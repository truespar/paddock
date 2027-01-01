// deltanet/band.cuh - the linear attention (GDN) of a decode walk in one
// launch, its state written once in sixteen tokens (slots 1221-1223).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after gemm/f16_dense.cuh (the f16 product, the device election).
//
// What a decode walk pays for this layer is its state's way from memory and
// back: 1 MB a sequence in f16, read and written every round, 17 MB a layer
// at eight sequences (twice that in f32), where the rest of the layer's planes
// are 34 in eight bits. The state need not move that often. With S' the state
// before a chunk of sixteen tokens, a later token t of the chunk wants
//
//   u = G S' k_t + sum_s<t  R(s, t) (k_s . k_t) d_s ,    d_t = b_t (v_t - u)
//   o = G S' q_t + sum_s<=t R(s, t) (k_s . q_t) d_s ,
//
// of which k_s and d_s are 12 KB a token over all heads. So S' stands in
// memory as it was a multiple of sixteen tokens after its sequence came into
// the band, in f16 and in the order the products read it, with a ring of the
// rows since beside it. A walk reads both, writes its rows behind them, and
// folds a chunk into S' once all of its tokens are the sequence's:
//
//   S' <- G S' + sum_s R(s, 15) k_s d_s^T.
//
// A row that a round takes back is a place in the ring that the next walk
// writes again: nothing is saved before a walk and nothing restored.
//
// Everything between the projections and the out projection's input is in
// here: the gates alpha and beta off the block input, the conv and its SiLU,
// the unit norms, the recurrence, the gated norm.
//
// A row's values are the same chain of operations whatever rows, sequences
// and launches are beside it, and wherever its chunk was cut into walks: a
// verify row is the decode tick's, bit for bit.
//
// A block is a value head of a run: eight warps of sixteen of its columns
// each, four tokens at a time.
#pragma once

struct PdGdnBand {
    // a head's width; tokens a chunk; of the conv; at a time
    static constexpr uint32_t D = 128u, C = 16u, TAPS = 4u, G = 4u;
    static constexpr uint32_t NW = D / 16u, NTH = NW * 32u;
    // rows a run, a chunk's at most
    static constexpr uint32_t MAXT = 16u;
    // a slot's rows: of the conv's input those before a walk and its own; of
    // the keys and writes a chunk's and what two walks put behind it
    static constexpr uint32_t RAW = TAPS - 1u + MAXT, RING = C - 1u + 2u * MAXT;
    static_assert(MAXT <= C, "a run ends in the chunk behind its first row's");
    // shared memory, in words.
    // [4][32][4]: four tokens' k and q, the right side of a product over a
    // head's 128
    static constexpr uint32_t KQ = 0u;
    // [8][32][4]: the chunk's k, the left side of the same
    static constexpr uint32_t KA = KQ + 512u;
    // [8][32][4]: the same k, the right side of a product over the chunk
    static constexpr uint32_t KT = KA + 1024u;
    // [4 tokens][2 kinds][4][2]: what the chunk's writes weigh, likewise
    static constexpr uint32_t WB = KT + 1024u;
    static constexpr uint32_t DIAG = WB + 64u;  // [4]: a token's own k . q
    // [16]: the chunk's decays, in logs
    static constexpr uint32_t LG = DIAG + 4u;
    static constexpr uint32_t SUMS = LG + 16u;  // [4 tokens][8 warps][2]
    // [8 values][8 warps]: alpha and beta in parts
    static constexpr uint32_t GATE = SUMS + 64u;
    static constexpr uint32_t WORDS = GATE + 64u;
    // what a slot has of a layer, in bytes: the state [hv][D][D] in f16, the
    // conv's inputs [RAW][channels] in f32, the ring's keys [RING][hk][D] and
    // writes [RING][hv][D] in f16 and decays [RING][hv]
    struct Slot {
        size_t raw, key, write, decay, bytes;
        uint32_t chan;
        __host__ __device__ __forceinline__ Slot(uint32_t hk, uint32_t hv)
            : raw((size_t)hv * D * D * 2u), key(raw + (size_t)RAW * (2u * hk + hv) * D * 4u),
              write(key + (size_t)RING * hk * D * 2u), decay(write + (size_t)RING * hv * D * 2u),
              bytes((decay + (size_t)RING * hv * 4u + 127u) & ~(size_t)127u),
              chan((2u * hk + hv) * D) {}
    };
};

// A run of a walk: rows off .. off + len of one slot's sequence, the first at
// `pos`. `base`: where the slot's state stands; `since`: where it came into the
// band, before which its rows are the window's. fresh: the state is still the
// slot's own plane's. to: the slot of the planes that slot 1223 writes.
struct PdGdnBandRun {
    uint32_t slot, off, len, pos, base, since, fresh, to;
};

struct PdGdnBandArgs {
    // [n][h] the block input, [n][2 hk D + hv D], [n][hv D]
    const float *x, *qkv, *z;
    const float *ab, *ssm_a, *dt, *conv, *nw;  // [2 hv][h], [hv], [hv], [2 hk D + hv D][4], [D]
    // [slots][hv][D][D] in the state class, [slots][3][2 hk D + hv D] in f32:
    // the slots' own
    const void* state;
    const float* win;
    unsigned char* band;  // [slots] PdGdnBand::Slot
    float* out;           // [n][hv D]
    const PdGdnBandRun* runs;
    float eps;
    // tiled: value head i reads key head i % hk, else i / (hv / hk). half: the
    // state class is f16, else f32
    uint32_t h, hk, hv, tiled, half;
};

#if PD_MMA_OK
__device__ __forceinline__ uint32_t pd_gnb_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float pd_gnb_lo(uint32_t v) {
    return __half2float(__low2half(*reinterpret_cast<const __half2*>(&v)));
}
__device__ __forceinline__ float pd_gnb_hi(uint32_t v) {
    return __half2float(__high2half(*reinterpret_cast<const __half2*>(&v)));
}
// loads whose place in the order of things stays
__device__ __forceinline__ uint4 pd_gnb_ld16(const void* p) {
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
// the state's own words, their lines leaving the L2 as `policy` says
__device__ __forceinline__ uint4 pd_gnb_state(const void* p, uint64_t policy) {
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(policy));
    return v;
}
__device__ __forceinline__ void pd_gnb_state(void* p, const uint32_t (&v)[4], uint64_t policy) {
    asm volatile("st.relaxed.gpu.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p),
                 "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "l"(policy)
                 : "memory");
}

struct PdGdnBandBlock {
    using Z = PdGdnBand;
    static constexpr uint32_t D = Z::D, C = Z::C;
    const PdGdnBandArgs& a;
    uint32_t* const sm;
    const uint32_t tid, w, lane, g, t, h, kh, col;  // a thread's columns: col, col + 8
    const bool keeps;                               // the key head's rows are this block's to keep
    const PdGdnBandRun u;
    const Z::Slot at;
    unsigned char* const mine;  // the slot's
    uint32_t s[8][4];  // the state: rows 16 i + {2t, 2t + 1}, {2t + 8, 2t + 9} of col, of col + 8
    // the chunk's writes: tokens {2t, 2t + 1} of col, of col + 8, {2t + 8, 2t +
    // 9} of col, of col + 8
    uint32_t d[4];

    __device__ __forceinline__ PdGdnBandBlock(const PdGdnBandArgs& a, uint32_t* sm,
                                              const PdGdnBandRun& run)
        : a(a), sm(sm), tid(threadIdx.x), w(tid >> 5), lane(tid & 31u), g(lane >> 2), t(lane & 3u),
          h(blockIdx.x), kh(a.tiled != 0u ? h % a.hk : h / (a.hv / a.hk)), col(w * 16u + g),
          keeps(a.tiled != 0u ? h < a.hk : h % (a.hv / a.hk) == 0u), u(run), at(a.hk, a.hv),
          mine(a.band + (size_t)run.slot * at.bytes) {}

    __device__ __forceinline__ float* smf(uint32_t i) const {
        return reinterpret_cast<float*>(sm + i);
    }
    __device__ __forceinline__ const __half* key(uint32_t pos) const {
        return reinterpret_cast<const __half*>(mine + at.key) +
               ((size_t)(pos % Z::RING) * a.hk + kh) * D;
    }
    __device__ __forceinline__ __half* write(uint32_t pos) const {
        return reinterpret_cast<__half*>(mine + at.write) +
               ((size_t)(pos % Z::RING) * a.hv + h) * D;
    }
    __device__ __forceinline__ float* decay(uint32_t pos) const {
        return reinterpret_cast<float*>(mine + at.decay) + (size_t)(pos % Z::RING) * a.hv + h;
    }
    __device__ __forceinline__ unsigned char* held(uint32_t i) const {
        return mine + (size_t)h * (D * D * 2u) + (w * 8u + i) * 512u + lane * 16u;
    }
    // where a lane's row x of the sixteen of part i lies in a slot's own state
    __device__ __forceinline__ size_t own_at(uint32_t slot, uint32_t i, uint32_t x) const {
        return (((size_t)slot * a.hv + h) * D + (i * 16u + t * 2u + (x >> 1) * 8u + (x & 1u))) * D +
               col;
    }

    // the state as it stands, off either arena
    __device__ __forceinline__ void load() {
        if (u.fresh != 0u) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i)
                #pragma unroll
                for (uint32_t o = 0; o < 2u; ++o) {
                    const size_t p = own_at(u.slot, i, o * 2u), q = own_at(u.slot, i, o * 2u + 1u);
                    if (a.half != 0u) {
                        const uint16_t* const v = reinterpret_cast<const uint16_t*>(a.state);
                        s[i][o * 2u] = v[p] | (uint32_t)v[q] << 16;
                        s[i][o * 2u + 1u] = v[p + 8u] | (uint32_t)v[q + 8u] << 16;
                    } else {
                        const float* const v = reinterpret_cast<const float*>(a.state);
                        s[i][o * 2u] = pd_gnb_h2(v[p], v[q]);
                        s[i][o * 2u + 1u] = pd_gnb_h2(v[p + 8u], v[q + 8u]);
                    }
                }
        } else {
            const uint64_t once = pd_l2_drop();
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint4 v = pd_gnb_state(held(i), once);
                s[i][0] = v.x, s[i][1] = v.y, s[i][2] = v.z, s[i][3] = v.w;
            }
        }
    }
    __device__ __forceinline__ void keep() const {
        const uint64_t once = pd_l2_drop();
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) pd_gnb_state(held(i), s[i], once);
    }
    // Where a pair of a key's values i, i + 1 of token (of the chunk) `s` lies
    // in KA, and value i of it in KT, as a half
    static __device__ __forceinline__ uint32_t ka(uint32_t s, uint32_t i) {
        return Z::KA + (i >> 4) * 128u + ((s & 7u) * 4u + (i >> 1 & 3u)) * 4u + (i >> 3 & 1u) * 2u +
               (s >> 3);
    }
    static __device__ __forceinline__ uint32_t kt(uint32_t s, uint32_t i) {
        return (Z::KT + (i >> 4) * 128u + ((i & 7u) * 4u + (s >> 1 & 3u)) * 4u +
                (i >> 3 & 1u) * 2u + (s >> 3)) *
                   2u +
               (s & 1u);
    }
    // Tokens [0, m) of the chunk at `base` off the ring: their keys to KA (and
    // KT), their writes to the lanes that hold them, their decays. The rest is
    // nought. A thread has eight values of a key.
    template <bool TURN>
    __device__ __forceinline__ void rows(uint32_t base, uint32_t m) {
        const uint32_t tok = tid >> 4, i0 = (tid & 15u) * 8u;
        uint4 k = make_uint4(0u, 0u, 0u, 0u);
        if (tok < m) k = pd_gnb_ld16(key(base + tok) + i0);
        float lg = 0.f;
        if (tid < m) lg = *decay(base + tid);
        uint32_t v[8];
        #pragma unroll
        for (uint32_t x = 0; x < 4u; ++x) {
            const uint32_t q = t * 2u + (x >> 1) * 8u + (x & 1u);
            v[x * 2u] = v[x * 2u + 1u] = 0u;
            if (q < m) {
                const uint16_t* const p = reinterpret_cast<const uint16_t*>(write(base + q)) + col;
                v[x * 2u] = p[0], v[x * 2u + 1u] = p[8];
            }
        }
        d[0] = v[0] | v[2] << 16, d[1] = v[1] | v[3] << 16, d[2] = v[4] | v[6] << 16,
        d[3] = v[5] | v[7] << 16;
        if (tid < C) smf(Z::LG)[tid] = lg;
        const uint32_t kv[4] = {k.x, k.y, k.z, k.w};
        #pragma unroll
        for (uint32_t x = 0; x < 4u; ++x) {
            sm[ka(tok, i0 + x * 2u)] = kv[x];
            if (TURN) {
                reinterpret_cast<uint16_t*>(sm)[kt(tok, i0 + x * 2u)] = (uint16_t)kv[x];
                reinterpret_cast<uint16_t*>(sm)[kt(tok, i0 + x * 2u + 1u)] =
                    (uint16_t)(kv[x] >> 16);
            }
        }
    }
    // the chunk's keys as a product over its tokens wants them, off KA
    __device__ __forceinline__ void turn() const {
        const uint32_t tok = tid >> 4, i0 = (tid & 15u) * 8u;
        #pragma unroll
        for (uint32_t x = 0; x < 4u; ++x) {
            const uint32_t v = sm[ka(tok, i0 + x * 2u)];
            reinterpret_cast<uint16_t*>(sm)[kt(tok, i0 + x * 2u)] = (uint16_t)v;
            reinterpret_cast<uint16_t*>(sm)[kt(tok, i0 + x * 2u + 1u)] = (uint16_t)(v >> 16);
        }
    }
    // the decays' logs summed from the chunk's first token on
    __device__ __forceinline__ void logs(float (&l)[17]) const {
        l[0] = 0.f;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; i += 4u) {
            const float4 v = *reinterpret_cast<const float4*>(smf(Z::LG) + i);
            l[i + 1u] = l[i] + v.x, l[i + 2u] = l[i + 1u] + v.y, l[i + 3u] = l[i + 2u] + v.z,
                  l[i + 4u] = l[i + 3u] + v.w;
        }
    }
    // (no index into registers: the stack is slow)
    static __device__ __forceinline__ float at_place(const float (&l)[17], uint32_t i) {
        float v = 0.f;
        #pragma unroll
        for (uint32_t k = 0; k < 17u; ++k) v = k == i ? l[k] : v;
        return v;
    }
    // the chunk into the state: KT, d and LG behind a barrier. F: what each of
    // its values goes through as it is done
    template <class F>
    __device__ __forceinline__ void fold(F land) {
        float l[17];
        logs(l);
        const float all = expf(l[16]);
        uint32_t e[4];
        {
            float r[4];
            #pragma unroll
            for (uint32_t x = 0; x < 4u; ++x)
                r[x] = expf(l[16] - at_place(l, t * 2u + (x >> 1) * 8u + (x & 1u) + 1u));
            #pragma unroll
            for (uint32_t x = 0; x < 4u; ++x)
                e[x] = pd_gnb_h2(pd_gnb_lo(d[x]) * r[x & 2u], pd_gnb_hi(d[x]) * r[(x & 2u) + 1u]);
        }
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint4 b = *reinterpret_cast<const uint4*>(sm + Z::KT + i * 128u + lane * 4u);
            #pragma unroll
            for (uint32_t o = 0; o < 2u; ++o) {
                float c[4] = {pd_gnb_lo(s[i][o * 2u]) * all, pd_gnb_hi(s[i][o * 2u]) * all,
                              pd_gnb_lo(s[i][o * 2u + 1u]) * all,
                              pd_gnb_hi(s[i][o * 2u + 1u]) * all};
                const uint32_t r[2] = {o == 0u ? b.x : b.z, o == 0u ? b.y : b.w};
                pd_f16_mma(c, e, r);
                land(i, o, c);
            }
        }
    }
    __device__ __forceinline__ void fold() {
        fold([&](uint32_t i, uint32_t o, const float (&c)[4]) {
            s[i][o * 2u] = pd_gnb_h2(c[0], c[1]), s[i][o * 2u + 1u] = pd_gnb_h2(c[2], c[3]);
        });
    }

    // ---- four tokens: rows n0 .. of the run, `n` of them its own; places p0
    // .. of the chunk ----

    // the conv's input at row i of the run
    __device__ __forceinline__ const float* raw(int32_t i) const {
        if (i >= 0) return a.qkv + (size_t)(u.off + i) * at.chan;
        const uint32_t p = u.pos + i;
        if ((int32_t)(p - u.since) >= 0)
            return reinterpret_cast<const float*>(mine + at.raw) + (size_t)(p % Z::RAW) * at.chan;
        return a.win + ((size_t)u.slot * (Z::TAPS - 1u) + (Z::TAPS - 1u + p - u.since)) * at.chan;
    }
    // alpha and beta of four rows, each in eight parts: what a warp has of
    // them. The walk's first four rows wait for the launch ahead here: the
    // weights need not, and nothing in front of this reads what it writes
    __device__ __forceinline__ void gates(uint32_t n0, uint32_t n) const {
        float v[8];
        const uint32_t k = tid * 8u;
        float4 wa[2][2];
        #pragma unroll
        for (uint32_t b = 0; b < 2u; ++b)
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i)
                wa[b][i] = *reinterpret_cast<const float4*>(a.ab + (size_t)(b * a.hv + h) * a.h +
                                                            k + i * 4u);
        if (n0 == 0u) PD_PDL_ARM_WAIT();
        #pragma unroll
        for (uint32_t x = 0; x < 4u; ++x) {
            const float* const p = a.x + (size_t)(u.off + n0 + (x < n ? x : 0u)) * a.h + k;
            const float4 x0 = *reinterpret_cast<const float4*>(p),
                         x1 = *reinterpret_cast<const float4*>(p + 4);
            #pragma unroll
            for (uint32_t b = 0; b < 2u; ++b) {
                const float4 &q = wa[b][0], &r = wa[b][1];
                float y = q.x * x0.x;
                y = fmaf(q.y, x0.y, y), y = fmaf(q.z, x0.z, y), y = fmaf(q.w, x0.w, y);
                y = fmaf(r.x, x1.x, y), y = fmaf(r.y, x1.y, y), y = fmaf(r.z, x1.z, y),
                y = fmaf(r.w, x1.w, y);
                v[x * 2u + b] = y;
            }
        }
        // a lane ends with one of the eight: the halves change lanes, then the
        // quarters ..
        const bool b4 = (lane & 16u) != 0u, b3 = (lane & 8u) != 0u, b2 = (lane & 4u) != 0u;
        float p[4], q[2], r;
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            p[i] =
                (b4 ? v[4u + i] : v[i]) + __shfl_xor_sync(0xffffffffu, b4 ? v[i] : v[4u + i], 16);
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i)
            q[i] = (b3 ? p[2u + i] : p[i]) + __shfl_xor_sync(0xffffffffu, b3 ? p[i] : p[2u + i], 8);
        r = (b2 ? q[1] : q[0]) + __shfl_xor_sync(0xffffffffu, b2 ? q[0] : q[1], 4);
        r += __shfl_xor_sync(0xffffffffu, r, 2);
        r += __shfl_xor_sync(0xffffffffu, r, 1);
        if (t == 0u) smf(Z::GATE)[((b4 ? 4u : 0u) + (b3 ? 2u : 0u) + (b2 ? 1u : 0u)) * 8u + w] = r;
    }
    __device__ __forceinline__ float eight(uint32_t i) const {  // a value's parts
        const float4 p = *reinterpret_cast<const float4*>(smf(i)),
                     q = *reinterpret_cast<const float4*>(smf(i + 4u));
        return ((p.x + p.y) + (p.z + p.w)) + ((q.x + q.y) + (q.z + q.w));
    }
    static __device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
    // the sum over a token's lanes of a warp
    static __device__ __forceinline__ float over_g(float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        return v + __shfl_xor_sync(0xffffffffu, v, 16);
    }
    __device__ __forceinline__ void tokens(uint32_t n0, uint32_t n, uint32_t p0) {
        const bool on = t < n;  // the lane's token
        const uint32_t pos = u.pos + n0 + t, at_chunk = p0 + t, e = w * 16u + g * 2u;
        const uint32_t kdim = a.hk * D, cq = kh * D + e, ck = kdim + kh * D + e,
                       cv = 2u * kdim + h * D + col;
        float q[2], k[2], v[2];
        float2 raw_q, raw_k, raw_v;
        {
            float2 xq[4], xk[4], xv[4];
            #pragma unroll
            for (uint32_t b = 0; b < 4u; ++b) {  // the row itself last
                const float* const r = raw((int32_t)(n0 + (on ? t : 0u)) - 3 + (int32_t)b);
                xq[b] = *reinterpret_cast<const float2*>(r + cq);
                xk[b] = *reinterpret_cast<const float2*>(r + ck);
                xv[b] = make_float2(r[cv], r[cv + 8u]);
            }
            const float4 w0 = *reinterpret_cast<const float4*>(a.conv + (size_t)cq * 4u),
                         w1 = *reinterpret_cast<const float4*>(a.conv + (size_t)cq * 4u + 4u);
            const float4 w2 = *reinterpret_cast<const float4*>(a.conv + (size_t)ck * 4u),
                         w3 = *reinterpret_cast<const float4*>(a.conv + (size_t)ck * 4u + 4u);
            const float4 w4 = *reinterpret_cast<const float4*>(a.conv + (size_t)cv * 4u),
                         w5 = *reinterpret_cast<const float4*>(a.conv + (size_t)cv * 4u + 32u);
            auto conv = [](const float4& c, float x0, float x1, float x2, float x3) {
                return silu(fmaf(c.w, x3, fmaf(c.z, x2, fmaf(c.y, x1, c.x * x0))));
            };
            q[0] = conv(w0, xq[0].x, xq[1].x, xq[2].x, xq[3].x),
            q[1] = conv(w1, xq[0].y, xq[1].y, xq[2].y, xq[3].y);
            k[0] = conv(w2, xk[0].x, xk[1].x, xk[2].x, xk[3].x),
            k[1] = conv(w3, xk[0].y, xk[1].y, xk[2].y, xk[3].y);
            v[0] = conv(w4, xv[0].x, xv[1].x, xv[2].x, xv[3].x),
            v[1] = conv(w5, xv[0].y, xv[1].y, xv[2].y, xv[3].y);
            raw_q = xq[3], raw_k = xk[3], raw_v = xv[3];
        }
        const float* const zp = a.z + ((size_t)(u.off + n0 + (on ? t : 0u)) * a.hv + h) * D + col;
        const float z0 = zp[0], z1 = zp[8];
        {
            const float sq = over_g(fmaf(q[0], q[0], q[1] * q[1])),
                        sk = over_g(fmaf(k[0], k[0], k[1] * k[1]));
            if (g == 0u) {
                smf(Z::SUMS)[t * 16u + w] = sq;
                smf(Z::SUMS)[t * 16u + 8u + w] = sk;
            }
        }
        __syncthreads();
        // the unit norms, the gates
        const float rq = rsqrtf(eight(Z::SUMS + t * 16u) + 1e-6f),
                    rk = rsqrtf(eight(Z::SUMS + t * 16u + 8u) + 1e-6f);
        const float beta = 1.0f / (1.0f + expf(-eight(Z::GATE + (t * 2u + 1u) * 8u)));
        const uint32_t hq = on ? pd_gnb_h2(q[0] * rq, q[1] * rq) : 0u,
                       hk = on ? pd_gnb_h2(k[0] * rk, k[1] * rk) : 0u;
        if (tid < 4u && on) {
            const float ax = eight(Z::GATE + t * 2u * 8u) + a.dt[h];
            const float lg = a.ssm_a[h] * (fmaxf(ax, 0.0f) + log1pf(expf(-fabsf(ax))));
            smf(Z::LG)[at_chunk] = lg;
            *decay(pos) = lg;
        }
        // (vector 0's)
        const uint32_t to =
            Z::KQ + (e >> 5) * 128u + (e >> 4 & 1u) * 2u + (e >> 3 & 1u) + (e >> 1 & 3u) * 4u;
        sm[to + t * 2u * 16u] = hk;
        sm[to + (t * 2u + 1u) * 16u] = hq;
        if (on) {
            sm[ka(at_chunk, e)] = hk;
            float* const rr =
                reinterpret_cast<float*>(mine + at.raw) + (size_t)(pos % Z::RAW) * at.chan;
            if (keeps) {
                *reinterpret_cast<uint32_t*>(const_cast<__half*>(key(pos)) + e) = hk;
                *reinterpret_cast<float2*>(rr + cq) = raw_q;
                *reinterpret_cast<float2*>(rr + ck) = raw_k;
            }
            rr[cv] = raw_v.x, rr[cv + 8u] = raw_v.y;
        }
        __syncthreads();
        // S' k and S' q: [two columns][token t's k, its q]
        float ab[4] = {0.f, 0.f, 0.f, 0.f};
        uint4 b[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            b[i] = *reinterpret_cast<const uint4*>(sm + Z::KQ + i * 128u + lane * 4u);
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t b0[2] = {b[i].x, b[i].y}, b1[2] = {b[i].z, b[i].w};
            pd_f16_mma(ab, s[i * 2u], b0);
            pd_f16_mma(ab, s[i * 2u + 1u], b1);
        }
        float l[17];
        logs(l);
        const float here = at_place(l, min(at_chunk, 15u) + 1u), decayed = expf(here);
        if (w == 0u) {
            // the chunk's keys by the four tokens' keys and queries, and what
            // that makes of a write since then
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint4 k0 = *reinterpret_cast<const uint4*>(sm + Z::KA + i * 256u + lane * 4u),
                            k1 = *reinterpret_cast<const uint4*>(sm + Z::KA + i * 256u + 128u +
                                                                 lane * 4u);
                const uint32_t a0[4] = {k0.x, k0.y, k0.z, k0.w}, a1[4] = {k1.x, k1.y, k1.z, k1.w};
                const uint32_t b0[2] = {b[i].x, b[i].y}, b1[2] = {b[i].z, b[i].w};
                pd_f16_mma(c, a0, b0);
                pd_f16_mma(c, a1, b1);
            }
            __half* const wb = reinterpret_cast<__half*>(sm + Z::WB) + t * 32u;
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t q = g + i * 8u, place = (q >> 1 & 3u) * 4u + i * 2u + (q & 1u);
                const float r = expf(here - at_place(l, q + 1u));
                wb[place] = __float2half_rn(q < at_chunk ? c[i * 2u] * r : 0.f);
                wb[16u + place] = __float2half_rn(q < at_chunk ? c[i * 2u + 1u] * r : 0.f);
                if (q == at_chunk) smf(Z::DIAG)[t] = c[i * 2u + 1u];
            }
        }
        __syncthreads();
        // token by token: what the state gives and the chunk's writes before
        // it, its own write, its output
        float o0 = 0.f, o1 = 0.f;
        uint32_t mine = 0u;
        const float own = smf(Z::DIAG)[t];
        #pragma unroll 1
        for (uint32_t x = 0; x < n; ++x) {
            const uint2 wv =
                *reinterpret_cast<const uint2*>(sm + Z::WB + x * 16u + (g & 1u) * 8u + t * 2u);
            const uint32_t r[2] = {wv.x, wv.y};
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            pd_f16_mma(c, d, r);
            const uint32_t pair = pd_gnb_h2(beta * (v[0] - fmaf(decayed, ab[0], c[0])),
                                            beta * (v[1] - fmaf(decayed, ab[2], c[2])));
            if (t == x) {
                mine = pair;
                o0 = fmaf(own, pd_gnb_lo(pair), fmaf(decayed, ab[1], c[1])),
                o1 = fmaf(own, pd_gnb_hi(pair), fmaf(decayed, ab[3], c[3]));
            }
            const uint32_t got = __shfl_sync(0xffffffffu, pair, (int)((lane & ~3u) | x)),
                           p = p0 + x;
            if ((p >> 1 & 3u) == t) {
                const uint32_t lo = (p & 1u) != 0u ? got << 16 : got & 0xFFFFu,
                               hi = (p & 1u) != 0u ? got & 0xFFFF0000u : got >> 16;
                if (p < 8u) d[0] |= lo, d[1] |= hi;
                else d[2] |= lo, d[3] |= hi;
            }
        }
        const float so = over_g(fmaf(o0, o0, o1 * o1));
        if (g == 0u) smf(Z::SUMS)[t * 16u + w] = so;
        __syncthreads();
        // (a query is of length one here, 1 / sqrt(D) in the recurrence: the
        // norm's mean takes that in)
        const float inv = rsqrtf(fmaf(eight(Z::SUMS + t * 16u), 1.0f / (float)(D * D), a.eps)) *
                          0.08838834764831845f;
        if (on) {
            float* const y = a.out + ((size_t)(u.off + n0 + t) * a.hv + h) * D + col;
            y[0] = a.nw[col] * (o0 * inv) / (1.0f + expf(-z0));
            y[8] = a.nw[col + 8u] * (o1 * inv) / (1.0f + expf(-z1));
            uint16_t* const to_d = reinterpret_cast<uint16_t*>(write(pos)) + col;
            to_d[0] = (uint16_t)mine, to_d[8] = (uint16_t)(mine >> 16);
        }
    }

    __device__ __forceinline__ void run() {
        load();
        // the chunk the state stands before, and its tokens
        uint32_t base = u.base, m = u.pos - u.base;
        if (m >= C) {
            rows<true>(base, C);
            __syncthreads();
            fold();
            keep();
            __syncthreads();
            base += C, m -= C;
        } else if (u.fresh != 0u) {
            keep();
        }
        rows<false>(base, m);
        PD_PDL_RELEASE();
        for (uint32_t n0 = 0; n0 < u.len;) {
            const uint32_t n = min(min(Z::G, u.len - n0), C - m);
            gates(n0, n);
            tokens(n0, n, m);
            n0 += n, m += n;
            // the walk goes on past the chunk's end: so does the state, in here
            if (m == C && n0 < u.len) {
                turn();
                __syncthreads();
                fold();
                __syncthreads();
                d[0] = d[1] = d[2] = d[3] = 0u, m = 0u;
                if (tid < C) smf(Z::LG)[tid] = 0.f;
            }
            __syncthreads();
        }
    }
    // the sequence's state and conv window at `pos` into slot `to` of `state`
    // and `win` (which may be the ones it came from)
    __device__ __forceinline__ void leave(void* state, float* win) {
        for (uint32_t c = h * Z::NTH + tid; c < at.chan; c += a.hv * Z::NTH) {
            float v[Z::TAPS - 1u];
            #pragma unroll
            for (uint32_t i = 0; i < Z::TAPS - 1u; ++i)
                v[i] = raw((int32_t)i - (int32_t)(Z::TAPS - 1u))[c];
            #pragma unroll
            for (uint32_t i = 0; i < Z::TAPS - 1u; ++i)
                win[((size_t)u.to * (Z::TAPS - 1u) + i) * at.chan + c] = v[i];
        }
        load();
        uint32_t base = u.base, m = u.pos - u.base;
        if (m >= C) {
            rows<true>(base, C);
            __syncthreads();
            fold();
            __syncthreads();
            base += C, m -= C;
        }
        rows<true>(base, m);
        __syncthreads();
        fold([&](uint32_t i, uint32_t o, const float (&c)[4]) {
            const size_t p = own_at(u.to, i, o * 2u), q = own_at(u.to, i, o * 2u + 1u);
            if (a.half != 0u) {
                __half* const v = reinterpret_cast<__half*>(state);
                v[p] = __float2half_rn(c[0]), v[q] = __float2half_rn(c[1]);
                v[p + 8u] = __float2half_rn(c[2]), v[q + 8u] = __float2half_rn(c[3]);
            } else {
                float* const v = reinterpret_cast<float*>(state);
                v[p] = c[0], v[q] = c[1], v[p + 8u] = c[2], v[q + 8u] = c[3];
            }
        });
    }
};
#endif  // PD_MMA_OK

__global__ void __launch_bounds__(PdGdnBand::NTH, 2) pd_gdn_band_kernel(const PdGdnBandArgs a) {
#if PD_MMA_OK
    extern __shared__ __align__(16) uint32_t pd_gnb_sm[];
    PdGdnBandBlock k(a, pd_gnb_sm, a.runs[blockIdx.y]);
    k.run();
#else
    (void)a;
#endif
}
__global__ void __launch_bounds__(PdGdnBand::NTH, 2)
    pd_gdn_band_leave_kernel(const PdGdnBandArgs a, void* state, float* win) {
#if PD_MMA_OK
    extern __shared__ __align__(16) uint32_t pd_gnb_sm[];
    PdGdnBandBlock k(a, pd_gnb_sm, a.runs[blockIdx.y]);
    k.leave(state, win);
#else
    (void)a;
    (void)state;
    (void)win;
#endif
}

// 1221: the bytes a slot of slots 1222 and 1223 has of a layer with hk key and
// hv value heads of d, a conv of `taps` and runs of up to `run` rows. 0 where
// the device does not elect the launch, the layer is not its own or the state
// class is neither f16 nor f32.
PD_EXPORT unsigned long long pd_gdn_band_slot(uint32_t hk, uint32_t hv, uint32_t d, uint32_t taps,
                                              uint32_t run) {
#ifdef PD_BS_HOST
    using Z = PdGdnBand;
    const int cls = pd_dns_state_class();
    if (!pd_f16_blk_gb10() || (cls != 0 && cls != 2) || d != Z::D || taps != Z::TAPS ||
        run > Z::MAXT || hk == 0u || hv % hk != 0u)
        return 0u;
    return Z::Slot(hk, hv).bytes;
#else
    (void)hk;
    (void)hv;
    (void)d;
    (void)taps;
    (void)run;
    return 0u;
#endif
}

// 1222: the linear attention of a decode walk from its projections to the out
// projection's rows: out[n][hv d] off the block input x[n][h], qkv[n][2 hk d +
// hv d] and z[n][hv d]. ab[2 hv][h], ssm_a[hv], dt[hv]: the gates' weights;
// conv[2 hk d + hv d][4]; norm_w[d]. runs[n_runs]: each a slot's next rows
// (PdGdnBandRun). band: [slots] of slot 1221's bytes, any before a slot's
// first run, which is `fresh` and comes from state[slots][hv][d][d], in the
// state class (f16 or f32); win[slots][3][2 hk d + hv d], f32, is read until
// three rows lie behind it. Both stay as they are. A run that begins 16 tokens
// or more after `base` moves the slot's state on by 16. The launch ahead on
// the stream may write x, qkv and z and none of the other planes, which are
// read before it has ended. A row's bits depend neither on the rows beside it
// nor on how its sequence came in runs. -1: declined, nothing touched.
PD_EXPORT int pd_gdn_band(const void* x, const void* qkv, const void* z, const void* ab,
                          const void* ssm_a, const void* dt, const void* conv, const void* norm_w,
                          const void* state, const void* win, void* band, void* out,
                          const void* runs, uint32_t n_runs, float eps, uint32_t h, uint32_t hk,
                          uint32_t hv, uint32_t tiled, void* stream) {
#ifdef PD_BS_HOST
    using Z = PdGdnBand;
    if (pd_gdn_band_slot(hk, hv, Z::D, Z::TAPS, 1u) == 0u || h != Z::NTH * 8u) return -1;
    if (n_runs == 0u) return 0;
    const PdGdnBandArgs a = {(const float*)x,
                             (const float*)qkv,
                             (const float*)z,
                             (const float*)ab,
                             (const float*)ssm_a,
                             (const float*)dt,
                             (const float*)conv,
                             (const float*)norm_w,
                             state,
                             (const float*)win,
                             (unsigned char*)band,
                             (float*)out,
                             (const PdGdnBandRun*)runs,
                             eps,
                             h,
                             hk,
                             hv,
                             tiled,
                             pd_dns_state_class() == 2 ? 1u : 0u};
    pd_pdl_go(pd_gdn_band_kernel, dim3(hv, n_runs), dim3(Z::NTH), Z::WORDS * 4u,
              (cudaStream_t)stream, a);
    return pd_launch_status();
#else
    (void)x;
    (void)qkv;
    (void)z;
    (void)ab;
    (void)ssm_a;
    (void)dt;
    (void)conv;
    (void)norm_w;
    (void)state;
    (void)win;
    (void)band;
    (void)out;
    (void)runs;
    (void)n_runs;
    (void)eps;
    (void)h;
    (void)hk;
    (void)hv;
    (void)tiled;
    (void)stream;
    return -1;
#endif
}

// 1223: what slot 1222's slots stand for: the state at `pos` of each run (its
// rows up to there, at most 31 behind `base`) into slot `to` of to_state, in
// the state class, the conv's last three inputs into that of to_win. The band
// stays as it is. win: the window slot 1222 reads; to_win may be it. No run is
// `fresh`: this launch has no state to take one from. -1: declined, nothing
// touched.
PD_EXPORT int pd_gdn_band_leave(const void* win, const void* band, const void* runs,
                                uint32_t n_runs, void* to_state, void* to_win, uint32_t hk,
                                uint32_t hv, uint32_t tiled, void* stream) {
#ifdef PD_BS_HOST
    using Z = PdGdnBand;
    if (pd_gdn_band_slot(hk, hv, Z::D, Z::TAPS, 1u) == 0u) return -1;
    if (n_runs == 0u) return 0;
    PdGdnBandArgs a = {};
    a.win = (const float*)win, a.band = (unsigned char*)band, a.runs = (const PdGdnBandRun*)runs,
    a.hk = hk, a.hv = hv, a.tiled = tiled, a.half = pd_dns_state_class() == 2 ? 1u : 0u;
    pd_gdn_band_leave_kernel<<<dim3(hv, n_runs), dim3(Z::NTH), Z::WORDS * 4u,
                               (cudaStream_t)stream>>>(a, to_state, (float*)to_win);
    return pd_launch_status();
#else
    (void)win;
    (void)band;
    (void)runs;
    (void)n_runs;
    (void)to_state;
    (void)to_win;
    (void)hk;
    (void)hv;
    (void)tiled;
    (void)stream;
    return -1;
#endif
}
