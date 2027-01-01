// The hyper-connection pass of a prompt walk over an f16 state, from a
// sublayer's output to the next one's input, in four launches: the combine
// with the next mix's norm, the low-rank down plane (split over K, then its
// combine), and the up plane with the gated mix in its epilogue. The planes
// the longer chain moves in between never land: the f32 normalized state, the
// [rows][hc * hidden] gate, and the low-rank rows' f32 copy. Every output is
// that chain's bit for bit - slot 1067's combine, slot 1182's GEMMs,
// pd_q4x_scale_silu, pd_q4x_hc_mix. Included by pack.cu after
// gemm/bf16_inv.cuh; the state's f16 load and store are qwen4exp.cuh's PdH.

// ---- the combine, and the norm of what it stores ----------------------------
// A block takes `per` rows, one after another, with all four streams of a row
// at once: each thread holds one float4 of each stream from the state's load
// to the narrowed store, so the state is read once and the sublayer's output
// once a row (a block a stream read both again), and the norm's weight stays
// in registers over the block's rows. The sum of squares is reduced as slot
// 1067 reduces it: a warp's tree, then the warps in order.
__global__ __launch_bounds__(1024) void pd_q4x_combine_norm_rn16_kernel(
        __half* __restrict__ h, const float* __restrict__ block_out, const float* __restrict__ inj,
        const float* __restrict__ norm_w, float* __restrict__ nscale, __nv_bfloat16* __restrict__ xn16,
        uint32_t hidden, uint32_t rows, uint32_t per, float eps) {
    constexpr uint32_t HC = 4u;
    __shared__ float wsum[HC][32];
    __shared__ float s_inv[HC];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, nw = blockDim.x >> 5;
    const uint32_t n4 = hidden >> 2;
    float4 w[HC];
    #pragma unroll
    for (uint32_t s = 0; s < HC; ++s) w[s] = reinterpret_cast<const float4*>(norm_w)[(size_t)s * n4 + tid];
    const uint32_t end = min(rows, (blockIdx.x + 1u) * per);
    for (uint32_t r = blockIdx.x * per; r < end; ++r) {
        const float4 bv = reinterpret_cast<const float4*>(block_out)[(size_t)r * n4 + tid];
        const float4 lg = reinterpret_cast<const float4*>(inj)[r];
        const float gi[HC] = {lg.x, lg.y, lg.z, lg.w};
        __half* hr = h + (size_t)r * HC * hidden;
        float4 v[HC];
        #pragma unroll
        for (uint32_t s = 0; s < HC; ++s) {
            const float wgt = 2.0f * pd_q4x_sig(gi[s] / (float)HC);
            const size_t at = (size_t)s * hidden + (size_t)tid * 4u;
            float4 x = PdH<__half>::ld4(hr, at);
            x.x += bv.x * wgt; x.y += bv.y * wgt;
            x.z += bv.z * wgt; x.w += bv.w * wgt;
            x = PdH<__half>::round4(x);
            PdH<__half>::st4(hr, at, x);
            v[s] = x;
            float acc = 0.0f;
            acc += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            for (uint32_t k = 16; k > 0; k >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, k);
            if (lane == 0) wsum[s][warp] = acc;
        }
        __syncthreads();
        if (tid < HC) {
            float t = 0.0f;
            for (uint32_t i = 0; i < nw; ++i) t += wsum[tid][i];
            s_inv[tid] = 1.0f / sqrtf(t / (float)hidden + eps);
            nscale[(size_t)r * HC + tid] = s_inv[tid];
        }
        __syncthreads();
        __nv_bfloat162* m2 = reinterpret_cast<__nv_bfloat162*>(xn16 + (size_t)r * HC * hidden);
        #pragma unroll
        for (uint32_t s = 0; s < HC; ++s) {
            const float inv = s_inv[s];
            const float4 x = v[s], wv = w[s];
            float4 o;
            o.x = x.x * inv + (x.x * inv) * wv.x;
            o.y = x.y * inv + (x.y * inv) * wv.y;
            o.z = x.z * inv + (x.z * inv) * wv.z;
            o.w = x.w * inv + (x.w * inv) * wv.w;
            const size_t at = (size_t)s * (hidden >> 1) + 2u * tid;
            m2[at] = __floats2bfloat162_rn(o.x, o.y);
            m2[at + 1u] = __floats2bfloat162_rn(o.z, o.w);
        }
    }
}

// ---- the up plane with the mix in its epilogue ------------------------------
// W is the plane pd_bf16_hcmix_permute lays out: rows (d / 8) * 32 + s * 8 +
// d % 8, so an m16n8k16 pair of a warp's fragments holds the four streams'
// gates of one output element. The normalized state they weigh is rebuilt from
// the f16 state with the combine's expression off its 1/rms, as slot 608 does
// for a Q8_0 plane; the tile's share of the state rides a cp.async group of
// its own beside the ring's first stages. K is one slab (PD_BF16_SQ_SLAB), so
// the gates are slot 1182's on any tile.
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT, uint32_t RG, uint32_t CG>
struct PdHcUp {
    static constexpr uint32_t KPAD = KT + 8u, D = BM / 4u, HPAD = BM + 8u;
    static constexpr uint32_t SMEM = ST * (BM + BN) * KPAD * 2u;
    static_assert(BN * HPAD * 2u <= SMEM, "the state's share fits the ring");
};

// The mix, from a warp's gates `acc` and its tile's share `sh_h` [BN][HPAD] of
// the state, D elements of each stream one after another.
template <uint32_t RG, uint32_t CG, uint32_t D, uint32_t HPAD>
__device__ __forceinline__ void pd_q4x_hc_mix_land(
        const float (&acc)[RG][CG][4], const __half* sh_h, const float* __restrict__ norm_w,
        const float* __restrict__ nscale, float* __restrict__ out, __nv_bfloat16* __restrict__ out16,
        __half* __restrict__ wire, uint32_t hidden, uint32_t N, uint32_t wr, uint32_t wc, uint32_t d0,
        uint32_t col_base, uint32_t g, uint32_t t) {
    #pragma unroll
    for (uint32_t rp = 0; rp < RG / 2u; ++rp) {
        const uint32_t dt = ((wr >> 5) + rp) * 8u + g, d = d0 + dt;
        if (d >= hidden) continue;
        float w[4];
        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) w[s] = norm_w[(size_t)s * hidden + d];
        #pragma unroll
        for (uint32_t cg = 0; cg < CG; ++cg)
            #pragma unroll
            for (uint32_t e = 0; e < 2u; ++e) {
                const uint32_t ct = wc + cg * 8u + 2u * t + e, c = col_base + ct;
                if (c >= N) continue;
                const float4 n4 = reinterpret_cast<const float4*>(nscale)[c];
                const float ns[4] = {n4.x, n4.y, n4.z, n4.w};
                float a = 0.0f;
                #pragma unroll
                for (uint32_t s = 0; s < 4u; ++s) {
                    const float v = __half2float(sh_h[ct * HPAD + s * D + dt]), inv = ns[s];
                    const float xn = v * inv + (v * inv) * w[s];
                    a += pd_q4x_sig(acc[2u * rp + (s >> 1)][cg][(s & 1u) * 2u + e]) * xn;
                }
                const size_t at = (size_t)c * hidden + d;
                float v = a / 4.0f;
                if (wire) {
                    // the value as the other ranks receive it
                    const __half r = __float2half_rn(v);
                    wire[at] = r;
                    v = __half2float(r);
                }
                out[at] = v;
                if (out16) out16[at] = __float2bfloat16(v);
            }
    }
}

template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT, uint32_t RG, uint32_t CG>
__global__ void __launch_bounds__(NW * 32u) pd_q4x_hc_up_mix_kernel(
        const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X, const __half* __restrict__ h,
        const float* __restrict__ norm_w, const float* __restrict__ nscale, float* __restrict__ out,
        __nv_bfloat16* __restrict__ out16, __half* __restrict__ wire, uint32_t K, uint32_t hidden, uint32_t N) {
#if PD_BF16MMA_OK
    using T = PdHcUp<BM, BN, NW, ST, KT, RG, CG>;
    constexpr uint32_t NTH = NW * 32u, WM = RG * 16u, WN = CG * 8u, WR = BM / WM, KPAD = T::KPAD, H8 = KT / 8u;
    static_assert(WR * (BN / WN) == NW && WM * WR == BM && (BN / WN) * WN == BN, "tile cover");
    static_assert(RG % 2u == 0u && BM % 32u == 0u, "a fragment pair holds the four streams");
    extern __shared__ __align__(16) __nv_bfloat16 pd_hcup_dyn[];
    auto sh_a = reinterpret_cast<__nv_bfloat16(*)[BM * KPAD]>(pd_hcup_dyn);
    auto sh_b = reinterpret_cast<__nv_bfloat16(*)[BN * KPAD]>(pd_hcup_dyn + ST * BM * KPAD);
    auto sh_h = reinterpret_cast<__half(*)[T::HPAD]>(pd_hcup_dyn);
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = (warp % WR) * WM, wc = (warp / WR) * WN;
    const uint32_t row_base = blockIdx.x * BM, col_base = blockIdx.y * BN, M = 4u * hidden, d0 = row_base >> 2;
    auto stage = [&](uint32_t k0, uint32_t buf) {
        #pragma unroll
        for (uint32_t i = tid; i < BM * H8; i += NTH) {
            const uint32_t row = i / H8, h8 = (i % H8) * 8u, gk = k0 + h8;
            pd_bf16m_cpa16(&sh_a[buf][row * KPAD + h8], W + (size_t)(row_base + row) * K + gk,
                           row_base + row < M && gk + 8u <= K);
        }
        #pragma unroll
        for (uint32_t i = tid; i < BN * H8; i += NTH) {
            const uint32_t col = i / H8, h8 = (i % H8) * 8u, gk = k0 + h8;
            pd_bf16m_cpa16(&sh_b[buf][col * KPAD + h8], X + (size_t)(col_base + col) * K + gk,
                           col_base + col < N && gk + 8u <= K);
        }
    };
    // the tile's elements of the state, stream after stream of a row
    auto state = [&] {
        constexpr uint32_t Q = T::D / 8u;
        #pragma unroll
        for (uint32_t i = tid; i < BN * 4u * Q; i += NTH) {
            const uint32_t q = i % Q, s = i / Q % 4u, c = i / (4u * Q);
            const bool ok = col_base + c < N && d0 + q * 8u < hidden;
            pd_bf16m_cpa16(&sh_h[c][s * T::D + q * 8u],
                           h + (size_t)(col_base + c) * M + (size_t)s * hidden + d0 + q * 8u, ok);
        }
    };
    const uint32_t l7 = lane & 7u, a_roff = ((lane & 8u) ? 8u : 0u) + l7;
    const uint32_t a_kof = (lane & 16u) ? 8u : 0u, b_kof = (lane & 8u) ? 8u : 0u;
    float acc[RG][CG][4] = {};
    #pragma unroll
    for (uint32_t s = 0; s < ST - 1u; ++s) {
        if (s * KT < K) stage(s * KT, s);
        pd_bf16m_cpa_commit();
    }
    uint32_t p = 0;
    for (uint32_t k0 = 0; k0 < K; k0 += KT) {
        const uint32_t pre = k0 + (ST - 1u) * KT;
        if (pre < K) stage(pre, (p + ST - 1u) % ST);
        pd_bf16m_cpa_commit();
        pd_bf16m_cpa_waitN<(int)ST - 1>();
        __syncthreads();
        #pragma unroll
        for (uint32_t sk = 0; sk < KT / 16u; ++sk) {
            uint32_t a[RG][4], b[CG][2];
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                pd_bf16m_ldm_x4(&sh_a[p][(wr + rg * 16u + a_roff) * KPAD + sk * 16u + a_kof], a[rg][0], a[rg][1],
                                a[rg][2], a[rg][3]);
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg)
                pd_bf16m_ldm_x2(&sh_b[p][(wc + cg * 8u + l7) * KPAD + sk * 16u + b_kof], b[cg][0], b[cg][1]);
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                #pragma unroll
                for (uint32_t cg = 0; cg < CG; ++cg) pd_bf16m_mma(acc[rg][cg], a[rg], b[cg]);
        }
        __syncthreads();
        p = (p + 1u) % ST;
    }
    state();
    pd_bf16m_cpa_commit();
    pd_bf16m_cpa_waitN<0>();
    __syncthreads();
    pd_q4x_hc_mix_land<RG, CG, T::D, T::HPAD>(acc, &sh_h[0][0], norm_w, nscale, out, out16, wire, hidden, N, wr, wc,
                                              d0, col_base, g, t);
#endif
}

// The same on 128 x 128 tiles fed by TMA (gemm/bf16_inv_tma.cuh's ring), for a
// low rank of whole stages. The state's share has room of its own here, so it
// comes in beside the first of them.
template <uint32_t NW, uint32_t RG, uint32_t CG>
__global__ void __launch_bounds__(NW * 32u, 1) pd_q4x_hc_up_mix_tma_kernel(
        const __grid_constant__ PdTmap wmap, const __grid_constant__ PdTmap xmap, const __half* __restrict__ h,
        const float* __restrict__ norm_w, const float* __restrict__ nscale, float* __restrict__ out,
        __nv_bfloat16* __restrict__ out16, __half* __restrict__ wire, uint32_t K, uint32_t hidden, uint32_t N) {
#if PD_BF16MMA_OK && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr uint32_t BM = 128u, BN = 128u, NTH = NW * 32u, WM = RG * 16u, WN = CG * 8u, WR = BM / WM;
    constexpr uint32_t D = BM / 4u, HPAD = BM + 8u;
    static_assert(WR * (BN / WN) == NW && RG % 2u == 0u && CG % 2u == 0u, "tile cover");
    extern __shared__ __align__(1024) unsigned char pd_hcupt_dyn[];
    PdBf16Ring<BM, BN, NW> ring(pd_hcupt_dyn);
    auto sh_h = reinterpret_cast<__half*>(pd_hcupt_dyn + ring.BYTES);
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = (warp % WR) * WM, wc = (warp / WR) * WN;
    const uint32_t row_base = blockIdx.x * BM, col_base = blockIdx.y * BN, M = 4u * hidden, d0 = row_base >> 2;
    ring.open(wmap, xmap, row_base, col_base, 0u, K);
    constexpr uint32_t Q = D / 8u;
    #pragma unroll
    for (uint32_t i = tid; i < BN * 4u * Q; i += NTH) {
        const uint32_t q = i % Q, s = i / Q % 4u, c = i / (4u * Q);
        pd_bf16m_cpa16(&sh_h[c * HPAD + s * D + q * 8u],
                       h + (size_t)(col_base + c) * M + (size_t)s * hidden + d0 + q * 8u, col_base + c < N);
    }
    pd_bf16m_cpa_commit();
    float acc[RG][CG][4] = {};
    for (uint32_t j = 0; j < ring.nk; ++j) {
        ring.take(j);
        #pragma unroll
        for (uint32_t sk = 0; sk < ring.KT / 16u; ++sk) ring.template mma<RG, CG>(acc, j, sk, wr, wc);
        ring.leave(j);
    }
    pd_bf16m_cpa_waitN<0>();
    __syncthreads();
    pd_q4x_hc_mix_land<RG, CG, D, HPAD>(acc, sh_h, norm_w, nscale, out, out16, wire, hidden, N, wr, wc, d0, col_base,
                                        g, t);
#endif
}

template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT, uint32_t RG, uint32_t CG>
static void pd_q4x_hc_up_go(const void* w, const __nv_bfloat16* x, const void* h, const void* norm_w, const float* ns,
                            void* out, void* out16, void* wire, uint32_t k, uint32_t hidden, uint32_t rows,
                            cudaStream_t st) {
    using T = PdHcUp<BM, BN, NW, ST, KT, RG, CG>;
    auto kern = pd_q4x_hc_up_mix_kernel<BM, BN, NW, ST, KT, RG, CG>;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, T::SMEM);
        set = true;
    }
    kern<<<dim3((4u * hidden + BM - 1u) / BM, (rows + BN - 1u) / BN), NW * 32u, T::SMEM, st>>>(
        (const __nv_bfloat16*)w, x, (const __half*)h, (const float*)norm_w, ns, (float*)out, (__nv_bfloat16*)out16,
        (__half*)wire, k, hidden, rows);
}

// `false`: not a card, a rank or a plane for it.
static bool pd_q4x_hc_up_tma_go(const void* w, const __nv_bfloat16* x, const void* h, const void* norm_w,
                                const float* ns, void* out, void* out16, void* wire, uint32_t k, uint32_t hidden,
                                uint32_t rows, cudaStream_t st) {
#ifdef PD_BF16_IT_HOST
    CUtensorMap wm, xm;
    if ((k & 63u) || (hidden & 31u) || !pd_bf16_inv_die().tma || !pd_bf16it_map(&wm, w, k, 4u * hidden, 128u)
        || !pd_bf16it_map(&xm, x, k, rows, 128u))
        return false;
    constexpr uint32_t smem = PdBf16Ring<128u, 128u, 16u>::BYTES + 128u * 136u * 2u;
    auto kern = pd_q4x_hc_up_mix_tma_kernel<16u, 4u, 2u>;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    kern<<<dim3((4u * hidden + 127u) / 128u, (rows + 127u) / 128u), 512u, smem, st>>>(
        wm, xm, (const __half*)h, (const float*)norm_w, ns, (float*)out, (__nv_bfloat16*)out16, (__half*)wire, k,
        hidden, rows);
    return true;
#else
    (void)w; (void)x; (void)h; (void)norm_w; (void)ns; (void)out; (void)out16; (void)wire; (void)k; (void)hidden;
    (void)rows; (void)st;
    return false;
#endif
}

// Slot 1188: h [rows, 4, hidden] += block_out [rows, hidden] weighed by `inj`
// [rows, 4], then out [rows, hidden] = the next mix of it, off `norm_w` [4 *
// hidden], `down` [lr + 4, 4 * hidden] and `up` [4 * hidden, lr] in
// pd_bf16_hcmix_permute's rows; `inj` becomes that mix's. `out16` (or null) is
// out in bf16. With `wire` (or null) it is f16, and out and out16 hold what it
// rounds to. `scratch`: rows * (8 * hidden + 2 * lr + 16) bytes, 16-byte
// aligned. us on RTX PRO 6000 Blackwell (cc 12.0, 188 SMs), hidden 2048, lr
// 256, the outputs in L2 - a walk whose planes are not gains more, for the
// 48 KB a row the longer chain writes in between:
//                         512 rows      1024 rows     2048 rows
//   combine + norm       14 -> 9.8      31 -> 15    128 -> 34
//   down, silu, narrow   27 -> 20       49 -> 36     91 -> 61
//   up + mix             24 -> 20       46 -> 37    158 -> 81
// -2 = declined, by shape, with nothing written.
PD_EXPORT
int pd_q4x_hc_turn_h16(void* h, const void* block_out, void* inj, const void* norm_w, const void* down, const void* up,
                       void* scratch, void* out, void* out16, void* wire, uint32_t rows, uint32_t hidden, uint32_t lr,
                       float eps, void* stream) {
    if (rows == 0u) return 0;
    const uint32_t nth = hidden >> 2;
    if ((hidden & 127u) || nth < 64u || nth > 1024u || lr == 0u || (lr & 31u) || lr > PD_BF16_SQ_SLAB) return -2;
    cudaStream_t st = (cudaStream_t)stream;
    auto* xn = (__nv_bfloat16*)scratch;
    auto* low = xn + (size_t)rows * 4u * hidden;
    auto* ns = (float*)(low + (size_t)rows * lr);
    // the down plane declines by its shape alone, ahead of the state's update
    if (((4u * hidden + PD_BF16_SQ_SLAB - 1u) / PD_BF16_SQ_SLAB) * (lr + 4u) > PD_BF16KS_ELEMS / 128u
        || !pd_bf16ks_scr(st))
        return -2;
    pd_q4x_combine_norm_rn16_kernel<<<rows, nth, 0, st>>>((__half*)h, (const float*)block_out, (const float*)inj,
                                                          (const float*)norm_w, ns, xn, hidden, rows, 1u, eps);
    const int r = pd_bf16_inv_go(down, nullptr, xn, nullptr, inj, 4u * hidden, lr, 4u, rows, PdInvLow{low, 0.25f}, stream);
    if (r) return r;
    if (rows <= 128u)
        pd_q4x_hc_up_go<128u, 64u, 8u, 3u, 64u, 4u, 2u>(up, low, h, norm_w, ns, out, out16, wire, lr, hidden, rows, st);
    // a TMA block has its SM to itself: at 512 rows of a hidden of 2048 its 256
    // blocks take two rounds of 188 SMs (21.5 us for the other tile's 20.3; at
    // 256 rows 10.7 for 13.0, at 1024 35.7 for 39.9)
    else if ((rows > 256u && rows <= 512u) || !pd_q4x_hc_up_tma_go(up, low, h, norm_w, ns, out, out16, wire, lr, hidden, rows, st))
        pd_q4x_hc_up_go<128u, 128u, 16u, 2u, 32u, 4u, 2u>(up, low, h, norm_w, ns, out, out16, wire, lr, hidden, rows, st);
    return pd_launch_status();
}
