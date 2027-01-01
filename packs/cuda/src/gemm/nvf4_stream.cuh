// gemm/nvf4_stream.cuh - the dense NVFP4 and B8 planes of a decode walk at the
// rate the memory brings them (slots 1215, 1216 and 1217).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after gemm/nvf4_hc_chain.cuh (PdStream, the f16 codes) and
// gemm/b8.cuh.
//
// A decode or verify walk reads each dense plane once, for 1 to 64 rows: what
// a launch costs is its weights' way from memory. The launches before this one
// (pd_nvf4_gemm_mrs and the GEMVs) ask for a ring of them after their
// predecessor's end, wait for each ring's turn, and past six rows their FMAs
// take longer than the bytes. Here a block has a warp that does nothing but
// bring words (PdStream): it starts while the launch before is still at work
// and keeps a window of copies on their way until the plane's last; seven
// warps work, on the tensor cores, which take 32 rows in the time the bytes
// need.
//
//   a block  holds one part of K, 1024 elements of every row of the launch,
//            for as long as it runs. They come once, at its beginning, ahead
//            of its words: a load waits behind the words its SM has on their
//            way, longer than a unit of them takes.
//   a task   is a tile of 16 outputs over that part: 16 KB of a B8 plane, 9 of
//            an NVFP4 one. A block's first two are its own, the others go to
//            whoever comes for them: the SMs get their bytes at rates that
//            differ, so that of even shares some would have far to go as the
//            first is done.
//   the parts of a tile meet in the L2: each lands its sums, and the one that
//            finds the others there adds them up, in their order.
//   the rows are in f16 over a power of two of their own a part, so that no
//            activation is out of f16's range.
//   past 32  a part of so many rows is more than a block's shared memory: the
//            blocks are two teams, each with the launch's tasks for half the
//            rows. What one of them has read the other finds in the L2.
//
// A row's sum is the same chain of products and sums whatever rows, blocks and
// launches are beside it: every width gives a row the same bits (a verify row
// is the decode tick's).

// A launch of a decode walk lets the next one go this many rounds of its
// tickets before the last: the blocks to come take a moment to be in line, and
// an SM that comes free before they are is another walk's, for a task of its
// own (lanes.cuh).
#define PD_LET_ROUNDS 3u

struct PdNvs {
    // warps that work; one more brings the words
    static constexpr uint32_t BLOCKS = 48u, NW = 7u, NTH = (NW + 1u) * 32u;
    // a part of K; a tile's outputs; the parts
    static constexpr uint32_t KP = 1024u, TR = 16u, MAXP = 4u;
    // a unit, 128 bytes of each output's words; those on their way
    static constexpr uint32_t UB = TR * 128u, WIN = 8u;
    // a team's rows; the words' places; a launch's teams at most
    static constexpr uint32_t MAXR = 32u, MAXU = 24u, TEAMS = 2u;
    // tasks whose scales are there; their bytes
    static constexpr uint32_t ZT = 8u, ZB = 1024u;
    static constexpr uint32_t OWN = 2u;  // a block's own tasks
    // the room: launches' tickets side by side, two lines each, behind them a
    // word a tile, and the sums of K in four parts
    static constexpr uint32_t SETS = 4u, LINE = 32u, WORDS = SETS * 2u * LINE;
    // a launch's at most, those of its teams together; over K of four parts
    static constexpr uint32_t TILES = 16384u, TILES4 = 256u;
    static constexpr uint32_t ROOM = (WORDS + TILES) * 4u + TILES4 * MAXP * MAXR * TR * 4u;
    static constexpr uint32_t SMEM = 96u * 1024u;  // a block's dynamic shared memory at most
};

struct PdNvsArgs {
    const uint8_t* data[3];  // up to three planes, row-major and of one format, over the same x
    const uint8_t* scale[3];
    float* y[3];  // [n][out]
    float s2[3];  // the planes' global scales, times the format's GLOBAL
    // plane p's outputs are [start[p], start[p + 1]) of the launch's, whole
    // tiles
    uint32_t start[4];
    const float* x;          // [n][in]
    uint32_t in, n, n0;      // of n rows the first team has n0
    uint32_t parts, kp, pl;  // parts of K, their length; the words' places, in units
    uint32_t at_z, at_w;     // shared memory: the rows, the scales, the words
    // this launch's tickets [team][part], and (a line on) the blocks that have
    // left: zero, and zero again
    uint32_t* next;
    uint32_t* met;  // [team][tile] its parts that are there: likewise
    float* part;    // [team][tiles][4][MAXR][TR]
};

// What a block's warps tell one another; every count only grows.
struct PdNvsFlags {
    volatile uint32_t landed;  // units of the stream
    // tasks whose record stands; how many this block has, ~0 until that is
    // known
    volatile uint32_t posted, ends;
    volatile uint32_t rows;  // warps that have brought their rows
    volatile uint32_t asked;
    volatile uint32_t done[PdNvs::MAXU];  // a place's last used unit, from 1
};
struct PdNvsTask {
    uint32_t tile, unit, step;
};  // its units are unit, unit + step ..

#if PD_GB10_OK
__device__ __forceinline__ void pd_nvs_copy(void* to, const void* from) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(to)),
        "l"(from));
}
// Sixteen bytes of a stream of weights to pd_nvs_at()'s address and OFF behind
// it, the line leaving the L2 as `policy` says (pd_f16_cpa16_l2, and why its
// address goes through a min)
__device__ __forceinline__ uint32_t pd_nvs_at(const void* to) {
    uint32_t at;
    asm volatile("min.u32 %0, %1, 0x3ffff;"
                 : "=r"(at)
                 : "r"((uint32_t)__cvta_generic_to_shared(to)));
    return at;
}
template <uint32_t OFF = 0u>
__device__ __forceinline__ void pd_nvs_once(uint32_t at, const void* from, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0 + %1], [%2], 16, %3;" ::"r"(at),
                 "n"(OFF), "l"(from), "l"(policy)
                 : "memory");
}
__device__ __forceinline__ float4 pd_nvs_load4(const float* p) {
    float4 v;
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}
// Eight elements of a row under one scale, as the left sides of two K steps.
// Which K a lane's share of a step stands for is free as long as the rows
// agree: here a lane's shares of eight steps are 32 neighbours, one load. The
// weights are exact in f16 (pd_hcd_frag).
__device__ __forceinline__ void pd_nvs_row(uint32_t p, uint32_t sc, uint32_t a[4]) {
    const uint32_t lo = p << 4, ml = lo & 0x70707070u, mh = p & 0x70707070u, s = sc * 0x00800080u;
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i)
        a[i] = pd_hcd_mul2(__byte_perm(0x3E3C3800u, 0x46444240u,
                                       __byte_perm(ml, mh, i | (i + 4u) << 4) & 0xFFFFu) |
                               (__byte_perm(lo, p, i << 4 | (i + 4u) << 12) & 0x80008000u),
                           s);
}

#endif  // PD_GB10_OK

// The formats. A lane's 16 bytes of a row's words in a unit are the left sides
// of KC pairs of K steps, eight elements a pair, and lie under one or two
// scales.
struct PdNvsW4 {  // NVFP4: codes of four bits, an e4m3 scale a 16
    // a span; a row's bytes of scales in a unit
    static constexpr uint32_t SP = 256u, SB = 16u, KC = 4u;
    static constexpr float GLOBAL = 256.0f;
    // a plane's row, in bytes
    __host__ __device__ static constexpr uint32_t words(uint32_t in) { return in / 2u; }
    __host__ __device__ static constexpr uint32_t scales(uint32_t in) { return in / 16u; }
#if PD_GB10_OK
    // the scales of a row's c-th 16 bytes in a unit
    static __device__ __forceinline__ uint32_t scale(const unsigned char* s, uint32_t c) {
        return *reinterpret_cast<const uint16_t*>(s + c * 2u);
    }
    static __device__ __forceinline__ void left(const uint4& w, uint32_t sc, uint32_t k,
                                                uint32_t a[4]) {
        pd_nvs_row(k == 0u   ? w.x
                   : k == 1u ? w.y
                   : k == 2u ? w.z
                             : w.w,
                   k < 2u ? sc & 0xFFu : sc >> 8, a);
    }
#endif
};
struct PdNvsW8 {  // B8: codes of eight bits, an exponent a 32
    static constexpr uint32_t SP = 128u, SB = 4u, KC = 2u;
    static constexpr float GLOBAL = 1.0f;
    __host__ __device__ static constexpr uint32_t words(uint32_t in) { return in; }
    __host__ __device__ static constexpr uint32_t scales(uint32_t in) { return in / PdB8::BLOCK; }
#if PD_GB10_OK
    static __device__ __forceinline__ uint32_t scale(const unsigned char* s, uint32_t c) {
        return s[c >> 1];
    }
    static __device__ __forceinline__ void left(const uint4& w, uint32_t sc, uint32_t k,
                                                uint32_t a[4]) {
        const uint32_t s = PdB8::step2(sc), o = PdB8::offset2(s), w0 = k == 0u ? w.x : w.z,
                       w1 = k == 0u ? w.y : w.w;
        a[0] = pd_b8_pair<0>(w0, s, o), a[1] = pd_b8_pair<2>(w0, s, o),
        a[2] = pd_b8_pair<0>(w1, s, o), a[3] = pd_b8_pair<2>(w1, s, o);
    }
#endif
};

#if PD_GB10_OK
template <uint32_t NG, class W, uint32_t TEAMS = 1u>
struct PdNvsBlock {
    using Z = PdNvs;
    static constexpr uint32_t CH = W::SP / 32u;  // pairs of K steps a unit
    // rows a warp brings at once: all of them in one go
    static constexpr uint32_t U = NG == 1u ? 2u : NG == 2u ? 3u : 5u;
    static constexpr uint32_t Q = Z::KP / 256u;
    const PdNvsArgs& a;
    PdNvsFlags& f;
    PdNvsTask* const rec;  // [16]
    float* const ex;       // [n] what a row's part is scaled back by
    unsigned char* const sm;
    const uint32_t lane, g, t;
    const uint32_t team, r0, n;  // the block's team; its rows r0 .. r0 + n
    const uint32_t s, units;     // the block's part; the units of a task
    const uint32_t tiles;

    __device__ __forceinline__ PdNvsBlock(const PdNvsArgs& a, uint32_t s, PdNvsFlags& f,
                                          PdNvsTask* rec, float* ex, unsigned char* sm)
        : a(a), f(f), rec(rec), ex(ex), sm(sm), lane(threadIdx.x & 31u), g(lane >> 2), t(lane & 3u),
          team(blockIdx.x % TEAMS), r0(TEAMS > 1u && team != 0u ? a.n0 : 0u),
          n(TEAMS == 1u  ? a.n
            : team != 0u ? a.n - a.n0
                         : a.n0),
          s(s), units(a.kp / W::SP), tiles(a.start[3] / Z::TR) {}
    __device__ __forceinline__ uint32_t plane(uint32_t r) const {
        return (r >= a.start[1] ? 1u : 0u) + (r >= a.start[2] ? 1u : 0u);
    }
    static __device__ __forceinline__ uint32_t spread(uint32_t v) {
        return __shfl_sync(0xffffffffu, v, 0);
    }
    // Where the 16 bytes c of an output's 128 lie in a unit's place. The memory
    // brings 64 bytes at a time, and they must land as such: a place 16 bytes
    // off, or a line taken apart, slows the stream. Odd outputs have their
    // halves the other way round, so that a product's eight are read from all
    // the banks.
    static __device__ __forceinline__ uint32_t word(uint32_t row, uint32_t c) {
        return row * 128u + (c ^ (row & 1u) << 2) * 16u;
    }

    // the warp that brings the words. Two tasks at a time, a unit of each in
    // turn, so that two warps share what comes
    template <int WIN>
    __device__ __forceinline__ void bring() const {
        PdStream st(&f.landed);
        const uint64_t once = pd_l2_drop();  // (the teams are near enough to find each other's)
        uint32_t* const next = a.next + team * Z::MAXP + s;
        const uint32_t row = W::words(a.in), sb = W::scales(a.in), l = lane >> 3, c = lane & 7u;
        // bytes of a part of an output's words, scales
        const uint32_t pw = W::words(a.kp), ps = W::scales(a.kp);
        // the output and 16 bytes of them a lane copies
        const uint32_t zl = ps >= 64u ? lane >> 2 : lane >> 1,
                       zc = ps >= 64u ? lane & 3u : lane & 1u;
        // the part's blocks, this one among them
        const uint32_t j = blockIdx.x / TEAMS / a.parts,
                       nb = (gridDim.x / TEAMS - s + a.parts - 1u) / a.parts;
        uint32_t tile[2] = {j, j + nb}, task = 0u, unit = 0u, ask;
        bool let = false;  // (lane 0's) the next launch go
        for (;;) {
            // (the answer waits behind the words on their way)
            ask = lane == 0u ? atomicAdd(next, 2u) : 0u;
            const uint32_t many = tile[0] >= tiles ? 0u : tile[1] >= tiles ? 1u : 2u;
            if (lane == 0u)
                for (uint32_t i = 0; i < many; ++i)
                    rec[(task + i) % 16u] = {tile[i], unit + i, many};
            __syncwarp();
            asm volatile("" ::: "memory");
            if (lane == 0u) f.posted = task + many;
            if (many == 0u) break;
            const bool near_end = tile[0] + 2u * nb * PD_LET_ROUNDS >= tiles;
            const uint8_t *w[2], *z[2];
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t r = tile[i] * Z::TR, p = plane(min(r, a.start[3] - 1u)),
                               q = r - a.start[p];
                w[i] = a.data[p] + (size_t)(q + l) * row + s * pw + c * 16u;
                z[i] = a.scale[p] + (size_t)(q + zl) * sb + s * ps + zc * 16u;
            }
            for (uint32_t u = 0; u < units; ++u)
                for (uint32_t i = 0; i < many; ++i, ++unit) {
                    const uint32_t at = unit % a.pl, want = unit < a.pl ? 0u : unit - a.pl + 1u;
                    if (spread(f.done[at]) != want) until<WIN - 1>(st, at, want);
                    __syncwarp();
                    // (the launch before is over)
                    if (near_end && lane == 0u && !let && f.rows != 0u) {
                        PD_PDL_RELEASE();
                        let = true;
                    }
                    if (u == 0u) {  // the task's scales, with its first words
                        unsigned char* const to = sm + a.at_z + (task + i) % Z::ZT * Z::ZB;
                        pd_f16_cpa16_l2(to + zl * 64u + zc * 16u, z[i], zc * 16u < ps, once);
                        if (ps >= 64u)
                            pd_f16_cpa16_l2(to + (zl + 8u) * 64u + zc * 16u, z[i] + 8u * sb, true,
                                            once);
                    }
                    const uint32_t to = pd_nvs_at(sm + a.at_w + at * Z::UB + word(l, c));
                    const uint8_t* const from = w[i] + u * 128u;
                    pd_nvs_once<0u>(to, from, once), pd_nvs_once<512u>(to, from + 4u * row, once);
                    pd_nvs_once<1024u>(to, from + 8u * row, once),
                        pd_nvs_once<1536u>(to, from + 12u * row, once);
                    pd_f16_cpa_commit();
                    ++st.asked;
                    st.template all_but<WIN - 1>();
                }
            task += many;
            const uint32_t k = spread(ask) + Z::OWN * nb;
            tile[0] = k, tile[1] = k + 1u;
        }
        // (its last ticket is back before it says that it has left)
        if (lane == 0u) f.ends = task, f.asked = ask;
        if (lane == 0u && !let) {
            while (f.rows == 0u) {}
            PD_PDL_RELEASE();
        }
        st.template all_but<0>();
        if (lane == 0u && atomicAdd(a.next + Z::LINE, 1u) == gridDim.x - 1u)
            for (uint32_t i = 0; i < TEAMS * Z::MAXP + 1u; ++i)
                a.next[i < TEAMS * Z::MAXP ? i : Z::LINE] = 0u;
    }
    template <int K>
    __device__ __forceinline__ void until(PdStream& st, uint32_t at, uint32_t want) const {
        st.template all_but<K>();
        if constexpr (K > 0) {
            if (spread(f.done[at]) != want) until<K - 1>(st, at, want);
        } else {
            while (f.done[at] != want) {}
        }
    }

    // The part of rows w, w + NW .. in f16, in the order of a lane's right
    // sides, over a power of two of the row's own that puts its largest at 2^14
    // and up: what is 2^28 times smaller still has its eleven bits
    __device__ __forceinline__ void bring_rows(uint32_t w) const {
        PD_PDL_ARM_WAIT();
        const uint32_t q = a.kp / 256u;
        float4 v[U][Q][2];
        #pragma unroll
        for (uint32_t i = 0; i < U; ++i) {
            const uint32_t r = w + i * Z::NW;
            if (r >= n) break;
            const float* const x = a.x + (size_t)(r0 + r) * a.in + s * a.kp + lane * 8u;
            #pragma unroll
            for (uint32_t h = 0; h < Q; ++h)
                if (h < q)
                    v[i][h][0] = pd_nvs_load4(x + h * 256u),
                    v[i][h][1] = pd_nvs_load4(x + h * 256u + 4u);
        }
        // a lane's eight elements of 256: the pair of K steps that takes them,
        // and the lane of a group
        const uint32_t e = W::KC == 2u ? lane & 15u : lane,
                       step = W::KC == 2u ? (lane >> 4) * CH + (e >> 3) * 2u + (e & 1u)
                                          : (e >> 4) * 4u + (e & 3u);
        const uint32_t mine = (W::KC == 2u ? e >> 1 & 3u : e >> 2 & 3u) * 16u;
        #pragma unroll
        for (uint32_t i = 0; i < U; ++i) {
            const uint32_t r = w + i * Z::NW;
            if (r >= n) break;
            float m = 1.17549435e-38f;
            #pragma unroll
            for (uint32_t h = 0; h < Q; ++h)
                if (h < q)
                    #pragma unroll
                    for (uint32_t d = 0; d < 2u; ++d)
                        m = fmaxf(fmaxf(m, fmaxf(fabsf(v[i][h][d].x), fabsf(v[i][h][d].y))),
                                  fmaxf(fabsf(v[i][h][d].z), fabsf(v[i][h][d].w)));
            #pragma unroll
            for (uint32_t o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            // 2^(e - 127) <= m < 2^(e - 126): times 2^(141 - e)
            const uint32_t b = min(max(__float_as_uint(m) >> 23, 15u), 254u);
            const float up = __uint_as_float((268u - b) << 23);
            #pragma unroll
            for (uint32_t h = 0; h < Q; ++h) {
                if (h >= q) break;
                const float4 p = v[i][h][0], o = v[i][h][1];
                const __half2 k[4] = {
                    __floats2half2_rn(p.x * up, p.y * up), __floats2half2_rn(p.z * up, p.w * up),
                    __floats2half2_rn(o.x * up, o.y * up), __floats2half2_rn(o.z * up, o.w * up)};
                *reinterpret_cast<uint4*>(sm + ((h * 8u + step) * n + r) * 64u + mine) =
                    *reinterpret_cast<const uint4*>(k);
            }
            if (lane == 0u) ex[r] = __uint_as_float((b - 14u) << 23);
        }
        asm volatile("" ::: "memory");
        __syncwarp();
        if (lane == 0u) atomicAdd(const_cast<uint32_t*>(&f.rows), 1u);
    }

    // the warps that work: tasks w, w + NW ..
    __device__ __forceinline__ void work(uint32_t w) const {
        bring_rows(w);
        while (f.rows < Z::NW) {}
        __syncwarp();
        for (uint32_t i = w;; i += Z::NW) {
            bool some = true;
            while (f.posted <= i)
                if (f.ends <= i) {
                    some = f.posted > i;
                    break;
                }
            if (!__any_sync(0xffffffffu, some)) break;
            __syncwarp();
            const PdNvsTask k = rec[i % 16u];
            const unsigned char* const z = sm + a.at_z + i % Z::ZT * Z::ZB;
            float acc[NG][4];
            #pragma unroll
            for (uint32_t q = 0; q < NG * 4u; ++q) acc[q / 4u][q % 4u] = 0.f;
            #pragma unroll 1
            for (uint32_t u = 0; u < units; ++u) {
                const uint32_t unit = k.unit + u * k.step, at = unit % a.pl;
                while (f.landed <= unit) {}
                __syncwarp();
                products(sm + a.at_w + at * Z::UB, z, u, acc);
                __syncwarp();
                if (lane == 0u) f.done[at] = unit + 1u;
            }
            land(k.tile, acc);
        }
    }
    // a unit's products, over all the launch's rows
    __device__ __forceinline__ void products(const unsigned char* p, const unsigned char* z,
                                             uint32_t u, float (&acc)[NG][4]) const {
        #pragma unroll
        for (uint32_t c = 0; c < 2u; ++c) {
            uint4 w[2];
            uint32_t sc[2];
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t row = g + h * 8u;
                w[h] = *reinterpret_cast<const uint4*>(p + word(row, c * 4u + t));
                sc[h] = W::scale(z + row * 64u + u * W::SB, c * 4u + t);
            }
            pairs(w, sc, u, c, acc);
        }
    }
    // those of the KC pairs of K steps that a lane's c-th 16 bytes of its two
    // outputs are the left sides of
    __device__ __forceinline__ void pairs(const uint4 (&w)[2], const uint32_t (&sc)[2], uint32_t u,
                                          uint32_t c, float (&acc)[NG][4]) const {
        #pragma unroll
        for (uint32_t k = 0; k < W::KC; ++k) {
            uint32_t lo[4], hi[4];
            W::left(w[0], sc[0], k, lo);
            W::left(w[1], sc[1], k, hi);
            const uint32_t l[2][4] = {{lo[0], hi[0], lo[1], hi[1]}, {lo[2], hi[2], lo[3], hi[3]}};
            #pragma unroll
            for (uint32_t q = 0; q < NG; ++q) {
                const uint4 b = *reinterpret_cast<const uint4*>(
                    sm + ((u * CH + c * W::KC + k) * n + min(q * 8u + g, n - 1u)) * 64u + t * 16u);
                const uint32_t b0[2] = {b.x, b.y}, b1[2] = {b.z, b.w};
                pd_f16_mma(acc[q], l[0], b0);
                pd_f16_mma(acc[q], l[1], b1);
            }
        }
    }
    // A tile's sums over this block's part. K of one part: the rows. Of two:
    // the first to come leaves its sums in the rows and the other adds its own,
    // the same sum either way. Of four: each beside the others', and the one
    // that finds them all there adds them up

    // a lane's sums: f(where its value is, row, output of the tile)
    template <class F>
    __device__ __forceinline__ void each(F f) const {
        #pragma unroll
        for (uint32_t q = 0; q < NG * 2u; ++q) {
            const uint32_t i = q / 2u * 8u + t * 2u + q % 2u;
            if (i >= n) break;
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) f(q * 2u + h, i, g + h * 8u);
        }
    }
    static __device__ __forceinline__ float load(const float* p) {
        float v;
        asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
        return v;
    }
    __device__ __forceinline__ void land(uint32_t tile, float (&acc)[NG][4]) const {
        const uint32_t r = tile * Z::TR, p = plane(r), out = a.start[p + 1u] - a.start[p];
        const float by = a.s2[p];
        float* const y = a.y[p] + (size_t)r0 * out + (r - a.start[p]);
        uint32_t* const met = a.met + team * (Z::TILES / Z::TEAMS) + tile;
        float v[NG * 4u];
        each([&](uint32_t e, uint32_t i, uint32_t) {
            v[e] = acc[e / 4u][e % 2u * 2u + e / 2u % 2u] * ex[i];
        });
        if (a.parts == 1u) {
            each([&](uint32_t e, uint32_t i, uint32_t o) { y[(size_t)i * out + o] = v[e] * by; });
        } else if (a.parts == 2u) {
            if (spread(lane == 0u ? atomicAdd(met, 1u) : 0u) == 0u) {
                each([&](uint32_t e, uint32_t i, uint32_t o) { y[(size_t)i * out + o] = v[e]; });
                __threadfence();
                __syncwarp();
                if (lane == 0u)
                    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 2;" ::"l"(met) : "memory");
                return;
            }
            uint32_t there = 0u;
            while (spread(there) != 4u)
                if (lane == 0u)
                    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                 : "=r"(there)
                                 : "l"(met)
                                 : "memory");
            __threadfence();
            float w[NG * 4u];
            each([&](uint32_t e, uint32_t i, uint32_t o) { w[e] = load(y + (size_t)i * out + o); });
            each([&](uint32_t e, uint32_t i, uint32_t o) {
                y[(size_t)i * out + o] = (v[e] + w[e]) * by;
            });
            if (lane == 0u) *met = 0u;
        } else {
            float* const part =
                a.part + (size_t)(team * (Z::TILES4 / Z::TEAMS) + tile) * (4u * Z::MAXR * Z::TR);
            each([&](uint32_t e, uint32_t i, uint32_t o) { part[(s * n + i) * Z::TR + o] = v[e]; });
            __threadfence();
            __syncwarp();
            if (spread(lane == 0u ? atomicAdd(met, 1u) : 0u) != 3u) return;
            __threadfence();
            if (lane == 0u) *met = 0u;
            float w[4][NG * 4u];
            each([&](uint32_t e, uint32_t i, uint32_t o) {
                #pragma unroll
                for (uint32_t d = 0; d < 4u; ++d) w[d][e] = load(part + (d * n + i) * Z::TR + o);
            });
            each([&](uint32_t e, uint32_t i, uint32_t o) {
                y[(size_t)i * out + o] = ((w[0][e] + w[1][e]) + (w[2][e] + w[3][e])) * by;
            });
        }
    }
};
#endif  // PD_GB10_OK

template <uint32_t NG, class W, uint32_t TEAMS>
__global__ void __launch_bounds__(PdNvs::NTH, NG <= 1u ? 2 : 1)
    pd_nvf4_stream_kernel(const PdNvsArgs a) {
#if PD_GB10_OK
    extern __shared__ __align__(128) unsigned char pd_nvs_sm[];
    __shared__ PdNvsFlags flags;
    __shared__ PdNvsTask rec[16];
    __shared__ float ex[PdNvs::MAXR];
    if (threadIdx.x < sizeof(PdNvsFlags) / 4u)
        reinterpret_cast<volatile uint32_t*>(&flags)[threadIdx.x] = threadIdx.x == 2u ? ~0u : 0u;
    __syncthreads();
    const PdNvsBlock<NG, W, TEAMS> k(a, blockIdx.x / TEAMS % a.parts, flags, rec, ex, pd_nvs_sm);
    const uint32_t warp = threadIdx.x >> 5;
    if (warp == PdNvs::NW) k.template bring<(int)PdNvs::WIN>();
    else k.work(warp);
#else
    (void)a;
#endif
}

#ifdef PD_BS_HOST
// Whether a launch of `out` outputs over rows of `in` is one: half a part of K,
// one, two or four, whole tiles, and bytes enough that the stream, not the
// launch, is what they cost. Measured on this device alone.
static uint32_t pd_nvf4_stream_parts(uint32_t in) { return in <= PdNvs::KP ? 1u : in / PdNvs::KP; }
static bool pd_nvf4_stream_plane(uint32_t in, uint32_t out, uint32_t teams = 1u) {
    using Z = PdNvs;
    const uint32_t s = pd_nvf4_stream_parts(in), tiles = out / Z::TR;
    if ((in % Z::KP != 0u && in != Z::KP / 2u) || in == 0u || s == 3u || s > Z::MAXP) return false;
    return pd_pdl_gb10() && out >= 512u && out % Z::TR == 0u &&
           tiles * teams <= (s == 4u ? Z::TILES4 : Z::TILES);
}
// false: the device refused the launch its shared memory, nothing launched
template <uint32_t NG, class W, uint32_t TEAMS = 1u>
static bool pd_nvf4_stream_go(const PdNvsArgs& a, uint32_t smem, cudaStream_t st) {
    static const bool fits =
        pd_smem_fits((const void*)pd_nvf4_stream_kernel<NG, W, TEAMS>, PdNvs::SMEM);
    if (!fits) return false;
    // (a team brings all the words, so each of two has the blocks that a launch
    // of one has, up to half the SMs: with a share of 24 or more they take them
    // all, with a smaller one twice the share)
    const uint32_t blocks =
        min(min(pd_lane_blocks(st, PdNvs::BLOCKS, PdNvs::MAXP), PdNvs::BLOCKS / TEAMS),
            a.parts * a.start[3] / PdNvs::TR) *
        TEAMS;
    pd_pdl_go(pd_nvf4_stream_kernel<NG, W, TEAMS>, dim3(blocks), dim3(PdNvs::NTH), smem, st, a);
    return true;
}
template <class W>
static bool pd_nvf4_stream_run(PdNvsArgs& a, uint32_t* room, uint32_t turn, cudaStream_t st) {
    using Z = PdNvs;
    for (float& f : a.s2) f *= W::GLOBAL;
    a.parts = pd_nvf4_stream_parts(a.in), a.kp = a.in / a.parts;
    a.next = room + turn % Z::SETS * 2u * Z::LINE, a.met = room + Z::WORDS;
    a.part = (float*)(a.met + Z::TILES);
    // Shared memory: half an SM's up to eight rows, so that the next launch's
    // blocks come up beside this one's; all of it past that
    const uint32_t most = a.n <= 8u ? 47u * 1024u : Z::SMEM;
    a.n0 = a.n <= Z::MAXR ? a.n : (a.n + 15u) / 16u * 8u;  // (half of them, in whole eights)
    a.at_z = (a.kp * 2u * a.n0 + 127u) & ~127u, a.at_w = a.at_z + Z::ZT * Z::ZB;
    a.pl = min(min(Z::MAXU, (Z::ZT - 2u) * (a.kp / W::SP)), (most - a.at_w) / Z::UB);
    const uint32_t smem = a.at_w + a.pl * Z::UB;
    switch ((a.n + 7u) / 8u) {
        case 1u:
            return pd_nvf4_stream_go<1u, W>(a, smem, st);
        case 2u:
            return pd_nvf4_stream_go<2u, W>(a, smem, st);
        case 3u:
            return pd_nvf4_stream_go<3u, W>(a, smem, st);
        case 4u:
            return pd_nvf4_stream_go<4u, W>(a, smem, st);
        case 5u:
        case 6u:
            return pd_nvf4_stream_go<3u, W, 2u>(a, smem, st);
        default:
            return pd_nvf4_stream_go<4u, W, 2u>(a, smem, st);
    }
}
#endif

// 1215: the rows a launch of slot 1216 takes at most over a plane [out][in]; 0
// where it is not one of its planes.
PD_EXPORT uint32_t pd_nvf4_gemm_stream_takes(uint32_t in_dim, uint32_t out_dim) {
#ifdef PD_BS_HOST
    for (uint32_t teams = PdNvs::TEAMS; teams > 0u; --teams)
        if (pd_nvf4_stream_plane(in_dim, out_dim, teams)) return PdNvs::MAXR * teams;
    return 0u;
#else
    (void)in_dim;
    (void)out_dim;
    return 0u;
#endif
}

// 1217: the bytes of the room that the launches of slot 1216 on one stream
// share.
PD_EXPORT unsigned long long pd_nvf4_gemm_stream_room(void) { return PdNvs::ROOM; }

// 1216: y_p[n][out_p] = x[n][in] * W_p^T for up to three row-major planes over
// the same rows, as many as slot 1215 says, of NVFP4 (bits 4: codes low nibble
// first, an e4m3 scale byte a 16, a global scale f_p) or of B8 (bits 8:
// gemm/b8.cuh); out_p a plane's rows or its first ones, a multiple of 16, 0 no
// such plane. room: slot 1217's bytes, zero at first, then this stream's
// launches'; turn: one more from launch to launch, whose blocks may meet.
// -1: declined, nothing touched.
PD_EXPORT int pd_nvf4_gemm_stream(const void* d0, const void* s0, float f0, void* y0, uint32_t n0,
                                  const void* d1, const void* s1, float f1, void* y1, uint32_t n1,
                                  const void* d2, const void* s2, float f2, void* y2, uint32_t n2,
                                  const void* x, uint32_t in_dim, uint32_t batch, uint32_t bits,
                                  void* room, uint32_t turn, void* stream) {
#ifdef PD_BS_HOST
    const uint32_t teams = batch <= PdNvs::MAXR ? 1u : 2u;
    if (batch > PdNvs::MAXR * PdNvs::TEAMS || (bits != 4u && bits != 8u) || room == nullptr ||
        (n0 | n1 | n2) % PdNvs::TR != 0u || !pd_nvf4_stream_plane(in_dim, n0 + n1 + n2, teams))
        return -1;
    if (batch == 0u) return 0;
    PdNvsArgs a = {{(const uint8_t*)d0, (const uint8_t*)d1, (const uint8_t*)d2},
                   {(const uint8_t*)s0, (const uint8_t*)s1, (const uint8_t*)s2},
                   {(float*)y0, (float*)y1, (float*)y2},
                   {f0, f1, f2},
                   {0u, n0, n0 + n1, n0 + n1 + n2},
                   (const float*)x,
                   in_dim,
                   batch,
                   batch};
    const bool went =
        bits == 4u ? pd_nvf4_stream_run<PdNvsW4>(a, (uint32_t*)room, turn, (cudaStream_t)stream)
                   : pd_nvf4_stream_run<PdNvsW8>(a, (uint32_t*)room, turn, (cudaStream_t)stream);
    if (!went) return -1;
    return pd_launch_status();
#else
    (void)d0;
    (void)s0;
    (void)f0;
    (void)y0;
    (void)n0;
    (void)d1;
    (void)s1;
    (void)f1;
    (void)y1;
    (void)n1;
    (void)d2;
    (void)s2;
    (void)f2;
    (void)y2;
    (void)n2;
    (void)x;
    (void)in_dim;
    (void)batch;
    (void)bits;
    (void)room;
    (void)turn;
    (void)stream;
    return -1;
#endif
}
