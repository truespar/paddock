// gemm/pf_tile.cuh - the dense planes of a prompt walk in eight bits on both
// sides, by tiles of 256 output rows x 128 tokens (slots 1210 - 1211).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after tma_desc.cuh (the copy engine's maps), gemm/int8_mma.cuh (its
// barriers), gemm/f16_dense.cuh (what a line is kept in the L2 by),
// gemm/s8_rows.cuh (the operands' format), moe/block_scale_quant.cuh (which
// devices do e4m3), moe/nvf4_sorted.cuh (how many SMs this one has),
// qwen4exp.cuh (the gate's sigmoid) and lanes.cuh.
//
// y[n][out] = x[n][in] * W^T. W [out][in] is s8 over a scale an output row, x
// s8 over a power of two for each stretch of 128 or 256 columns. The tensor
// cores take a product of bytes over 32 of K in the time of an f16 one over 16,
// and the operands are half as many bytes.
//
//   bytes    e4m3 has the same rate and rounds each value to 1 in 16, whatever
//            its scale. Integers over a scale a row keep more of the weights;
//            of the rows only where the row is of one size, and the rows the
//            output projections read are not: 128 columns of them are one
//            head's.
//   a sum    runs through the row in 32 bits, the same whatever the order, and
//            where a stretch of another unit begins it is shifted into that:
//            one instruction and no second set of sums, for which a tile has no
//            registers. A row's units lie so close (PdS8::room) that no sum can
//            leave the 32 bits.
//   a tile   brings (rows + tokens) x 64 bytes for each 64 of K, which are 2048
//            cycles of the tensor cores: 256 x 128 asks a quarter less of the
//            L2 than 128 x 128.
//   a block  an SM, going from tile to tile; its ring runs on into the next
//            one's K. Sixteen warps compute 64 rows x 32 tokens each, and the
//            copy engine brings: a chunk is three boxes of it. The warps ask
//            for them by turns, so that the slowest has no more of it to do
//            than the others. A seventeenth warp for it would leave a thread 96
//            registers where it has 128.
//   a band   of weight tiles goes by all the tokens, then the next: what a band
//            holds stays in the L2. The bands of a launch are of one size, so
//            that a narrow plane's tile does not read the walk's rows once more
//            for itself.
//   planes   over the same rows go together, two of any whole tiles and a third:
//            a short walk's few tiles of one plane leave most of the SMs idle,
//            and every launch of its own waits for its last one.
//   landing  64 KB of an SM's at once would keep the tensor cores waiting. So a
//            warp turns its values into runs of 64 bytes, and of its eight six
//            stay in registers: one a stretch is stored while the next tile's
//            products run. The rows' scales come with the ring, not by loads at
//            the end.
//   a gate   over a second plane, silu(x W_0^T) * (x W_1^T): a tile then is 128
//            rows of the one and the same 128 of the other under them, and a
//            thread holds both factors of its values. The shared expert's,
//            whose activation read and wrote 33 MB for its own.
//   a third  plane lands in f32 whatever the others do, and may have any number
//            of rows: the router and the shared expert's gate beside that
//            expert's planes, the gates of the linear attention beside its
//            projections, which were f16 products of their own. Its tiles are
//            whole all the same.
//
// A row's values are its own sums, so they are the same whatever lies beside it
// in a walk and however many rows that has.

struct PdPft {
    static constexpr uint32_t NW = 16u;              // warps
    static constexpr uint32_t BM = 256u, BN = 128u;  // a tile's output rows, tokens
    // bytes of K a chunk, chunks in the ring
    static constexpr uint32_t RB = 64u, PL = 4u;
    // a warp's fragments: of 16 tokens, of 8 rows
    static constexpr uint32_t TG = 2u, WG = 8u;
    static constexpr uint32_t BAND = 10u << 20;  // bytes of weights a band has at most
    // Shared memory, all but the last 400 bytes a block can have: the ring's
    // chunks (the weights' rows, the tokens'), two tiles' scales, four
    // stretches' units, and the flags (a variable of their own would take a
    // whole KB)
    static constexpr uint32_t AT_X = BM * RB, CHUNK = AT_X + BN * RB;
    static constexpr uint32_t AT_S = PL * CHUNK, AT_E = AT_S + 2u * BM * 4u, AT_F = AT_E + 4u * BN,
                              SMEM = AT_F + 128u;
};

// what a tile leaves: its sums, or (f16) the first plane's gate
enum : uint32_t { PD_PFT_F32 = 0u, PD_PFT_F16 = 1u, PD_PFT_GLU = 2u };

// What a block's warps tell one another: two barriers a place of the ring, at
// which its bytes arrive and the warps that are through with them; and what the
// block's tiles are, tile i at i % 4: its plane, the first of its rows there,
// its first token. w: 0 behind the block's last.
struct PdPftFlags {
    uint64_t full[PdPft::PL], used[PdPft::PL];
    uint4 tile[4];
};
static_assert(sizeof(PdPftFlags) <= PdPft::SMEM - PdPft::AT_F, "the flags' place");
// The planes and the rows as the copy engine reads them
struct PdPftMaps {
    PdTmap w[3], x;
};

struct PdPftArgs {
    // up to three planes over the same rows: [out][in]; with a gate it and what
    // it gates
    const unsigned char* w[3];
    const float* ws[3];  // [out]
    void* y[3];          // [n][wide]
    uint32_t start[4];   // plane p has the weight tiles start[p] .. start[p + 1]
    // a plane's values a token, with what pads them; the third's rows, its
    // tiles' others are none
    uint32_t wide[3], last;
    const unsigned char* x;  // [n][in]
    const signed char* xe;   // [in / seg][xn] a stretch's power of two
    uint32_t xn;             // n to a whole 16
    uint32_t in, n;
    uint32_t band;  // weight tiles a band
    // tiles a block takes before it leaves its SM (lanes.cuh); 0: its share of
    // them all
    uint32_t stay;
};

#if PD_F8W8_OK && __CUDA_ARCH__ >= 900  // (the copy engine's)
#define PD_PFT_OK 1
// D += A * B, m16n8k32 over s8; the fragments lie as pd_f16_mma's, two elements
// of K where it has one
__device__ __forceinline__ void pd_pft_mma(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// v * 2^by, by of -31 .. 31: one shift, of v as the high word of 64 bits
__device__ __forceinline__ int32_t pd_pft_shift(int32_t v, int32_t by) {
    return (int32_t)((int64_t)((uint64_t)(uint32_t)v << 32) >> (32 - by));
}
// Four 8-row pieces of an operand, 32 of K, at `from` + AT
template <uint32_t AT>
__device__ __forceinline__ void pd_pft_load(uint32_t from, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4 + %5];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(from), "n"(AT));
}
// What one thread asks of the copy engine: `bytes` more are to arrive at a
// barrier; a box of 64 bytes x 128 rows of a map, which lies in shared memory as
// `at` has it; a line
__device__ __forceinline__ void pd_pft_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void pd_pft_box(uint32_t to, const PdTmap& map, uint32_t byte,
                                           uint32_t row, uint32_t bar, uint64_t policy) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(to),
        "l"(&map), "r"((int)byte), "r"((int)row), "r"(bar), "l"(policy)
        : "memory");
}
__device__ __forceinline__ void pd_pft_box(uint32_t to, const PdTmap& map, uint32_t byte,
                                           uint32_t row, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(to),
                 "l"(&map), "r"((int)byte), "r"((int)row), "r"(bar)
                 : "memory");
}
__device__ __forceinline__ void pd_pft_line(uint32_t to, const void* from, uint32_t bytes,
                                            uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, "
                 "[%3];" ::"r"(to),
                 "l"(from), "r"(bytes), "r"(bar)
                 : "memory");
}

// ROWB: the bytes of a row where they are known ahead, for addresses that are a
// base and a constant; 0: a.in
template <uint32_t LAND, uint32_t ROWB>
struct PdPftBlock {
    using Z = PdPft;
    static constexpr bool GLU = LAND == PD_PFT_GLU;
    static constexpr uint32_t BW = GLU ? Z::BM / 2u : Z::BM;  // a tile's rows of a plane
    static constexpr uint32_t S = PdS8::seg(ROWB) / Z::RB;    // chunks a stretch
    // A lane's f16 values of a tile are so many runs a token, of 64 bytes by
    // four lanes; in all; and as many as there are registers for wait for the
    // next tile (with seven the compiler puts the operands' places on the
    // stack, and every chunk begins with a load)
    static constexpr uint32_t PER = GLU ? 1u : 2u, RUNS = Z::TG * 2u * PER,
                              KEPT = RUNS < 6u ? RUNS : 6u;
    typedef uint4 Kept[KEPT];
    const PdPftArgs& a;
    const PdPftMaps& m;
    PdPftFlags& f;
    unsigned char* const sm;
    const uint32_t lane, in, nc, nx, nw, total;  // nc: a tile's chunks

    __device__ __forceinline__ PdPftBlock(const PdPftArgs& a, const PdPftMaps& m, PdPftFlags& f,
                                          unsigned char* sm)
        : a(a), m(m), f(f), sm(sm), lane(threadIdx.x & 31u), in(ROWB != 0u ? ROWB : a.in),
          nc(in / Z::RB), nx((a.n + Z::BN - 1u) / Z::BN), nw(a.start[3]), total(nw * nx) {}
    static __device__ __forceinline__ uint32_t shared(const void* p) {
        return (uint32_t)__cvta_generic_to_shared(p);
    }
    // 16-byte piece p of a chunk's row: an ldmatrix's rows on eight sets of
    // banks, as the copy engine turns them by itself
    static __device__ __forceinline__ uint32_t at(uint32_t row, uint32_t p) {
        return row * Z::RB + ((p ^ (row >> 1 & 3u)) << 4);
    }
    // the block's i-th tile, ~0 behind its last
    __device__ __forceinline__ uint32_t task(uint32_t i) const {
        if (a.stay != 0u && i >= a.stay) return ~0u;
        const uint32_t t = a.stay != 0u ? blockIdx.x * a.stay + i : blockIdx.x + i * gridDim.x;
        return t < total ? t : ~0u;
    }
    // ...as the others read it: two divisions, by one thread, a tile ahead
    __device__ __forceinline__ void note(uint32_t i) const {
        const uint32_t t = task(i);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (t != ~0u) {
            const uint32_t w0 = t / (a.band * nx) * a.band, bw = min(a.band, nw - w0),
                           r = t - w0 * nx, wt = w0 + r % bw;
            const uint32_t p = (wt >= a.start[1] ? 1u : 0u) + (wt >= a.start[2] ? 1u : 0u);
            v = make_uint4(p, (wt - a.start[p]) * (p == 2u ? Z::BM : BW), r / bw * Z::BN, 1u);
        }
        f.tile[i & 3u] = v;
    }
    // rows between a warp's first fragments and where the gated plane's begin,
    // beside the 8 a fragment
    static __device__ __forceinline__ constexpr uint32_t gap(uint32_t wg) {
        return GLU && wg >= Z::WG / 2u ? Z::BM / 2u - Z::WG * 4u : 0u;
    }

    // The block's chunk number `chunk` into its place, by one thread. A tile's
    // scales come with its first chunk, a stretch's units with its: whoever
    // read what lay there is past a chunk the ring has already waited for.
    __device__ __forceinline__ void ask(uint32_t chunk) const {
        const uint32_t i = chunk / nc, c = chunk % nc;
        const uint4 v = f.tile[i & 3u];
        if (v.w == 0u) return;
        const uint32_t p = v.x, row = v.y, tok = v.z;
        // a tile of a gate and, from its row BW on, of what it gates
        const bool two = GLU && p != 2u;
        const uint32_t to = shared(sm) + chunk % Z::PL * Z::CHUNK,
                       bar = shared(f.full + chunk % Z::PL),
                       units = c % S == 0u ? min(Z::BN, a.xn - tok) : 0u;
        pd_pft_expect(bar, Z::CHUNK + units + (c == 0u ? Z::BM * 4u : 0u));
        // the plane's lines stay for the band's other token tiles, and go first
        // once its last one has them: what comes after this launch needs the L2
        // for its own
        const uint64_t hold = tok + Z::BN < a.n ? pd_l2_keep() : pd_l2_drop();
        pd_pft_box(to, m.w[p], c * Z::RB, row, bar, hold);
        pd_pft_box(to + 128u * Z::RB, two ? m.w[1] : m.w[p], c * Z::RB, two ? row : row + 128u, bar,
                   hold);
        pd_pft_box(to + Z::AT_X, m.x, c * Z::RB, tok, bar);
        if (units != 0u)
            pd_pft_line(shared(sm) + Z::AT_E + (chunk / S & 3u) * Z::BN,
                        a.xe + (size_t)(c / S) * a.xn + tok, units, bar);
        if (c == 0u) {
            const uint32_t s = shared(sm) + Z::AT_S + (i & 1u) * Z::BM * 4u, half = Z::BM / 2u;
            pd_pft_line(s, a.ws[p] + row, half * 4u, bar);
            pd_pft_line(s + half * 4u, two ? a.ws[1] + row : a.ws[p] + row + half, half * 4u, bar);
        }
    }
    // a stretch's units of this lane's tokens, eight tokens apart
    __device__ __forceinline__ const signed char* units(uint32_t stretch, uint32_t wn) const {
        return reinterpret_cast<const signed char*>(sm + Z::AT_E + (stretch & 3u) * Z::BN) + wn +
               (lane >> 2);
    }

    template <uint32_t WG>
    __device__ __forceinline__ void rows(int32_t (&acc)[Z::TG][Z::WG][4],
                                         const uint32_t (&ft)[Z::TG][4], uint32_t from) const {
        uint32_t fw[4];
        pd_pft_load<(gap(WG) + WG * 8u) * Z::RB>(from, fw);
        #pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t two[2] = {fw[h * 2u], fw[h * 2u + 1u]};
            #pragma unroll
            for (uint32_t tg = 0; tg < Z::TG; ++tg) pd_pft_mma(acc[tg][WG + h], ft[tg], two);
        }
        if constexpr (WG + 2u < Z::WG) rows<WG + 2u>(acc, ft, from);
    }
    // Four times 64 rows (of two planes 32 each), four times 32 tokens. With
    // the sums and the values of the tile before, a thread's registers are all
    // but taken: what is needed once a stretch is read again where it is used.
    __device__ __forceinline__ void work(uint32_t warp) const {
        const uint32_t wm = (warp & 3u) * (BW / 4u), wn = (warp >> 2) * 32u;
        if (warp == 0u && lane == 0u) {
            note(0u), note(1u);
            #pragma unroll 1
            for (uint32_t c = 0; c < Z::PL; ++c) ask(c);
        }
        // a lane's operands in the ring's first place, which the compiler would
        // work out anew for each load if it knew what they are
        uint32_t x0 = shared(sm + Z::AT_X + at(wn + (lane & 15u), lane >> 4)),
                 w0 = shared(sm + at(wm + (lane >> 4) * 8u + (lane & 7u), lane >> 3 & 1u));
        asm volatile("" : "+r"(x0), "+r"(w0));
        Kept kept;
        uint32_t chunk = 0u;
        for (uint32_t i = 0; task(i) != ~0u; ++i) {
            if (i != 0u && warp == 0u && lane == 0u) note(i + 1u);
            int32_t acc[Z::TG][Z::WG][4] = {};
            #pragma unroll 1
            for (uint32_t c = 0; c < nc; ++c, ++chunk) {
                const uint32_t slot = chunk % Z::PL;
                while (!pd_mma_bar_try_wait(f.full + slot, chunk / Z::PL & 1u)) {}
                __syncwarp();
                if (c % S == 0u) {
                    if (c != 0u) enter(units(chunk / S - 1u, wn), units(chunk / S, wn), acc);
                    if (LAND != PD_PFT_F32 && i != 0u && c / S < KEPT)
                        store(kept, i - 1u, c / S, wm, wn);
                }
                #pragma unroll
                for (uint32_t k = 0; k < Z::RB / 32u; ++k) {
                    // (a row's pieces are turned: the second 32 of K lie where
                    // the first do, one bit of the address changed)
                    const uint32_t x = (x0 ^ (k * 32u)) + slot * Z::CHUNK,
                                   w = (w0 ^ (k * 32u)) + slot * Z::CHUNK;
                    uint32_t ft[Z::TG][4];
                    pd_pft_load<0u>(x, ft[0]);
                    pd_pft_load<16u * Z::RB>(x, ft[1]);
                    rows<0u>(acc, ft, w);
                }
                __syncwarp();
                if (lane != 0u) continue;
                pd_mma_bar_arrive(f.used + slot);
                // the place before this one, once all are through with it
                if (chunk == 0u || warp != chunk * 5u % Z::NW) continue;
                while (!pd_mma_bar_try_wait(f.used + (chunk - 1u) % Z::PL,
                                            (chunk - 1u) / Z::PL & 1u)) {}
                ask(chunk - 1u + Z::PL);
            }
            put(i, acc, units(chunk / S - 1u, wn), wm, wn, kept);
            // (what the next tile has no stretch for)
            if (LAND != PD_PFT_F32)
                #pragma unroll 1
                for (uint32_t k = task(i + 1u) != ~0u ? nc / S : 0u; k < KEPT; ++k)
                    store(kept, i, k, wm, wn);
        }
    }
    // Where this lane's part of run k of tile i goes; null: nowhere
    __device__ __forceinline__ uint4* place(uint32_t i, uint32_t k, uint32_t wm,
                                            uint32_t wn) const {
        const uint4 t = f.tile[i & 3u];
        const uint32_t tok = t.z + wn + (lane >> 2) + k / PER * 8u;
        if (t.x == 2u || tok >= a.n) return nullptr;
        __half* const y = reinterpret_cast<__half*>(a.y[t.x]) + (size_t)tok * a.wide[t.x];
        return reinterpret_cast<uint4*>(y + t.y + wm + (k % PER * 4u + (lane & 3u)) * 8u);
    }
    __device__ __forceinline__ void store(const Kept& v, uint32_t i, uint32_t k, uint32_t wm,
                                          uint32_t wn) const {
        uint4* const to = place(i, k, wm, wn);
        if (to == nullptr) return;
        switch (k) {  // (registers have no index)
        case 0u: *to = v[0]; break;
        case 1u: *to = v[1]; break;
        case 2u: *to = v[2]; break;
        case 3u: *to = v[3]; break;
        case 4u: *to = v[4u % KEPT]; break;
        default: *to = v[5u % KEPT]; break;
        }
    }
    // A stretch begins: a lane's four tokens' sums go on in its units
    __device__ __forceinline__ void enter(const signed char* from, const signed char* to,
                                          int32_t (&acc)[Z::TG][Z::WG][4]) const {
        #pragma unroll
        for (uint32_t k = 0; k < Z::TG * 2u; ++k) {
            const int32_t by = (int32_t)from[k * 8u] - to[k * 8u];
            #pragma unroll
            for (uint32_t m = 0; m < Z::WG * 2u; ++m) {
                int32_t& v = acc[k >> 1][m >> 1][(k & 1u) * 2u + (m & 1u)];
                v = pd_pft_shift(v, by);
            }
        }
    }
    // Words of four lanes beside each other turned: lane 4g + t comes with word
    // t of four runs and leaves with run t
    static __device__ __forceinline__ void turn(uint32_t (&v)[4]) {
        const uint32_t t = threadIdx.x & 3u;
        #pragma unroll
        for (uint32_t h = 2u; h > 0u; h >>= 1) {
            const bool up = t & h;
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                if (i & h) continue;
                const uint32_t r = __shfl_xor_sync(0xffffffffu, up ? v[i] : v[i + h], h);
                if (up) v[i] = r;
                else v[i + h] = r;
            }
        }
    }
    // Tile i's sums, in the units of its last stretch, land
    __device__ __forceinline__ void put(uint32_t i, const int32_t (&acc)[Z::TG][Z::WG][4],
                                        const signed char* unit, uint32_t wm, uint32_t wn,
                                        Kept& kept) const {
        const uint32_t t2 = (lane & 3u) * 2u;
        const uint4 t = f.tile[i & 3u];
        const uint32_t p = t.x, row = t.y + wm, tok0 = t.z + wn + (lane >> 2);
        const float2* const scale =
            reinterpret_cast<const float2*>(sm + Z::AT_S + (i & 1u) * Z::BM * 4u + (wm + t2) * 4u);
        float2 sc[Z::WG];
        #pragma unroll
        for (uint32_t k = 0; k < Z::WG; ++k) sc[k] = scale[k * 4u + gap(k) / 2u];
        auto value = [&](uint32_t k, uint32_t wg, float xs) {
            const int32_t* const s = acc[k >> 1][wg] + (k & 1u) * 2u;
            return make_float2((float)s[0] * (sc[wg].x * xs), (float)s[1] * (sc[wg].y * xs));
        };
        if (LAND == PD_PFT_F32 || p == 2u) {
            #pragma unroll
            for (uint32_t k = 0; k < Z::TG * 2u; ++k) {
                const uint32_t tok = tok0 + k * 8u;
                const float xs = pd_s8_pow2(unit[k * 8u]);
                float* const to = reinterpret_cast<float*>(a.y[p]) + (size_t)tok * a.wide[p] + row;
                if (tok < a.n)  // (a break here costs the products' loop registers)
                    #pragma unroll
                    for (uint32_t j = 0; j < Z::WG; ++j) {
                        const uint32_t at = gap(j) + j * 8u + t2;
                        if (p != 2u || row + at < a.last)
                            *reinterpret_cast<float2*>(to + at) = value(k, j, xs);
                    }
            }
            return;
        }
        #pragma unroll
        for (uint32_t k = 0; k < RUNS; ++k) {
            const uint32_t tk = k / PER, u = k % PER * 4u;
            const float xs = pd_s8_pow2(unit[tk * 8u]);
            uint32_t v[4];
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                float2 f = value(tk, u + j, xs);
                if (GLU) {
                    const float2 b = value(tk, Z::WG / 2u + j, xs);
                    f = make_float2(f.x * pd_q4x_sig_approx(f.x) * b.x,
                                    f.y * pd_q4x_sig_approx(f.y) * b.y);
                }
                const __half2 h = __floats2half2_rn(f.x, f.y);
                v[j] = *reinterpret_cast<const uint32_t*>(&h);
            }
            turn(v);
            const uint4 half8 = make_uint4(v[0], v[1], v[2], v[3]);
            if (k < KEPT) kept[k % KEPT] = half8;
            else if (uint4* const to = place(i, k, wm, wn)) *to = half8;
        }
    }
};
#else
#define PD_PFT_OK 0
#endif

template <uint32_t LAND, uint32_t ROWB>
__global__ void __launch_bounds__(PdPft::NW * 32u, 1)
    pd_pf_tile_kernel(const PdPftArgs a, const __grid_constant__ PdPftMaps m) {
#if PD_PFT_OK
    // (512: the copy engine turns a row's pieces by the address' bits 7 and 8,
    // and `at` by the row's number)
    extern __shared__ __align__(512) unsigned char pd_pft_sm[];
    PdPftFlags& flags = *reinterpret_cast<PdPftFlags*>(pd_pft_sm + PdPft::AT_F);
    if (threadIdx.x < PdPft::PL) {
        pd_mma_bar_init(flags.full + threadIdx.x, 1u);
        pd_mma_bar_init(flags.used + threadIdx.x, PdPft::NW);
        // the init must reach the async proxy before the copy engine credits
        // bytes against these barriers (PTX fence.mbarrier_init; without it
        // complete_tx can land on the stale word, f16_dense.cuh's note)
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const PdPftBlock<LAND, ROWB> k(a, m, flags, pd_pft_sm);
    k.work(threadIdx.x >> 5);
#else
    (void)a;
    (void)m;
#endif
}

#ifdef PD_BS_HOST
template <uint32_t LAND, uint32_t ROWB>
static int pd_pf_tile_go(const PdPftArgs& a, const PdPftMaps& m, void* stream) {
    using Z = PdPft;
    static const bool fits = pd_smem_fits((const void*)pd_pf_tile_kernel<LAND, ROWB>, Z::SMEM);
    if (!fits) return -1;
    const uint32_t tiles = a.start[3] * ((a.n + Z::BN - 1u) / Z::BN);
    const uint32_t blocks =
        a.stay != 0u ? (tiles + a.stay - 1u) / a.stay : min(tiles, pd_nv4m_ms_sms());
    pd_pf_tile_kernel<LAND, ROWB><<<blocks, Z::NW * 32u, Z::SMEM, (cudaStream_t)stream>>>(a, m);
    return pd_launch_status();
}
template <uint32_t LAND>
static int pd_pf_tile_of(const PdPftArgs& a, const PdPftMaps& m, void* stream) {
    if (a.in == 2048u) return pd_pf_tile_go<LAND, 2048u>(a, m, stream);
    if constexpr (LAND != PD_PFT_GLU)
        if (a.in == 4096u) return pd_pf_tile_go<LAND, 4096u>(a, m, stream);
    return pd_pf_tile_go<LAND, 0u>(a, m, stream);
}
#endif

// 1210: where slot 1211 takes planes over `in_dim` columns, how many of them a
// stretch has that shares a unit; 0 where it does not. Elected where it was
// measured, GB10; the sizes are its ring's.
PD_EXPORT uint32_t pd_pf_tile_seg(uint32_t in_dim) {
#ifdef PD_BS_HOST
    return pd_f16_blk_gb10() && pd_tmap_encode() != nullptr && in_dim != 0u &&
                   in_dim % 256u == 0u && in_dim <= PdS8::MAX_IN
               ? PdS8::seg(in_dim)
               : 0u;
#else
    (void)in_dim;
    return 0u;
#endif
}

// 1211: y_p[rows][out_p] = x[rows][in] * W_p^T for up to three planes over the
// same rows (out_p 0: none): W_p [out_p][in] s8 over ws_p [out_p] f32, x s8
// over 2^xe [in / seg][rows to a whole 16], i8; y f32, or with h16 f16. h16 2:
// y0 = silu(x * W_0^T) * (x * W_1^T), f16, the two planes of one shape. The
// first two have whole 256s of rows. The third lands in f32 always and may have
// any number: then w2 and ws2 hold a whole 256 of them, and y2's rows are out2
// to a whole 8 wide. -1: declined, nothing touched.
PD_EXPORT int pd_pf_tile(const void* w0, const void* ws0, void* y0, uint32_t out0, const void* w1,
                         const void* ws1, void* y1, uint32_t out1, const void* w2, const void* ws2,
                         void* y2, uint32_t out2, const void* x, const void* xe, uint32_t in_dim,
                         uint32_t rows, uint32_t h16, void* stream) {
#ifdef PD_BS_HOST
    using Z = PdPft;
    if (rows == 0u) return 0;
    if (pd_pf_tile_seg(in_dim) == 0u || out0 % Z::BM != 0u || out1 % Z::BM != 0u ||
        out0 + out1 + out2 == 0u)
        return -1;
    const bool glu = h16 == PD_PFT_GLU;
    if (glu && (out1 != out0 || out0 == 0u)) return -1;
    PdPftArgs a = {{(const unsigned char*)w0, (const unsigned char*)w1, (const unsigned char*)w2},
                   {(const float*)ws0, (const float*)ws1, (const float*)ws2},
                   {y0, y1, y2},
                   {0u, out0 / Z::BM, (out0 + out1) / Z::BM,
                    (out0 + out1) / Z::BM + (out2 + Z::BM - 1u) / Z::BM},
                   {out0, out1, (out2 + 7u) & ~7u},
                   out2,
                   (const unsigned char*)x,
                   (const signed char*)xe,
                   PdS8::stride(rows),
                   in_dim,
                   rows,
                   0u,
                   pd_lane_stay(stream)};
    PdPftMaps m;
    const uint32_t outs[3] = {out0, out1, (a.start[3] - a.start[2]) * Z::BM};
    CUtensorMap map;
    for (uint32_t p = 0; p < 3u; ++p) {
        if (outs[p] == 0u) continue;
        if (!pd_tmap_2d_k64(&map, a.w[p], in_dim, outs[p])) return -1;
        m.w[p] = map;
    }
    if (!pd_tmap_2d_k64(&map, a.x, in_dim, rows)) return -1;
    m.x = map;
    // (a tile has rows of both: the tiles of one plane are twice as many as its
    // rows make)
    if (glu) a.start[1] = a.start[2];
    const uint32_t most = Z::BAND / (Z::BM * in_dim), bands = (a.start[3] + most - 1u) / most;
    a.band = (a.start[3] + bands - 1u) / bands;
    return glu         ? pd_pf_tile_of<PD_PFT_GLU>(a, m, stream)
           : h16 != 0u ? pd_pf_tile_of<PD_PFT_F16>(a, m, stream)
                       : pd_pf_tile_of<PD_PFT_F32>(a, m, stream);
#else
    (void)w0;
    (void)ws0;
    (void)y0;
    (void)out0;
    (void)w1;
    (void)ws1;
    (void)y1;
    (void)out1;
    (void)w2;
    (void)ws2;
    (void)y2;
    (void)out2;
    (void)x;
    (void)xe;
    (void)in_dim;
    (void)rows;
    (void)h16;
    (void)stream;
    return -1;
#endif
}
