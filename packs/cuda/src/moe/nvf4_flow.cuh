// moe/nvf4_flow.cuh - a prompt walk's routed experts by blocks that stay: one
// an SM, its tasks one behind the other off one ring (slots 1237 - 1238). Two
// launches: gate and up, and the down with the layer's tail.
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after moe/nvf4_sorted.cuh (the sorted layout, the block-scaled MMA),
// gemm/int8_mma.cuh (its barriers), gemm/f16_dense.cuh (what a line is kept in
// the L2 by) and lanes.cuh.
//
// The kernels of nvf4_sorted.cuh take a block of warps a token block, or a
// tile of one: thousands a layer. The memory is idle while such a block waits
// for its first bytes and through its epilogue; while a layer's weights pass
// through the L2 the walk's own rows fall out of it; and the partials, eight
// rows of them a token, go out to memory and come back. Here
//   a block stays and takes task after task off the launch's count. One of its
//           warps does nothing but bring bytes, the next task's behind the
//           current one's, and the sixteen others compute. Barriers say how the
//           ring stands (PdFlowRing), so that nobody has to look for copies that
//           have landed.
//   one     warp is enough for what the L2 gives an SM as long as its loop is
//           short: of a long one the SM does not keep the instructions, and
//           reads them anew each time round. Hence one row length, and
//           addresses that are a base and a constant.
//   tasks   go out by ticket, and a task waits for earlier tickets alone. So
//           the launch comes to its end with whatever blocks are there: beside
//           another stream's launches some SMs may be taken for a while, and a
//           fixed share of the tasks would wait for them.
//   scales  come 32 bytes a weight row at a time, and not in pieces of 8.
//   a warp  takes 16 outputs of 32 tokens, the shape that loads the fewest
//           fragments for its sums.
//   lines   that are read again soon stay in the L2 (evict_last), as far as
//           the context's share for such lines goes, which the engine raises
//           at load (CU_LIMIT_PERSISTING_L2_CACHE_SIZE).

// What the blocks of these launches tell one another: u32 words, zero between
// launches, each kind on a line of its own.
struct PdMoeRoom {
    static constexpr uint32_t LINE = 32u, BANDS = 16u, ROWS = 16384u;
    // the next ticket; blocks that take no more
    static constexpr uint32_t GU_NEXT = 0u, GU_LEFT = LINE;
    static constexpr uint32_t NEXT = 2u * LINE, LEFT = 3u * LINE;
    // the down: parts of its beginning taken, and done;
    static constexpr uint32_t BEGIN = 4u * LINE, BEGUN = 5u * LINE;
    // [BANDS] a band's blocks of tokens added,
    static constexpr uint32_t DOWN = 6u * LINE;
    // its tokens taken to land, and landed
    static constexpr uint32_t LAND = 7u * LINE, LANDED = 8u * LINE;
    // [ROWS] what a token's partials stay under
    static constexpr uint32_t BOUND = 9u * LINE;
    static constexpr uint32_t WORDS = BOUND + ROWS;
    // bytes of sums, behind the words
    static constexpr uint32_t L2 = 8u << 20;
    static constexpr uint64_t BYTES = WORDS * 4u + (uint64_t)L2;
    // Tiles a band: as many as the sums have room for, and eight at most
    __host__ __device__ static constexpr uint32_t tiles(uint32_t rows, uint32_t cells) {
        const uint32_t n = (uint32_t)(L2 / ((uint64_t)rows * cells * 4u));
        return n < 1u ? 1u : n > 8u ? 8u : n;
    }
};
// Where the piece q (16 bytes) of a staged row's 64 lies: a row is a line of
// shared memory, which a beat of the memory's or the L2's fills in one turn,
// and its pieces are turned so that the eight rows an ldmatrix reads lie on
// eight of the banks.
__device__ __forceinline__ uint32_t pd_moe_word(uint32_t row, uint32_t q) {
    return row * 64u + (q ^ (row >> 1 & 3u)) * 16u;
}
struct PdMoeGu {
    // the row length it is for, 32s of K a chunk, chunks
    static constexpr uint32_t NIN = 2048u, KB = 4u, NK = NIN / (KB * 32u);
    // bytes of a row's words and scales, of its words a chunk
    static constexpr uint32_t ROWB = NIN / 2u, SB = NIN / 16u, LINE = KB * 16u;
    // tokens of a block, outputs of a tile, warps that compute
    static constexpr uint32_t BT = 64u, R = 128u, NW = 16u;
    // chunks in the ring; chunks a piece of a weight row's scales serves, of a
    // token's
    static constexpr uint32_t PL = 4u, CW = 4u, CX = 2u;
    // Chunks on their way at most. The memory brings tiles from here and there
    // the slower the more of them wait for it. A wide walk has most of its bytes
    // from the L2 and needs to look ahead, and so does one of 4096 rows beside a
    // decode lane, where a block leaves after a task. Chosen on GB10 alone:
    // another die that takes these walks (cc 12.0 under PADDOCK_HC_CHAIN=1)
    // looks as far ahead, unmeasured.
    __host__ __device__ static constexpr uint32_t reach(uint32_t rows) {
        return rows <= 3072u ? 1u : rows <= 6144u ? 2u : PL;
    }
    // Shared memory: the ring's chunks (gate, up, the tokens), two pieces of
    // both planes' scales, two of the tokens'
    static constexpr uint32_t WB = R * LINE, CB = 2u * WB + BT * LINE;
    static constexpr uint32_t SW = R * CW * 8u, SX = BT * CX * 8u;
    static constexpr uint32_t AT_S = PL * CB, AT_X = AT_S + 2u * 2u * SW, SMEM = AT_X + 2u * SX;
};
struct PdMoeGuTask {
    // the block of tokens, the tile's first row, how many of the block's are
    // tokens (they come first)
    uint32_t blk, row0, live;
    float s2g, s2u, gs;
};
struct PdMoeGuArgs {
    const uint8_t *gdata, *gscale, *udata, *uscale;  // [e][ff][NIN / 2], [e][ff][NIN / 16]
    const float *gscale2, *uscale2, *gs_out;
    const uint32_t *row, *expert;  // the sorted blocks: [nb][BT], [nb]
    const uint8_t *xq, *xs;        // the rows
    uint8_t *fq, *fs;
    uint32_t* words;             // PdMoeRoom's
    uint32_t ff, nb, reach, stay, sms;  // `stay`: pd_lane_quota's
};
// The down and the tail. The sorted kernels' down writes a row of partials for
// each of a token's eight picks and the fold reads them all back: 537 MB out
// and 537 in a layer at 8192 rows, where the layer's weights are 151. Here the
// partials never leave the chip. The outputs are taken a band at a time, so
// many that the band's sums for all the walk's tokens stay in the L2; every
// block of tokens adds its products there, and as the band's last one is in,
// the sums get the shared expert's rows and land.
//   the sums  are fixed point, 32 bits an output over a power of two of the
//             token's own, two outputs an add: in whatever order the blocks
//             come, the sum is the same. The power comes off a bound
//             (Cauchy-Schwarz over the activations' scales and the largest
//             weight the planes can hold), so no sum can overflow; some 20 bits
//             are left under a token's largest output.
//   the tasks in the order of their tickets: band after band its blocks of
//   tokens. A band's adds wait until the band before has
//             landed, and that until its own adds are in; the ring fills
//             meanwhile. Landing a band is everybody's who waits for it: a warp
//             takes a few tokens at a time until none are left to take, and so
//             with the beginning (the sums at zero, the bounds). Behind the
//             last band come tickets for its landing alone.
// A token's row depends on no other token's, nor on the walk's cut.
struct PdMoeDn {
    // the row lengths it is for; 32s of K a chunk, chunks
    static constexpr uint32_t FF = 512u, H = 2048u, KB = 4u, NK = FF / (KB * 32u);
    static constexpr uint32_t ROWB = FF / 2u, SB = FF / 16u, LINE = KB * 16u;
    // tokens of a block, outputs of a tile, warps that compute
    static constexpr uint32_t BT = 64u, R = 128u, NW = 16u, TILES = H / R, NP = 8u;
    // chunks in the ring, on their way at most (PdMoeGu::reach; here two do at
    // every width), tiles whose scales are there
    static constexpr uint32_t PL = 6u, REACH = 2u, ZL = 3u;
    // of the beginning; tokens a warp takes of a landing at a time
    static constexpr uint32_t PARTS = 768u, FEW = 4u;
    static constexpr uint32_t ENDS = 48u;  // tickets for the last band's landing
    static constexpr uint32_t WB = R * LINE, ZB = R * SB, YB = BT * (ROWB + SB);
    static constexpr uint32_t AT_Z = PL * WB, AT_Y = AT_Z + ZL * ZB, SMEM = AT_Y + 2u * YB;
};
struct PdMoeDnTask {
    uint32_t kind, band, live;  // DOWN: how many of its block's are tokens
    // DOWN: a token's first cell in the sums (PD_MOE_PAD: none), what its
    // products are scaled by
    uint2 col[PdMoeDn::BT];
    static constexpr uint32_t DOWN = 0u, LAND = 1u, NONE = 2u;
};
struct PdMoeDnArgs {
    const uint8_t *data, *scale;  // [e][H][FF / 2], [e][H][FF / 16]
    const float* scale2;
    const uint32_t *row, *slot, *expert;  // the sorted blocks: [nb][BT], [nb][BT], [nb]
    const float* w;                       // [rows][NP]
    const uint8_t *fq, *fs;               // the activations by sorted place
    const uint2* shared;                  // [rows][H] in f16, the shared expert's rows
    const float* gate;                    // their gates' logits, srs apart
    uint2* out;                           // [rows][H] in f16
    uint64_t* sums;                       // [rows][tiles * R / 2], whatever is in them
    uint32_t* words;                      // PdMoeRoom's
    uint32_t srs, rows, nb, tiles;        // `tiles` of R outputs a band
    uint32_t stay, sms;                   // pd_lane_quota's
};
#if PD_BS_OK
// How a block's ring stands. Chunk c has the place c % PL, in its turn c / PL:
// full once the chunk's copies are in, which arrive there by themselves as they
// land, and used once the computing warps are through with it.
template <uint32_t PL>
struct PdFlowRing {
    uint64_t full[PL], used[PL];
    // (in front of a __syncthreads)
    __device__ __forceinline__ void start(uint32_t warps) {
        if (threadIdx.x < PL)
            pd_mma_bar_init(full + threadIdx.x, 32u),
                pd_mma_bar_init(used + threadIdx.x, warps);
    }
    static __device__ __forceinline__ void until(uint64_t* bar, uint32_t chunk) {
        while (!pd_mma_bar_try_wait(bar + chunk % PL, chunk / PL & 1u)) {}
        __syncwarp();
    }
    // the bringing warp has asked for all of a chunk
    __device__ __forceinline__ void asked(uint32_t chunk) {
        pd_mma_cp_arrive_noinc(full + chunk % PL);
    }
    // a computing warp is through with one
    __device__ __forceinline__ void done(uint32_t chunk) {
        __syncwarp();
        if ((threadIdx.x & 31u) == 0u) pd_mma_bar_arrive(used + chunk % PL);
    }
};
// What a block's warps tell one another beside it
struct PdMoeGuFlags {
    PdFlowRing<PdMoeGu::PL> ring;
    volatile uint32_t ends;  // how many tasks this block has, ~0 until that is known
    __device__ __forceinline__ void start() {
        ring.start(PdMoeGu::NW);
        if (threadIdx.x == 0u) ends = ~0u;
        __syncthreads();
    }
};
// (every count only grows)
struct PdMoeDnFlags {
    PdFlowRing<PdMoeDn::PL> ring;
    volatile uint32_t ends;         // (PdMoeGuFlags')
    volatile uint32_t posted;       // tasks whose record stands
    volatile uint32_t downs, open;  // bands whose adds are in; bands that may add
    volatile uint32_t past[2];      // warps done with a record
    // warps done with the adds the block is to tell the others of before a task
    volatile uint32_t told[2];
    volatile uint32_t out;  // warps that have left
    __device__ __forceinline__ void start() {
        ring.start(PdMoeDn::NW);
        if (threadIdx.x == 0u) {
            ends = ~0u, posted = 0u, downs = 0u, open = 0u, out = 0u;
            past[0] = 0u, past[1] = 0u, told[0] = 0u, told[1] = 0u;
        }
        __syncthreads();
    }
};
// The next `n` tickets of a launch, which lane 0 alone knows; what lane 0 knows
__device__ __forceinline__ uint32_t pd_moe_take(uint32_t* next, uint32_t n) {
    return (threadIdx.x & 31u) == 0u ? atomicAdd(next, n) : 0u;
}
__device__ __forceinline__ uint32_t pd_moe_spread(uint32_t v) {
    return __shfl_sync(0xffffffffu, v, 0);
}
// A base the compiler is to take as it is. Where it sees what one is made of, it
// works out every copy's address from the beginning.
template <class T>
__device__ __forceinline__ void pd_moe_base(T& v) {
    asm volatile("" : "+l"(v));
}
// pd_e2m1_rn by three sums: below 2 the grid's step is a half, below 4 one,
// above it two, so the code of |v| is the least of rint(2 |v|), rint(|v|) + 2,
// rint(|v| / 2) + 4 and 7. The same code for every v.
__device__ __forceinline__ uint32_t pd_e2m1_rn_min(float v) {
    const float a = fabsf(v), m = 12582912.0f;  // 1.5 x 2^23: a sum's last bits are the integer
    const float r =
        fminf(fminf(fmaf(a, 2.0f, m), a + (m + 2.0f)), fminf(fmaf(a, 0.5f, m + 4.0f), m + 7.0f));
    return (__float_as_uint(r) & 7u) | (v < 0.0f ? 8u : 0u);
}
// A warp's 32 blocks of 16 outputs into NVFP4: lane 4g + t comes with two
// outputs, the g-th and the g + 8th, of each of eight blocks (k) and leaves
// with all of block k = g: its 16 codes and its scale's byte. The blocks'
// largest, their scales and the codes each go in three exchanges of halves, so
// a block's scale is worked out once and not by all its eight lanes. The scale
// and the codes are pd_nvf4_scale(_gs)'s and pd_e2m1_rn's.
__device__ __forceinline__ uint32_t pd_nv4m_blocks(const float (&v0)[8], const float (&v1)[8],
                                                   float gs, uint2& code) {
    const uint32_t g = (threadIdx.x & 31u) >> 2;
    float m[8];
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) m[k] = fmaxf(fabsf(v0[k]), fabsf(v1[k]));
    #pragma unroll
    for (uint32_t h = 4u; h > 0u; h >>= 1) {
        const bool up = g & h;
        #pragma unroll
        for (uint32_t i = 0; i < h; ++i)
            m[i] = fmaxf(up ? m[i + h] : m[i],
                         __shfl_xor_sync(0xffffffffu, up ? m[i] : m[i + h], h * 4u));
    }
    const uint32_t sb = gs > 0.0f ? pd_nvf4_scale_gs(m[0], gs, &m[0]) : pd_nvf4_scale(m[0], &m[0]);
    #pragma unroll
    for (uint32_t h = 1u; h < 8u; h <<= 1) {
        const bool up = g & h;
        #pragma unroll
        for (uint32_t i = 0; i < h; ++i) {
            const float own = m[i], other = __shfl_xor_sync(0xffffffffu, own, h * 4u);
            m[i] = up ? other : own, m[i + h] = up ? own : other;
        }
    }
    uint32_t a = 0u, b = 0u;  // block k at nibble k
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k)
        a |= pd_e2m1_rn_min(v0[k] * m[k]) << (4u * k), b |= pd_e2m1_rn_min(v1[k] * m[k])
                                                            << (4u * k);
    // blocks by lanes turned into lanes by blocks: 16 bits of both words, 8, 4
    uint32_t r = __shfl_xor_sync(0xffffffffu, __byte_perm(a, b, g & 4u ? 0x5410u : 0x7632u), 16u);
    a = __byte_perm(a, r, g & 4u ? 0x3254u : 0x5410u);
    b = __byte_perm(b, r, g & 4u ? 0x3276u : 0x7610u);
    r = __shfl_xor_sync(0xffffffffu, __byte_perm(a, b, g & 2u ? 0x6420u : 0x7531u), 8u);
    a = __byte_perm(a, r, g & 2u ? 0x3514u : 0x5240u);
    b = __byte_perm(b, r, g & 2u ? 0x3716u : 0x7260u);
    const uint32_t lo = 0x0f0f0f0fu;
    r = __shfl_xor_sync(0xffffffffu, g & 1u ? (a & lo) | (b & lo) << 4 : (a >> 4 & lo) | (b & ~lo),
                        4u);
    code = g & 1u ? make_uint2((r & lo) | (a & ~lo), (r >> 4 & lo) | (b & ~lo))
                  : make_uint2((a & lo) | (r & lo) << 4, (b & lo) | (r & ~lo));
    return sb;
}

struct PdMoeGuBlock {
    using Z = PdMoeGu;
    static constexpr uint32_t WT = Z::BT / 16u;  // fragments of 8 tokens a warp
    const PdMoeGuArgs& a;
    PdMoeGuFlags& f;
    PdMoeGuTask* const rec;  // [2]
    unsigned char* const sm;
    const uint32_t lane, tiles, ntask;

    __device__ __forceinline__ PdMoeGuBlock(const PdMoeGuArgs& a, PdMoeGuFlags& f, PdMoeGuTask* rec,
                                            unsigned char* sm)
        : a(a), f(f), rec(rec), sm(sm), lane(threadIdx.x & 31u), tiles(a.ff / Z::R),
          ntask(a.nb * tiles) {}
    // Where the piece q (16 bytes: two chunks) of a weight row's scales lies:
    // turned inside its row, so that the sixteen rows of one load lie two to a
    // place of the banks.
    static __device__ __forceinline__ uint32_t wscale(uint32_t row, uint32_t q) {
        return row * Z::CW * 8u + (q ^ (row >> 2 & 1u)) * 16u;
    }
    static __device__ __forceinline__ uint32_t xscale(uint32_t col) { return col * Z::CX * 8u; }

    // A task's expert and tokens: of every eight the one a lane's copies are
    // for, and of every 32 this lane's. A load waits behind the copies on their
    // way, so they are asked for two tasks ahead, and the expert's scales one.
    struct Look {
        uint32_t t, e, of8[Z::BT / 8u], of32[Z::BT / 32u];
    };
    __device__ __forceinline__ Look look(uint32_t t) const {
        Look k;
        const bool any = t < ntask;
        const uint32_t blk = any ? t / tiles : 0u;
        const uint32_t* const row = a.row + (size_t)blk * Z::BT;
        k.t = t, k.e = any ? a.expert[blk] : PD_MOE_PAD;
        #pragma unroll
        for (uint32_t i = 0; i < Z::BT / 8u; ++i) k.of8[i] = row[i * 8u + (lane >> 2)];
        #pragma unroll
        for (uint32_t i = 0; i < Z::BT / 32u; ++i) k.of32[i] = row[i * 32u + lane];
        return k;
    }
    struct Scales {
        float g, u, s;
    };
    __device__ __forceinline__ Scales scales(uint32_t e) const {
        const uint32_t i = e == PD_MOE_PAD ? 0u : e;
        return {a.gscale2[i], a.uscale2[i], a.gs_out != nullptr ? a.gs_out[i] : 0.0f};
    }
    // (a place without a token gets some row's bytes: what comes of them stays here)
    static __device__ __forceinline__ size_t some(uint32_t row) {
        return row == PD_MOE_PAD ? 0u : row;
    }
    // A lane brings 16 bytes of each of sixteen rows of a plane a chunk, four
    // neighbours to a base (as far as a copy's constant reaches) and the next four
    // NEXT rows on, so that memory is asked for a tile's rows almost in order; and
    // of eight tokens
    __device__ __forceinline__ void bring() const {
        const uint32_t l = lane >> 2, q = lane & 3u, h = lane >> 1, p = lane & 1u;
        const uint64_t last = pd_l2_keep();
        uint32_t* const next_of = a.words + PdMoeRoom::GU_NEXT;
        const uint32_t quota = pd_lane_quota(blockIdx.x, a.stay, a.sms), n0 = min(quota, 3u),
                       t0 = pd_moe_spread(pd_moe_take(next_of, n0));
        uint32_t t2 = n0 > 2u ? t0 + 2u : ~0u;
        Look now = look(t0), next = look(n0 > 1u ? t0 + 1u : ~0u), then;
        Scales by = scales(now.e);
        constexpr uint32_t NEXT = 32u;
        uint64_t step = NEXT * Z::ROWB;
        pd_moe_base(step);
        uint32_t n = 0u, chunk = 0u;
        // (blocks without an expert are the list's last)
        for (; now.e != PD_MOE_PAD; ++n, now = next, next = then) {
            const uint32_t ahead = n + 3u < quota ? pd_moe_take(next_of, 1u) : ~0u;
            then = look(t2);
            const Scales more = scales(next.e);
            const uint32_t row0 = now.t % tiles * Z::R;
            const size_t w0 = (size_t)now.e * a.ff + row0;
            const size_t wb = (w0 + l * 4u + 2u) * Z::ROWB + q * 16u,
                         zb = (w0 + h * 8u) * Z::SB + p * 16u;
            const uint8_t *w[2] = {a.gdata + wb, a.udata + wb},
                          *z[2] = {a.gscale + zb, a.uscale + zb};
            const uint8_t *x[Z::BT / 8u], *y[Z::BT / 32u];
            uint32_t live = 0u;
            #pragma unroll
            for (uint32_t i = 0; i < Z::BT / 32u; ++i)
                live += __popc(__ballot_sync(0xffffffffu, now.of32[i] != PD_MOE_PAD)),
                    y[i] = a.xs + some(now.of32[i]) * Z::SB;
            #pragma unroll
            for (uint32_t i = 0; i < Z::BT / 8u; ++i)
                x[i] = a.xq + some(now.of8[i]) * Z::ROWB + q * 16u;
            #pragma unroll 1
            for (uint32_t c = 0; c < Z::NK; ++c, ++chunk) {
                // (the tokens' scales lie two pieces deep, so the older one's
                // last reader is the chunk three back. A barrier is waited for
                // in each of its turns: nobody may arrive in one before that.)
                if (chunk >= Z::PL) {
                    f.ring.until(f.ring.used, chunk - Z::PL);
                    if (c % Z::CX == 0u) f.ring.until(f.ring.used, chunk - Z::PL + 1u);
                }
                if (chunk >= a.reach) f.ring.until(f.ring.full, chunk - a.reach);
                if (c == 0u && lane == 0u) {
                    PdMoeGuTask& r = rec[n & 1u];
                    r.blk = now.t / tiles, r.row0 = row0, r.live = live;
                    r.s2g = by.g, r.s2u = by.u, r.gs = by.s;
                    __threadfence_block();
                }
                unsigned char* const to = sm + chunk % Z::PL * Z::CB;
                if (c % Z::CW == 0u) {
                    unsigned char* const at = sm + Z::AT_S + (chunk / Z::CW & 1u) * (2u * Z::SW);
                    #pragma unroll
                    for (uint32_t k = 0; k < 2u; ++k) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 8u; ++i)
                            pd_cp_async16(at + k * Z::SW + wscale(h * 8u + i, p), z[k] + i * Z::SB,
                                          true);
                        z[k] += Z::CW * 8u;
                        pd_moe_base(z[k]);
                    }
                }
                #pragma unroll
                for (uint32_t k = 0; k < 2u; ++k) {
                    const uint8_t* b = w[k];
                    #pragma unroll
                    for (uint32_t i = 0; i < Z::R; i += NEXT) {
                        #pragma unroll
                        for (uint32_t j = 0; j < 4u; ++j)
                            pd_cp_async16(to + k * Z::WB + pd_moe_word(i + l * 4u + j, q),
                                          b + j * Z::ROWB - 2u * Z::ROWB, true);
                        b += step;
                    }
                    w[k] += Z::LINE;
                    pd_moe_base(w[k]);
                }
                #pragma unroll
                for (uint32_t i = 0; i < Z::BT / 8u; ++i) {
                    if (i * 8u >= live) break;
                    pd_f16_cpa16_l2(to + 2u * Z::WB + pd_moe_word(i * 8u + l, q), x[i], true, last);
                    x[i] += Z::LINE;
                    pd_moe_base(x[i]);
                }
                if (c % Z::CX == 0u) {
                    unsigned char* const at = sm + Z::AT_X + (chunk / Z::CX & 1u) * Z::SX;
                    #pragma unroll
                    for (uint32_t i = 0; i < Z::BT / 32u; ++i) {
                        if (i * 32u >= live) break;
                        pd_f16_cpa16_l2(at + xscale(i * 32u + lane), y[i], true, last);
                        y[i] += Z::CX * 8u;
                        pd_moe_base(y[i]);
                    }
                }
                f.ring.asked(chunk);
            }
            t2 = pd_moe_spread(ahead), by = more;
        }
        // A chunk without bytes, for the warps that wait for the next
        if (chunk >= Z::PL) f.ring.until(f.ring.used, chunk - Z::PL);
        if (lane == 0u) f.ends = n;
        __threadfence_block();
        f.ring.asked(chunk);
        // This block takes no more. The last to say so leaves the counts as they
        // were found.
        uint32_t* const left = a.words + PdMoeRoom::GU_LEFT;
        if (lane == 0u && atomicAdd(left, 1u) == gridDim.x - 1u) *next_of = 0u, *left = 0u;
        asm volatile("cp.async.wait_all;" ::: "memory");
    }

    // Sixteen warps: eight times 16 outputs, twice 32 tokens (every other eight
    // of the block's, so that a block half full keeps both busy). An
    // instruction is 16 outputs x 8 tokens x 64 of K.
    __device__ __forceinline__ void work(uint32_t warp) const {
        const uint32_t g = lane >> 2, tq = lane & 3u;
        const uint32_t i0 = (warp & 7u) * 16u, col0 = (warp >> 3) * 8u;
        const uint32_t wr = i0 + (lane >> 3 & 1u) * 8u + (lane & 7u), rs = i0 + g + (tq & 1u) * 8u;
        for (uint32_t n = 0, chunk = 0;; ++n) {
            const PdMoeGuTask& r = rec[n & 1u];
            float accg[WT][4] = {}, accu[WT][4] = {};
            bool live[WT];
            for (uint32_t c = 0; c < Z::NK; ++c, ++chunk) {
                f.ring.until(f.ring.full, chunk);
                if (c == 0u) {
                    if (f.ends <= n) return;
                    #pragma unroll
                    for (uint32_t j = 0; j < WT; ++j) live[j] = col0 + j * 16u < r.live;
                }
                const unsigned char *const tg = sm + chunk % Z::PL * Z::CB, *const tu = tg + Z::WB,
                                           *const ty = tu + Z::WB;
                const unsigned char* const zg = sm + Z::AT_S + (chunk / Z::CW & 1u) * 2u * Z::SW +
                                                (c & 1u) * 8u + wscale(rs, c % Z::CW >> 1);
                const unsigned char* const zy =
                    sm + Z::AT_X + (chunk / Z::CX & 1u) * Z::SX + (c & 1u) * 8u;
                uint32_t amg[2][4], amu[2][4];
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    pd_ldm_x4(amg[h], tg + pd_moe_word(wr, h * 2u + (lane >> 4)));
                    pd_ldm_x4(amu[h], tu + pd_moe_word(wr, h * 2u + (lane >> 4)));
                }
                const uint2 sag = *reinterpret_cast<const uint2*>(zg),
                            sau = *reinterpret_cast<const uint2*>(zg + Z::SW);
                #pragma unroll
                for (uint32_t j = 0; j < WT; ++j) {
                    if (!live[j]) continue;
                    uint32_t bm[4];
                    pd_ldm_x4(bm, ty + pd_moe_word(col0 + j * 16u + (lane & 7u), lane >> 3));
                    const uint2 sb =
                        *reinterpret_cast<const uint2*>(zy + xscale(col0 + j * 16u + g));
                    #pragma unroll
                    for (uint32_t h = 0; h < 2u; ++h) {
                        pd_nv4_mma(accg[j], amg[h][0], amg[h][1], amg[h][2], amg[h][3], bm[h * 2u],
                                   bm[h * 2u + 1u], h ? sag.y : sag.x, h ? sb.y : sb.x);
                        pd_nv4_mma(accu[j], amu[h][0], amu[h][1], amu[h][2], amu[h][3], bm[h * 2u],
                                   bm[h * 2u + 1u], h ? sau.y : sau.x, h ? sb.y : sb.x);
                    }
                }
                f.ring.done(chunk);
            }
            put(r, accg, accu, r.row0 + i0, col0);
        }
    }
    // silu(gate) x up into NVFP4, 16 outputs of a token a block: lane 4g + t
    // leaves with those of the token 2t + (k & 1) of the fragment k >> 1, k = g
    __device__ __forceinline__ void put(const PdMoeGuTask& r, const float (&accg)[WT][4],
                                        const float (&accu)[WT][4], uint32_t rb,
                                        uint32_t col0) const {
        const uint32_t g = lane >> 2, tq = lane & 3u;
        const float s2g = r.s2g, s2u = r.s2u, gs = r.gs;
        const size_t row = (size_t)r.blk * Z::BT;
        float v0[2u * WT], v1[2u * WT];
        #pragma unroll
        for (uint32_t k = 0; k < 2u * WT; ++k) {
            const bool pad = col0 + (k >> 1) * 16u + 2u * tq + (k & 1u) >= r.live;
            const float g0 = accg[k >> 1][k & 1u] * s2g, g1 = accg[k >> 1][(k & 1u) + 2u] * s2g;
            const float u0 = accu[k >> 1][k & 1u] * s2u, u1 = accu[k >> 1][(k & 1u) + 2u] * s2u;
            v0[k] = pad ? 0.0f : g0 * (1.0f / (1.0f + __expf(-g0))) * u0;
            v1[k] = pad ? 0.0f : g1 * (1.0f / (1.0f + __expf(-g1))) * u1;
        }
        uint2 code;
        const uint32_t sb = pd_nv4m_blocks(v0, v1, gs, code);
        const size_t at = row + col0 + (g >> 1) * 16u + 2u * tq + (g & 1u);
        *reinterpret_cast<uint2*>(a.fq + at * (a.ff >> 1) + (rb >> 1)) = code;
        a.fs[at * (a.ff >> 4) + (rb >> 4)] = (uint8_t)sb;
    }
};

__device__ __forceinline__ float pd_e4m3_up(uint32_t b) {  // a scale: never negative
    const uint32_t e = b >> 3 & 15u, m = b & 7u;
    return e != 0u ? __uint_as_float((e + 120u) << 23 | m << 20) : (float)m * 0.001953125f;
}
__device__ __forceinline__ uint32_t pd_ld_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

struct PdMoeDnBlock {
    using Z = PdMoeDn;
    using W = PdMoeRoom;
    using T = PdMoeDnTask;
    static constexpr uint32_t WT = Z::BT / 16u;  // fragments of 8 tokens a warp
    const PdMoeDnArgs& a;
    PdMoeDnFlags& f;
    PdMoeDnTask* const rec;  // [2]
    unsigned char* const sm;
    const uint32_t lane, bands, cells;  // cells of two outputs a token has in a band

    __device__ __forceinline__ PdMoeDnBlock(const PdMoeDnArgs& a, PdMoeDnFlags& f, PdMoeDnTask* rec,
                                            unsigned char* sm)
        : a(a), f(f), rec(rec), sm(sm), lane(threadIdx.x & 31u),
          bands((Z::TILES + a.tiles - 1u) / a.tiles), cells(a.tiles * Z::R / 2u) {}
    // the tiles of a band, and its first: what does not go up in bands of
    // a.tiles is the first one's
    __device__ __forceinline__ uint32_t tiles(uint32_t band) const {
        return band != 0u ? a.tiles : Z::TILES - (bands - 1u) * a.tiles;
    }
    __device__ __forceinline__ uint32_t first(uint32_t band) const {
        return band != 0u ? Z::TILES - (bands - band) * a.tiles : 0u;
    }
    // (PdMoeGuBlock's)
    static __device__ __forceinline__ uint32_t wscale(uint32_t row, uint32_t q) {
        return row * Z::SB + (q ^ (row >> 2 & 1u)) * 16u;
    }
    // the rows of a product's 16 are the even outputs and then the odd ones, so
    // that a thread's two are neighbours: one add
    static __device__ __forceinline__ uint32_t from(uint32_t r) {
        return (r & ~15u) + ((r & 7u) << 1) + (r >> 3 & 1u);
    }
    // a token's fixed point: eight partials under 2^(e + 1) each stay under
    // 2^31 of 2^(e - 27)
    static __device__ __forceinline__ float per_unit(uint32_t bound) {
        return __uint_as_float((127u + 27u + 127u - max(bound >> 23, 28u)) << 23);
    }
    static __device__ __forceinline__ float unit(uint32_t bound) {
        return __uint_as_float((max(bound >> 23, 28u) - 27u) << 23);
    }

    // A ticket's task, and what its record is made of in two looks: whose the
    // tokens are, and what they weigh
    struct Look {
        uint32_t kind, band, at;
        uint32_t e, t[2], slot[2];
    };
    __device__ __forceinline__ Look look(uint32_t ticket, uint32_t nl) const {
        Look k;
        k.kind = T::DOWN, k.band = ticket / nl, k.at = ticket % nl, k.e = 0u;
        if (k.band >= bands)
            k.kind = ticket - bands * nl < Z::ENDS ? T::LAND : T::NONE, k.band = bands - 1u;
        if (k.kind != T::DOWN) return k;
        k.e = a.expert[k.at];
        #pragma unroll
        for (uint32_t j = 0; j < 2u; ++j)
            k.t[j] = a.row[(size_t)k.at * Z::BT + j * 32u + lane],
            k.slot[j] = a.slot[(size_t)k.at * Z::BT + j * 32u + lane];
        return k;
    }
    // how many blocks of tokens the list has (those without an expert are its
    // last): a search by 32
    __device__ __forceinline__ uint32_t blocks() const {
        uint32_t lo = 0u, hi = a.nb;
        while (lo < hi) {
            const uint32_t step = (hi - lo + 31u) / 32u, i = lo + lane * step;
            const uint32_t c = __popc(
                __ballot_sync(0xffffffffu, i < hi && a.expert[min(i, a.nb - 1u)] != PD_MOE_PAD));
            if (c == 0u) break;
            hi = min(lo + c * step, hi), lo += (c - 1u) * step + 1u;
        }
        return lo;
    }
    // the warps are done with the task two before the n-th: its record, its
    // activations
    __device__ __forceinline__ void until_past(uint32_t n) const {
        while (f.past[n & 1u] < (n >> 1) * Z::NW) {}
        __syncwarp();
    }
    __device__ __forceinline__ void bring() const {
        const uint32_t l = lane >> 2, q = lane & 3u, h = lane >> 1, p = lane & 1u, nl = blocks();
        uint32_t* const next_of = a.words + W::NEXT;
        const uint32_t quota = pd_lane_quota(blockIdx.x, a.stay, a.sms), n0 = min(quota, 3u),
                       t0 = pd_moe_spread(pd_moe_take(next_of, n0));
        uint32_t t2 = n0 > 2u ? t0 + 2u : ~0u;
        Look now = look(t0, nl), next = look(n0 > 1u ? t0 + 1u : ~0u, nl), then;
        uint32_t n = 0u, chunk = 0u;
        bool begun = false;
        for (; now.kind != T::NONE; ++n, now = next, next = then, t2 = pd_moe_spread(t2)) {
            const uint32_t ahead = n + 3u < quota ? pd_moe_take(next_of, 1u) : ~0u;
            then = look(t2, nl);
            t2 = ahead;
            until_past(n);
            T& r = rec[n & 1u];
            if (now.kind != T::DOWN) {
                if (lane == 0u) r.kind = now.kind, r.band = now.band;
                __syncwarp();
                if (lane == 0u) f.posted = n + 1u;
                continue;
            }
            if (!begun) {  // (the bounds)
                while (pd_moe_spread(lane == 0u ? pd_ld_gpu(a.words + W::BEGUN) : 0u) <
                       Z::PARTS) {}
                __threadfence();
                begun = true;
            }
            uint32_t live = 0u, b[2];
            float w2[2];
            const float s2 = a.scale2[now.e];
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                live += __popc(__ballot_sync(0xffffffffu, now.t[j] != PD_MOE_PAD));
                const bool pad = now.t[j] == PD_MOE_PAD;  // (nobody writes a pad's slot)
                const uint32_t t = pad ? 0u : now.t[j];
                w2[j] = a.w[(size_t)t * Z::NP + (pad ? 0u : now.slot[j])],
                b[j] = pd_ld_gpu(a.words + W::BOUND + t);
            }
            if (lane == 0u) r.kind = now.kind, r.band = now.band, r.live = live;
            __syncwarp();
            if (lane == 0u) f.posted = n + 1u;
            // the tokens' activations, all of K
            unsigned char* const y = sm + Z::AT_Y + (n & 1u) * Z::YB;
            const uint8_t* const cq = a.fq + ((size_t)now.at * Z::BT + l) * Z::ROWB + q * 16u;
            const uint8_t* const cs = a.fs + ((size_t)now.at * Z::BT + h) * Z::SB + p * 16u;
            #pragma unroll
            for (uint32_t i8 = 0; i8 < Z::BT; i8 += 8u) {
                if (i8 >= live) break;
                #pragma unroll
                for (uint32_t c = 0; c < Z::NK; ++c)
                    pd_cp_async16(y + c * Z::BT * Z::LINE + pd_moe_word(i8 + l, q),
                                  cq + i8 * Z::ROWB + c * Z::LINE, true);
                if (i8 % 16u == 0u)
                    pd_cp_async16(y + Z::BT * Z::ROWB + (i8 + h) * Z::SB + p * 16u, cs + i8 * Z::SB,
                                  true);
            }
            // the band's tiles, of which a lane has sixteen neighbouring outputs
            const uint32_t nt = tiles(now.band);
            const size_t w0 = (size_t)now.e * Z::H + first(now.band) * Z::R;
            const uint8_t* w = a.data + (w0 + l * 16u + 8u) * Z::ROWB + q * 16u;
            const uint8_t* z = a.scale + (w0 + from(h)) * Z::SB + p * 16u;
            #pragma unroll 1
            for (uint32_t tile = 0; tile < nt; ++tile) {
                #pragma unroll 1
                for (uint32_t c = 0; c < Z::NK; ++c, ++chunk) {
                    if (chunk >= Z::PL) f.ring.until(f.ring.used, chunk - Z::PL);
                    if (chunk >= Z::REACH) f.ring.until(f.ring.full, chunk - Z::REACH);
                    // ahead of the tile's last chunk, behind which it is read
                    if (tile == 0u && c + 1u == Z::NK) {
                        #pragma unroll
                        for (uint32_t j = 0; j < 2u; ++j)
                            r.col[j * 32u + lane] =
                                now.t[j] == PD_MOE_PAD
                                    ? make_uint2(PD_MOE_PAD, 0u)
                                    : make_uint2(now.t[j] * cells,
                                                 __float_as_uint(w2[j] * s2 * per_unit(b[j])));
                        __threadfence_block();
                    }
                    if (c == 0u) {
                        #pragma unroll
                        for (uint32_t i16 = 0; i16 < Z::R; i16 += 16u)
                            pd_cp_async16(
                                sm + Z::AT_Z + chunk / Z::NK % Z::ZL * Z::ZB + wscale(i16 + h, p),
                                z + i16 * Z::SB, true);
                        z += Z::R * Z::SB;
                    }
                    unsigned char* const to = sm + chunk % Z::PL * Z::WB;
                    #pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i)
                        pd_cp_async16(to + pd_moe_word(l * 16u + i, q),
                                      w + ((int)from(i) - 8) * (int)Z::ROWB, true);
                    w += Z::LINE;
                    pd_moe_base(w);
                    f.ring.asked(chunk);
                }
                w += (Z::R - 1u) * Z::ROWB;
            }
        }
        until_past(n);
        if (lane == 0u) f.ends = n;
        asm volatile("cp.async.wait_all;" ::: "memory");
    }

    // This warp's stores and adds are done: count `at` goes up by `by`
    __device__ __forceinline__ void tell(uint32_t at, uint32_t by) const {
        __threadfence();
        __syncwarp();
        if (lane == 0u)
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(a.words + at), "r"(by)
                         : "memory");
    }
    // ...as the last of the block's warps says so
    __device__ __forceinline__ void tell(volatile uint32_t* told, uint32_t at, uint32_t by) const {
        __threadfence();
        __syncwarp();
        if (lane == 0u && (atomicAdd(const_cast<uint32_t*>(told), 1u) + 1u) % Z::NW == 0u) {
            __threadfence();  // (behind the other warps' word)
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(a.words + at), "r"(by)
                         : "memory");
        }
    }
    // count `at` has come to `want`: one warp looks, and tells the others by
    // `flag`, which comes to `to`
    __device__ __forceinline__ void until(volatile uint32_t& flag, uint32_t to, uint32_t at,
                                          uint32_t want, uint32_t warp) const {
        if (warp == 0u && __shfl_sync(0xffffffffu, (uint32_t)flag, 0) < to) {
            while (__shfl_sync(0xffffffffu, lane == 0u ? pd_ld_gpu(a.words + at) : 0u, 0) < want) {}
            if (lane == 0u) {
                __threadfence();  // (behind the count, as in `tell`)
                flag = to;
            }
        }
        while (flag < to) __nanosleep(50);
        __threadfence();
        __syncwarp();
    }

    // The beginning, by whatever warps are there: the sums at zero, their lines
    // in the L2; and the largest the partials of a token can be, |w s2| |D's
    // row| |h|, a row of D under six times the largest scale there is in every
    // place
    __device__ __forceinline__ void begin(uint32_t nb, uint64_t last) const {
        if (__shfl_sync(0xffffffffu, lane == 0u ? pd_ld_gpu(a.words + W::BEGIN) : 0u, 0) >=
            Z::PARTS)
            return;
        uint32_t next = lane == 0u ? atomicAdd(a.words + W::BEGIN, 1u) : 0u, done = 0u;
        for (;; ++done) {
            const uint32_t part = __shfl_sync(0xffffffffu, next, 0);
            if (part >= Z::PARTS) break;
            next = lane == 0u ? atomicAdd(a.words + W::BEGIN, 1u) : 0u;
            begin_part(part, nb, last);
        }
        if (done != 0u) tell(W::BEGUN, done);
    }
    static __device__ __forceinline__ uint32_t share(uint32_t n) {
        return (n + Z::PARTS - 1u) / Z::PARTS;
    }
    __device__ __forceinline__ void begin_part(uint32_t part, uint32_t nb, uint64_t last) const {
        const uint32_t ns = share(a.rows), t0 = part * ns,
                       rows = t0 < a.rows ? min(ns, a.rows - t0) : 0u;
        #pragma unroll 1
        for (uint32_t u = lane; u < rows * cells / 2u; u += 32u)
            asm volatile("st.global.L2::cache_hint.v2.u64 [%0], {%1, %1}, %2;" ::"l"(
                             a.sums + (size_t)t0 * cells + u * 2u),
                         "l"(0ull), "l"(last)
                         : "memory");
        constexpr uint32_t U = 4u;
        const float most = sqrtf((float)Z::FF) * 6.0f * 448.0f * 24.0f;
        const uint32_t nk = share(nb), k0 = part * nk,
                       mine = k0 < nb ? min(nk, nb - k0) * Z::BT : 0u;
        for (uint32_t p0 = lane; p0 < mine; p0 += U * 32u) {
            uint32_t t[U], e[U], sl[U];
            uint4 v[U][2];
            #pragma unroll
            for (uint32_t i = 0; i < U; ++i) {
                const uint32_t p = p0 + i * 32u;
                t[i] = PD_MOE_PAD;
                if (p >= mine) break;
                const size_t at = (size_t)k0 * Z::BT + p;
                e[i] = a.expert[k0 + p / Z::BT], t[i] = a.row[at], sl[i] = a.slot[at];
                v[i][0] = *reinterpret_cast<const uint4*>(a.fs + at * Z::SB),
                v[i][1] = *reinterpret_cast<const uint4*>(a.fs + at * Z::SB + 16u);
            }
            #pragma unroll
            for (uint32_t i = 0; i < U; ++i) {
                if (p0 + i * 32u >= mine) break;
                if (t[i] == PD_MOE_PAD || e[i] == PD_MOE_PAD) continue;
                float sq = 0.0f;
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint4 x = v[i][j >> 2];
                    const uint32_t y = (j & 3u) == 0u   ? x.x
                                       : (j & 3u) == 1u ? x.y
                                       : (j & 3u) == 2u ? x.z
                                                        : x.w;
                    #pragma unroll
                    for (uint32_t b = 0; b < 32u; b += 8u) {
                        const float g = pd_e4m3_up(y >> b & 0xFFu);
                        sq += g * g;
                    }
                }
                atomicMax(
                    a.words + W::BOUND + t[i],
                    __float_as_uint(fabsf(a.w[(size_t)t[i] * Z::NP + sl[i]] * a.scale2[e[i]]) *
                                    most * sqrtf(sq)));
            }
        }
    }
    // Sixteen warps: eight times 16 outputs, twice 32 tokens
    __device__ __forceinline__ void work(uint32_t warp) const {
        const uint32_t g = lane >> 2, tq = lane & 3u;
        const uint32_t i0 = (warp & 7u) * 16u, col0 = (warp >> 3) * 8u;
        const uint32_t wr = i0 + (lane >> 3 & 1u) * 8u + (lane & 7u), rs = i0 + g + (tq & 1u) * 8u;
        const uint64_t last = pd_l2_keep();
        const uint32_t nl = blocks();
        begin(nl, last);
        uint32_t n = 0u, chunk = 0u;
        // the band this block adds in, its blocks of tokens there that nobody
        // else knows of yet
        uint32_t cur = 0u, mine = 0u;
        uint32_t in = 0u;  // bands it may add in
        for (;; ++n) {
            bool some = true;
            while (f.posted <= n) {
                if (f.ends <= n) {
                    some = false;
                    break;
                }
                __nanosleep(20);
            }
            some = __all_sync(0xffffffffu, some);
            __syncwarp();  // (the record is read behind its count)
            const T& r = rec[n & 1u];
            const uint32_t kind = some ? r.kind : T::NONE, band = some ? r.band : 0u;
            if (mine != 0u && (kind != T::DOWN || band != cur))
                tell(f.told + (n & 1u), W::DOWN + cur, mine), mine = 0u;
            if (kind == T::NONE) break;
            const uint32_t before = band + (kind == T::LAND);  // the bands that have to have landed
            if (in <= before) {
                if (before == 0u) until(f.open, 1u, W::BEGUN, Z::PARTS, warp);
                else settle(before - 1u, nl, warp, last);
                in = before + 1u;
            }
            if (kind == T::DOWN) {
                cur = band, ++mine;
                const unsigned char* const y = sm + Z::AT_Y + (n & 1u) * Z::YB;
                bool live[WT];
                #pragma unroll
                for (uint32_t j = 0; j < WT; ++j) live[j] = col0 + j * 16u < r.live;
                for (uint32_t tile = 0; tile < tiles(band); ++tile) {
                    float acc[WT][4] = {};
                    for (uint32_t c = 0; c < Z::NK; ++c, ++chunk) {
                        f.ring.until(f.ring.full, chunk);
                        const unsigned char* const tw = sm + chunk % Z::PL * Z::WB;
                        const unsigned char* const ty = y + c * Z::BT * Z::LINE;
                        const unsigned char* const zw = sm + Z::AT_Z +
                                                        chunk / Z::NK % Z::ZL * Z::ZB +
                                                        wscale(rs, c >> 1) + (c & 1u) * 8u;
                        const unsigned char* const zy = y + Z::BT * Z::ROWB + c * 8u;
                        uint32_t am[2][4];
                        #pragma unroll
                        for (uint32_t h = 0; h < 2u; ++h)
                            pd_ldm_x4(am[h], tw + pd_moe_word(wr, h * 2u + (lane >> 4)));
                        const uint2 sa = *reinterpret_cast<const uint2*>(zw);
                        #pragma unroll
                        for (uint32_t j = 0; j < WT; ++j) {
                            if (!live[j]) continue;
                            uint32_t bm[4];
                            pd_ldm_x4(bm,
                                      ty + pd_moe_word(col0 + j * 16u + (lane & 7u), lane >> 3));
                            const uint2 sb =
                                *reinterpret_cast<const uint2*>(zy + (col0 + j * 16u + g) * Z::SB);
                            #pragma unroll
                            for (uint32_t h = 0; h < 2u; ++h)
                                pd_nv4_mma(acc[j], am[h][0], am[h][1], am[h][2], am[h][3],
                                           bm[h * 2u], bm[h * 2u + 1u], h ? sa.y : sa.x,
                                           h ? sb.y : sb.x);
                        }
                        f.ring.done(chunk);
                    }
                    const uint32_t cell = (tile * Z::R + i0) / 2u + g;
                    #pragma unroll
                    for (uint32_t k = 0; k < 2u * WT; ++k) {
                        const uint2 to = r.col[col0 + (k >> 1) * 16u + tq * 2u + (k & 1u)];
                        if (to.x == PD_MOE_PAD) continue;
                        const float by = __uint_as_float(to.y);
                        const int32_t lo = __float2int_rn(acc[k >> 1][k & 1u] * by),
                                      hi = __float2int_rn(acc[k >> 1][(k & 1u) + 2u] * by);
                        const uint64_t v = ((uint64_t)(uint32_t)hi << 32) + (uint64_t)(int64_t)lo;
                        asm volatile(
                            "red.relaxed.gpu.global.add.L2::cache_hint.u64 [%0], %1, %2;" ::"l"(
                                a.sums + (to.x + cell)),
                            "l"(v), "l"(last)
                            : "memory");
                    }
                }
            }
            __syncwarp();
            if (lane == 0u) atomicAdd(const_cast<uint32_t*>(f.past + (n & 1u)), 1u);
        }
        // The last block out leaves the counts as it found them. (A block's
        // warps leave when no ticket of its is open, but others' may still look
        // at the last band's.)
        if (lane == 0u && atomicAdd(const_cast<uint32_t*>(&f.out), 1u) == Z::NW - 1u &&
            atomicAdd(a.words + W::LEFT, 1u) == gridDim.x - 1u)
            for (uint32_t i = W::NEXT; i < W::BOUND; ++i) a.words[i] = 0u;
    }
    // Band `b` is in the rows when this returns: once its adds are in, warps
    // take FEW tokens at a time for as long as there are any
    __device__ __forceinline__ void settle(uint32_t b, uint32_t nl, uint32_t warp,
                                           uint64_t last) const {
        until(f.downs, b + 1u, W::DOWN + b, nl, warp);
        uint32_t next = lane == 0u ? atomicAdd(a.words + W::LAND + b, Z::FEW) : 0u, done = 0u;
        for (;;) {
            const uint32_t t = __shfl_sync(0xffffffffu, next, 0);
            if (t >= a.rows) break;
            // (on its way while these land)
            next = lane == 0u ? atomicAdd(a.words + W::LAND + b, Z::FEW) : 0u;
            const uint32_t rows = min(Z::FEW, a.rows - t);
            land(b, t, rows, last);
            done += rows;
        }
        if (done != 0u) tell(W::LANDED + b, done);
        until(f.open, b + 2u, W::LANDED + b, a.rows, warp);
    }
    // a band's sums of `rows` tokens from t0 on, with the shared expert's, into
    // the rows. They are zero again, or behind the last band not to be written
    // to memory, and the tokens' bounds as they were found.
    __device__ __forceinline__ void land(uint32_t band, uint32_t t0, uint32_t rows,
                                         uint64_t last) const {
        constexpr uint32_t U = 4u;  // tiles on their way
        const uint32_t nt = tiles(band);
        const bool end = band + 1u == bands;
        for (uint32_t u0 = 0u; u0 < rows * nt; u0 += U) {
            unsigned long long v[U][2];
            uint2 x[U];
            float k[U], sg[U];
            #pragma unroll
            for (uint32_t i = 0; i < U; ++i) {
                const uint32_t u = u0 + i, t = t0 + u / nt, tile = u % nt;
                if (u >= rows * nt) break;
                const unsigned long long* const c =
                    reinterpret_cast<const unsigned long long*>(a.sums) + (size_t)t * cells +
                    tile * (Z::R / 2u) + lane * 2u;
                asm volatile("ld.relaxed.gpu.global.L2::cache_hint.v2.u64 {%0, %1}, [%2], %3;"
                             : "=l"(v[i][0]), "=l"(v[i][1])
                             : "l"(c), "l"(last)
                             : "memory");
                x[i] = a.shared[((size_t)t * Z::H + (first(band) + tile) * Z::R) / 4u + lane];
                k[i] = unit(pd_ld_gpu(a.words + W::BOUND + t)), sg[i] = a.gate[(size_t)t * a.srs];
            }
            // (a line is let go below that other lanes have read here)
            __syncwarp();
            #pragma unroll
            for (uint32_t i = 0; i < U; ++i) {
                const uint32_t u = u0 + i, t = t0 + u / nt, tile = u % nt;
                if (u >= rows * nt) break;
                const float g = pd_q4x_sig(sg[i]), un = k[i];
                // two outputs: the cell's two sums and the shared expert's halves
                auto two = [&](unsigned long long c, const uint32_t& of) {
                    const float2 s = __half22float2(reinterpret_cast<const __half2&>(of));
                    const int32_t lo = (int32_t)(uint32_t)c,
                                  hi = (int32_t)(uint32_t)(
                                      (c - (unsigned long long)(long long)lo) >> 32);
                    return __floats2half2_rn(fmaf(s.x, g, (float)lo * un),
                                             fmaf(s.y, g, (float)hi * un));
                };
                const __half2 o[2] = {two(v[i][0], x[i].x), two(v[i][1], x[i].y)};
                a.out[((size_t)t * Z::H + (first(band) + tile) * Z::R) / 4u + lane] =
                    *reinterpret_cast<const uint2*>(o);
                uint64_t* const c = a.sums + (size_t)t * cells + tile * (Z::R / 2u);
                if (!end)
                    asm volatile(
                        "st.global.L2::cache_hint.v2.u64 [%0], {%1, %1}, %2;" ::"l"(c + lane * 2u),
                        "l"(0ull), "l"(last)
                        : "memory");
                else if (lane < 4u)
                    asm volatile("discard.global.L2 [%0], 128;" ::"l"(c + lane * 16u) : "memory");
            }
        }
        if (end && lane < rows) a.words[W::BOUND + t0 + lane] = 0u;
    }
};
#endif  // PD_BS_OK

__global__ void __launch_bounds__((PdMoeGu::NW + 1u) * 32u, 1)
    pd_nvf4_moe_gu_flow_kernel(const PdMoeGuArgs a) {
#if PD_BS_OK
    extern __shared__ __align__(128) unsigned char pd_flow_sm[];
    __shared__ PdMoeGuFlags flags;
    __shared__ PdMoeGuTask rec[2];
    flags.start();
    const PdMoeGuBlock k(a, flags, rec, pd_flow_sm);
    if (threadIdx.x >= PdMoeGu::NW * 32u) k.bring();
    else k.work(threadIdx.x >> 5);
#else
    (void)a;
#endif
}
__global__ void __launch_bounds__((PdMoeDn::NW + 1u) * 32u, 1)
    pd_nvf4_moe_tail_kernel(const PdMoeDnArgs a) {
#if PD_BS_OK
    extern __shared__ __align__(128) unsigned char pd_flow_sm[];
    __shared__ PdMoeDnFlags flags;
    __shared__ PdMoeDnTask rec[2];
    flags.start();
    const PdMoeDnBlock k(a, flags, rec, pd_flow_sm);
    if (threadIdx.x >= PdMoeDn::NW * 32u) k.bring();
    else k.work(threadIdx.x >> 5);
#else
    (void)a;
#endif
}

#ifdef PD_BS_HOST
static int pd_nvf4_moe_gu_flow_go(PdMoeGuArgs a, void* stream) {
    PD_DEV_ONCE(bool, attr,
        cudaFuncSetAttribute(pd_nvf4_moe_gu_flow_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)PdMoeGu::SMEM) == cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    a.stay = pd_lane_stay(stream), a.sms = pd_nv4m_ms_sms();
    const uint32_t grid = pd_lane_grid(a.nb * (a.ff / PdMoeGu::R), a.stay, a.sms);
    pd_nvf4_moe_gu_flow_kernel<<<grid, (PdMoeGu::NW + 1u) * 32u, PdMoeGu::SMEM,
                                 (cudaStream_t)stream>>>(a);
    return pd_launch_status();
}
static int pd_nvf4_moe_tail_go(PdMoeDnArgs a, void* stream) {
    PD_DEV_ONCE(bool, attr,
        cudaFuncSetAttribute(pd_nvf4_moe_tail_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)PdMoeDn::SMEM) == cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    using Z = PdMoeDn;
    a.stay = pd_lane_stay(stream), a.sms = pd_nv4m_ms_sms();
    const uint32_t grid =
        pd_lane_grid((Z::TILES + a.tiles - 1u) / a.tiles * a.nb + Z::ENDS, a.stay, a.sms);
    pd_nvf4_moe_tail_kernel<<<grid, (Z::NW + 1u) * 32u, Z::SMEM, (cudaStream_t)stream>>>(a);
    return pd_launch_status();
}
#endif

// slot 1237: the bytes of the room slot 1238 wants for walks of up to `rows`
// tokens, the same for every one; 0 where the experts are not its own: the die,
// their shape. PADDOCK_NV4M_FLOW=0 says so of all.
PD_EXPORT
unsigned long long pd_nvf4_moe_walk_room(uint32_t rows, uint32_t embd, uint32_t ff, uint32_t np) {
#ifndef PD_BS_HOST
    (void)rows;
    (void)embd;
    (void)ff;
    (void)np;
    return 0ull;
#else
    static const bool on = [] {
        const char* e = pd_env("PADDOCK_NV4M_FLOW");
        return e == nullptr || e[0] != '0';
    }();
    if (!on || !pd_dev_bs_sass() || embd != PdMoeDn::H || ff != PdMoeDn::FF || np != PdMoeDn::NP ||
        rows > PdMoeRoom::ROWS)
        return 0ull;
    return PdMoeRoom::BYTES;
#endif
}

// slot 1238: the routed experts of a prompt walk and the layer's tail, over
// moe_align_bm(64) blocks: gate and up into fq and fs (slot 1084's bytes for a
// token's pick), then the rows: the sums of their picks' outputs (slot 408's,
// in fixed point) and the shared expert's under its gate. `shared` and `out` in
// f16. `room`: slot 1237's bytes, zero at first and then this slot's alone. On
// a stream that gives way to another's (slot 1211) a block leaves its SM after
// so many tasks.
PD_EXPORT
int pd_nvf4_moe_walk(const void* gdata, const void* gscale, const void* gscale2, const void* udata,
                     const void* uscale, const void* uscale2, const void* gs_out, const void* ddata,
                     const void* dscale, const void* dscale2, const void* sorted_row,
                     const void* sorted_slot, const void* block_expert, const void* xq,
                     const void* xs, const void* topk_w, void* fq, void* fs, const void* shared,
                     const void* gate, uint32_t srs, void* out, void* room, uint32_t embd,
                     uint32_t ff, uint32_t np, uint32_t rows, uint32_t nb, void* stream) {
#ifndef PD_BS_HOST
    (void)gdata;
    (void)gscale;
    (void)gscale2;
    (void)udata;
    (void)uscale;
    (void)uscale2;
    (void)gs_out;
    (void)ddata;
    (void)dscale;
    (void)dscale2;
    (void)sorted_row;
    (void)sorted_slot;
    (void)block_expert;
    (void)xq;
    (void)xs;
    (void)topk_w;
    (void)fq;
    (void)fs;
    (void)shared;
    (void)gate;
    (void)srs;
    (void)out;
    (void)room;
    (void)embd;
    (void)ff;
    (void)np;
    (void)rows;
    (void)nb;
    (void)stream;
    return cudaErrorNotSupported;
#else
    if (rows == 0u || nb == 0u) return 0;
    if (pd_nvf4_moe_walk_room(rows, embd, ff, np) == 0ull) return -1;
    uint32_t* const words = (uint32_t*)room;
    const int rc = pd_nvf4_moe_gu_flow_go(
        {(const uint8_t*)gdata, (const uint8_t*)gscale, (const uint8_t*)udata,
         (const uint8_t*)uscale, (const float*)gscale2, (const float*)uscale2, (const float*)gs_out,
         (const uint32_t*)sorted_row, (const uint32_t*)block_expert, (const uint8_t*)xq,
         (const uint8_t*)xs, (uint8_t*)fq, (uint8_t*)fs, words, ff, nb, PdMoeGu::reach(rows), 0u,
         0u},
        stream);
    if (rc != 0) return rc;
    return pd_nvf4_moe_tail_go({(const uint8_t*)ddata,
                                (const uint8_t*)dscale,
                                (const float*)dscale2,
                                (const uint32_t*)sorted_row,
                                (const uint32_t*)sorted_slot,
                                (const uint32_t*)block_expert,
                                (const float*)topk_w,
                                (const uint8_t*)fq,
                                (const uint8_t*)fs,
                                (const uint2*)shared,
                                (const float*)gate,
                                (uint2*)out,
                                (uint64_t*)(words + PdMoeRoom::WORDS),
                                words,
                                srs,
                                rows,
                                nb,
                                PdMoeRoom::tiles(rows, PdMoeDn::R),
                                0u,
                                0u},
                               stream);
#endif
}
