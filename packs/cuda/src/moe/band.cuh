// moe/band.cuh - a decode walk's routed experts in one launch, be they
// NVFP4 or FP8 (slots 1218, 1219, 1220).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after gemm/nvf4_stream.cuh (the codes as a product's left sides, a
// stream of copies).
//
// What a walk of up to 64 rows pays for its experts is their way from memory,
// and the launches before this one paid more: gate and up waited for a block's
// 18 KB before the first of its products, and down read an expert once for
// every pick of it. Here an expert is read once for up to eight picks, and
// nothing waits for anything but the memory:
//
//   a column  an expert and up to eight of the walk's picks of it. Every block
//             lays out the same ones off the routing.
//   a task    16 outputs of gate and the same 16 of up over all of K, or 128
//             of down: 36.9 KB of a column's NVFP4 words, 64 of its FP8 ones.
//             Blocks take them by ticket, gate and up of all the columns
//             first, so that none waits for a block that
//             has no SM, and none for places that a down of its ring holds.
//   a place   6 to 9 KB of a block's shared memory: a step of K of a task's
//             two tiles, gate's and up's or two of down's. A warp of copies
//             fills it and a team of two warps uses it up, a tile each: on the
//             tensor cores, where eight rows cost what one does.
//   a ring    half a block's places, the warp that fills them step by step of
//             one task after another, and two of the teams in turns. A warp's
//             questions take as long as its words, so a block has two that
//             ask: fewer blocks then keep the memory busy, and the other SMs
//             are another stream's (lanes.cuh).
//   the rows  lie in the L2 in f16 over a power of two of their own, in the
//             order of a product's right sides, and come with the words they
//             meet.
//   down      takes a pick's SwiGLU, which gate and up have left in the L2,
//             into registers once its column's gate and up are all done.
//
// A pick's sums are the same chain of products whatever picks, blocks and
// launches are beside it: a verify row is the decode tick's.

// FP8 as the stream's formats are (nvf4_stream.cuh): e4m3 codes, an f32 scale a
// 128 x 128, which a step's sums are times
struct PdNvsF8 {
    static constexpr uint32_t SP = 128u, KC = 2u;
    static constexpr float GLOBAL = 256.0f;
    __host__ __device__ static constexpr uint32_t words(uint32_t in) { return in; }
#if PD_GB10_OK
    // codes I and I + 1 of a word as an f16 pair, 1/256 of each: an e4m3's bits
    // in f16's place, the subnormal ones too
    template <uint32_t I>
    static __device__ __forceinline__ uint32_t pair(uint32_t v) {
        const uint32_t x = __byte_perm(v, 0u, I == 0u ? 0x4140u : 0x4342u);
        return (x & 0x007F007Fu) << 7 | (x & 0x00800080u) << 8;
    }
    static __device__ __forceinline__ void left(const uint4& w, uint32_t, uint32_t k,
                                                uint32_t a[4]) {
        const uint32_t w0 = k == 0u ? w.x : w.z, w1 = k == 0u ? w.y : w.w;
        a[0] = pair<0>(w0), a[1] = pair<2>(w0), a[2] = pair<0>(w1), a[3] = pair<2>(w1);
    }
#endif
};

// PD_LET_ROUNDS of a launch behind which a mix of two teams stands: that one
// needs the other walk's SMs too
#define PD_LET_ROUNDS_WIDE 8u

struct PdMoeBand {
    // warps that work, two a team; those that bring the words, one a ring
    static constexpr uint32_t NW = 8u, TEAMS = NW / 2u, RINGS = 2u, NTH = (NW + RINGS) * 32u;
    static constexpr uint32_t NE = 256u, NIN = 2048u, FF = 512u, NOUT = 2048u, K = 8u, MAXN = 64u;
    // a tile's outputs, a column's picks, a down task's tiles
    static constexpr uint32_t TR = 16u, CAP = 8u, TILES = 8u;
    // a column's tasks
    static constexpr uint32_t TA = FF / TR, TB = NOUT / (TILES * TR);
    // columns: every expert's last one may be nearly empty
    static constexpr uint32_t MAXC = (MAXN * K + NE * (CAP - 1u)) / CAP;
    // a launch's counters, a line each: tickets, rows taken, rows there, blocks
    // that have left; then a column's finished tasks
    enum { NEXT = 0u, TAKEN = 32u, READY = 64u, LEFT = 96u, GU = 128u, COUNTS = 128u + MAXC };
    // the room: the rows' image, what each is scaled back by, and the counters
    // of launches that overlap
    static constexpr uint32_t BACK = MAXN * NIN * 2u, SETS = 4u,
                              ROOM = BACK + MAXN * 4u + SETS * COUNTS * 4u;
};
struct PdMoeBandArgs {
    // gate, up, down: codes [expert][output][K / 2] and scales
    // [expert][output][K / 16], or [expert][output][K] and f32 [expert][output
    // / 128][K / 128], or tiles: gate's and up's, -, down's
    const uint8_t *w[3], *z[3];
    const float* s2[3];   // [expert]; null in a format without them (FP8)
    const uint32_t* idx;  // [n K]: the rows' picks,
    const float* weight;  //   and what each weighs
    const float* x;       // [n][NIN]
    uint32_t n;
    float* act;            // [n K][FF]
    float* part;           // [n K][NOUT]
    unsigned char* image;  // the room
    uint32_t* count;       // this launch's counters: zero, and zero again
};
// How a task's two tiles come to a place: gate's and up's 16 outputs, or two
// tiles of down's, over a step of K
struct PdMoeSource {
    const uint8_t *w[2], *z[2];  // their codes and scales
    // from output to output, from KH steps to the next, from step to step
    uint32_t rw, rz, dw, dz, dk;
    uint4 col;
    bool rows;  // gate and up's: the rows come with them
};

// The formats: what a step is, where it lies in the memory and in a place, and
// how it is multiplied.
//   BLOCKS       as many as keep the bus busy
//   KH           the steps of down's K
//   order(k)     where K, or an output of gate and up for down's, lies in a row
//                for a lane's eight to be one load
//   SPLIT        the eight go by halves: 0 4 1 5 2 6 3 7
//   products()   a tile over a step against the eight rows' right sides `b`;
//                `kc`: the step's scale among the four there, where a step has
//                one

// row-major, the scales apart (nvf4_stream.cuh's formats): NVFP4, FP8
template <class W>
struct PdMoePlanes : PdMoeBand {
    // (else eight bits, scales a step)
    static constexpr bool FOUR = W::SP == 256u;
    static constexpr uint32_t BLOCKS = 24u, SP = W::SP, KH = FF / SP, PAIRS = SP / 32u;
    // a tile's codes and scales over a step
    static constexpr uint32_t WB = TR * 128u, ZB = FOUR ? 256u : 64u, TILE = WB + ZB;
    // whether a plane has a scale an expert
    static constexpr bool GLOBALS = FOUR, SPLIT = false;
    static constexpr float GLOBAL = W::GLOBAL;
    // steps on their way at a time
    static constexpr uint32_t WIN = FOUR ? 5u : 7u;
    __host__ __device__ static constexpr uint32_t order(uint32_t k) {
        return FOUR ? (k & 0x187u) | (k >> 3 & 3u) << 5 | (k >> 5 & 3u) << 3
                    : (k & 0x1C7u) | (k >> 3 & 1u) << 5 | (k >> 4 & 3u) << 3;
    }
#if PD_GB10_OK
    // Where the 16 bytes c of an output's 128 lie (nvf4_stream.cuh, word())
    static __device__ __forceinline__ uint32_t word(uint32_t row, uint32_t c) {
        return row * 128u + (c ^ (row & 1u) << 2) * 16u;
    }
    // task i of down, or of gate and up, of expert e
    static __device__ __forceinline__ void source(const PdMoeBandArgs& a, PdMoeSource& s, size_t e,
                                                  uint32_t i) {
        if (!s.rows) {
            s.rw = W::words(FF), s.dw = 2u * TR * s.rw, s.dk = 128u;
            s.w[0] = a.w[2] + (e * NOUT + i * TILES * TR) * s.rw, s.w[1] = s.w[0] + TR * s.rw;
            if (FOUR) {
                s.rz = FF / 16u, s.dz = 2u * TR * s.rz;
                s.z[0] = a.z[2] + (e * NOUT + i * TILES * TR) * s.rz, s.z[1] = s.z[0] + TR * s.rz;
            } else {  // (the 128 outputs are one scale's)
                s.rz = s.dz = 0u;
                s.z[0] = s.z[1] = a.z[2] + (e * (NOUT / 128u) + i) * (FF / 128u * 4u);
            }
        } else {
            s.rw = W::words(NIN), s.dw = KH * 128u, s.dk = 128u;
            s.rz = FOUR ? NIN / 16u : 0u, s.dz = FOUR ? KH * 16u : 16u;
            for (uint32_t h = 0; h < 2u; ++h) {
                s.w[h] = a.w[h] + (e * FF + i * TR) * s.rw;
                s.z[h] = a.z[h] + (FOUR ? (e * FF + i * TR) * s.rz
                                        : (e * (FF / 128u) + i * TR / 128u) * (NIN / 128u * 4u));
            }
        }
    }
    // A task's scales on their way to the L2 in one stretch each, a task ahead,
    // and not sixteen bytes of a row at a time from one row after another
    static __device__ __forceinline__ void ahead(const PdMoeSource& s) {
        if (!FOUR) return;
        const uint32_t lane = threadIdx.x & 31u;
        if (s.rows) {
            if (lane < 2u) pd_l2_prefetch_bulk(lane == 0u ? s.z[0] : s.z[1], TR * NIN / 16u);
        } else if (lane == 0u) {
            pd_l2_prefetch_bulk(s.z[0], 8u * TR * FF / 16u);
        }
    }
    // step j of a task's words to a place
    static __device__ __forceinline__ void fetch(const PdMoeSource& q, uint32_t j,
                                                 unsigned char* to, uint64_t once) {
        const uint32_t lane = threadIdx.x & 31u, l = lane >> 3, c = lane & 7u, zr = lane & 15u,
                       zu = lane >> 4;
        #pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint8_t* const w = q.w[h] + j / KH * q.dw + j % KH * q.dk + l * q.rw + c * 16u;
            const uint32_t at = pd_nvs_at(to + h * WB + word(l, c));
            pd_nvs_once<0u>(at, w, once), pd_nvs_once<512u>(at, w + 4u * q.rw, once);
            pd_nvs_once<1024u>(at, w + 8u * q.rw, once),
                pd_nvs_once<1536u>(at, w + 12u * q.rw, once);
        }
        if (FOUR || zr == 0u)  // (no index: the stack is slow beside copies)
            pd_nvs_once(pd_nvs_at(to + 2u * WB + zu * ZB + zr * 16u),
                        (zu == 0u ? q.z[0] : q.z[1]) + j / (FOUR ? KH : 4u) * q.dz +
                            (FOUR ? j % KH * 16u : 0u) + zr * q.rz,
                        once);
    }
    static __device__ __forceinline__ void products(const unsigned char* place, uint32_t tile,
                                                    uint32_t kc, const uint4 (&b)[PAIRS],
                                                    float (&sum)[4]) {
        const unsigned char *const w = place + tile * WB, *const z = place + 2u * WB + tile * ZB;
        const uint32_t lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
        float acc[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) acc[i] = FOUR ? sum[i] : 0.f;
        #pragma unroll
        for (uint32_t c = 0; c < 2u; ++c) {
            uint4 v[2];
            uint32_t sc[2] = {0u, 0u};
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t row = g + h * 8u;
                v[h] = *reinterpret_cast<const uint4*>(w + word(row, c * 4u + t));
                if constexpr (FOUR) sc[h] = W::scale(z + row * 16u, c * 4u + t);
            }
            #pragma unroll
            for (uint32_t k = 0; k < W::KC; ++k) {
                uint32_t lo[4], hi[4];
                W::left(v[0], sc[0], k, lo);
                W::left(v[1], sc[1], k, hi);
                const uint32_t l[2][4] = {{lo[0], hi[0], lo[1], hi[1]},
                                          {lo[2], hi[2], lo[3], hi[3]}};
                const uint4& r = b[c * W::KC + k];
                const uint32_t b0[2] = {r.x, r.y}, b1[2] = {r.z, r.w};
                pd_f16_mma(acc, l[0], b0);
                pd_f16_mma(acc, l[1], b1);
            }
        }
        const float by = FOUR ? 1.f : reinterpret_cast<const float*>(z)[kc];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) sum[i] = FOUR ? acc[i] : fmaf(acc[i], by, sum[i]);
    }
#endif
};
using PdMoeNvf4 = PdMoePlanes<PdNvsW4>;
using PdMoeFp8 = PdMoePlanes<PdNvsF8>;

// A launch over gate and up in G, down in D
template <class G, class D>
struct PdMoeBandOf : PdMoeBand {
    static_assert(G::SP == D::SP, "a task is as many steps in either format");
    static constexpr bool ONE = std::is_same<G, D>::value;
    static constexpr uint32_t BLOCKS = G::BLOCKS > D::BLOCKS ? G::BLOCKS : D::BLOCKS;
    // a step's K; a task's steps; those of two of down's tiles
    static constexpr uint32_t SP = G::SP, STEPS = NIN / SP, KH = G::KH;
    // a row's part of a step; where the rows lie in a place
    static constexpr uint32_t RB = SP * 2u, ROWS = 2u * G::TILE;
    // a place: two tiles and the rows
    static constexpr uint32_t PB = ROWS + CAP * RB > 2u * D::TILE ? ROWS + CAP * RB : 2u * D::TILE;
    // a ring's; on their way at a time
    static constexpr uint32_t PLACES = (101376u - 6656u) / PB / RINGS,
                              WIN = G::WIN < PLACES ? G::WIN : PLACES;
    static_assert(PB % 64u == 0u && PLACES <= 8u && STEPS == TILES / 2u * KH);
};
struct PdMoeBandTask {
    uint32_t ticket, unit;
};  // the ring's step that its first one is
struct PdMoeRing {
    volatile uint32_t landed;  // steps of the stream
    // tasks whose record stands; how many this ring has, ~0 until that is known
    volatile uint32_t posted, ends;
    volatile uint32_t asked;
    // a place's last step that is used up, from 1 and modulo 2^16, by either
    // warp of a team
    volatile uint16_t done[8][2];
    PdMoeBandTask rec[8];
};
struct PdMoeBandShared {
    PdMoeRing ring[PdMoeBand::RINGS];
    volatile uint32_t columns, gone;  // rings whose words are all asked for
    float ex[PdMoeBand::MAXN];        // what a row is scaled back by
    // the ring's task, from 1, whose up lies in `up`; the last one whose was
    // taken
    volatile uint32_t met[PdMoeBand::TEAMS], read[PdMoeBand::TEAMS];
    __align__(16) float up[PdMoeBand::TEAMS][128];
    // an expert | picks - 1 << 8 | the picks' ninth bits << 16, their bytes
    uint32_t col[PdMoeBand::MAXC][3];
};

#if PD_GB10_OK
template <class G, class D>
struct PdMoeBandBlock {
    using Z = PdMoeBandOf<G, D>;
    static_assert(Z::RINGS * Z::PLACES * Z::PB + sizeof(PdMoeBandShared) <= 101376u);
    const PdMoeBandArgs& a;
    PdMoeBandShared& f;
    PdMoeRing& ring;  // this warp's
    unsigned char* const sm;
    unsigned char* const places;  // the ring's
    const uint32_t lane, g, t;

    __device__ __forceinline__ PdMoeBandBlock(const PdMoeBandArgs& a, PdMoeBandShared& f,
                                              unsigned char* sm, uint32_t r)
        : a(a), f(f), ring(f.ring[r]), sm(sm), places(sm + r * (Z::PLACES * Z::PB)),
          lane(threadIdx.x & 31u), g(lane >> 2), t(lane & 3u) {}
    static __device__ __forceinline__ uint32_t spread(uint32_t v) {
        return __shfl_sync(0xffffffffu, v, 0);
    }
    static __device__ __forceinline__ uint32_t now(const uint32_t* p) {
        uint32_t v;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    }
    static __device__ __forceinline__ void add(uint32_t* p) {
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p) : "memory");
    }
    __device__ __forceinline__ uint4 column(uint32_t c) const {
        return make_uint4(f.col[c][0], f.col[c][1], f.col[c][2], 0u);
    }
    static __device__ __forceinline__ uint32_t expert(const uint4& col) { return col.x & 0xFFu; }
    static __device__ __forceinline__ uint32_t many(const uint4& col) {
        return (col.x >> 8 & 7u) + 1u;
    }
    static __device__ __forceinline__ uint32_t pick(const uint4& col, uint32_t i) {
        return ((i < 4u ? col.y : col.z) >> (i & 3u) * 8u & 0xFFu) | (col.x >> (16u + i) & 1u) << 8;
    }

    // ---- the columns: every block lays out the same ones ----
    // the walk's picks, a byte each, at the head of the places (one warp)
    __device__ __forceinline__ void picks() const {
        uint32_t* const to = reinterpret_cast<uint32_t*>(sm);
        constexpr uint32_t H = Z::MAXN * Z::K / 128u;
        uint4 v[H];
        #pragma unroll
        for (uint32_t h = 0; h < H; ++h)
            if (h * 32u + lane < a.n * (Z::K / 4u)) {
                const uint32_t* const p = a.idx + (h * 32u + lane) * 4u;
                asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v[h].x), "=r"(v[h].y), "=r"(v[h].z), "=r"(v[h].w)
                             : "l"(p)
                             : "memory");
            }
        #pragma unroll
        for (uint32_t h = 0; h < H; ++h)
            if (h * 32u + lane < a.n * (Z::K / 4u))
                to[h * 32u + lane] = v[h].x | v[h].y << 8 | v[h].z << 16 | v[h].w << 24;
    }
    // a thread an expert: the picks of it in the walk's order, eight a column,
    // the columns in the experts' order
    __device__ __forceinline__ void columns() const {
        const uint32_t e = threadIdx.x, warp = e >> 5, words = e < Z::NE ? a.n * (Z::K / 4u) : 0u;
        const uint32_t* const of = reinterpret_cast<const uint32_t*>(sm);
        uint16_t* const mine = reinterpret_cast<uint16_t*>(sm + Z::MAXN * Z::K) + e * Z::MAXN;
        uint32_t* const sum =
            reinterpret_cast<uint32_t*>(sm + Z::MAXN * Z::K + Z::NE * Z::MAXN * 2u);
        uint32_t m = 0u;
        bool seen = false;
        for (uint32_t w = 0; w < words; ++w) {
            const uint32_t d = of[w] ^ e * 0x01010101u;
            // the top bit of a byte that is zero
            const uint32_t hit = ~(((d & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | d | 0x7F7F7F7Fu);
            // (a row has an expert once. The routing gives a row of no numbers
            // the first one eight times: one of them is enough to spoil it)
            seen = seen && w % (Z::K / 4u) != 0u;
            if (hit == 0u || seen) continue;
            mine[m++] = (uint16_t)(w * 4u + ((uint32_t)__ffs((int)hit) - 1u) / 8u);
            seen = true;
        }
        const uint32_t c = (m + Z::CAP - 1u) / Z::CAP, before = (1u << lane) - 1u;
        uint32_t at = 0u, all = 0u, here = 0u;
        #pragma unroll
        for (uint32_t b = 0; (Z::MAXN / Z::CAP) >> b != 0u; ++b) {
            const uint32_t has = __ballot_sync(0xffffffffu, (c >> b & 1u) != 0u);
            at += (uint32_t)__popc(has & before) << b, here += (uint32_t)__popc(has) << b;
        }
        if (lane == 0u) sum[warp] = here;
        __syncthreads();
        #pragma unroll
        for (uint32_t w = 0; w < Z::NW + 1u; ++w) {
            const uint32_t s = sum[w];
            at += w < warp ? s : 0u, all += s;
        }
        for (uint32_t i = 0; i < c; ++i) {
            const uint32_t k = min(m - i * Z::CAP, Z::CAP);
            uint32_t v[3] = {e | (k - 1u) << 8, 0u, 0u};
            for (uint32_t j = 0; j < k; ++j) {
                const uint32_t pick = mine[i * Z::CAP + j];
                v[0] |= pick >> 8 << (16u + j), v[1u + j / 4u] |= (pick & 0xFFu) << j % 4u * 8u;
            }
            uint32_t* const to = f.col[at + i];
            to[0] = v[0], to[1] = v[1], to[2] = v[2];
        }
        if (e == 0u) f.columns = all;
        __syncthreads();
    }

    // ---- a warp that brings words ----
    __device__ __forceinline__ PdMoeSource source(uint32_t ticket, uint32_t C) const {
        PdMoeSource s;
        const bool down = ticket >= C * Z::TA;
        const uint32_t k = down ? ticket - C * Z::TA : ticket, c = down ? k / Z::TB : k / Z::TA,
                       i = down ? k % Z::TB : k % Z::TA;
        s.col = column(c);
        s.rows = !down;
        const size_t e = expert(s.col);
        if (Z::ONE || !down) G::source(a, s, e, i);
        else D::source(a, s, e, i);
        return s;
    }
    __device__ __forceinline__ void ahead(const PdMoeSource& s) const {
        if (Z::ONE || s.rows) G::ahead(s);
        else D::ahead(s);
    }
    __device__ __forceinline__ uint32_t ticket(uint32_t which) const {
        return lane == 0u ? atomicAdd(a.count + which, 1u) : 0u;
    }
    // the rows' part of step j to place `at`
    __device__ __forceinline__ void rows(const uint4& col, uint32_t j, uint32_t at) const {
        if (lane * 16u >= Z::RB) return;
        const uint32_t n = many(col), o = j * Z::RB + lane * 16u;
        unsigned char* const to = places + at * Z::PB + Z::ROWS + g * 512u + t * 16u;
        #pragma unroll
        for (uint32_t i = 0; i < Z::CAP; ++i) {
            if (i >= n) break;
            pd_nvs_copy(to + i * 64u, a.image + (size_t)(pick(col, i) / Z::K) * (Z::NIN * 2u) + o);
        }
    }
    __device__ __forceinline__ uint32_t ended(uint32_t at) const {
        return *reinterpret_cast<const volatile uint32_t*>(ring.done[at]);
    }
    static __device__ __forceinline__ uint32_t both(uint32_t v) { return (v & 0xFFFFu) * 0x10001u; }
    template <int K>
    __device__ __forceinline__ void until(PdStream& st, uint32_t at, uint32_t want) const {
        st.template all_but<K>();
        if constexpr (K > 0) {
            if (spread(ended(at)) != want) until<K - 1>(st, at, want);
        } else {
            while (ended(at) != want) {}
        }
    }
    // step j of a task's words to place `at`, and of the rows that meet them
    __device__ __forceinline__ void step(const PdMoeSource& q, uint32_t j, uint32_t at,
                                         uint64_t once) const {
        unsigned char* const to = places + at * Z::PB;
        if (Z::ONE || q.rows) G::fetch(q, j, to, once);
        else D::fetch(q, j, to, once);
        if (q.rows) rows(q.col, j, at);
    }
    template <int WIN>
    __device__ __forceinline__ void bring(uint32_t ask) const {
        PdStream st(&ring.landed);
        const uint32_t C = f.columns, T = C * (Z::TA + Z::TB);
        // (an expert of several columns comes again within a megabyte of words)
        const uint64_t once = pd_l2_drop();
        // nothing is asked for before the rows are there: what waits for an
        // answer waits behind the words its SM has on their way
        while (spread(lane == 0u ? now(a.count + Z::READY) : 0u) < a.n) {}
        __threadfence();
        float e[Z::MAXN / 32u];
        #pragma unroll
        for (uint32_t h = 0; h < Z::MAXN / 32u; ++h)
            if (h * 32u + lane < a.n)
                asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];"
                             : "=f"(e[h])
                             : "l"(a.image + Z::BACK + (h * 32u + lane) * 4u)
                             : "memory");
        #pragma unroll
        for (uint32_t h = 0; h < Z::MAXN / 32u; ++h)
            if (h * 32u + lane < a.n) f.ex[h * 32u + lane] = e[h];
        __syncwarp();
        // The next launch may line up for the SMs once both rings are some
        // rounds of tickets from the end (PD_LET_ROUNDS). Behind more rows than
        // a team of the mix takes it is one of all the SMs, and waits until the
        // blocks of another walk have left theirs
        const uint32_t rest =
            Z::RINGS * gridDim.x * (a.n <= PdHcd::MAXR ? PD_LET_ROUNDS : PD_LET_ROUNDS_WIDE);
        bool let = false;
        auto go_on = [&] {
            let = true;
            if (spread(lane == 0u ? atomicAdd(const_cast<uint32_t*>(&f.gone), 1u) : 0u) ==
                Z::RINGS - 1u)
                PD_PDL_RELEASE();
        };
        uint32_t task = 0u, unit = 0u, next = spread(ask);
        ask = ticket(Z::NEXT);
        if (next < T) ahead(source(next, C));
        for (; next < T; ++task) {
            const uint32_t k = next;
            const PdMoeSource now = source(k, C);
            if (lane == 0u) ring.rec[task % 8u] = {k, unit};
            __syncwarp();
            asm volatile("" ::: "memory");
            if (lane == 0u) ring.posted = task + 1u;
            #pragma unroll 1
            for (uint32_t j = 0; j < Z::STEPS; ++j) {
                if (j == 1u) {  // (behind this task's first words)
                    next = spread(ask);
                    if (!let && next + rest >= T) go_on();
                    if (next < T) ahead(source(next, C));
                    ask = ticket(Z::NEXT);  // (the answer waits behind the words on their way)
                }
                const uint32_t at = unit % Z::PLACES,
                               want = unit < Z::PLACES ? 0u : both(unit - Z::PLACES + 1u);
                if (spread(ended(at)) != want) until<WIN - 1>(st, at, want);
                __syncwarp();
                step(now, j, at, once);
                pd_f16_cpa_commit();
                ++st.asked;
                st.template all_but<WIN - 1>();
                ++unit;
            }
        }
        // (its last ticket is back before its block says that it has left)
        if (lane == 0u) ring.ends = task, ring.asked = ask;
        if (!let) go_on();
        st.template all_but<0>();
    }

    // ---- the warps that work ----
    // the rows in f16, over a power of two that puts a row's largest at 2^14
    // and up: what is 2^28 times smaller still has its eleven bits. A row to
    // whoever comes for it
    __device__ __forceinline__ void image(uint32_t took) const {
        for (;; took = ticket(Z::TAKEN)) {
            const uint32_t r = spread(took);
            if (r >= a.n) return;
            const float* const x = a.x + (size_t)r * Z::NIN + lane * 8u;
            constexpr uint32_t Q = Z::NIN / 256u;
            float4 v[Q][2];
            #pragma unroll
            for (uint32_t h = 0; h < Q * 2u; ++h)
                v[h / 2u][h % 2u] = pd_nvs_load4(x + h / 2u * 256u + h % 2u * 4u);
            float m = 1.17549435e-38f;
            #pragma unroll
            for (uint32_t h = 0; h < Q * 2u; ++h) {
                const float4 p = v[h / 2u][h % 2u];
                m = fmaxf(fmaxf(m, fmaxf(fabsf(p.x), fabsf(p.y))), fmaxf(fabsf(p.z), fabsf(p.w)));
            }
            float back;
            const float up = scale_of(m, 0xffffffffu, 16u, back);
            unsigned char* const to = a.image + (size_t)r * (Z::NIN * 2u) + G::order(lane * 8u) * 2u;
            #pragma unroll
            for (uint32_t h = 0; h < Q; ++h) {
                uint32_t q[4];
                const float4 lo = v[h][0], hi = v[h][1];
                if constexpr (G::SPLIT)
                    halves(make_float4(lo.x, hi.x, lo.y, hi.y), up, q),
                        halves(make_float4(lo.z, hi.z, lo.w, hi.w), up, q + 2);
                else halves(lo, up, q), halves(hi, up, q + 2);
                *reinterpret_cast<uint4*>(to + h * 512u) = make_uint4(q[0], q[1], q[2], q[3]);
            }
            if (lane == 0u) *reinterpret_cast<float*>(a.image + Z::BACK + r * 4u) = back;
            __threadfence();
            __syncwarp();
            if (lane == 0u) add(a.count + Z::READY);
        }
    }
    static __device__ __forceinline__ void halves(const float4& v, float by, uint32_t* to) {
        const __half2 a = __floats2half2_rn(v.x * by, v.y * by),
                      b = __floats2half2_rn(v.z * by, v.w * by);
        to[0] = *reinterpret_cast<const uint32_t*>(&a),
        to[1] = *reinterpret_cast<const uint32_t*>(&b);
    }
    // the power of two for lanes that share a row: every `first`-th lane away
    // and half of that and so on down to one
    static __device__ __forceinline__ float scale_of(float m, uint32_t mask, uint32_t first,
                                                     float& back) {
        for (uint32_t o = first; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(mask, m, o));
        // 2^(b - 127) <= m < 2^(b - 126): times 2^(141 - b)
        const uint32_t b = min(max(__float_as_uint(m) >> 23, 15u), 254u);
        back = __uint_as_float((b - 14u) << 23);
        return __uint_as_float((268u - b) << 23);
    }
    __device__ __forceinline__ void land(uint32_t unit) const {
        while (ring.landed <= unit) {}
        __syncwarp();
    }
    __device__ __forceinline__ void leave(uint32_t unit, uint32_t half) const {
        __syncwarp();
        if (lane == 0u) ring.done[unit % Z::PLACES][half] = (uint16_t)(unit + 1u);
    }
    template <class W>
    __device__ __forceinline__ float scale2(uint32_t p, uint32_t e) const {
        return W::GLOBALS ? a.s2[p][e] * W::GLOBAL : W::GLOBAL;
    }
    // 16 outputs of gate (half 0) or up (1) for a column's picks, and their
    // SwiGLU with the other warp's. i: the ring's task
    __device__ __forceinline__ void gate_up(const PdMoeBandTask k, uint32_t i, uint32_t team,
                                            uint32_t half) const {
        const uint32_t c = k.ticket / Z::TA, r0 = k.ticket % Z::TA * Z::TR;
        const uint4 col = column(c);
        const uint32_t e = expert(col), n = many(col), mine = min(g, n - 1u);
        const float s = scale2<G>(half, e);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 1
        for (uint32_t j = 0; j < Z::STEPS; ++j) {
            const uint32_t unit = k.unit + j;
            land(unit);
            const unsigned char* const p = places + unit % Z::PLACES * Z::PB;
            uint4 b[G::PAIRS];
            #pragma unroll
            for (uint32_t i = 0; i < G::PAIRS; ++i)
                b[i] =
                    *reinterpret_cast<const uint4*>(p + Z::ROWS + (i * 8u + mine) * 64u + t * 16u);
            G::products(p, half, j % 4u, b, acc);
            leave(unit, half);
        }
        #pragma unroll
        for (uint32_t q = 0; q < 2u; ++q) {
            const uint32_t o = t * 2u + q;
            const float ex = o < n ? f.ex[pick(col, o) / Z::K] : 0.f;
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) acc[h * 2u + q] = acc[h * 2u + q] * ex * s;
        }
        float4* const up = reinterpret_cast<float4*>(f.up[team]) + lane;
        if (half != 0u) {  // up: to the warp with gate, once that has taken the one before
            while (f.read[team] != f.met[team]) {}
            __syncwarp();
            *up = make_float4(acc[0], acc[1], acc[2], acc[3]);
            __syncwarp();
            asm volatile("" ::: "memory");
            if (lane == 0u) f.met[team] = i + 1u;
            return;
        }
        while (f.met[team] != i + 1u) {}
        __syncwarp();
        const float4 v = *up;
        __syncwarp();
        if (lane == 0u) f.read[team] = i + 1u;
        #pragma unroll
        for (uint32_t q = 0; q < 2u; ++q) {
            const uint32_t o = t * 2u + q;
            if (o >= n) break;
            const uint32_t slot = pick(col, o);
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const float ga = acc[h * 2u + q],
                            with = h == 0u ? (q == 0u ? v.x : v.y) : (q == 0u ? v.z : v.w);
                a.act[(size_t)slot * Z::FF + D::order(r0 + g + h * 8u)] =
                    ga * (1.0f / (1.0f + expf(-ga))) * with;
            }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0u) add(a.count + Z::GU + c);
    }
    // Every other one of the eight tiles of 128 outputs of down for a column's
    // picks, each times its pick's weight
    __device__ __forceinline__ void down(const PdMoeBandTask k, uint32_t C, uint32_t half) const {
        const uint32_t q = k.ticket - C * Z::TA, c = q / Z::TB, r0 = q % Z::TB * (8u * Z::TR);
        const uint4 col = column(c);
        const uint32_t e = expert(col), n = many(col), mine = min(g, n - 1u);
        const float s2 = scale2<D>(2u, e);
        float by[2];
        uint32_t done = lane == 0u ? now(a.count + Z::GU + c) : 0u;
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) by[i] = a.weight[pick(col, min(t * 2u + i, n - 1u))] * s2;
        while (spread(done) < Z::TA) done = lane == 0u ? now(a.count + Z::GU + c) : 0u;
        __threadfence();
        uint4 b[16u / D::PAIRS][D::PAIRS];  // a pair of K steps' right sides, by half a place
        float ex[2];
        {
            // (as D's order left them: a lane's 8 of each pair of K steps)
            const float* const x = a.act + (size_t)pick(col, mine) * Z::FF + t * 8u;
            float4 v[16][2];
            #pragma unroll
            for (uint32_t i = 0; i < 32u; ++i)
                v[i / 2u][i % 2u] = pd_nvs_load4(x + i / 2u * 32u + i % 2u * 4u);
            float m = 1.17549435e-38f;
            #pragma unroll
            for (uint32_t i = 0; i < 32u; ++i) {
                const float4 p = v[i / 2u][i % 2u];
                m = fmaxf(fmaxf(m, fmaxf(fabsf(p.x), fabsf(p.y))), fmaxf(fabsf(p.z), fabsf(p.w)));
            }
            float back;
            const float up = scale_of(m, 0xffffffffu, 2u, back);
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) {
                uint32_t h[4];
                halves(v[i][0], up, h), halves(v[i][1], up, h + 2);
                b[i / D::PAIRS][i % D::PAIRS] = make_uint4(h[0], h[1], h[2], h[3]);
            }
            ex[0] = __shfl_sync(0xffffffffu, back, t * 8u),
            ex[1] = __shfl_sync(0xffffffffu, back, t * 8u + 4u);
        }
        #pragma unroll 1
        for (uint32_t j = half; j < Z::TILES; j += 2u) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (uint32_t h = 0; h < Z::KH; ++h) {
                const uint32_t unit = k.unit + j / 2u * Z::KH + h;
                land(unit);
                D::products(places + unit % Z::PLACES * Z::PB, half, h, b[h], acc);
                leave(unit, half);
            }
            #pragma unroll
            for (uint32_t q = 0; q < 2u; ++q) {
                const uint32_t i = t * 2u + q;
                if (i >= n) break;
                float* const to = a.part + (size_t)pick(col, i) * Z::NOUT + r0 + j * Z::TR + g;
                to[0] = acc[q] * ex[q] * by[q], to[8] = acc[2u + q] * ex[q] * by[q];
            }
        }
    }
    __device__ __forceinline__ void work(uint32_t w) const {
        const uint32_t team = w >> 1, half = w & 1u;
        for (uint32_t i = team / Z::RINGS;; i += Z::TEAMS / Z::RINGS) {
            bool some = true;
            while (ring.posted <= i)
                if (ring.ends <= i) {
                    some = ring.posted > i;
                    break;
                }
            if (!__any_sync(0xffffffffu, some)) break;
            __syncwarp();
            const PdMoeBandTask k = ring.rec[i % 8u];
            const uint32_t C = f.columns;
            if (k.ticket < C * Z::TA) {
                gate_up(k, i, team, half);
            } else {
                down(k, C, half);
            }
        }
    }
};
#endif  // PD_GB10_OK

template <class G, class D>
__global__ void __launch_bounds__(PdMoeBand::NTH, 1) pd_moe_band_kernel(const PdMoeBandArgs a) {
#if PD_GB10_OK
    using Z = PdMoeBandOf<G, D>;
    extern __shared__ __align__(128) unsigned char pd_moe_band_sm[];
    PdMoeBandShared& f =
        *reinterpret_cast<PdMoeBandShared*>(pd_moe_band_sm + Z::RINGS * Z::PLACES * Z::PB);
    const uint32_t i = threadIdx.x, warp = i >> 5;
    if (i < Z::RINGS) f.ring[i].landed = f.ring[i].posted = 0u, f.ring[i].ends = ~0u;
    if (i < Z::RINGS * 8u) *reinterpret_cast<volatile uint32_t*>(f.ring[i / 8u].done[i % 8u]) = 0u;
    if (i < Z::TEAMS) f.met[i] = f.read[i] = 0u;
    if (i == 0u) f.columns = f.gone = 0u;
    __syncthreads();
    const PdMoeBandBlock<G, D> k(a, f, pd_moe_band_sm,
                                 warp >= Z::NW ? warp - Z::NW : (warp >> 1) % Z::RINGS);
    // a first ticket each, of the tasks or of the rows: they are this launch's,
    // not the one's before
    const uint32_t took = k.ticket(warp >= Z::NW ? Z::NEXT : Z::TAKEN);
    PD_PDL_ARM_WAIT();
    if (warp == Z::NW) k.picks();
    else if (warp < Z::NW) k.image(took);
    __syncthreads();
    k.columns();
    if (warp >= Z::NW) k.template bring<(int)Z::WIN>(took);
    else k.work(warp);
    // the last block to leave clears the counters
    __syncthreads();
    if (i == 0u) f.columns = atomicAdd(a.count + Z::LEFT, 1u) == gridDim.x - 1u ? 1u : 0u;
    __syncthreads();
    if (f.columns != 0u)
        for (uint32_t c = i; c < Z::COUNTS; c += Z::NTH) a.count[c] = 0u;
#else
    (void)a;
#endif
}

// 1218: the bytes of the room slots 1219 and 1220 work in; 0 where
// experts of such a shape are not their own. Measured on this device alone.
PD_EXPORT unsigned long long pd_moe_band_room(uint32_t embd, uint32_t ff, uint32_t n_expert,
                                              uint32_t k) {
#ifdef PD_BS_HOST
    using Z = PdMoeBand;
    return pd_pdl_gb10() && embd == Z::NIN && ff == Z::FF && n_expert == Z::NE && k == Z::K
               ? Z::ROOM
               : 0u;
#else
    (void)embd;
    (void)ff;
    (void)n_expert;
    (void)k;
    return 0u;
#endif
}

#ifdef PD_BS_HOST
template <class G, class D>
static int pd_moe_band_go(PdMoeBandArgs& a, void* room, uint32_t turn, void* stream) {
    using Z = PdMoeBandOf<G, D>;
    if (a.n > Z::MAXN || room == nullptr) return -1;
    if (a.n == 0u) return 0;
    static const bool armed =
        cudaFuncSetAttribute((const void*)pd_moe_band_kernel<G, D>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 101376) == cudaSuccess;
    if (!armed) return -1;
    a.image = (unsigned char*)room,
    a.count = (uint32_t*)(a.image + Z::BACK + Z::MAXN * 4u) + turn % Z::SETS * Z::COUNTS;
    pd_pdl_go(pd_moe_band_kernel<G, D>, dim3(pd_lane_blocks(stream, Z::BLOCKS)), dim3(Z::NTH),
              Z::RINGS * Z::PLACES * Z::PB + (uint32_t)sizeof(PdMoeBandShared),
              (cudaStream_t)stream, a);
    return pd_launch_status();
}
#endif

// 1219: the routed experts of `rows` rows (1 to 64) x[rows][embd], each with
// its k picks and what they weigh: part[rows k][embd] = weight * (silu(gate x)
// * up x) down^T, whose sum over a row's picks is the caller's. act[rows
// k][ff]: the SwiGLU between, in an order of its own. Row-major planes
// [expert][output][K], codes low nibble first, an e4m3 scale a 16, a global
// scale an expert. room: zero at first, then this stream's launches of slots
// 1219 and 1220; turn: one more from launch to launch, whose blocks may meet.
// -1: declined, nothing touched.
PD_EXPORT int pd_nvf4_moe_band(const void* gate, const void* gate_scale, const void* gate_scale2,
                               const void* up, const void* up_scale, const void* up_scale2,
                               const void* down, const void* down_scale, const void* down_scale2,
                               const void* idx, const void* topk_w, const void* x, uint32_t rows,
                               void* act, void* part, void* room, uint32_t turn, void* stream) {
#ifdef PD_BS_HOST
    PdMoeBandArgs a = {
        {(const uint8_t*)gate, (const uint8_t*)up, (const uint8_t*)down},
        {(const uint8_t*)gate_scale, (const uint8_t*)up_scale, (const uint8_t*)down_scale},
        {(const float*)gate_scale2, (const float*)up_scale2, (const float*)down_scale2},
        (const uint32_t*)idx,
        (const float*)topk_w,
        (const float*)x,
        rows,
        (float*)act,
        (float*)part,
        nullptr,
        nullptr};
    return pd_moe_band_go<PdMoeNvf4, PdMoeNvf4>(a, room, turn, stream);
#else
    (void)gate;
    (void)gate_scale;
    (void)gate_scale2;
    (void)up;
    (void)up_scale;
    (void)up_scale2;
    (void)down;
    (void)down_scale;
    (void)down_scale2;
    (void)idx;
    (void)topk_w;
    (void)x;
    (void)rows;
    (void)act;
    (void)part;
    (void)room;
    (void)turn;
    (void)stream;
    return -1;
#endif
}

// 1220: slot 1219 over FP8 experts (slots 1056-1058's planes): e4m3 codes
// [expert][output][K], an f32 scale a 128 x 128 [expert][output / 128][K /
// 128].
PD_EXPORT int pd_f8g_moe_band(const void* gate, const void* gate_scale, const void* up,
                              const void* up_scale, const void* down, const void* down_scale,
                              const void* idx, const void* topk_w, const void* x, uint32_t rows,
                              void* act, void* part, void* room, uint32_t turn, void* stream) {
#ifdef PD_BS_HOST
    PdMoeBandArgs a = {
        {(const uint8_t*)gate, (const uint8_t*)up, (const uint8_t*)down},
        {(const uint8_t*)gate_scale, (const uint8_t*)up_scale, (const uint8_t*)down_scale},
        {nullptr, nullptr, nullptr},
        (const uint32_t*)idx,
        (const float*)topk_w,
        (const float*)x,
        rows,
        (float*)act,
        (float*)part,
        nullptr,
        nullptr};
    return pd_moe_band_go<PdMoeFp8, PdMoeFp8>(a, room, turn, stream);
#else
    (void)gate;
    (void)gate_scale;
    (void)up;
    (void)up_scale;
    (void)down;
    (void)down_scale;
    (void)idx;
    (void)topk_w;
    (void)x;
    (void)rows;
    (void)act;
    (void)part;
    (void)room;
    (void)turn;
    (void)stream;
    return -1;
#endif
}
