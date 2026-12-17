// attn/qsa_group.cuh - a prompt walk's sparse attention by groups of eight
// positions, from the projection's q | gate halves to the out projection's
// input (slots 1208 and 1209).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after attn/qsa_pair.cuh, gemm/nvf4_hc_chain.cuh (PdStream), lanes.cuh,
// moe/nvf4_sorted.cuh (pd_nv4m_ms_sms) and moe/f8g.cuh (pd_f8g_pack4).
//
// A row attends to 512 blocks of four tokens its indexer picked and to the
// block it stands in. Slot 1055 gathers them for two rows at a time. Neighbours
// pick much the same blocks, so here eight rows gather at once:
//   the plan   is the union of a group's picks and, for each two rows, the
//              list of those that these want. Worked out once for both kv
//              heads, and for a row that sees no more blocks than it may pick
//              without a selection: it wants them all.
//   a task     of the attention is a group and a kv head. A block stays on its
//              SM and takes task after task by ticket. One of its warps does
//              nothing but bring bytes, all through one ring: a task's rows q,
//              the union's K and V, the rows' gates, then the next task's. Four
//              compute, each a tile of its own on a core of its own - two rows
//              x eight heads, what one product takes - eight blocks at a time
//              and at its own pace.
//   tasks      go out a kv head at a time, all groups of one before the
//              other's: the pools' lines of two heads are apart, so a head at a
//              time more of the rows behind a block still want it as it passes
//              through the L2.
//   products   are 8 bits by 8: the pools' K and V as they are, the rows q and
//              the softmax's weights rounded to the same e4m3. Twice the rate
//              of halves, nothing to convert, and a tile's rows q fit its
//              warp's registers.
//   the order  of the union is not the sequence's: blocks that all want stand
//              between those that few do in the same proportion all the way, so
//              that every tile finds its next eight close by in the ring. In
//              the sequence's order the warps wait for one another.
//   the ends   are the walk's passes around the kernel, done on the way: the
//              rows' norm, rotary positions and cast as they are staged, the
//              output's gate as it lands. A row is read once and written once,
//              in halves.
// A group is eight positions from a multiple of eight, so a row's partners do
// not move with where a walk begins, and neither the order its picks were
// listed in nor the groups beside it reach its bits. Those of its eight that
// the walk holds do: a walk that begins or ends inside an eight gives the rows
// there fewer partners, and their bits may differ from a walk's that holds the
// eight whole.

struct PdQsg {
    // positions a group; query heads a kv head, kv heads; a head's width, what
    // of it turns; tokens a block
    static constexpr uint32_t P = 8u, G = 8u, KVH = 2u, HD = 256u, ROT = 64u, TOK = 4u;
    // tiles, of two positions: a warp's each
    static constexpr uint32_t NW = P / 2u;
    // bytes of a place in the ring: a block's K, then its V
    static constexpr uint32_t UNIT = 2u * TOK * HD;
    // places one group of copies fills, places, groups on their way
    static constexpr uint32_t BATCH = 4u, RING = 48u, WIN = 4u;
    static constexpr uint32_t STEP = 8u;  // blocks a warp takes at a time
    // places of a task's rows q, and of its gates
    static constexpr uint32_t ROWS = P * G * HD * 2u / UNIT;
    // places before its blocks: the turns, the norm's weights; the rows q
    static constexpr uint32_t PRE = BATCH + ROWS;
    static constexpr uint32_t SMEM = RING * UNIT;
    static constexpr uint32_t PAGE = 1u << 14;  // blocks the plan marks at a time
    // A group's words of the plan: the rows' turns {cos, sin} [P][ROT / 2], the
    // union's blocks, each tile's list, two to a word
    static constexpr uint32_t TURNS = P * ROT;
    static __host__ __device__ constexpr uint32_t units(uint32_t k) { return (P * k + 5u) & ~3u; }
    // (2 k + 2 places)
    static __host__ __device__ constexpr uint32_t list(uint32_t k) { return (k + 4u) & ~3u; }
    static __host__ __device__ constexpr uint32_t words(uint32_t k) {
        return TURNS + units(k) + NW * list(k);
    }
};
// A group as the attention finds it, the first thing in the launches' room.
// Behind the last one: the next ticket, and the blocks that take no more.
struct PdQsgHead {
    // the union's blocks; the group's first row, its rows, that row's place
    // among eight
    uint32_t n, row0, rows, i0;
    // the tokens each row sees of the union's first two blocks, 8 bits a row;
    // the lists' lengths, 16 bits each
    uint32_t see[2], len[2];
};

// ---- the plan. The union's blocks are their first token's row in the pool /
// 4. A list has the places in the union (13 bits) with the rows of the tile's
// two that want them (2 bits). The union's first two are the blocks the group's
// own rows stand in, whose tokens a row sees up to itself (PdQsgHead::see).
struct PdQsgPlanArgs {
    const uint2* grp;
    const uint32_t *pos, *mpos, *slots, *tables, *sel, *cnt;
    uint32_t* plan;
    PdQsgHead* head;
    uint32_t bps, rows, k;
    uint32_t sec[3];  // the pairs of the t, h and w axes
    float theta;
};
// The tiles that want a block, a bit each, from the rows that do (bits 24 - 31)
__device__ __forceinline__ uint32_t pd_qsg_class(uint32_t v) {
    const uint32_t t = v >> 24 | v >> 25;
    return (t & 1u) | (t >> 1 & 2u) | (t >> 2 & 4u) | (t >> 3 & 8u);
}
__global__ void __launch_bounds__(256) pd_q4x_qsa_plan_kernel(PdQsgPlanArgs a) {
    using Z = PdQsg;
    constexpr uint32_t WORDS = Z::PAGE / 4u, PER = WORDS / 256u, CL = 1u << Z::NW;
    __shared__ uint32_t mark[WORDS], got[Z::P * 512u + 4u], ws[8], own;
    // [warp][class], 16 bits each: the blocks of a class in the warps before;
    // behind them, in all
    __shared__ uint32_t cs[9][CL / 2u];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = blockIdx.x;
    const uint2 gr = a.grp[g];
    const uint32_t p = a.pos[gr.x], i0 = p & 7u, b0 = (p - i0) >> 2;
    const uint32_t* const tab = a.tables + (size_t)a.slots[gr.x] * a.bps;
    const bool any = warp >= i0 && warp < i0 + gr.y;  // a warp a row
    const uint32_t r = gr.x + warp - i0, sees = any ? (p + warp - i0 + 1u) >> 2 : 0u;
    const bool all_of = sees <= a.k;  // (the selection's rows are not read then)
    const uint32_t c = all_of ? sees : a.cnt[r];
    uint32_t* const words = a.plan + (size_t)g * Z::words(a.k);
    if (any) {
        // pd_imrope_kernel's angle, bit for bit: the position times theta as
        // many times as the pair's number
        const uint32_t q = lane;
        float b = (float)a.mpos[(size_t)(q % 3u == 1u && q < 3u * a.sec[1]   ? 1u
                                         : q % 3u == 2u && q < 3u * a.sec[2] ? 2u
                                         : q % 3u == 0u && q < 3u * a.sec[0] ? 0u
                                                                             : 3u) *
                                    a.rows +
                                r];
        for (uint32_t i = 0; i < q; ++i) b *= a.theta;
        reinterpret_cast<float2*>(words)[warp * (Z::ROT / 2u) + lane] =
            make_float2(cosf(b), sinf(b));
    }
    uint32_t s[16];
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t i = lane + 32u * j;
        s[j] = i >= c ? ~0u : all_of ? i : a.sel[(size_t)r * a.k + i];
    }
    if (tid == 0u) own = 0u;
    // the blocks that some row wants, in the sequence's order
    uint32_t n = 0u;
    for (uint32_t w = 0; w <= (b0 + 1u) / Z::PAGE; ++w) {
        for (uint32_t i = tid; i < WORDS; i += 256u) mark[i] = 0u;
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t b = s[j];
            if (b / Z::PAGE != w) continue;
            if (b >= b0) atomicOr(&own, 1u << (warp * 2u + (b - b0)));
            else atomicOr(&mark[(b % Z::PAGE) >> 2], 1u << ((b & 3u) * 8u + warp));
        }
        __syncthreads();
        uint32_t m[PER], x = 0u;
        #pragma unroll
        for (uint32_t i = 0; i < PER; ++i) {
            m[i] = mark[tid * PER + i];
            x += __popc((((m[i] & 0x7f7f7f7fu) + 0x7f7f7f7fu) | m[i]) & 0x80808080u);
        }
        const uint32_t mine = x;
        #pragma unroll
        for (uint32_t o = 1; o < 32u; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31u) ws[warp] = x;
        __syncthreads();
        uint32_t at = n + x - mine;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t v = ws[i];
            n += v;
            if (i < warp) at += v;
        }
        #pragma unroll
        for (uint32_t i = 0; i < PER; ++i) {
            if (m[i] == 0u) continue;
            const uint32_t unit = tab[w * WORDS + tid * PER + i] * 4u;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t v = m[i] >> (8u * j) & 0xffu;
                if (v != 0u) got[at++] = (unit + j) | v << 24;
            }
        }
        __syncthreads();
    }
    // a block's place among those of its class, and how many there are of each
    const uint32_t per = (n + 255u) / 256u, lo = min(tid * per, n), hi = min(lo + per, n);
    uint32_t sum[CL / 2u] = {};
    for (uint32_t i = lo; i < hi; ++i) {
        const uint32_t q = pd_qsg_class(got[i]);
        sum[q >> 1] += 1u << (16u * (q & 1u));
    }
    #pragma unroll
    for (uint32_t q = 0; q < CL / 2u; ++q) {
        uint32_t x = sum[q];
        #pragma unroll
        for (uint32_t o = 1; o < 32u; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31u) cs[warp][q] = x;
        sum[q] = x - sum[q];
    }
    __syncthreads();
    if (tid < CL / 2u) {
        uint32_t x = 0u;
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) {
            const uint32_t v = cs[w][tid];
            cs[w][tid] = x;
            x += v;
        }
        cs[8][tid] = x;
    }
    __syncthreads();
    uint32_t all[CL];
    #pragma unroll
    for (uint32_t q = 0; q < CL / 2u; ++q) {
        sum[q] += cs[warp][q];
        all[2u * q] = cs[8][q] & 0xffffu, all[2u * q + 1u] = cs[8][q] >> 16;
    }
    // the tokens the group's rows see of their own two blocks: those up to
    // itself of the one a row stands in, all of one it has behind it when it
    // picked it
    uint32_t see[2] = {0u, 0u}, first[Z::NW] = {};  // which of the two a tile looks at
    const uint32_t picks = own;
    #pragma unroll
    for (uint32_t i = 0; i < Z::P; ++i) {
        if (i < i0 || i >= i0 + gr.y) continue;
        const uint32_t o = picks >> (2u * i) & 3u;
        uint32_t v = i < 3u ? (2u << i) - 1u : (o & 1u) * 15u;
        if (i >= 4u) v |= i < 7u ? ((2u << (i - 4u)) - 1u) << 4 : (o >> 1) * 0xf0u;
        see[i >> 2] |= v << (8u * (i & 3u));
        first[i >> 1] |= (v & 15u ? 1u : 0u) | (v >> 4 ? 2u : 0u);
    }
    // Its place in the union: the i-th of its class's m stands (2 i + 1) / 2 m
    // of the way, so before it stand those of every class that are not as far;
    // as far (to 2^-19 of the way), the lower class goes first. In a tile's
    // list: the same over the classes it is in.
    uint32_t* const out = words + Z::TURNS;
    auto list = [&](uint32_t t) {
        return reinterpret_cast<uint16_t*>(out + Z::units(a.k) + t * Z::list(a.k));
    };
    for (uint32_t i = lo; i < hi; ++i) {
        const uint32_t v = got[i], k = pd_qsg_class(v),
                       at = sum[k >> 1] >> (16u * (k & 1u)) & 0xffffu,
                       way = ((2u * at + 1u) << 18) / all[k];
        sum[k >> 1] += 1u << (16u * (k & 1u));
        uint32_t place = 2u, in[Z::NW];
        #pragma unroll
        for (uint32_t t = 0; t < Z::NW; ++t) in[t] = __popc(first[t]);
        #pragma unroll
        for (uint32_t q = 1; q < CL; ++q) {
            const uint32_t before =
                q == k ? at : ((way + (q < k ? 1u : 0u)) * all[q] + (1u << 18) - 1u) >> 19;
            place += before;
            #pragma unroll
            for (uint32_t t = 0; t < Z::NW; ++t) in[t] += q >> t & 1u ? before : 0u;
        }
        out[place] = v & 0xffffffu;
        #pragma unroll
        for (uint32_t t = 0; t < Z::NW; ++t)
            if (k >> t & 1u) list(t)[in[t]] = (uint16_t)(place | (v >> (24u + 2u * t) & 3u) << 13);
    }
    if (tid == 0u) {
        const uint32_t unit = tab[b0 >> 2] * 4u + (b0 & 3u);
        out[0] = unit, out[1] = unit + 1u;
        PdQsgHead h = {n + 2u, gr.x, gr.y, i0, {see[0], see[1]}, {0u, 0u}};
        #pragma unroll
        for (uint32_t t = 0; t < Z::NW; ++t) {
            uint32_t len = __popc(first[t]);
            if (first[t] & 1u) list(t)[0] = (uint16_t)(3u << 13);
            if (first[t] & 2u) list(t)[len - 1u] = (uint16_t)(1u | 3u << 13);
            #pragma unroll
            for (uint32_t q = 1; q < CL; ++q) len += q >> t & 1u ? all[q] : 0u;
            h.len[t >> 1] |= len << (16u * (t & 1u));
        }
        a.head[g] = h;
        if (g == 0u) a.head[gridDim.x].n = 0u, a.head[gridDim.x].row0 = 0u;
    }
}

struct PdQsgArgs {
    const __half* qg;        // [rows][KVH G][2][HD]: the projection's q | gate rows
    const float* w;          // [HD], the q norm's weights
    const uint8_t *kc, *vc;  // the pools' planes, e4m3
    const uint32_t* plan;
    PdQsgHead* head;
    __half* out;                    // [rows][KVH G][HD], gated
    uint32_t groups, k, stay, sms;  // `stay`: pd_lane_quota's
    float eps, scale;               // scale: log2(e) / sqrt(HD)
};
// What a block's warps tell one another; every count only grows, places and
// groups of copies from the block's first on.
struct PdQsgFlags {
    volatile uint32_t landed, posted;   // groups of copies that are in; tasks whose record stands
    volatile uint32_t done[PdQsg::NW];  // the places before this one a warp does not need any more
};
struct PdQsgTask {
    PdQsgHead h;  // (n = 0: there are no more)
    uint32_t g, kvh;
};

#if PD_QSAP_OK && PD_GB10_OK
struct PdQsgBlock {
    using Z = PdQsg;
    // a row's values by eights: a product's tiles; a step's tokens by eights
    static constexpr uint32_t OT = Z::HD / 8u, NT = Z::STEP / 2u;
    const PdQsgArgs& a;
    PdQsgFlags& f;
    PdQsgTask* const rec;  // [4]
    unsigned char* const sm;
    const uint32_t warp, lane;

    __device__ __forceinline__ PdQsgBlock(const PdQsgArgs& a, PdQsgFlags& f, PdQsgTask* rec,
                                          unsigned char* sm)
        : a(a), f(f), rec(rec), sm(sm), warp(threadIdx.x >> 5), lane(threadIdx.x & 31u) {}

    // 16 bytes of a token's row lie turned inside their 128, by the row's place
    // among eight: the rows of a load then lie on as many places of the banks,
    // and the copies still fill whole lines of 64
    static __device__ __forceinline__ uint32_t turn(uint32_t place, uint32_t tok) {
        return (place & 1u) * 4u + tok;
    }
    __device__ __forceinline__ unsigned char* at(uint32_t place) const {
        return sm + place % Z::RING * Z::UNIT;
    }
    __device__ __forceinline__ const uint32_t* plan(uint32_t g) const {
        return a.plan + (size_t)g * Z::words(a.k);
    }

    // ---- the warp that brings
    // A task's group, and the first of its blocks. Loads wait behind the copies
    // on their way, so they are asked for a task ahead (and a window ahead,
    // within one).
    struct Look {
        uint32_t t;
        PdQsgHead h;
        uint4 u[2];
    };
    __device__ __forceinline__ uint4 window(uint32_t g, uint32_t n, uint32_t j) const {
        const uint32_t at = j * 32u + lane;
        return at * 4u < n ? reinterpret_cast<const uint4*>(plan(g) + Z::TURNS)[at]
                           : make_uint4(0u, 0u, 0u, 0u);
    }
    __device__ __forceinline__ Look look(uint32_t t) const {
        Look k;
        k.t = t, k.h.n = 0u;
        if (t < a.groups * Z::KVH) {
            const uint32_t g = t % a.groups;
            k.h = a.head[g];
            k.u[0] = window(g, ~0u, 0u), k.u[1] = window(g, ~0u, 1u);
        }
        return k;
    }
    __device__ __forceinline__ uint32_t take(uint32_t n) const {
        return lane == 0u ? atomicAdd(&a.head[a.groups].n, n) : 0u;
    }
    static __device__ __forceinline__ uint32_t spread(uint32_t v) {
        return __shfl_sync(0xffffffffu, v, 0);
    }
    // Until the places before `end` may be written. While they may not, the
    // copies on their way are told in one by one.
    template <int K = (int)Z::WIN>
    __device__ __forceinline__ void room(PdStream& s, uint32_t end) const {
        uint32_t d = f.done[lane & 3u];
        d = min(d, __shfl_xor_sync(0xffffffffu, d, 1));
        d = min(d, __shfl_xor_sync(0xffffffffu, d, 2));
        if (spread(d) + Z::RING >= end) return;
        if constexpr (K > 0) {
            s.template all_but<K - 1>();
            room<K - 1>(s, end);
        } else {
            while (min(min(f.done[0], f.done[1]), min(f.done[2], f.done[3])) + Z::RING < end) {}
            __syncwarp();
        }
    }
    static __device__ __forceinline__ void sent(PdStream& s) {
        pd_f16_cpa_commit();
        ++s.asked;
        s.template all_but<(int)Z::WIN - 1>();
    }
    // the group's rows q (part 0) or their gates (1): places `to` on, a batch
    // two positions
    __device__ __forceinline__ void bring_rows(PdStream& s, const PdQsgHead& h, uint32_t kvh,
                                               uint32_t part, uint32_t to) const {
        constexpr uint32_t NH = Z::KVH * Z::G;
        #pragma unroll
        for (uint32_t b = 0; b < Z::ROWS / Z::BATCH; ++b) {
            room(s, to + (b + 1u) * Z::BATCH);
            unsigned char* const at0 = at(to + b * Z::BATCH) + lane * 16u;
            #pragma unroll
            for (uint32_t m = 0; m < 2u; ++m) {
                const uint32_t i = b * 2u + m;
                const bool ok = i >= h.i0 && i < h.i0 + h.rows;
                const unsigned char* const from =
                    reinterpret_cast<const unsigned char*>(
                        a.qg +
                        (((size_t)(h.row0 + i - h.i0) * NH + kvh * Z::G) * 2u + part) * Z::HD) +
                    lane * 16u;
                #pragma unroll
                for (uint32_t r = 0; r < Z::G; ++r)
                    pd_f16_cpa16(at0 + (m * Z::G + r) * Z::HD * 2u, from + r * Z::HD * 4u, ok);
            }
            sent(s);
        }
    }
    __device__ __forceinline__ void bring() const {
        PdStream s(&f.landed);
        const uint32_t il = lane & 15u, th = lane >> 4,
                       quota = pd_lane_quota(blockIdx.x, a.stay, a.sms);
        constexpr size_t TOKEN = Z::KVH * Z::HD;  // bytes of a token's row in a pool
        const uint32_t t0 = spread(take(min(quota, 2u)));
        Look now = look(t0), next = look(quota > 1u ? t0 + 1u : ~0u);
        uint32_t base = 0u, n = 0u;  // the task's first place; tasks before it
        for (; now.h.n != 0u; ++n) {
            const uint32_t ahead = n + 2u < quota ? take(1u) : ~0u;
            const uint32_t g = now.t % a.groups, kvh = now.t / a.groups,
                           batches = (now.h.n + Z::BATCH - 1u) / Z::BATCH;
            if (lane == 0u) {
                rec[n & 3u] = PdQsgTask{now.h, g, kvh};
                __threadfence_block();
                f.posted = n + 1u;
            }
            {
                room(s, base + Z::BATCH);
                const unsigned char* const turns =
                    reinterpret_cast<const unsigned char*>(plan(g)) + lane * 16u;
                unsigned char* const to = at(base) + lane * 16u;
                #pragma unroll
                for (uint32_t i = 0; i < Z::TURNS * 4u; i += 512u)
                    pd_f16_cpa16(to + i, turns + i, true);
                #pragma unroll
                for (uint32_t i = 0; i < Z::HD * 4u; i += 512u)
                    pd_f16_cpa16(to + Z::UNIT + i,
                                 reinterpret_cast<const unsigned char*>(a.w) + lane * 16u + i,
                                 true);
                sent(s);
            }
            bring_rows(s, now.h, kvh, 0u, base + Z::BATCH);
            const unsigned char *const k0 = a.kc + kvh * Z::HD + il * 16u, *const v0 = a.vc +
                                                                                       kvh * Z::HD +
                                                                                       il * 16u;
            for (uint32_t b = 0; b < batches; ++b) {
                const uint32_t by = b & 31u;
                if (by == 0u && b != 0u)
                    now.u[0] = now.u[1], now.u[1] = window(g, now.h.n, b / 32u + 1u);
                const uint4 e = {__shfl_sync(0xffffffffu, now.u[0].x, by),
                                 __shfl_sync(0xffffffffu, now.u[0].y, by),
                                 __shfl_sync(0xffffffffu, now.u[0].z, by),
                                 __shfl_sync(0xffffffffu, now.u[0].w, by)};
                room(s, base + Z::PRE + (b + 1u) * Z::BATCH);
                unsigned char* const to = at(base + Z::PRE + b * Z::BATCH);
                auto copy = [&](uint32_t j, uint32_t tok, size_t from) {  // the batch's block j
                    unsigned char* const d =
                        to + j * Z::UNIT + tok * Z::HD + (il ^ turn(j, tok)) * 16u;
                    pd_f16_cpa16(d, k0 + from, true);
                    pd_f16_cpa16(d + Z::TOK * Z::HD, v0 + from, true);
                };
                if (b == 0u) {
                    // the group's own two blocks come first; the rows past its
                    // last one may not be written yet
                    const uint32_t last = now.h.i0 + now.h.rows - 1u;
                    #pragma unroll
                    for (uint32_t i = 0; i < 2u * Z::TOK; i += 2u)
                        copy((i + th) / Z::TOK, (i + th) % Z::TOK,
                             ((size_t)e.x * Z::TOK + min(i + th, last)) * TOKEN);
                }
                const uint32_t u[4] = {e.x, e.y, e.z, e.w};
                #pragma unroll
                for (uint32_t j = 0; j < Z::BATCH; ++j) {
                    if (b * Z::BATCH + j >= now.h.n || (b == 0u && j < 2u)) continue;
                    const size_t from = ((size_t)u[j] * Z::TOK + th) * TOKEN;
                    #pragma unroll
                    for (uint32_t i = 0; i < Z::TOK; i += 2u) copy(j, i + th, from + i * TOKEN);
                }
                sent(s);
            }
            bring_rows(s, now.h, kvh, 1u, base + Z::PRE + batches * Z::BATCH);
            base += Z::PRE + batches * Z::BATCH + Z::ROWS;
            now = next, next = look(spread(ahead));
        }
        if (lane == 0u) {
            rec[n & 3u].h.n = 0u;
            __threadfence_block();
            f.posted = n + 1u;
            // the last block that takes no more leaves the two counts as they
            // were found
            if (atomicAdd(&a.head[a.groups].row0, 1u) == gridDim.x - 1u)
                a.head[a.groups].n = 0u, a.head[a.groups].row0 = 0u;
        }
        s.template all_but<0>();
    }

    // ---- the warps that compute
    // until the place is filled
    __device__ __forceinline__ void in(uint32_t place) const {
        while (f.landed <= place / Z::BATCH) {}
        __syncwarp();
    }
    __device__ __forceinline__ void done(uint32_t place) const {
        __syncwarp();
        if (lane == 0u) f.done[warp] = place;
    }
    static __device__ __forceinline__ void ldm(uint32_t (&r)[4], uint32_t at) {
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
            "{%0,%1,%2,%3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
            : "r"(at));
    }
    static __device__ __forceinline__ void ldm_trans(uint32_t (&r)[4], uint32_t at) {
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0,%1,%2,%3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
            : "r"(at));
    }
    static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&q)[4], uint32_t b0,
                                               uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1));
    }
    // The tile's rows q, normalized, turned and rounded, as the products take
    // them: of each 32 values this lane has 4c .. 4c + 3 and those 16 on, of
    // row h and of row h + 8 - the two positions' head h.
    __device__ __forceinline__ void stage(uint32_t (&q)[Z::HD / 32u][4], uint32_t base,
                                          const bool (&ok)[2]) const {
        const uint32_t h = lane >> 2, c = lane & 3u;
        const float4* const w = reinterpret_cast<const float4*>(at(base + 1u));
        #pragma unroll
        for (uint32_t m = 0; m < 2u; ++m) {
            const uint32_t i = warp * 2u + m;
            const uint2* const x =
                reinterpret_cast<const uint2*>(at(base + Z::BATCH + i * 2u) + h * Z::HD * 2u) + c;
            const float4* const tu =
                reinterpret_cast<const float4*>(at(base) + i * (Z::ROT / 2u) * 8u) + 2u * c;
            auto get = [&](uint32_t j, float (&v)[4]) {
                const uint2 y = x[j * 4u];
                const __half2* const p = reinterpret_cast<const __half2*>(&y);
                const float2 u0 = __half22float2(p[0]), u1 = __half22float2(p[1]);
                v[0] = u0.x, v[1] = u0.y, v[2] = u1.x, v[3] = u1.y;
            };
            float ss = 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < Z::HD / 16u; ++j) {
                float v[4];
                get(j, v);
                ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            }
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float inv = 1.0f / sqrtf(ss * (1.0f / (float)Z::HD) + a.eps);
            auto norm = [&](uint32_t j, float (&v)[4]) {
                get(j, v);
                const float4 u = w[j * 4u + c];
                v[0] = v[0] * inv * u.x, v[1] = v[1] * inv * u.y, v[2] = v[2] * inv * u.z,
                v[3] = v[3] * inv * u.w;
            };
            auto put = [&](uint32_t j, const float (&v)[4]) {
                q[j >> 1][(j & 1u) * 2u + m] = ok[m] ? pd_f8g_pack4(v[0], v[1], v[2], v[3]) : 0u;
            };
            #pragma unroll
            for (uint32_t j = 0; j < Z::HD / 16u; ++j) {
                constexpr uint32_t R = Z::ROT / 32u;  // the chunks a pair's two values are apart
                float v[4], u[4];
                if (j < R) {
                    norm(j, v), norm(j + R, u);
                    const float4 t0 = tu[j * 8u], t1 = tu[j * 8u + 1u];
                    const float cs[4] = {t0.x, t0.z, t1.x, t1.z}, sn[4] = {t0.y, t0.w, t1.y, t1.w};
                    #pragma unroll
                    for (uint32_t e = 0; e < 4u; ++e) {
                        const float z = v[e];
                        v[e] = z * cs[e] - u[e] * sn[e], u[e] = z * sn[e] + u[e] * cs[e];
                    }
                    put(j, v), put(j + R, u);
                } else if (j >= 2u * R) {
                    norm(j, v), put(j, v);
                }
            }
        }
    }
    struct Sums {
        // this lane's two rows, h and h + 8: P V, the score that is worth
        // 2^TOP, the weights' sum
        float o[OT][4], m[2], l[2];
    };
    // A weight is worth 2^TOP of e4m3's 448 as it becomes the largest, and
    // nothing moves while the next ones stay under 2^8.75: weights down to
    // 2^-12 of the largest keep all their bits.
    static constexpr float TOP = 6.0f, ROOM = 2.75f;
    static __device__ __forceinline__ float ex2(float x) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    // Eight blocks, 32 tokens: the scores of the tile's sixteen rows, their
    // softmax so far, its products with V. `v`: the blocks as the list has
    // them, counted from place `blocks`, a place that is only filled up wanted
    // by neither; `own`: the tokens the two positions see of the group's own
    // two (the first of a list), if they may be among them.
    __device__ __forceinline__ void step(Sums& x, const uint32_t (&q)[Z::HD / 32u][4],
                                         uint32_t blocks, const uint32_t (&v)[NT], bool first,
                                         uint32_t own) const {
        const uint32_t ring = (uint32_t)__cvta_generic_to_shared(sm), tok = lane & 3u,
                       c = lane & 3u;
        // `see`: four bits a tile, of either row the tokens 2c and 2c + 1
        uint32_t k_at[NT], v_at = 0u, see = 0u;
        #pragma unroll
        for (uint32_t t = 0; t < NT; ++t) {
            const uint32_t u = blocks + (v[t] >> ((lane & 4u) << 2) & 0x1fffu),
                           d = ring + u % Z::RING * Z::UNIT + tok * Z::HD;
            k_at[t] = d + ((lane >> 3) ^ turn(u, tok)) * 16u;
            if (lane >> 3 == t) v_at = d + Z::TOK * Z::HD + turn(u, tok) * 16u;
            const uint32_t w = v[t] >> ((c & 2u) << 3);
            uint32_t m = (w >> 13 & 1u) * 3u | (w >> 14 & 1u) * 12u;
            if (t == 0u && first && (w & 0x1fffu) < 2u && m != 0u) {
                const uint32_t n = own >> (4u * (w & 1u) + 2u * (c & 1u));
                m = (n & 3u) | (n >> 8 & 3u) << 2;
            }
            see |= m << (4u * t);
        }
        float sc[NT][4] = {};
        #pragma unroll
        for (uint32_t j = 0; j < Z::HD / 64u; ++j) {  // 64 values of a row
            uint32_t kb[NT][4];
            #pragma unroll
            for (uint32_t t = 0; t < NT; ++t)
                ldm(kb[t], (k_at[t] ^ (j & 1u) * 64u) + (j >> 1) * 128u);
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i)
                #pragma unroll
                for (uint32_t t = 0; t < NT; ++t)
                    mma(sc[t], q[2u * j + i], kb[t][2u * i], kb[t][2u * i + 1u]);
        }
        // the softmax, base 2
        float mx[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (uint32_t t = 0; t < NT; ++t)
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                sc[t][i] = see >> (4u * t + i) & 1u ? sc[t][i] * a.scale : -INFINITY;
                mx[i >> 1] = fmaxf(mx[i >> 1], sc[t][i]);
            }
        float rf[2], cr[2];
        bool moved = false;
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            const bool up = mx[i] > x.m[i] + ROOM;
            cr[i] = up ? ex2(x.m[i] - mx[i]) : 1.0f;
            moved |= up;
            x.m[i] = up ? mx[i] : x.m[i];
            rf[i] = x.m[i] == -INFINITY ? 0.0f : TOP - x.m[i];  // (nothing seen yet: no inf - inf)
        }
        if (__any_sync(0xffffffffu, moved)) {
            #pragma unroll
            for (uint32_t t = 0; t < OT; ++t)
                x.o[t][0] *= cr[0], x.o[t][1] *= cr[0], x.o[t][2] *= cr[1], x.o[t][3] *= cr[1];
        }
        // The weights as the products take them: a slot 4c + i of each sixteen
        // is the token 2c + i % 2 of an eight, i / 2 the which. Their sum is of
        // what they were rounded to.
        uint32_t pa[4];
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            __half2 y[4];
            #pragma unroll
            for (uint32_t t = 0; t < NT; t += 2u) {
                const uint32_t p = pd_f8g_pack4(
                    ex2(sc[t][2u * i] + rf[i]), ex2(sc[t][2u * i + 1u] + rf[i]),
                    ex2(sc[t + 1u][2u * i] + rf[i]), ex2(sc[t + 1u][2u * i + 1u] + rf[i]));
                uint32_t e0, e1;
                pd_qsap_h4(p, e0, e1);
                y[t] = *reinterpret_cast<const __half2*>(&e0),
                y[t + 1u] = *reinterpret_cast<const __half2*>(&e1);
                pa[t + i] = p;
            }
            const float2 z = __half22float2(__hadd2(__hadd2(y[0], y[1]), __hadd2(y[2], y[3])));
            x.l[i] = x.l[i] * cr[i] + (z.x + z.y);
        }
        // P V: tile 2d has the values 16d + 2n of a row, tile 2d + 1 those
        // beside them
        #pragma unroll
        for (uint32_t d = 0; d < Z::HD / 16u; ++d) {
            uint32_t b[4];
            ldm_trans(b, (v_at ^ (d & 7u) * 16u) + (d >> 3) * 128u);
            mma(x.o[2u * d], pa, __byte_perm(b[0], b[1], 0x6420u),
                __byte_perm(b[2], b[3], 0x6420u));
            mma(x.o[2u * d + 1u], pa, __byte_perm(b[0], b[1], 0x7531u),
                __byte_perm(b[2], b[3], 0x7531u));
        }
    }
    // The tile's rows, normalized and gated, in halves: each 8 bytes where its
    // gates lay, then whole rows to memory, 512 bytes an instruction.
    __device__ __forceinline__ void land(const Sums& x, const PdQsgTask& t, uint32_t gates,
                                         const bool (&ok)[2]) const {
        const uint32_t h = lane >> 2, c = lane & 3u;
        #pragma unroll
        for (uint32_t m = 0; m < 2u; ++m) {
            const uint32_t i = warp * 2u + m;
            unsigned char* const rows = at(gates + i * 2u);
            uint2* const gate = reinterpret_cast<uint2*>(rows + h * Z::HD * 2u) + c;
            float l = x.l[m], inv;
            l += __shfl_xor_sync(0xffffffffu, l, 1);
            l += __shfl_xor_sync(0xffffffffu, l, 2);
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(l));
            #pragma unroll
            for (uint32_t d = 0; d < Z::HD / 16u; ++d) {
                const uint2 s = gate[d * 4u];
                const float2 g0 = __half22float2(reinterpret_cast<const __half2*>(&s)[0]),
                             g1 = __half22float2(reinterpret_cast<const __half2*>(&s)[1]);
                auto out = [&](float o, float g) {  // o / l / (1 + e^-g)
                    float y;
                    asm("rcp.approx.ftz.f32 %0, %1;"
                        : "=f"(y)
                        : "f"(1.0f + ex2(g * -1.4426950408889634f)));
                    return o * inv * y;
                };
                const __half2 z[2] = {__floats2half2_rn(out(x.o[2u * d][2u * m], g0.x),
                                                        out(x.o[2u * d + 1u][2u * m], g0.y)),
                                      __floats2half2_rn(out(x.o[2u * d][2u * m + 1u], g1.x),
                                                        out(x.o[2u * d + 1u][2u * m + 1u], g1.y))};
                gate[d * 4u] = *reinterpret_cast<const uint2*>(z);
            }
            __syncwarp();
            if (!ok[m]) continue;
            uint4* const to =
                reinterpret_cast<uint4*>(
                    a.out + ((size_t)(t.h.row0 + i - t.h.i0) * Z::KVH + t.kvh) * Z::G * Z::HD) +
                lane;
            #pragma unroll
            for (uint32_t r = 0; r < Z::G; ++r)
                to[r * (Z::HD / 8u)] = reinterpret_cast<const uint4*>(rows + r * Z::HD * 2u)[lane];
        }
    }
    // 32 steps of a list, a lane's eight places each; those behind the list's
    // end are the last one's once more, seen by none
    __device__ __forceinline__ uint4 listed(const uint4* list, uint32_t len, uint32_t j) const {
        return (j + lane) * Z::STEP < len ? list[j + lane] : make_uint4(0u, 0u, 0u, 0u);
    }
    // ... and whether the ring can hold each step's blocks at once
    __device__ __forceinline__ bool settle(uint4& w, uint32_t len, uint32_t j) const {
        const uint32_t at = (j + lane) * Z::STEP;
        if (at < len && at + Z::STEP > len) {
            uint32_t v[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (uint32_t i = 1; i < Z::STEP; ++i)
                if (at + i >= len) {
                    const uint32_t last = v[(i - 1u) >> 1] >> (16u * ((i - 1u) & 1u)) & 0x1fffu;
                    v[i >> 1] = i & 1u ? (v[i >> 1] & 0xffffu) | last << 16 : last;
                }
            w = make_uint4(v[0], v[1], v[2], v[3]);
        }
        // (one vote of the whole warp, the lanes behind the list's end with it)
        const bool holds = at >= len || (w.w >> 16 & 0x1fffu | (Z::BATCH - 1u)) <
                                            (w.x & 0x1fffu) + Z::RING;
        return __all_sync(0xffffffffu, holds);
    }
    __device__ __forceinline__ void work() const {
        uint32_t base = 0u, n = 0u;
        for (;; ++n) {
            while (f.posted <= n) {}
            __syncwarp();
            const PdQsgTask t = rec[n & 3u];
            if (t.h.n == 0u) break;
            const uint32_t len = t.h.len[warp >> 1] >> (16u * (warp & 1u)) & 0xffffu,
                           blocks = base + Z::PRE, gates = blocks + (t.h.n + 3u & ~3u);
            const uint32_t see01 = t.h.see[warp >> 1] >> (16u * (warp & 1u));
            const bool ok[2] = {warp * 2u >= t.h.i0 && warp * 2u < t.h.i0 + t.h.rows,
                                warp * 2u + 1u >= t.h.i0 && warp * 2u + 1u < t.h.i0 + t.h.rows};
            const uint4* const list = reinterpret_cast<const uint4*>(
                plan(t.g) + Z::TURNS + Z::units(a.k) + warp * Z::list(a.k));
            uint4 now = listed(list, len, 0u), next = listed(list, len, 32u);
            in(blocks - 1u);
            uint32_t q[Z::HD / 32u][4];
            stage(q, base, ok);
            Sums x;
            #pragma unroll
            for (uint32_t i = 0; i < OT; ++i)
                #pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) x.o[i][e] = 0.0f;
            x.m[0] = x.m[1] = -INFINITY, x.l[0] = x.l[1] = 0.0f;
            bool whole = true;
            for (uint32_t j = 0; j * Z::STEP < len; ++j) {
                const uint32_t by = j & 31u;
                if (by == 0u) {
                    if (j != 0u) now = next, next = listed(list, len, j + 32u);
                    whole = settle(now, len, j);
                }
                const uint32_t e[NT] = {
                    __shfl_sync(0xffffffffu, now.x, by), __shfl_sync(0xffffffffu, now.y, by),
                    __shfl_sync(0xffffffffu, now.z, by), __shfl_sync(0xffffffffu, now.w, by)};
                for (uint32_t i = 0; i < (whole ? 1u : Z::STEP); ++i) {
                    uint32_t v[NT] = {e[0], e[1], e[2], e[3]};
                    if (!whole) {  // one block at a time, the other seven seen by none
                        const uint32_t one =
                            (i < 4u ? (i < 2u ? e[0] : e[1]) : (i < 6u ? e[2] : e[3])) >>
                                (16u * (i & 1u)) &
                            0xffffu;
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t)
                            v[t] = (one & 0x1fffu) * 0x10001u |
                                   (t == i >> 1 ? (one & 0x6000u) << (16u * (i & 1u)) : 0u);
                    }
                    done(blocks + (v[0] & 0x1fffu));
                    in(blocks + (v[3] >> 16 & 0x1fffu));
                    step(x, q, blocks, v, j == 0u, see01);
                }
            }
            done(gates);
            in(gates + Z::ROWS - 1u);
            land(x, t, gates, ok);
            base = gates + Z::ROWS;
            done(base);
        }
    }
};
#endif

// Register-fit: five warps of up to 255 registers a thread, and the ring all
// the shared memory there is: one block an SM.
__global__ void __launch_bounds__((PdQsg::NW + 1u) * 32u, 1) pd_q4x_qsa_group_kernel(PdQsgArgs a) {
#if PD_QSAP_OK && PD_GB10_OK
    extern __shared__ __align__(128) unsigned char qsg_sm[];
    __shared__ PdQsgTask rec[4];
    __shared__ PdQsgFlags f;
    if (threadIdx.x < PdQsg::NW) f.done[threadIdx.x] = 0u;
    if (threadIdx.x == 0u) f.landed = 0u, f.posted = 0u;
    __syncthreads();
    const PdQsgBlock b(a, f, rec, qsg_sm);
    if (threadIdx.x >> 5 < PdQsg::NW) b.work();
    else b.bring();
#else
    (void)a;
#endif
}

// slot 1208: the bytes of the room slot 1209 wants for walks of up to `groups`
// groups. 0 where the attention is not its own: other than 16 heads of 256 over
// two kv heads with 64 turned, a pool of another type, more picks than the
// plan's lists hold or fewer than 20 (the look-ahead reads 256 words of a
// group's plan, which fewer picks do not fill), another device than the one the
// ring was measured on.
PD_EXPORT
unsigned long long pd_q4x_qsa_walk_room(uint32_t groups, uint32_t nh, uint32_t nkv, uint32_t hd,
                                        uint32_t n_rot, uint32_t k, uint32_t kv_dtype) {
#if defined(PD_BS_HOST)
    using Z = PdQsg;
    if (kv_dtype != PD_KV_FP8_E4M3 || hd != Z::HD || nkv != Z::KVH || nh != nkv * Z::G ||
        n_rot != Z::ROT || k < 20u || k > 512u || !pd_pdl_gb10())
        return 0ull;
    return (groups + 1ull) * sizeof(PdQsgHead) + (unsigned long long)groups * Z::words(k) * 4ull;
#else
    (void)groups;
    (void)nh;
    (void)nkv;
    (void)hd;
    (void)n_rot;
    (void)k;
    (void)kv_dtype;
    return 0ull;
#endif
}

// slot 1209: a prompt walk's sparse attention. `grp` [groups][2]: a group's
// first row and its rows, at most eight with consecutive positions of one slot,
// none past a multiple of eight. `mpos` [4][rows] are the rows' rotary
// positions by axis, 64 of a head's values turn. `sel` [rows][k] / `cnt` are
// read for the rows that see more than `k` blocks whole. `qg` [rows][16][512]
// halves (the q | gate projection's rows as they land), `q_norm` [256], the
// pools' e4m3 planes; `out` [rows][4096] halves, normalized and gated. `room`:
// slot 1208's bytes, any content. -1 as slot 1208's 0.
PD_EXPORT
int pd_q4x_qsa_walk(const void* grp, const void* pos, const void* mpos, const void* slots,
                    const void* block_tables, uint32_t blocks_per_slot, const void* sel,
                    const void* cnt, const void* qg, const void* q_norm, const void* pool_k,
                    const void* pool_v, void* out, void* room, uint32_t groups, uint32_t rows,
                    uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t n_rot, uint32_t k,
                    float theta_scale, uint32_t s0, uint32_t s1, uint32_t s2, float eps,
                    float scale, uint32_t kv_dtype, void* stream) {
#ifdef PD_BS_HOST
    if (groups == 0u) return 0;
    if (pd_q4x_qsa_walk_room(groups, nh, nkv, hd, n_rot, k, kv_dtype) == 0ull) return -1;
    static const bool fits = pd_smem_fits((const void*)pd_q4x_qsa_group_kernel, PdQsg::SMEM);
    if (!fits) return -1;
    PdQsgHead* const head = (PdQsgHead*)room;
    uint32_t* const plan = (uint32_t*)(head + groups + 1u);
    const PdQsgPlanArgs p = {(const uint2*)grp,
                             (const uint32_t*)pos,
                             (const uint32_t*)mpos,
                             (const uint32_t*)slots,
                             (const uint32_t*)block_tables,
                             (const uint32_t*)sel,
                             (const uint32_t*)cnt,
                             plan,
                             head,
                             blocks_per_slot,
                             rows,
                             k,
                             {s0, s1, s2},
                             theta_scale};
    pd_q4x_qsa_plan_kernel<<<groups, 256, 0, (cudaStream_t)stream>>>(p);
    const int rc = pd_launch_status();
    if (rc != 0) return rc;
    // an SM a task where there are as many; else in turns, where the stream
    // gives way to another's launches
    const uint32_t tasks = groups * PdQsg::KVH, sms = pd_nv4m_ms_sms(),
                   stay = tasks <= sms ? 1u : pd_lane_stay(stream);
    const PdQsgArgs a = {(const __half*)qg,
                         (const float*)q_norm,
                         (const uint8_t*)pool_k,
                         (const uint8_t*)pool_v,
                         plan,
                         head,
                         (__half*)out,
                         groups,
                         k,
                         stay,
                         sms,
                         eps,
                         scale * 1.4426950408889634f};
    pd_q4x_qsa_group_kernel<<<pd_lane_grid(tasks, stay, sms), (PdQsg::NW + 1u) * 32u, PdQsg::SMEM,
                              (cudaStream_t)stream>>>(a);
    return pd_launch_status();
#else
    (void)grp;
    (void)pos;
    (void)mpos;
    (void)slots;
    (void)block_tables;
    (void)blocks_per_slot;
    (void)sel;
    (void)cnt;
    (void)qg;
    (void)q_norm;
    (void)pool_k;
    (void)pool_v;
    (void)out;
    (void)room;
    (void)groups;
    (void)rows;
    (void)nh;
    (void)nkv;
    (void)hd;
    (void)n_rot;
    (void)k;
    (void)theta_scale;
    (void)s0;
    (void)s1;
    (void)s2;
    (void)eps;
    (void)scale;
    (void)kv_dtype;
    (void)stream;
    return -1;
#endif
}
