// attn/qsa_row.cuh - a decode walk's sparse attention, a row and a kv head a
// task, from the projection's q | gate rows to the out projection's (slots 1194
// - 1195).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after gemm/nvf4_hc_chain.cuh and lanes.cuh (pd_lane_blocks).
//
// A row attends to the 512 blocks of four tokens its indexer picked and to what
// it sees of the block it stands in: 1 MB of K and V a kv head. Slot 696 splits
// that over 16 blocks, each with room for two times 16 tokens, and stands still
// for the memory at every one of them; before it run the split, the norm and
// the rotation of q, behind it the sum over the splits and the gate, a launch
// each. Here:
//   a task     is a row and a kv head. A block takes task after task by ticket.
//              One of its warps does nothing but bring bytes, all through one
//              ring: the task's rows q, its blocks' K and V in the sequence's
//              order, its gates, then the next task's.
//   a step     is four blocks, the 16 tokens one product takes. Four warps
//              compute, step after step in turn, each at its own pace and with
//              a softmax and sums of its own; behind the last step the four are
//              added up in the warps' order.
//   products   are 8 bits by 8, the pools' K and V as they are; the rows q and
//              the softmax's weights go in as two e4m3 parts, the first four
//              bits and the next four. Halves would need every token widened.
//   rows       of one sequence pick much the same blocks and are neighbours in
//              the order of the tasks: what one has fetched the others find in
//              the L2.
//   the ends   are done on the way: the rows' norm and rotary positions as they
//              are staged, the gate as a row lands.
// What a row gets depends on its own q, picks and tokens alone: not on the rows
// beside it, how many blocks there are, or where a task runs.

struct PdQsr {
    // query heads a kv head, kv heads; a head's width, what of it turns; tokens
    // a block
    static constexpr uint32_t G = 8u, KVH = 2u, HD = 256u, ROT = 64u, TOK = 4u;
    // warps that compute (a row's bits hang on it)
    static constexpr uint32_t NW = 4u;
    static constexpr uint32_t STEP = 4u, TS = STEP * TOK;  // blocks and tokens a step
    // a place of the ring: a step's K, its V; the rows q; the gates
    static constexpr uint32_t PLACE = 2u * TS * HD;
    static constexpr uint32_t PL = 10u, WIN = 6u;  // places; those on their way
    // picks a row; words of its list in shared memory
    static constexpr uint32_t KMAX = 512u, LIST = KMAX + 4u;
    // shared memory: the ring, a row's sums as they go from warp to warp, two
    // tasks' lists, the norm's weights, the flags, the records
    static constexpr uint32_t AT_SUMS = PL * PLACE, AT_LIST = AT_SUMS + G * HD * 4u + 64u,
                              AT_W = AT_LIST + 2u * LIST * 4u, AT_FLAGS = AT_W + HD * 4u,
                              AT_REC = AT_FLAGS + 32u, SMEM = AT_REC + 4u * 32u;
    static constexpr uint32_t BLOCKS = 48u;
    // steps before a block's last that the next launch may go
    static constexpr uint32_t LET = 10u;
    // bytes the launches of a stream share: the next ticket, the blocks that
    // take no more
    static constexpr uint32_t ROOM = 64u;
    static_assert(SMEM <= 101376u && AT_FLAGS % 16u == 0u, "one block's");
};

struct PdQsrArgs {
    const float* qg;         // [rows][KVH G][2][HD]: the projection's q | gate rows
    const float* w;          // [HD], the q norm's weights
    const uint8_t *kc, *vc;  // the pools' planes, e4m3
    const uint32_t *pos, *mpos, *slots, *tables, *sel, *cnt;
    float* out;  // [rows][KVH G][HD], gated
    uint32_t* room;
    uint32_t bps, rows, k;
    uint32_t sec[3];          // the pairs of the t, h and w axes
    float theta, eps, scale;  // scale: log2(e) / sqrt(HD)
};
// What a block's warps tell one another, words at AT_FLAGS. Every one only
// grows; places count from the block's first on.
struct PdQsrFlag {
    static constexpr uint32_t DONE = 0u, LANDED = 16u, POSTED = 20u, ADDED = 24u;
    // DONE [4]  the places before this one a warp does not need any more
    // LANDED    places that are in       POSTED    tasks whose record stands
    // ADDED     warps that have put their sums on top, four a task
};
struct PdQsrTask {
    uint32_t row, kvh, tokens, pad;  // row ~0: there are no more tasks; tokens it sees
    uint32_t mpos[4];
};

#if PD_F8W8_OK
struct PdQsrBlock {
    using Z = PdQsr;
    using F = PdQsrFlag;
    static constexpr uint32_t ALL = 0xffffffffu, PC = Z::HD / 16u;  // a row's pieces of 16 values
    const PdQsrArgs& a;
    unsigned char* const sm;
    const uint32_t ring, flags;  // where the ring and the flags are in shared memory
    const uint32_t warp, lane;
    __device__ __forceinline__ PdQsrBlock(const PdQsrArgs& a, unsigned char* sm)
        : a(a), sm(sm), ring((uint32_t)__cvta_generic_to_shared(sm)), flags(ring + Z::AT_FLAGS),
          warp(threadIdx.x >> 5), lane(threadIdx.x & 31u) {}
    static __device__ __forceinline__ uint32_t spread(uint32_t v, uint32_t from = 0u) {
        return __shfl_sync(ALL, v, from);
    }
    static __device__ __forceinline__ float ex2(float x) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ uint32_t flag(uint32_t which) const {
        uint32_t v;
        asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(flags + which) : "memory");
        return v;
    }
    __device__ __forceinline__ void tell(uint32_t which, uint32_t v) const {
        asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(flags + which), "r"(v) : "memory");
    }
    __device__ __forceinline__ PdQsrTask& record(uint32_t n) const {
        return reinterpret_cast<PdQsrTask*>(sm + Z::AT_REC)[n & 3u];
    }

    // ---- the warp that brings: asked and landed rounds, the places known to
    // be free, the next one in the ring
    struct Stream {
        uint32_t asked = 0u, in = 0u, free = Z::PL, at;
    };
    // A task as it is looked up, in four goes: a load waits behind the copies
    // on their way, so each go's are all asked for before the first is used,
    // and that well after.
    struct Look {
        uint32_t t, pos, cnt, slot, mpos[4];
        // the lane's picks, four every 128; their pages
        uint4 b[Z::KMAX / 128u], g[Z::KMAX / 128u];
        uint32_t tail;  // the page of the block the row stands in
    };
    __device__ __forceinline__ void ticket(Look& k) const {
        k.t = lane == 0u ? atomicAdd(&a.room[0], 1u) + gridDim.x : 0u;
    }
    __device__ __forceinline__ void row(Look& k) const {
        k.t = spread(k.t);
        if (k.t >= a.rows * Z::KVH) {
            k.t = ~0u;
            return;
        }
        const uint32_t r = k.t % a.rows;
        k.pos = a.pos[r], k.cnt = a.cnt[r], k.slot = a.slots[r];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) k.mpos[i] = a.mpos[i * a.rows + r];
        const uint4* const sel = reinterpret_cast<const uint4*>(a.sel + (size_t)r * a.k) + lane;
        #pragma unroll
        for (uint32_t i = 0; i < Z::KMAX / 128u; ++i)
            k.b[i] = (i * 32u + lane) * 4u < a.k ? sel[i * 32u] : make_uint4(0u, 0u, 0u, 0u);
    }
    __device__ __forceinline__ void pages(Look& k) const {
        if (k.t == ~0u) return;
        const uint32_t* const tab = a.tables + (size_t)k.slot * a.bps;
        #pragma unroll
        // (what lies behind the last pick is the first page's, and not used)
        for (uint32_t i = 0; i < Z::KMAX / 128u; ++i) {
            const uint32_t at = (i * 32u + lane) * 4u;
            auto page = [&](uint32_t b, uint32_t e) { return tab[at + e < k.cnt ? b >> 2 : 0u]; };
            k.g[i].x = page(k.b[i].x, 0u), k.g[i].y = page(k.b[i].y, 1u),
            k.g[i].z = page(k.b[i].z, 2u), k.g[i].w = page(k.b[i].w, 3u);
        }
        k.tail = tab[(k.pos + 1u & 3u) != 0u ? k.pos >> 4 : 0u];
    }
    // The list: each block's first token's row in the pool, the row's own block
    // behind the picks.
    __device__ __forceinline__ void list(const Look& k, uint32_t which) const {
        if (k.t == ~0u) return;
        uint32_t* const to = reinterpret_cast<uint32_t*>(sm + Z::AT_LIST) + which * Z::LIST;
        #pragma unroll
        for (uint32_t i = 0; i < Z::KMAX / 128u; ++i) {
            const uint4 b = k.b[i], g = k.g[i];
            auto at = [](uint32_t page, uint32_t block) { return page * 16u + (block & 3u) * 4u; };
            reinterpret_cast<uint4*>(to)[i * 32u + lane] =
                make_uint4(at(g.x, b.x), at(g.y, b.y), at(g.z, b.z), at(g.w, b.w));
        }
        __syncwarp();
        if (lane == 0u) to[k.cnt] = k.tail * 16u + (k.pos & 12u);
        __syncwarp();
    }
    // all but the last K rounds asked for are there
    template <int K>
    __device__ __forceinline__ void all_but(Stream& s) const {
        pd_f16_cpa_waitN<K>();
        if (s.asked <= s.in + (uint32_t)K) return;
        s.in = s.asked - (uint32_t)K;
        __syncwarp();
        // the lanes' landed bytes before the flag other warps read them by,
        // as POSTED and ADDED are told
        __threadfence_block();
        if (lane == 0u) tell(F::LANDED, s.in);
    }
    __device__ __forceinline__ uint32_t least() const {
        uint32_t x, y, z, w;
        asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                     : "r"(flags + F::DONE)
                     : "memory");
        return spread(min(min(x, y), min(z, w)));
    }
    // Until the next place may be written. While it may not, the copies on
    // their way are told in one by one.
    template <int K = (int)Z::WIN - 1>
    __device__ __forceinline__ void room(Stream& s) const {
        if (s.free > s.asked) return;
        s.free = least() + Z::PL;
        if constexpr (K > 0) {
            if (s.free > s.asked) return;
            all_but<K - 1>(s);
            room<K - 1>(s);
        } else {
            while (s.free <= s.asked) s.free = least() + Z::PL;
        }
    }
    __device__ __forceinline__ void sent(Stream& s) const {
        pd_f16_cpa_commit();
        ++s.asked;
        s.at += Z::PLACE;
        if (s.at == ring + Z::PL * Z::PLACE) s.at = ring;
        all_but<(int)Z::WIN - 1>(s);
    }
    // 16 bytes, to a place's address in shared memory; nobody reads them again
    // once the rows beside this one have
    template <uint32_t TO, uint32_t FROM>
    static __device__ __forceinline__ void copy(uint32_t to, const unsigned char* from,
                                                uint32_t bytes, uint64_t once) {
        asm volatile(
            "cp.async.cg.shared.global.L2::cache_hint [%0+%4], [%1+%5], 16, %2, %3;" ::"r"(to),
            "l"(from), "r"(bytes), "l"(once), "n"(TO), "n"(FROM)
            : "memory");
    }
    // A lane's 16 pieces of a step: pieces c and c + 8 (c = lane % 8) of its
    // block's four tokens, K's and V's, token t's piece p at p ^ (t % 8) (`d`:
    // where the lane's lie from the place's start on). Of them the row sees
    // `seen` tokens.
    template <bool WHOLE, uint32_t M = 0u>
    static __device__ __forceinline__ void block(uint32_t to, const uint32_t (&d)[Z::TOK],
                                                 const unsigned char* k, const unsigned char* v,
                                                 uint32_t seen, uint64_t once) {
        constexpr uint32_t ROW = Z::KVH * Z::HD, V = Z::TS * Z::HD;
        const uint32_t n = WHOLE || M < seen ? 16u : 0u;
        uint32_t at;  // (through a min: see pd_f16_cpa16_l2)
        asm volatile("min.u32 %0, %1, 0x3ffff;" : "=r"(at) : "r"(to + d[M]));
        copy<0u, M * ROW>(at, k, n, once), copy<V, M * ROW>(at, v, n, once);
        copy<128u, M * ROW + 128u>(at, k, n, once), copy<V + 128u, M * ROW + 128u>(at, v, n, once);
        if constexpr (M + 1u < Z::TOK) block<WHOLE, M + 1u>(to, d, k, v, seen, once);
    }
    // the task's eight rows q (part 0) or their gates (1)
    __device__ __forceinline__ void bring_rows(Stream& s, const Look& k, uint32_t part) const {
        room(s);
        const uint32_t r = k.t % a.rows, kvh = k.t / a.rows;
        const unsigned char* const from =
            reinterpret_cast<const unsigned char*>(
                a.qg + (((size_t)r * Z::KVH + kvh) * Z::G * 2u + part) * Z::HD) +
            lane * 16u;
        unsigned char* const to = sm + (s.at - ring) + lane * 16u;
        #pragma unroll
        for (uint32_t h = 0; h < Z::G; ++h)
            #pragma unroll
            for (uint32_t o = 0; o < Z::HD * 4u; o += 512u)
                pd_f16_cpa16(to + h * Z::HD * 4u + o, from + h * Z::HD * 8u + o, true);
        sent(s);
    }
    __device__ __forceinline__ void bring() const {
        constexpr size_t ROW = Z::KVH * Z::HD;        // bytes of a token's row in a pool
        const uint32_t i = lane >> 3, c = lane & 7u;  // the lane's block of a step, its piece
        const uint64_t once = pd_l2_drop();
        uint32_t d[Z::TOK];
        #pragma unroll
        for (uint32_t m = 0; m < Z::TOK; ++m)
            d[m] = (i * Z::TOK + m) * Z::HD + (c ^ ((i * Z::TOK + m) & 7u)) * 16u;
        Stream s;
        s.at = ring;
        Look now, next;
        now.t = blockIdx.x;  // (there are no more blocks than tasks)
        row(now), pages(now), list(now, 0u);
        uint32_t n = 0u;
        bool let = false;  // the next launch go
        auto go_on = [&] {
            let = true;
            if (lane == 0u) PD_PDL_RELEASE();
        };
        for (; now.t != ~0u; ++n) {
            const uint32_t tail = now.pos + 1u & 3u, blocks = now.cnt + (tail != 0u ? 1u : 0u),
                           steps = (blocks + Z::STEP - 1u) / Z::STEP;
            const uint32_t kvh = now.t / a.rows;
            if (lane == 0u) {
                record(n) = PdQsrTask{now.t % a.rows,
                                      kvh,
                                      now.cnt * Z::TOK + tail,
                                      0u,
                                      {now.mpos[0], now.mpos[1], now.mpos[2], now.mpos[3]}};
                __threadfence_block();
                tell(F::POSTED, n + 1u);
            }
            bring_rows(s, now, 0u);
            const unsigned char *const k0 = a.kc + kvh * Z::HD + c * 16u, *const v0 = a.vc +
                                                                                      kvh * Z::HD +
                                                                                      c * 16u;
            const uint32_t* const from =
                reinterpret_cast<const uint32_t*>(sm + Z::AT_LIST) + (n & 1u) * Z::LIST + i;
            uint32_t asked = 0u;  // how far the next task is looked up
            auto ahead = [&](uint32_t to) {
                if (asked < 1u && to >= 1u) ticket(next), asked = 1u;
                if (asked < 2u && to >= 2u) row(next), asked = 2u;
                if (asked < 3u && to >= 3u) pages(next), asked = 3u;
                if (asked < 4u && to >= 4u) list(next, n + 1u & 1u), asked = 4u;
            };
            uint32_t g = from[0];
            for (uint32_t j = 0; j < steps; ++j) {
                if ((j & 31u) == 8u) ahead(1u + (j >> 5));
                room(s);
                const unsigned char *const k = k0 + (size_t)g * ROW, *const v =
                                                                         v0 + (size_t)g * ROW;
                if (j * Z::STEP + Z::STEP <= now.cnt) {
                    block<true>(s.at, d, k, v, Z::TOK, once);
                } else {  // the last picks and what is seen of the row's own block
                    const uint32_t b = j * Z::STEP + i;
                    block<false>(s.at, d, k, v,
                                 b < now.cnt  ? Z::TOK
                                 : b < blocks ? tail
                                              : 0u,
                                 once);
                }
                g = from[min(j + 1u, Z::KMAX / Z::STEP) * Z::STEP];
                sent(s);
                // (its blocks take a moment to be in line for the SMs that
                // these leave: PD_LET_ROUNDS)
                if (!let && asked >= 2u && next.t == ~0u && steps - j <= Z::LET) go_on();
            }
            ahead(4u);
            bring_rows(s, now, 1u);
            now = next;
        }
        if (lane == 0u) {
            record(n).row = ~0u;
            __threadfence_block();
            tell(F::POSTED, n + 1u);
            // the last block that takes no more leaves the two counts as they
            // were found
            if (atomicAdd(&a.room[1], 1u) == gridDim.x - 1u) a.room[0] = 0u, a.room[1] = 0u;
        }
        if (!let) go_on();
        all_but<0>(s);
    }

    // ---- the warps that compute
    __device__ __forceinline__ uint32_t at(uint32_t place) const {
        return place % Z::PL * Z::PLACE;
    }
    __device__ __forceinline__ void in(uint32_t place) const {  // until the place is filled
        while (flag(F::LANDED) <= place) {}
        __syncwarp();
    }
    __device__ __forceinline__ void done(uint32_t place) const {
        __syncwarp();
        if (lane == 0u) tell(F::DONE + warp * 4u, place);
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
    static __device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0, uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    // A value in two e4m3 parts: its first four bits, and the next four.
    static __device__ __forceinline__ float first(float v) {
        return __uint_as_float(__float_as_uint(v) & 0xfff00000u);
    }
    static __device__ __forceinline__ uint32_t pack(float v0, float v1, float v2, float v3) {
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
        return (uint32_t)lo | (uint32_t)hi << 16;
    }
    // The eight rows q, normalized, turned and in their two parts: of each 16
    // values this lane has 4 (lane % 4) .. + 3 of head lane / 4.
    __device__ __forceinline__ void stage(uint32_t (&q)[PC][2], const uint32_t* mpos,
                                          uint32_t place) const {
        constexpr uint32_t R = Z::ROT / 32u;  // the pieces a pair's two values are apart
        const uint32_t h = lane >> 2, j = lane & 3u;
        const float4* const x =
            reinterpret_cast<const float4*>(sm + at(place) + h * Z::HD * 4u) + j;
        const float4* const w = reinterpret_cast<const float4*>(sm + Z::AT_W) + j;
        // A pair a lane: pd_imrope_kernel's angle, the position times theta as
        // many times as the pair's number.
        float cs, sn;
        {
            const uint32_t o = lane, m = o % 3u;
            float b = (float)mpos[m == 1u && o < 3u * a.sec[1]   ? 1u
                                  : m == 2u && o < 3u * a.sec[2] ? 2u
                                  : m == 0u && o < 3u * a.sec[0] ? 0u
                                                                 : 3u];
            for (uint32_t i = 0; i < o; ++i) b *= a.theta;
            sincosf(b, &sn, &cs);
        }
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t p = 0; p < PC; ++p) {
            const float4 v = x[p * 4u];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss += __shfl_xor_sync(ALL, ss, 1);
        ss += __shfl_xor_sync(ALL, ss, 2);
        const float inv = 1.0f / sqrtf(ss * (1.0f / (float)Z::HD) + a.eps);
        auto norm = [&](uint32_t p, float (&v)[4]) {
            const float4 y = x[p * 4u], u = w[p * 4u];
            v[0] = y.x * inv * u.x, v[1] = y.y * inv * u.y, v[2] = y.z * inv * u.z,
            v[3] = y.w * inv * u.w;
        };
        auto put = [&](uint32_t p, const float (&v)[4]) {
            const float u[4] = {first(v[0]), first(v[1]), first(v[2]), first(v[3])};
            q[p][0] = pack(u[0], u[1], u[2], u[3]),
            q[p][1] = pack(v[0] - u[0], v[1] - u[1], v[2] - u[2], v[3] - u[3]);
        };
        #pragma unroll
        for (uint32_t p = 0; p < PC; ++p) {
            float v[4], u[4];
            if (p < R) {
                norm(p, v), norm(p + R, u);
                #pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) {
                    const uint32_t o = p * 16u + j * 4u + e;
                    const float c = __shfl_sync(ALL, cs, o), s = __shfl_sync(ALL, sn, o), z = v[e];
                    v[e] = z * c - u[e] * s, u[e] = z * s + u[e] * c;
                }
                put(p, v), put(p + R, u);
            } else if (p >= 2u * R) {
                norm(p, v), put(p, v);
            }
        }
    }
    // A warp's part of a row, this lane's: P V of heads 2 c and 2 c + 1 (c =
    // lane % 4), the weights' sum, the score that is worth 2^TOP.
    struct Sums {
        float o[PC][4], l[4], m[2];
    };
    // A weight is worth 2^TOP of e4m3's 448 as it becomes the largest, and
    // nothing moves while the next ones stay under 2^8.75: those down to 2^-8
    // of the largest keep their eight bits, the others are off by 2^-16 of it.
    static constexpr float TOP = 6.0f, OVER = 2.75f;
    // Sixteen tokens, `tokens` of them seen: the eight heads' scores, their
    // softmax so far, its products with V.
    __device__ __forceinline__ void step(Sums& x, const uint32_t (&q)[PC][2], uint32_t place,
                                         uint32_t tokens) const {
        const uint32_t tok = lane & 15u, t = lane >> 2, k_at = ring + at(place) + tok * Z::HD,
                       v_at = k_at + Z::TS * Z::HD;
        auto piece = [&](uint32_t p) { return ((p + (lane >> 4)) ^ (tok & 7u)) * 16u; };
        float s[2][4] = {};
        #pragma unroll
        for (uint32_t p = 0; p < PC; p += 2u) {
            uint32_t r[4];
            ldm(r, k_at + piece(p));
            mma(s[0], r[0], r[1], r[2], r[3], q[p][0], q[p + 1u][0]);
            mma(s[1], r[0], r[1], r[2], r[3], q[p][1], q[p + 1u][1]);
        }
        // the softmax, base 2
        float y[2][2];  // [token t, t + 8][head 2 c, 2 c + 1]
                        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i)
            #pragma unroll
            for (uint32_t e = 0; e < 2u; ++e)
                y[i][e] = (s[0][2u * i + e] + s[1][2u * i + e]) * a.scale;
        if (tokens < Z::TS) {
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i)
                if (t + 8u * i >= tokens) y[i][0] = y[i][1] = -INFINITY;
        }
        if (__any_sync(ALL, fmaxf(y[0][0], y[1][0]) > x.m[0] + OVER ||
                                fmaxf(y[0][1], y[1][1]) > x.m[1] + OVER)) {
            #pragma unroll
            for (uint32_t e = 0; e < 2u; ++e) {
                float mx = fmaxf(y[0][e], y[1][e]);
                mx = fmaxf(mx, __shfl_xor_sync(ALL, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(ALL, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(ALL, mx, 16));
                const bool up = mx > x.m[e] + OVER;
                const float c = up ? ex2(x.m[e] - mx) : 1.0f;
                x.m[e] = up ? mx : x.m[e];
                #pragma unroll
                for (uint32_t p = 0; p < PC; ++p) x.o[p][e] *= c, x.o[p][2u + e] *= c;
                x.l[e] *= c, x.l[2u + e] *= c;
            }
        }
        uint32_t w[2];  // a head's two tokens, the first parts, then the second ones
                        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            const float r = TOP - x.m[e], v0 = ex2(y[0][e] + r), v1 = ex2(y[1][e] + r),
                        u0 = first(v0), u1 = first(v1);
            w[e] = pack(u0, u1, v0 - u0, v1 - u1);
        }
        // Turned: a lane has two heads of tokens t and t + 8, and the product
        // wants of head lane / 4 the tokens 2 c, 2 c + 1 and those 8 on. Lanes
        // of even t give their first head while the others give their second,
        // then the other way round.
        const bool odd = t & 1u, one = lane >> 2 & 1u;
        const uint32_t from = 8u * (lane & 3u) + (lane >> 3);
        const uint32_t g0 = __shfl_sync(ALL, odd ? w[1] : w[0], one ? from + 4u : from),
                       g1 = __shfl_sync(ALL, odd ? w[0] : w[1], one ? from : from + 4u);
        const uint32_t lo = one ? g1 : g0, hi = one ? g0 : g1;
        // The product's 32 are the sixteen tokens with the weights' first
        // parts, then with their second ones: four at a time tokens 2 c, 2 c +
        // 1, 2 c + 8, 2 c + 9, as V's bytes lie once turned.
        const uint32_t b0 = __byte_perm(lo, hi, 0x5140u), b1 = __byte_perm(lo, hi, 0x7362u);
        constexpr uint32_t ONE = 0x38383838u;
        mma(x.l, ONE, ONE, ONE, ONE, b0, b1);
        #pragma unroll
        for (uint32_t p = 0; p < PC; p += 2u) {
            uint32_t r[4];
            ldm_trans(r, v_at + piece(p));
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t a0 = __byte_perm(r[2u * i], r[2u * i + 1u], 0x6420u),
                               a1 = __byte_perm(r[2u * i], r[2u * i + 1u], 0x7531u);
                mma(x.o[p + i], a0, a1, a0, a1, b0, b1);
            }
        }
    }
    // The warps' parts one on top of the other, in their order; the last one
    // divides, gates and lands the rows.
    __device__ __forceinline__ void add(Sums& x, uint32_t row, uint32_t kvh, uint32_t n,
                                        uint32_t gates) const {
        float4* const o = reinterpret_cast<float4*>(sm + Z::AT_SUMS) + lane;
        float4* const ml =
            reinterpret_cast<float4*>(sm + Z::AT_SUMS + Z::G * Z::HD * 4u) + (lane & 3u);
        while (flag(F::ADDED) != n * Z::NW + warp) {}
        __syncwarp();
        if (warp != 0u) {
            const float4 y = *ml;
            const float m0[2] = {y.x, y.y}, l0[2] = {y.z, y.w};
            float c0[2], c1[2];
            #pragma unroll
            for (uint32_t e = 0; e < 2u; ++e) {
                const float m = fmaxf(x.m[e], m0[e]);  // (the first warp has seen a token: finite)
                c0[e] = ex2(m0[e] - m), c1[e] = ex2(x.m[e] - m);
                x.l[e] = l0[e] * c0[e] + x.l[e] * c1[e], x.m[e] = m;
            }
            #pragma unroll
            for (uint32_t p = 0; p < PC; ++p) {
                const float4 v = o[p * 32u];
                x.o[p][0] = v.x * c0[0] + x.o[p][0] * c1[0],
                x.o[p][1] = v.y * c0[1] + x.o[p][1] * c1[1];
                x.o[p][2] = v.z * c0[0] + x.o[p][2] * c1[0],
                x.o[p][3] = v.w * c0[1] + x.o[p][3] * c1[1];
            }
        }
        if (warp != Z::NW - 1u) {
            #pragma unroll
            for (uint32_t p = 0; p < PC; ++p)
                o[p * 32u] = make_float4(x.o[p][0], x.o[p][1], x.o[p][2], x.o[p][3]);
            if (lane < 4u) *ml = make_float4(x.m[0], x.m[1], x.l[0], x.l[1]);
            __syncwarp();
            __threadfence_block();
            if (lane == 0u) tell(F::ADDED, n * Z::NW + warp + 1u);
            return;
        }
        __syncwarp();
        if (lane == 0u) tell(F::ADDED, (n + 1u) * Z::NW);
        in(gates);
        float inv[2];
        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e)
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv[e]) : "f"(x.l[e]));
        const float* const gate = reinterpret_cast<const float*>(sm + at(gates));
        float* const out = a.out + ((size_t)row * Z::KVH + kvh) * Z::G * Z::HD;
        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            const uint32_t d0 = (2u * (lane & 3u) + e) * Z::HD + 2u * (lane >> 2);
            #pragma unroll
            for (uint32_t p = 0; p < PC; ++p) {
                const float2 g = *reinterpret_cast<const float2*>(gate + d0 + 16u * p);
                auto open = [](float v) {  // 1 / (1 + e^-v)
                    float r;
                    asm("rcp.approx.ftz.f32 %0, %1;"
                        : "=f"(r)
                        : "f"(1.0f + ex2(v * -1.4426950408889634f)));
                    return r;
                };
                *reinterpret_cast<float2*>(out + d0 + 16u * p) = make_float2(
                    x.o[p][e] * inv[e] * open(g.x), x.o[p][2u + e] * inv[e] * open(g.y));
            }
        }
    }
    __device__ __forceinline__ void work() const {
        uint32_t base = 0u;
        for (uint32_t n = 0;; ++n) {
            while (flag(F::POSTED) <= n) {}
            __syncwarp();
            const PdQsrTask& t = record(n);
            const uint32_t row = t.row, kvh = t.kvh, tokens = t.tokens;
            if (row == ~0u) break;
            const uint32_t steps = (tokens + Z::TS - 1u) / Z::TS, gates = base + 1u + steps;
            in(base);
            uint32_t q[PC][2];
            stage(q, t.mpos, base);
            Sums x;
            #pragma unroll
            for (uint32_t p = 0; p < PC; ++p)
                #pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) x.o[p][e] = 0.0f;
            x.m[0] = x.m[1] = -INFINITY, x.l[0] = x.l[1] = x.l[2] = x.l[3] = 0.0f;
            for (uint32_t j = warp; j < steps; j += Z::NW) {
                done(base + 1u + j);
                in(base + 1u + j);
                step(x, q, base + 1u + j, tokens - j * Z::TS);
            }
            done(gates);
            add(x, row, kvh, n, gates);
            base = gates + 1u;
            done(base);
        }
    }
};
#endif

// Register-fit: five warps, and the ring all the shared memory there is: one
// block an SM.
__global__ void __launch_bounds__((PdQsr::NW + 1u) * 32u, 1) pd_q4x_qsa_row_kernel(PdQsrArgs a) {
#if PD_F8W8_OK
    extern __shared__ __align__(128) unsigned char qsr_sm[];
    const uint32_t tid = threadIdx.x;
    if (tid < PdQsr::HD / 4u)
        reinterpret_cast<float4*>(qsr_sm + PdQsr::AT_W)[tid] =
            reinterpret_cast<const float4*>(a.w)[tid];
    if (tid < 8u) reinterpret_cast<uint32_t*>(qsr_sm + PdQsr::AT_FLAGS)[tid] = 0u;
    PD_PDL_ARM_WAIT();
    __syncthreads();
    const PdQsrBlock b(a, qsr_sm);
    if (tid >> 5 < PdQsr::NW) b.work();
    else b.bring();
#else
    (void)a;
#endif
}

// slot 1194: the bytes the launches of slot 1195 on one stream share, zero at
// first; 0 where `k`, the most picks of a row, is not a multiple of 4 from 4
// to KMAX, or the device is another than the one the ring was measured on.
PD_EXPORT
uint32_t pd_q4x_qsa_row_room(uint32_t k) {
#if defined(PD_BS_HOST)
    return k != 0u && k <= PdQsr::KMAX && k % 4u == 0u && pd_f16_blk_gb10() ? PdQsr::ROOM : 0u;
#else
    (void)k;
    return 0u;
#endif
}

// slot 1195: the attention of a decode walk's `rows` over their picks (`sel`
// [rows][k] ascending, `cnt` [rows]) and the tokens of the block each stands
// in, up to itself: `qg` [rows][16][512] is the q | gate projection's rows as
// they land, `q_norm` [256], the pools' e4m3 planes, `mpos` [4][rows] the
// rotary positions by axis; `out` [rows][4096], normalized and gated. -1 for a
// shape it does not take (other than 16 heads of 256 over two kv heads, 64 of a
// head's values turned, a pool of another type).
PD_EXPORT
int pd_q4x_qsa_row(const void* qg, const void* q_norm, const void* pool_k, const void* pool_v,
                   const void* pos, const void* mpos, const void* slots, const void* block_tables,
                   uint32_t blocks_per_slot, const void* sel, const void* cnt, void* out,
                   void* room, uint32_t rows, uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t k,
                   uint32_t n_rot, float theta_scale, uint32_t s0, uint32_t s1, uint32_t s2,
                   float eps, float scale, uint32_t kv_dtype, void* stream) {
    using Z = PdQsr;
    if (rows == 0u) return 0;
    if (kv_dtype != 1u || hd != Z::HD || nkv != Z::KVH || nh != nkv * Z::G || n_rot != Z::ROT ||
        room == nullptr || pd_q4x_qsa_row_room(k) == 0u)
        return -1;
    const PdQsrArgs a = {(const float*)qg,
                         (const float*)q_norm,
                         (const uint8_t*)pool_k,
                         (const uint8_t*)pool_v,
                         (const uint32_t*)pos,
                         (const uint32_t*)mpos,
                         (const uint32_t*)slots,
                         (const uint32_t*)block_tables,
                         (const uint32_t*)sel,
                         (const uint32_t*)cnt,
                         (float*)out,
                         (uint32_t*)room,
                         blocks_per_slot,
                         rows,
                         k,
                         {s0, s1, s2},
                         theta_scale,
                         eps,
                         scale * 1.4426950408889634f};
    static const bool armed =
        cudaFuncSetAttribute(pd_q4x_qsa_row_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)Z::SMEM) == cudaSuccess;
    if (!armed) return -1;
    pd_pdl_go(pd_q4x_qsa_row_kernel, dim3(min(pd_lane_blocks(stream, Z::BLOCKS), rows * Z::KVH)),
              dim3((Z::NW + 1u) * 32u), Z::SMEM, (cudaStream_t)stream, a);
    return pd_launch_status();
}
