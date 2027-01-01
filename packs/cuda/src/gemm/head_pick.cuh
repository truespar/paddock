// gemm/head_pick.cuh - the best tokens of a walk's rows without their logits
// (slots 1227 and 1228).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after gemm/nvf4_stream.cuh (PdNvsBlock's rows and products,
// PdStream).
//
// The output head is the widest plane of a decode walk: Qwen4's is 248320 rows
// of 2048, 524 MB in B8 and 286 in NVFP4, and all a sampler takes of a row of
// logits is its few best. Two launches:
//
//   the screen   reads a copy of the head in two bits a weight, 160 MB, and
//                leaves a byte an id and row: where the id stands above the
//                mean output, in eighths of a logit. The copy holds each output
//                less the mean one, so a row needs no zero of its own.
//   the reading  takes of each row the ids whose byte is within a margin of the
//                best one's, 64 at least and 1024 at most, computes their
//                logits off the head itself in the sums of slot 1216 (the same
//                bits), and leaves the 64 best of those in pd_topk_rows' order:
//                its list, unless an id the copy puts lower belongs in it. A
//                row that would need more, or ids under LOW, is one the copy
//                cannot tell: it says so, and nothing is trimmed.
//
// The margin is what the copy's error asks for: a measured rate, not a bound
// (forward/spec.rs, COPY_SCREEN_ERROR). What a row gets depends on no row
// beside it and not on how many there are.
//
// The copy is a run of tasks of 32 outputs: their scales (f32), then for every
// 256 columns the codes of the first 16 outputs, 64 B each, with their blocks'
// scales, 16 B each, and those of the other 16. A code c stands for 2c - 3, a
// block of 16 columns has a scale of 1 to 42, and their product is the s8 the
// tensor cores take. A block's 16 codes are in the order that two masks take
// apart (PdHp::at).

struct PdHp {
    // warps that work; one more brings the words
    static constexpr uint32_t BLOCKS = 48u, NW = 7u, NTH = (NW + 1u) * 32u;
    // a launch's rows; the head's columns
    static constexpr uint32_t MAXR = 32u, NIN = 2048u;
    // a unit's columns; a tile's outputs, a task's
    static constexpr uint32_t COLS = 256u, TR = 16u, NOUT = 2u * TR;
    // an output's bytes of a unit: codes, scales
    static constexpr uint32_t CB = COLS / 4u, SB = COLS / 16u;
    static constexpr uint32_t UB = TR * (CB + SB), PB = 2u * UB, HB = NOUT * 4u, UNITS = NIN / COLS;
    // a task's bytes: 161 lines
    static constexpr uint32_t TASK = HB + UNITS * PB;
    // units on their way; their places; tasks whose scales are there
    static constexpr uint32_t WIN = 7u, MAXP = 16u, RING = 4u;
    // a logit's steps of a byte; two steps a bin
    static constexpr uint32_t STEPS = 8u, BINS = 128u;
    // ids read of a row; those given back
    static constexpr uint32_t LEAST = 64u, MOST = 1024u, HEAD = 64u;
    // neighbouring ids a reading block takes; its threads
    static constexpr uint32_t PIECE = 64u, NR = 256u;
    static constexpr uint32_t MARGIN = 8u * STEPS / 2u;  // in bins
    // what the byte 1 stands for: less is not kept apart. The 1024th of a row's
    // ids is hardly ever that low
    static constexpr float LOW = 2.5f;
    // the output a row's i-th byte is of
    __host__ __device__ static constexpr uint32_t id(uint32_t i) {
        return (i & ~31u) | (i >> 2 & 7u) | (i & 3u) << 3;
    }
    // the place of a block's i-th column among its codes
    __host__ __device__ static constexpr uint32_t at(uint32_t i) {
        return (i & 8u) | (i & 3u) << 1 | (i >> 2 & 1u);
    }

    // The room, in words: the tickets, two words a row, the rows' bins, their
    // ids, their bytes
    static constexpr uint32_t LINE = 32u, GOT = 2u * LINE, BIN0 = GOT + 2u * MAXR,
                              LIST = BIN0 + MAXR * BINS;
    static constexpr uint32_t CODE = LIST + MAXR * MOST * 2u;
    __host__ __device__ static constexpr unsigned long long room(uint32_t vocab) {
        return CODE * 4ull + (unsigned long long)MAXR * vocab;
    }
};

struct PdHpScreen {
    const uint8_t* image;
    const float* x;  // [n][NIN]
    uint8_t* code;   // [n][vocab]
    // [n][BINS]; the tickets, and a line on the blocks that have left
    uint32_t *bins, *next;
    uint32_t n, vocab, places;
    // shared memory: the tasks' scales, the block's bins, the words (the rows
    // are first)
    uint32_t at_z, at_h, at_w;
};
struct PdHpFlags {
    volatile uint32_t landed, posted, ends, rows, asked;
    volatile uint32_t done[PdHp::MAXP];  // a place's last used unit, from 1
};
struct PdHpRead {
    const uint8_t *data, *scale;  // the head
    float by;
    const float* x;
    const uint8_t* code;
    uint32_t *bins, *got;      // [n][BINS]; [n][2]: the ids listed, the blocks done
    unsigned long long* list;  // [n][MOST]
    uint32_t* out;             // [n][HEAD][2]: id, the logit's bits
    uint32_t n, vocab;
    uint8_t margin[PdHp::MAXR];  // in bins
};

#if PD_GB10_OK
__device__ __forceinline__ void pd_hp_mma(int d[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                          uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// A block's 16 weights as bytes, four registers of four columns: the four there
// are, -3s, -s, s and 3s, and a choice for each.
__device__ __forceinline__ void pd_hp_left(uint32_t w, uint32_t s, uint32_t a[4]) {
    const uint32_t v = s * 0x0300FEFDu + 0x00010100u, e = w & 0x33333333u, o = w >> 2 & 0x33333333u;
    a[0] = __byte_perm(v, v, e), a[1] = __byte_perm(v, v, o), a[2] = __byte_perm(v, v, e >> 16),
    a[3] = __byte_perm(v, v, o >> 16);
}

template <uint32_t NG>
struct PdHpBlock {
    using Z = PdHp;
    const PdHpScreen& a;
    PdHpFlags& f;
    uint32_t* const rec;  // [8] the tasks
    float* const mul;     // [n] a row's scale, in steps of a byte
    unsigned char* const sm;
    const uint32_t lane, g, t, tasks;
    __device__ __forceinline__ PdHpBlock(const PdHpScreen& a, PdHpFlags& f, uint32_t* rec,
                                         float* mul, unsigned char* sm)
        : a(a), f(f), rec(rec), mul(mul), sm(sm), lane(threadIdx.x & 31u), g(lane >> 2),
          t(lane & 3u), tasks(a.vocab / Z::NOUT) {}
    static __device__ __forceinline__ uint32_t spread(uint32_t v) {
        return __shfl_sync(0xffffffffu, v, 0);
    }

    // the warp that brings the words, a task's units one after the other
    __device__ __forceinline__ bool free(uint32_t at, uint32_t want) const {
        return spread(f.done[at]) == want;
    }
    template <int K>
    __device__ __forceinline__ void until(PdStream& st, uint32_t at, uint32_t want) const {
        st.template all_but<K>();
        if constexpr (K > 0) {
            if (!free(at, want)) until<K - 1>(st, at, want);
        } else {
            while (!free(at, want)) {}
        }
    }
    __device__ __forceinline__ void bring() const {
        constexpr int W = (int)Z::WIN - 1;
        PdStream st(&f.landed);
        // nobody reads these lines again: the rows' bytes are to stay instead
        const uint64_t first = pd_l2_drop();
        uint32_t task = blockIdx.x, next = task + gridDim.x, j = 0u;
        // (the answer waits behind the words on their way)
        uint32_t ask = lane == 0u ? atomicAdd(a.next, 1u) : 0u;
        for (; task < tasks; ++j) {
            if (lane == 0u) rec[j % 8u] = task;
            __syncwarp();
            asm volatile("" ::: "memory");
            if (lane == 0u) f.posted = j + 1u;
            const uint8_t* const from = a.image + (size_t)task * Z::TASK + lane * 16u;
            #pragma unroll 1
            for (uint32_t u = 0; u < Z::UNITS; ++u) {
                const uint32_t at = st.asked % a.places,
                               want = st.asked < a.places ? 0u : st.asked - a.places + 1u;
                if (!free(at, want)) until<W>(st, at, want);
                __syncwarp();
                if (u == 0u && lane < Z::HB / 16u)
                    pd_nvs_copy(sm + a.at_z + j % Z::RING * Z::HB + lane * 16u, from);
                #pragma unroll
                for (uint32_t h = 0; h < Z::PB; h += 512u)
                    pd_f16_cpa16_l2(sm + a.at_w + at * Z::PB + h + lane * 16u,
                                    from + Z::HB + u * Z::PB + h, true, first);
                pd_f16_cpa_commit();
                ++st.asked;
                st.template all_but<W>();
            }
            task = next, next = spread(ask) + 2u * gridDim.x;
            if (lane == 0u) ask = atomicAdd(a.next, 1u);
        }
        // (its last ticket is back before it says that it has left)
        if (lane == 0u) f.ends = j, f.asked = ask;
        // the launch before is over and all of this one's words are asked for:
        // the next may come up beside it
        while (f.rows == 0u) {}
        PD_PDL_RELEASE();
        st.template all_but<0>();
        if (lane == 0u && atomicAdd(a.next + Z::LINE, 1u) == gridDim.x - 1u)
            a.next[0] = 0u, a.next[Z::LINE] = 0u;
    }

    // rows w, w + NW .. in s8 over a scale each, in the order of a lane's right
    // sides: the warps of a product take 64 bytes side by side
    __device__ __forceinline__ void rows(uint32_t w) const {
        PD_PDL_ARM_WAIT();
        #pragma unroll 1
        for (uint32_t r = w; r < a.n; r += Z::NW) {
            const float* const x = a.x + (size_t)r * Z::NIN + lane * 64u;
            float4 v[16];
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) v[i] = pd_nvs_load4(x + i * 4u);
            float m = 1.17549435e-38f;
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i)
                m = fmaxf(fmaxf(m, fmaxf(fabsf(v[i].x), fabsf(v[i].y))),
                          fmaxf(fabsf(v[i].z), fabsf(v[i].w)));
            #pragma unroll
            for (uint32_t o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float up = 127.0f / m;
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                uint32_t q[4];
                #pragma unroll
                for (uint32_t k = 0; k < 4u; ++k) {
                    const float4 p = v[i * 4u + k];
                    const uint32_t lo = __byte_perm(__float2int_rn(p.x * up),
                                                    __float2int_rn(p.y * up), 0x0040u),
                                   hi = __byte_perm(__float2int_rn(p.z * up),
                                                    __float2int_rn(p.w * up), 0x0040u);
                    q[k] = __byte_perm(lo, hi, 0x5410u);
                }
                *reinterpret_cast<uint4*>(sm + ((g * 4u + i) * a.n + r) * 64u + t * 16u) =
                    make_uint4(q[0], q[1], q[2], q[3]);
            }
            if (lane == 0u) mul[r] = m / 127.0f * (float)Z::STEPS;
        }
        asm volatile("" ::: "memory");
        __syncwarp();
        if (lane == 0u) atomicAdd(const_cast<uint32_t*>(&f.rows), 1u);
    }

    // the warps that work: the block's tasks w, w + NW ..
    __device__ __forceinline__ void work(uint32_t w) const {
        rows(w);
        while (f.rows < Z::NW) {}
        __syncwarp();
        #pragma unroll 1
        for (uint32_t j = w;; j += Z::NW) {
            bool some = true;
            while (f.posted <= j)
                if (f.ends <= j) {
                    some = f.posted > j;
                    break;
                }
            if (!__any_sync(0xffffffffu, some)) break;
            __syncwarp();
            int acc[2][NG][4];
            #pragma unroll
            for (uint32_t q = 0; q < NG * 8u; ++q) acc[q / 4u / NG][q / 4u % NG][q % 4u] = 0;
            #pragma unroll 1
            for (uint32_t u = 0; u < Z::UNITS; ++u) {
                const uint32_t unit = j * Z::UNITS + u, at = unit % a.places;
                while (f.landed <= unit) {}
                __syncwarp();
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h)
                    products(sm + a.at_w + at * Z::PB + h * Z::UB, u, acc[h]);
                if (u == Z::UNITS - 1u)
                    land(rec[j % 8u],
                         reinterpret_cast<const float*>(sm + a.at_z + j % Z::RING * Z::HB), acc);
                __syncwarp();
                if (lane == 0u) f.done[at] = unit + 1u;
            }
        }
    }
    __device__ __forceinline__ void products(const unsigned char* p, uint32_t u,
                                             int (&acc)[NG][4]) const {
        const uint4 c0 = *reinterpret_cast<const uint4*>(p + g * Z::CB + t * 16u),
                    c1 = *reinterpret_cast<const uint4*>(p + (g + 8u) * Z::CB + t * 16u);
        const unsigned char* const z = p + Z::TR * Z::CB;
        const uint32_t s0 = *reinterpret_cast<const uint32_t*>(z + g * Z::SB + t * 4u),
                       s1 = *reinterpret_cast<const uint32_t*>(z + (g + 8u) * Z::SB + t * 4u);
        const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w}, w1[4] = {c1.x, c1.y, c1.z, c1.w};
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            uint32_t lo[4], hi[4];
            pd_hp_left(w0[i], s0 >> i * 8u & 0xFFu, lo);
            pd_hp_left(w1[i], s1 >> i * 8u & 0xFFu, hi);
            #pragma unroll
            for (uint32_t q = 0; q < NG; ++q) {
                const uint4 b = *reinterpret_cast<const uint4*>(
                    sm + ((u * 4u + i) * a.n + min(q * 8u + g, a.n - 1u)) * 64u + t * 16u);
                pd_hp_mma(acc[q], lo[0], hi[0], lo[1], hi[1], b.x, b.y);
                pd_hp_mma(acc[q], lo[2], hi[2], lo[3], hi[3], b.z, b.w);
            }
        }
    }
    // A task's bytes, and the bins that count them. A row's 32 go out as eight
    // lanes have them, four apiece (PdHp::id): whole sectors of the L2, never
    // a part of one
    __device__ __forceinline__ void land(uint32_t task, const float* by,
                                         const int (&acc)[2][NG][4]) const {
        #pragma unroll
        for (uint32_t q = 0; q < NG * 2u; ++q) {
            const uint32_t r = q / 2u * 8u + t * 2u + q % 2u;
            if (r >= a.n) break;
            const float m = mul[r];
            uint32_t* const bin = reinterpret_cast<uint32_t*>(sm + a.at_h) + r * (Z::BINS / 2u);
            uint32_t four = 0u;
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                const float y =
                    fmaf((float)acc[k / 2u][q / 2u][k % 2u * 2u + q % 2u] * by[g + k * 8u], m,
                         1.0f - Z::LOW * (float)Z::STEPS);
                const uint32_t c = min((uint32_t)max(__float2int_rz(y), 0), 255u);
                four |= c << k * 8u;
                if (c >= 2u) atomicAdd(bin + (c >> 2), 1u << (c >> 1 & 1u) * 16u);
            }
            *reinterpret_cast<uint32_t*>(a.code + (size_t)r * a.vocab + task * Z::NOUT + g * 4u) =
                four;
        }
    }
};
#endif  // PD_GB10_OK

template <uint32_t NG>
__global__ void __launch_bounds__(PdHp::NTH, 1) pd_head_screen2_kernel(const PdHpScreen a) {
#if PD_GB10_OK
    using Z = PdHp;
    extern __shared__ __align__(128) unsigned char pd_hp_sm[];
    __shared__ PdHpFlags flags;
    __shared__ uint32_t rec[8];
    __shared__ float mul[Z::MAXR];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t* const bin = reinterpret_cast<uint32_t*>(pd_hp_sm + a.at_h);
    if (tid < sizeof(PdHpFlags) / 4u)
        reinterpret_cast<volatile uint32_t*>(&flags)[tid] = tid == 2u ? ~0u : 0u;
    for (uint32_t i = tid; i < a.n * (Z::BINS / 2u); i += Z::NTH) bin[i] = 0u;
    __syncthreads();
    const PdHpBlock<NG> k(a, flags, rec, mul, pd_hp_sm);
    if (warp == Z::NW) k.bring();
    else k.work(warp);
    __syncthreads();
    // the block's counts beside the others'
    for (uint32_t r = warp; r < a.n; r += Z::NTH / 32u) {
        const uint2 v = reinterpret_cast<const uint2*>(bin + r * (Z::BINS / 2u))[lane];
        const uint32_t c[4] = {v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16};
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            if (c[i] != 0u)
                asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(a.bins + r * Z::BINS +
                                                                              lane * 4u + i),
                             "r"(c[i])
                             : "memory");
    }
#else
    (void)a;
#endif
}

#if PD_GB10_OK
// The least bin of a row that is read: every warp of the block works it out,
// off the row's counts. BINS: the row cannot be told, because fewer than LEAST
// of its ids are over LOW, or what has to be read does not fit: more than MOST
// ids within the margin or in and above the bin of the LEAST-th, or a margin
// that reaches into bin 0, whose ids are not counted. A cut never trims what
// the margin asked for.
__device__ __forceinline__ uint32_t pd_hp_cut(const uint32_t* bins, uint32_t margin) {
    using Z = PdHp;
    const uint32_t lane = threadIdx.x & 31u;
    const uint4 v = reinterpret_cast<const uint4*>(bins)[lane];
    const uint32_t c[4] = {v.x, v.y, v.z, v.w};
    const uint32_t own = v.x + v.y + v.z + v.w;
    uint32_t sum = own;  // of this lane and those above
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_down_sync(0xffffffffu, sum, d);
        if (lane + d < 32u) sum += o;
    }
    uint32_t over = sum - own, best = 0u, want = 0u, fit = Z::BINS;
    #pragma unroll
    for (uint32_t i = 4u; i-- > 0u;) {
        const uint32_t b = lane * 4u + i;
        over += c[i];
        if (c[i] != 0u) best = max(best, b);
        if (over >= Z::LEAST) want = max(want, b);
        if (over <= Z::MOST) fit = b;
    }
    #pragma unroll
    for (uint32_t d = 16u; d > 0u; d >>= 1) {
        best = max(best, __shfl_xor_sync(0xffffffffu, best, d));
        want = max(want, __shfl_xor_sync(0xffffffffu, want, d));
        fit = min(fit, __shfl_xor_sync(0xffffffffu, fit, d));
    }
    // the bins in and above `fit` hold MOST ids at most; `want == 0`: fewer
    // than LEAST over LOW
    const uint32_t cut = min(want, best > margin ? best - margin : 0u);
    return cut == 0u || cut < fit ? Z::BINS : cut;
}
// keys, best first; 0 is behind them all
__device__ __forceinline__ void pd_hp_sort(unsigned long long* k, uint32_t len) {
    #pragma unroll 1
    for (uint32_t size = 2u; size <= len; size <<= 1)
        #pragma unroll 1
        for (uint32_t j = size >> 1; j > 0u; j >>= 1) {
            // the i-th pair: those whose bit j is clear
            #pragma unroll 1
            for (uint32_t i = threadIdx.x; i < len / 2u; i += PdHp::NR) {
                const uint32_t lo = (i & ~(j - 1u)) << 1 | (i & (j - 1u)), hi = lo | j;
                const unsigned long long x = k[lo], y = k[hi];
                if ((lo & size) == 0u ? x < y : x > y) k[lo] = y, k[hi] = x;
            }
            __syncthreads();
        }
}
#endif

// Block (s, r): what the s-th of a row's blocks finds of it, every gridDim.x-th
// piece of its bytes. Each leaves the logits of its ids in the row's list, and
// the last of them puts the list in order.
template <class W>
__global__ void __launch_bounds__(PdHp::NR, 2) pd_head_read_kernel(const PdHpRead a) {
#if PD_GB10_OK
    using Z = PdHp;
    // a part of K, its units: the sums of slot 1216 are of two
    constexpr uint32_t KP = PdNvs::KP, UN = KP / W::SP;
    __shared__ __align__(16) unsigned char sm[2u * KP * 2u];
    __shared__ float ex[2];
    __shared__ PdNvsFlags flags;
    __shared__ uint32_t ids[Z::MOST];
    __shared__ unsigned long long keys[Z::MOST];
    __shared__ uint32_t many, at;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2,
                   t = lane & 3u, row = blockIdx.y;
    const PdNvsArgs r = {{a.data, nullptr, nullptr},
                         {a.scale, nullptr, nullptr},
                         {nullptr, nullptr, nullptr},
                         {a.by, 0.f, 0.f},
                         {0u, 0u, 0u, 0u},
                         a.x + (size_t)row * Z::NIN,
                         Z::NIN,
                         1u,
                         1u,
                         2u,
                         KP,
                         0u,
                         0u,
                         0u,
                         nullptr,
                         nullptr,
                         nullptr};
    const PdNvsBlock<1, W> part0(r, 0u, flags, nullptr, ex, sm),
        part1(r, 1u, flags, nullptr, ex + 1, sm + KP * 2u);
    if (tid == 0u) many = 0u, flags.rows = 0u;
    __syncthreads();
    if (warp == 0u) part0.bring_rows(0u);
    if (warp == 1u) part1.bring_rows(0u);
    PD_PDL_ARM_WAIT();
    PD_PDL_RELEASE();
    const uint32_t cut = pd_hp_cut(a.bins + row * Z::BINS, a.margin[row]);
    if (cut < Z::BINS) {
        // its pieces, 16 ids a thread, four of them at once
        const uint32_t least = cut * 2u * 0x01010101u;
        const uint8_t* const code = a.code + (size_t)row * a.vocab;
        #pragma unroll 1
        for (uint32_t i = tid; (i >> 2) * gridDim.x * Z::PIECE < a.vocab; i += 4u * Z::NR) {
            uint32_t id[4];
            uint4 v[4];
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t n = i + k * Z::NR;
                id[k] = ((n >> 2) * gridDim.x + blockIdx.x) * Z::PIECE + (n & 3u) * 16u;
                v[k] = make_uint4(0u, 0u, 0u, 0u);
                if (id[k] < a.vocab) v[k] = *reinterpret_cast<const uint4*>(code + id[k]);
            }
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    for (uint32_t m = __vcmpgeu4(w[j], least) & 0x80808080u; m != 0u; m &= m - 1u)
                        ids[atomicAdd(&many, 1u)] =
                            Z::id(id[k] + j * 4u + ((__ffs((int)m) - 1) >> 3));
            }
        }
    }
    __syncthreads();
    const uint32_t m = many;
    uint32_t place = 0u;
    if (tid == 0u && m != 0u) place = atomicAdd(a.got + row * 2u, m);
    // 16 ids a warp, whatever ids: a tile of slot 1216's
    #pragma unroll 1
    for (uint32_t i0 = warp * 16u; i0 < m; i0 += Z::NR / 2u) {
        const uint32_t i[2] = {i0 + g, i0 + g + 8u},
                       id[2] = {ids[min(i[0], m - 1u)], ids[min(i[1], m - 1u)]};
        float v[2][2];
        #pragma unroll
        for (uint32_t s = 0; s < 2u; ++s) {
            float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (uint32_t u0 = 0; u0 < UN; u0 += 4u) {
                uint4 w[4][2][2];
                uint32_t sc[4][2][2];
                #pragma unroll
                for (uint32_t e = 0; e < 16u; ++e) {
                    const uint32_t u = e >> 2, c = e >> 1 & 1u, h = e & 1u;
                    w[u][c][h] = *reinterpret_cast<const uint4*>(
                        a.data + (size_t)id[h] * W::words(Z::NIN) + s * W::words(KP) +
                        (u0 + u) * 128u + (c * 4u + t) * 16u);
                    sc[u][c][h] = W::scale(a.scale + (size_t)id[h] * W::scales(Z::NIN) +
                                               s * W::scales(KP) + (u0 + u) * W::SB,
                                           c * 4u + t);
                }
                #pragma unroll
                for (uint32_t e = 0; e < 8u; ++e)
                    (s == 0u ? part0 : part1)
                        .pairs(w[e >> 1][e & 1u], sc[e >> 1][e & 1u], u0 + (e >> 1), e & 1u, acc);
            }
            v[s][0] = acc[0][0] * ex[s], v[s][1] = acc[0][2] * ex[s];
        }
        #pragma unroll
        for (uint32_t h = 0; h < 2u; ++h)
            if (t == 0u && i[h] < m)
                keys[i[h]] = (unsigned long long)pd_okey((v[0][h] + v[1][h]) * a.by) << 32 |
                             (uint32_t)~id[h];
    }
    if (tid == 0u) at = place;
    __syncthreads();
    unsigned long long* const list = a.list + (size_t)row * Z::MOST;
    for (uint32_t i = tid; i < m; i += Z::NR) list[at + i] = keys[i];
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        many = atomicAdd(a.got + row * 2u + 1u, 1u) == gridDim.x - 1u ? 1u : 0u;
        __threadfence();
        uint32_t v;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                     : "=r"(v)
                     : "l"(a.got + row * 2u)
                     : "memory");
        at = v;
    }
    __syncthreads();
    if (many == 0u) return;
    // the row's last block: the list in order, and the row's counts as they
    // were
    const uint32_t have = at;
    uint32_t len = Z::HEAD;
    while (len < have) len <<= 1;
    for (uint32_t i = tid; i < len; i += Z::NR) keys[i] = i < have ? list[i] : 0ull;
    __syncthreads();
    pd_hp_sort(keys, len);
    uint32_t* const out = a.out + (size_t)row * (2u * Z::HEAD);
    if (tid < Z::HEAD) {
        const uint32_t k = (uint32_t)(keys[tid] >> 32);
        out[tid * 2u] = tid < have ? ~(uint32_t)keys[tid] : 0xFFFFFFFFu;
        out[tid * 2u + 1u] =
            tid < have ? k ^ (k & 0x80000000u ? 0x80000000u : 0xFFFFFFFFu) : 0xFF800000u;
    }
    if (tid < Z::BINS) a.bins[row * Z::BINS + tid] = 0u;
    if (tid < 2u) a.got[row * 2u + tid] = 0u;
#else
    (void)a;
#endif
}

#ifdef PD_BS_HOST
template <uint32_t NG>
static void pd_head_screen2_go(const PdHpScreen& a, uint32_t smem, cudaStream_t st) {
    static const bool armed =
        cudaFuncSetAttribute((const void*)pd_head_screen2_kernel<NG>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 100000) == cudaSuccess;
    (void)armed;
    pd_pdl_go(pd_head_screen2_kernel<NG>,
              dim3(min(pd_lane_blocks(st, PdHp::BLOCKS), a.vocab / PdHp::NOUT)), dim3(PdHp::NTH),
              smem, st, a);
}
#endif

// 1227: the bytes of the room that slot 1228 works in over heads of up to
// `vocab` outputs of `in_dim` columns; 0 where the launch is not offered.
PD_EXPORT unsigned long long pd_head_pick_room(uint32_t in_dim, uint32_t vocab) {
#ifdef PD_BS_HOST
    return in_dim == PdHp::NIN && vocab % PdHp::PIECE == 0u && vocab >= 4096u && pd_pdl_gb10()
               ? PdHp::room(vocab)
               : 0ull;
#else
    (void)in_dim;
    (void)vocab;
    return 0ull;
#endif
}

// 1228: the 64 best of rows x [n][in] over the first `vocab` outputs of a head
// of NVFP4 (bits 4) or B8 (bits 8; data, scale and f as slot 1216's), n up to
// 32: out[n][64][2], each an id and its logit's bits, best first, ids up among
// equals, of the ids read: those the copy puts within the margin of the row's
// best, 64 at least. That is pd_topk_rows' list unless an id the copy puts
// lower belongs in it. 0xFFFFFFFF and -inf throughout a row that the screen
// cannot tell (pd_hp_cut; the caller reads that one whole). image: the head's
// copy in two bits (above). margin[n], or null for 8: how many logits below a
// row's best an id can lie by the copy and be read. room: slot 1227's bytes,
// zero at first, then one stream's. -1: declined.
PD_EXPORT int pd_head_pick(const void* image, const void* data, const void* scale, float f,
                           uint32_t bits, const void* x, uint32_t in_dim, uint32_t vocab,
                           uint32_t n, const uint8_t* margin, void* out, void* room, void* stream) {
#ifdef PD_BS_HOST
    using Z = PdHp;
    if (n > Z::MAXR || (bits != 4u && bits != 8u) || image == nullptr || room == nullptr ||
        pd_head_pick_room(in_dim, vocab) == 0ull)
        return -1;
    if (n == 0u) return 0;
    const cudaStream_t st = (cudaStream_t)stream;
    uint32_t* const w = (uint32_t*)room;
    PdHpScreen s = {
        (const uint8_t*)image, (const float*)x, (uint8_t*)(w + Z::CODE), w + Z::BIN0, w, n, vocab};
    s.at_z = n * Z::NIN, s.at_h = s.at_z + Z::RING * Z::HB, s.at_w = s.at_h + n * Z::BINS * 2u;
    s.places = min(Z::MAXP, (97u * 1024u - s.at_w) / Z::PB);
    const uint32_t smem = s.at_w + s.places * Z::PB;
    switch ((n + 7u) / 8u) {
        case 1u:
            pd_head_screen2_go<1u>(s, smem, st);
            break;
        case 2u:
            pd_head_screen2_go<2u>(s, smem, st);
            break;
        case 3u:
            pd_head_screen2_go<3u>(s, smem, st);
            break;
        default:
            pd_head_screen2_go<4u>(s, smem, st);
            break;
    }
    PdHpRead r = {(const uint8_t*)data,
                  (const uint8_t*)scale,
                  f * (bits == 4u ? PdNvsW4::GLOBAL : PdNvsW8::GLOBAL),
                  (const float*)x,
                  s.code,
                  s.bins,
                  w + Z::GOT,
                  (unsigned long long*)(w + Z::LIST),
                  (uint32_t*)out,
                  n,
                  vocab};
    for (uint32_t i = 0; i < n; ++i)
        r.margin[i] = (uint8_t)(margin == nullptr ? Z::MARGIN
                                                  : min(margin[i] * (Z::STEPS / 2u), Z::BINS - 1u));
    const dim3 grid(n <= 12u ? 16u : 8u, n);
    if (bits == 4u) pd_pdl_go(pd_head_read_kernel<PdNvsW4>, grid, dim3(Z::NR), 0u, st, r);
    else pd_pdl_go(pd_head_read_kernel<PdNvsW8>, grid, dim3(Z::NR), 0u, st, r);
    return pd_launch_status();
#else
    (void)image;
    (void)data;
    (void)scale;
    (void)f;
    (void)bits;
    (void)x;
    (void)in_dim;
    (void)vocab;
    (void)n;
    (void)margin;
    (void)out;
    (void)room;
    (void)stream;
    return -1;
#endif
}
