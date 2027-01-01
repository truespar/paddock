// comm/tp_link.cuh - the collectives of a tensor-parallel rank group: the
// one-shot all-reduce, its two halves by rows, and the all-gather, over
// peer-mapped device memory.
// Textually-included segment of the single pack translation unit; needs
// abi.cuh only.
//
// Shape. Every rank stores its part straight into every peer's receive
// buffer, then polls its OWN memory. PCIe writes are posted, so a push never
// waits for the link's round trip and a poll never crosses it. The proof that
// a unit has arrived travels inside it: 12 payload bytes and the call number
// share one 16-byte store, so there is no flag, no fence.sys (950 cycles over
// PCIe here) and no barrier. Two RTX PRO 6000 Max-Q cards on PCIe 5 x16
// under different host bridges, in a CUDA graph: 12 KB costs 0.65 us over the
// same local work, against 1.65 with a fence and a flag a block
// (bench/p2p_probe.cu). Technique: self-synchronizing transfers, flash-comm
// (Wang, Li, Zhao 2026, arXiv 2611.06634); this implementation is our own.
//
// Same bits on every rank. A sum folds in rank order 0..n-1 whatever order
// the units arrived in, so each rank ends with the same floats - what lets
// every rank run the router's top-k and the sampler for itself and agree.
//
// Two wires. f32 sends three values a unit, exactly: decode, and every row a
// verify has to match. f16 sends six: a prompt walk moves 16.8 MB a sublayer
// at 2048 rows, and keeps its state in f16 between them anyway. Each rank
// rounds its OWN part the same way before it adds, so the bits still agree.
//
// Two forms of a unit. The one above gives a quarter of the link to the proof;
// past PD_TP_FULL_BYTES a peer (the walks of prompts) that costs more than a
// fence, and all 16 bytes are payload: a block sends its units, fences at
// system scope, then stores one flag that holds the call number, and the block
// of the same index over there waits for the flag. Such units live in memory
// of their own: payload where a call number is read could pass for one.
// SM stores move 40-44 GB/s here in any shape (width, order, block count).
//
// The call number lives on the device, so a replayed graph advances it. It is
// one number for the whole link: a launch moves every counter, whatever its
// grid, by having block b own the counters b, b + grid, ... A counter that
// moved only when its block ran would let a unit left by an earlier call of
// another size pass for this one.
//
// Two slots are enough. A rank writes call c + 1 only after it holds every
// peer's call c, and a peer sends c only after its own c - 1 has finished, so
// nobody still reads the slot being written.
//
// The contract: every rank issues the same sequence of calls, with the same
// sizes, on a link, and a link belongs to one stream.
//
// A second way over, for the walks of prompts (slots 1186, 1187): the copy
// engines carry f16 rows, 53 GB/s against the stores' 44 and no SM waiting on
// them, and the engine orders the two GPUs with events. What a rank does
// between the halves of the sum then goes in groups of rows, one computing
// while the next crosses. The two kernels here are the ends of such a copy:
// the wire is the f16 one above, so the bits are too.

#define PD_TP_MAX_RANKS 8u
#define PD_TP_CTRS 512u            // also the widest grid
#define PD_TP_PAYLOAD 3u           // f32 a unit, beside the call number
#define PD_TP_BLOCK_UNITS 256u     // one a thread
#define PD_TP_FULL_BYTES (384u << 10)

extern "C" {
// Mirrored by the engine's TpLinkRaw.
struct PdTpLink {
    // every rank's receive buffer: [slot 2][source rank][units], then the full
    // units, [slot 2][source rank][full + PD_TP_CTRS], a block's flag past them
    void* rx[PD_TP_MAX_RANKS];
    void* ctr;                     // u32[PD_TP_CTRS + 1], this device; the last is "failed"
    void* host;                    // u32[2], mapped host memory: {failed call, stop request}
    uint32_t units;                // numbered units a source has in a slot
    uint32_t rank, ranks;
    uint32_t spin_ms;              // how long a peer may keep us waiting
    uint32_t full;                 // full units a source has in a slot
};
}

struct PdTpUnit { uint32_t a, b, c, call; };

__device__ __forceinline__ void pd_tp_store(uint4* p, uint32_t a, uint32_t b, uint32_t c, uint32_t call) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(call) : "memory");
}
__device__ __forceinline__ PdTpUnit pd_tp_load(const uint4* p) {
    PdTpUnit u;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u.a), "=r"(u.b), "=r"(u.c), "=r"(u.call) : "l"(p) : "memory");
    return u;
}

// Wait for `call` in *p. A peer that died, or a host that asked us to stop,
// must not hang the card: the slow path looks up every ~4M cycles, and a
// failure is sticky, so the rest of a captured graph falls straight through.
__device__ __noinline__ PdTpUnit pd_tp_wait_slow(const uint4* p, uint32_t call, const PdTpLink& l) {
    volatile uint32_t* failed = (volatile uint32_t*)l.ctr + PD_TP_CTRS;
    volatile uint32_t* host = (volatile uint32_t*)l.host;
    PdTpUnit u = pd_tp_load(p);
    if (*failed) return u;
    const long long limit = (long long)l.spin_ms * 2300000ll;
    long long t0 = clock64(), look = t0;
    while (u.call != call) {
        const long long now = clock64();
        if (now - look > 4000000ll) {
            look = now;
            if (*failed) break;
            if (now - t0 > limit || host[1]) { *failed = 1u; host[0] = call; __threadfence_system(); break; }
        }
        u = pd_tp_load(p);
    }
    return u;
}
__device__ __forceinline__ PdTpUnit pd_tp_wait(const uint4* p, uint32_t call, const PdTpLink& l) {
    PdTpUnit u = pd_tp_load(p);
    for (uint32_t i = 0; u.call != call && i < 4096u; ++i) u = pd_tp_load(p);
    return u.call == call ? u : pd_tp_wait_slow(p, call, l);
}

__device__ __forceinline__ uint32_t pd_tp_begin(const PdTpLink& l) {
    return ((volatile uint32_t*)l.ctr)[blockIdx.x] + 1u;
}
__device__ __forceinline__ void pd_tp_end(const PdTpLink& l, uint32_t call) {
    __syncthreads();
    for (uint32_t j = blockIdx.x + gridDim.x * threadIdx.x; j < PD_TP_CTRS; j += gridDim.x * blockDim.x)
        ((volatile uint32_t*)l.ctr)[j] = call;
}
__device__ __forceinline__ uint4* pd_tp_slot(const PdTpLink& l, uint32_t at, uint32_t call, uint32_t from) {
    return (uint4*)l.rx[at] + (size_t)((call & 1u) * l.ranks + from) * l.units;
}

__device__ __forceinline__ uint4* pd_tp_full_slot(const PdTpLink& l, uint32_t at, uint32_t call, uint32_t from) {
    return (uint4*)l.rx[at] + (size_t)2u * l.ranks * l.units +
           (size_t)((call & 1u) * l.ranks + from) * (l.full + PD_TP_CTRS);
}

// A wire: values in f16 or f32, in full units or numbered ones.
template <bool HALF, bool FULL>
struct PdTpWire {
    static constexpr uint32_t WORDS = FULL ? 4u : PD_TP_PAYLOAD, VALS = HALF ? 2u * WORDS : WORDS;

    // the unit at value e of x's n
    static __device__ __forceinline__ void pack(const float* x, uint32_t e, uint32_t n, uint32_t (&w)[4]) {
        w[3] = 0u;
        for (uint32_t k = 0; k < WORDS; ++k) {
            if (HALF) {
                const uint32_t i = e + 2u * k;
                const uint32_t lo = i < n ? __half_as_ushort(__float2half_rn(x[i])) : 0u;
                const uint32_t hi = i + 1u < n ? __half_as_ushort(__float2half_rn(x[i + 1u])) : 0u;
                w[k] = lo | (hi << 16);
            } else {
                w[k] = e + k < n ? __float_as_uint(x[e + k]) : 0u;
            }
        }
    }
    // ... and back: value i of a unit
    static __device__ __forceinline__ float value(const uint32_t (&w)[4], uint32_t i) {
        if (!HALF) return __uint_as_float(w[i]);
        const uint32_t v = w[i >> 1];
        return __half2float(__ushort_as_half((unsigned short)((i & 1u) ? v >> 16 : v & 0xffffu)));
    }
    static __device__ __forceinline__ void send(const PdTpLink& l, uint32_t to, uint32_t call, uint32_t u,
                                                const uint32_t (&w)[4]) {
        if (FULL) pd_tp_store(pd_tp_full_slot(l, to, call, l.rank) + u, w[0], w[1], w[2], w[3]);
        else pd_tp_store(pd_tp_slot(l, to, call, l.rank) + u, w[0], w[1], w[2], call);
    }
    // Between a block's last send and its first take. The barrier puts every
    // thread's units before thread 0's fence, the fence before the flags; the
    // way in is the mirror. Every flag is waited for, a run of none too, so
    // no rank gets two calls ahead.
    static __device__ __forceinline__ void meet(const PdTpLink& l, uint32_t call) {
        if (!FULL) return;
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence_system();
            for (uint32_t p = 0; p < l.ranks; ++p)
                if (p != l.rank) pd_tp_store(pd_tp_full_slot(l, p, call, l.rank) + l.full + blockIdx.x, 0u, 0u, 0u, call);
            for (uint32_t p = 0; p < l.ranks; ++p)
                if (p != l.rank) pd_tp_wait(pd_tp_full_slot(l, l.rank, call, p) + l.full + blockIdx.x, call, l);
            __threadfence_system();
        }
        __syncthreads();
    }
    static __device__ __forceinline__ void take(const PdTpLink& l, uint32_t from, uint32_t call, uint32_t u,
                                                uint32_t (&w)[4]) {
        const PdTpUnit v = FULL ? pd_tp_load(pd_tp_full_slot(l, l.rank, call, from) + u)
                                : pd_tp_wait(pd_tp_slot(l, l.rank, call, from) + u, call, l);
        w[0] = v.a; w[1] = v.b; w[2] = v.c; w[3] = v.call;
    }
    // The unit u of `ranks`, summed in rank order into y; x is this rank's.
    static __device__ __forceinline__ void fold(const PdTpLink& l, uint32_t ranks, uint32_t call, const float* x, float* y,
                                                uint32_t u, uint32_t n) {
        uint32_t own[4];
        pack(x, u * VALS, n, own);
        float sum[VALS];
        for (uint32_t p = 0; p < ranks; ++p) {
            uint32_t w[4] = {own[0], own[1], own[2], own[3]};
            if (p != l.rank) take(l, p, call, u, w);
            // rank 0 starts the sum: adding it to +0.0 would lose a -0.0
            for (uint32_t i = 0; i < VALS; ++i) {
                const float v = value(w, i);
                sum[i] = p ? sum[i] + v : v;
            }
        }
        for (uint32_t i = 0; i < VALS; ++i)
            if (u * VALS + i < n) y[u * VALS + i] = sum[i];
    }
    static __host__ __device__ __forceinline__ uint32_t units(uint32_t n) { return (n + VALS - 1u) / VALS; }
};

// y = x_0 + x_1 + ... + x_{n-1}, folded in rank order. y may be x. RANKS 0
// reads the count off the link; a decode's call of two is 0.1 us faster known.
template <uint32_t RANKS, bool HALF, bool FULL>
__global__ void pd_tp_reduce_kernel(PdTpLink l, const float* x, float* y, uint32_t n) {
    using W = PdTpWire<HALF, FULL>;
    const uint32_t step = gridDim.x * blockDim.x, id = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t units = W::units(n), call = pd_tp_begin(l), R = RANKS ? RANKS : l.ranks;
    for (uint32_t u = id; u < units; u += step) {
        uint32_t w[4];
        W::pack(x, u * W::VALS, n, w);
        for (uint32_t p = 0; p < R; ++p)
            if (p != l.rank) W::send(l, p, call, u, w);
    }
    W::meet(l, call);
    for (uint32_t u = id; u < units; u += step) W::fold(l, R, call, x, y, u, n);
    pd_tp_end(l, call);
}

struct PdTpWidths { uint32_t w[PD_TP_MAX_RANKS]; };

// y [rows, w_0 + w_1 + ...] = the ranks' parts [rows, w_r] side by side.
__global__ void pd_tp_gather_kernel(PdTpLink l, const float* part, float* y, uint32_t rows, PdTpWidths ws) {
    const uint32_t step = gridDim.x * blockDim.x, id = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t call = pd_tp_begin(l), mine = ws.w[l.rank];
    uint32_t total = 0, off = 0;
    for (uint32_t p = 0; p < l.ranks; ++p) { if (p == l.rank) off = total; total += ws.w[p]; }
    const uint32_t n = rows * mine, units = (n + PD_TP_PAYLOAD - 1u) / PD_TP_PAYLOAD;
    for (uint32_t u = id; u < units; u += step) {
        const uint32_t e = u * PD_TP_PAYLOAD;
        float v[PD_TP_PAYLOAD];
        for (uint32_t k = 0; k < PD_TP_PAYLOAD; ++k) {
            const uint32_t i = e + k;
            v[k] = i < n ? part[i] : 0.f;
            if (i < n) y[(size_t)(i / mine) * total + off + i % mine] = v[k];
        }
        for (uint32_t p = 0; p < l.ranks; ++p)
            if (p != l.rank)
                pd_tp_store(pd_tp_slot(l, p, call, l.rank) + u, __float_as_uint(v[0]), __float_as_uint(v[1]),
                            __float_as_uint(v[2]), call);
    }
    off = 0;
    for (uint32_t p = 0; p < l.ranks; off += ws.w[p], ++p) {
        if (p == l.rank) continue;
        const uint32_t wp = ws.w[p], np = rows * wp, up = (np + PD_TP_PAYLOAD - 1u) / PD_TP_PAYLOAD;
        for (uint32_t u = id; u < up; u += step) {
            const PdTpUnit w = pd_tp_wait(pd_tp_slot(l, l.rank, call, p) + u, call, l);
            const uint32_t v[PD_TP_PAYLOAD] = {w.a, w.b, w.c};
            for (uint32_t k = 0; k < PD_TP_PAYLOAD; ++k) {
                const uint32_t i = u * PD_TP_PAYLOAD + k;
                if (i < np) y[(size_t)(i / wp) * total + off + i % wp] = __uint_as_float(v[k]);
            }
        }
    }
    pd_tp_end(l, call);
}

// Where a chunk of each rank's run of a plane lies: `len` values from `at`.
struct PdTpRuns { uint32_t at[PD_TP_MAX_RANKS], len[PD_TP_MAX_RANKS]; };

// The two halves of an all-reduce, for a sum whose consumer works row by row.
// Scatter: y [len_me] = the ranks' x over MY run, summed in rank order. Spread:
// y over every run = that run's rank's part. Together they move the bytes the
// one-shot moves, and what lies between them - a hyper-connection mix, any
// token-wise layer - each rank does for its own rows instead of for all.
template <bool HALF, bool FULL>
__global__ void pd_tp_scatter_kernel(PdTpLink l, const float* x, float* y, PdTpRuns rs) {
    using W = PdTpWire<HALF, FULL>;
    const uint32_t step = gridDim.x * blockDim.x, id = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t call = pd_tp_begin(l);
    for (uint32_t p = 0; p < l.ranks; ++p) {
        if (p == l.rank) continue;
        const uint32_t n = rs.len[p], units = W::units(n);
        for (uint32_t u = id; u < units; u += step) {
            uint32_t w[4];
            W::pack(x + rs.at[p], u * W::VALS, n, w);
            W::send(l, p, call, u, w);
        }
    }
    W::meet(l, call);
    const uint32_t n = rs.len[l.rank], units = W::units(n);
    for (uint32_t u = id; u < units; u += step) W::fold(l, l.ranks, call, x + rs.at[l.rank], y, u, n);
    pd_tp_end(l, call);
}

// The f16 wire rounds a rank's own run as its peers receive it: one plane,
// the same bits on every rank.
template <bool HALF, bool FULL>
__global__ void pd_tp_spread_kernel(PdTpLink l, const float* part, float* y, PdTpRuns rs) {
    using W = PdTpWire<HALF, FULL>;
    const uint32_t step = gridDim.x * blockDim.x, id = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t call = pd_tp_begin(l);
    {
        const uint32_t n = rs.len[l.rank], units = W::units(n);
        for (uint32_t u = id; u < units; u += step) {
            uint32_t w[4];
            W::pack(part, u * W::VALS, n, w);
            for (uint32_t p = 0; p < l.ranks; ++p)
                if (p != l.rank) W::send(l, p, call, u, w);
            for (uint32_t i = 0; i < W::VALS; ++i)
                if (u * W::VALS + i < n) y[rs.at[l.rank] + u * W::VALS + i] = W::value(w, i);
        }
    }
    W::meet(l, call);
    for (uint32_t p = 0; p < l.ranks; ++p) {
        if (p == l.rank) continue;
        const uint32_t n = rs.len[p], units = W::units(n);
        for (uint32_t u = id; u < units; u += step) {
            uint32_t w[4];
            W::take(l, p, call, u, w);
            for (uint32_t i = 0; i < W::VALS; ++i)
                if (u * W::VALS + i < n) y[rs.at[p] + u * W::VALS + i] = W::value(w, i);
        }
    }
    pd_tp_end(l, call);
}

// The grid is a function of the size alone, so unlike ranks still pair up.
static inline uint32_t pd_tp_grid(uint32_t units) {
    const uint32_t g = (units + PD_TP_BLOCK_UNITS - 1u) / PD_TP_BLOCK_UNITS;
    return g < 1u ? 1u : g > PD_TP_CTRS ? PD_TP_CTRS : g;
}
// How n values a peer go: 0 not at all, 1 numbered units, 2 full ones.
static inline int pd_tp_form(const PdTpLink* l, uint32_t n, uint32_t wire, uint32_t* grid) {
    const uint32_t numbered = wire ? PdTpWire<true, false>::units(n) : PdTpWire<false, false>::units(n);
    const uint32_t full = wire ? PdTpWire<true, true>::units(n) : PdTpWire<false, true>::units(n);
    const bool f = full <= l->full && (full * 16u >= PD_TP_FULL_BYTES || numbered > l->units);
    if (wire > 1u || (!f && numbered > l->units)) return 0;
    *grid = pd_tp_grid(f ? full : numbered);
    return f ? 2 : 1;
}
static inline bool pd_tp_link_ok(const PdTpLink* l) {
    return l && l->ctr && l->host && l->ranks >= 2u && l->ranks <= PD_TP_MAX_RANKS && l->rank < l->ranks;
}

// wire: 0 = f32, exact; 1 = f16
PD_EXPORT int pd_tp_reduce_f32(const void* link, const void* x, void* y, uint32_t n, uint32_t wire, void* stream) {
    const PdTpLink* l = (const PdTpLink*)link;
    if (n == 0u) return 0;
    uint32_t g = 0;
    const int form = pd_tp_link_ok(l) ? pd_tp_form(l, n, wire, &g) : 0;
    if (!form) return cudaErrorInvalidValue;
    const float* xf = (const float*)x;
    float* yf = (float*)y;
    const cudaStream_t s = (cudaStream_t)stream;
    if (form == 2) {
        if (wire) pd_tp_reduce_kernel<0u, true, true><<<g, 256, 0, s>>>(*l, xf, yf, n);
        else pd_tp_reduce_kernel<0u, false, true><<<g, 256, 0, s>>>(*l, xf, yf, n);
    } else if (l->ranks == 2u) {
        if (wire) pd_tp_reduce_kernel<2u, true, false><<<g, 256, 0, s>>>(*l, xf, yf, n);
        else pd_tp_reduce_kernel<2u, false, false><<<g, 256, 0, s>>>(*l, xf, yf, n);
    } else {
        if (wire) pd_tp_reduce_kernel<0u, true, false><<<g, 256, 0, s>>>(*l, xf, yf, n);
        else pd_tp_reduce_kernel<0u, false, false><<<g, 256, 0, s>>>(*l, xf, yf, n);
    }
    return cudaGetLastError();
}

PD_EXPORT int pd_tp_gather_f32(const void* link, const void* part, void* y, uint32_t rows,
                               const uint32_t* widths, void* stream) {
    const PdTpLink* l = (const PdTpLink*)link;
    if (rows == 0u) return 0;
    if (!pd_tp_link_ok(l) || !widths) return cudaErrorInvalidValue;
    PdTpWidths ws{};
    uint32_t most = 0;
    for (uint32_t p = 0; p < l->ranks; ++p) {
        ws.w[p] = widths[p];
        if (widths[p] == 0u) return cudaErrorInvalidValue;
        if (widths[p] > most) most = widths[p];
    }
    const uint32_t units = (rows * most + PD_TP_PAYLOAD - 1u) / PD_TP_PAYLOAD;
    if (units > l->units) return cudaErrorInvalidValue;
    pd_tp_gather_kernel<<<pd_tp_grid(units), 256, 0, (cudaStream_t)stream>>>(*l, (const float*)part, (float*)y, rows, ws);
    return cudaGetLastError();
}

// at / len: u32[ranks] each, in values. Slot 1180 scatters, slot 1181 spreads.
static int pd_tp_runs_go(bool scatter, const void* link, const void* x, void* y, const uint32_t* at,
                         const uint32_t* len, uint32_t wire, void* stream) {
    const PdTpLink* l = (const PdTpLink*)link;
    if (!pd_tp_link_ok(l) || !at || !len || x == y) return cudaErrorInvalidValue;
    PdTpRuns rs{};
    uint32_t most = 0;
    for (uint32_t p = 0; p < l->ranks; ++p) {
        rs.at[p] = at[p];
        rs.len[p] = len[p];
        if (len[p] > most) most = len[p];
    }
    if (most == 0u) return 0;
    uint32_t g = 0;
    const int form = pd_tp_form(l, most, wire, &g);
    if (!form) return cudaErrorInvalidValue;
    const float* xf = (const float*)x;
    float* yf = (float*)y;
    const cudaStream_t s = (cudaStream_t)stream;
#define PD_TP_GO(K)                                                                  \
    do {                                                                             \
        if (form == 2) {                                                             \
            if (wire) K<true, true><<<g, 256, 0, s>>>(*l, xf, yf, rs);               \
            else K<false, true><<<g, 256, 0, s>>>(*l, xf, yf, rs);                   \
        } else {                                                                     \
            if (wire) K<true, false><<<g, 256, 0, s>>>(*l, xf, yf, rs);              \
            else K<false, false><<<g, 256, 0, s>>>(*l, xf, yf, rs);                  \
        }                                                                            \
    } while (0)
    if (scatter) PD_TP_GO(pd_tp_scatter_kernel);
    else PD_TP_GO(pd_tp_spread_kernel);
#undef PD_TP_GO
    return cudaGetLastError();
}
PD_EXPORT int pd_tp_scatter_f32(const void* link, const void* x, void* y, const uint32_t* at,
                                const uint32_t* len, uint32_t wire, void* stream) {
    return pd_tp_runs_go(true, link, x, y, at, len, wire, stream);
}
PD_EXPORT int pd_tp_spread_f32(const void* link, const void* part, void* y, const uint32_t* at,
                               const uint32_t* len, uint32_t wire, void* stream) {
    return pd_tp_runs_go(false, link, part, y, at, len, wire, stream);
}

// ---- f16 rows the copy engines brought (slots 1186, 1187) ----
// A thread takes 8 values, so runs start at and count multiples of 8.
#define PD_TP_VEC 8u

struct PdTpSrcs { const __half* p[PD_TP_MAX_RANKS]; };

__device__ __forceinline__ void pd_tp_vec_f16(const __half* p, float (&v)[PD_TP_VEC]) {
    const uint4 r = *(const uint4*)p;
    const uint32_t w[4] = {r.x, r.y, r.z, r.w};
    for (uint32_t i = 0; i < PD_TP_VEC; ++i)
        v[i] = __half2float(__ushort_as_half((unsigned short)(i & 1u ? w[i >> 1] >> 16 : w[i >> 1] & 0xffffu)));
}
// ... and of f32 ones, rounded as a peer receives them
__device__ __forceinline__ void pd_tp_vec_f32(const float* p, float (&v)[PD_TP_VEC]) {
    const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
    const float x[PD_TP_VEC] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    for (uint32_t i = 0; i < PD_TP_VEC; ++i) v[i] = __half2float(__float2half_rn(x[i]));
}
__device__ __forceinline__ void pd_tp_vec_put(float* p, const float (&v)[PD_TP_VEC]) {
    *(float4*)p = make_float4(v[0], v[1], v[2], v[3]);
    *(float4*)(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

__global__ void pd_tp_fold_f16_kernel(PdTpSrcs from, const float* x, float* y, uint32_t rank, uint32_t ranks, uint32_t n) {
    const uint32_t e = (blockIdx.x * blockDim.x + threadIdx.x) * PD_TP_VEC;
    if (e >= n) return;
    float sum[PD_TP_VEC];
    for (uint32_t p = 0; p < ranks; ++p) {
        float v[PD_TP_VEC];
        if (p == rank) pd_tp_vec_f32(x + e, v);
        else pd_tp_vec_f16(from.p[p] + e, v);
        for (uint32_t i = 0; i < PD_TP_VEC; ++i) sum[i] = p ? sum[i] + v[i] : v[i];
    }
    pd_tp_vec_put(y + e, sum);
}

__global__ void pd_tp_land_f16_kernel(PdTpSrcs from, float* y, __nv_bfloat16* y16, PdTpRuns rs, uint32_t ranks) {
    const uint32_t e = (blockIdx.x * blockDim.x + threadIdx.x) * PD_TP_VEC;
    for (uint32_t p = 0; p < ranks; ++p) {
        if (e >= rs.len[p]) continue;
        float v[PD_TP_VEC];
        pd_tp_vec_f16(from.p[p] + e, v);
        if (y) pd_tp_vec_put(y + rs.at[p] + e, v);
        if (!y16) continue;
        uint32_t w[4];
        for (uint32_t i = 0; i < 4u; ++i)
            w[i] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16(v[2u * i])) |
                   (uint32_t)__bfloat16_as_ushort(__float2bfloat16(v[2u * i + 1u])) << 16;
        *(uint4*)(y16 + rs.at[p] + e) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

static inline uint32_t pd_tp_vec_grid(uint32_t n) { return (n + 256u * PD_TP_VEC - 1u) / (256u * PD_TP_VEC); }

PD_EXPORT int pd_tp_fold_f16(const void* const* from, const void* x, void* y, uint32_t rank, uint32_t ranks,
                             uint32_t n, void* stream) {
    if (!from || rank >= ranks || ranks > PD_TP_MAX_RANKS || n % PD_TP_VEC) return cudaErrorInvalidValue;
    if (n == 0u) return 0;
    PdTpSrcs s{};
    for (uint32_t p = 0; p < ranks; ++p) s.p[p] = (const __half*)from[p];
    pd_tp_fold_f16_kernel<<<pd_tp_vec_grid(n), 256, 0, (cudaStream_t)stream>>>(s, (const float*)x, (float*)y, rank, ranks, n);
    return cudaGetLastError();
}

PD_EXPORT int pd_tp_land_f16(const void* const* from, void* y, void* y16, const uint32_t* at, const uint32_t* len,
                             uint32_t ranks, void* stream) {
    if (!from || !at || !len || ranks > PD_TP_MAX_RANKS) return cudaErrorInvalidValue;
    PdTpSrcs s{};
    PdTpRuns rs{};
    uint32_t most = 0;
    for (uint32_t p = 0; p < ranks; ++p) {
        if ((at[p] | len[p]) % PD_TP_VEC) return cudaErrorInvalidValue;
        s.p[p] = (const __half*)from[p];
        rs.at[p] = at[p];
        rs.len[p] = len[p];
        if (len[p] > most) most = len[p];
    }
    if (most == 0u) return 0;
    pd_tp_land_f16_kernel<<<pd_tp_vec_grid(most), 256, 0, (cudaStream_t)stream>>>(s, (float*)y, (__nv_bfloat16*)y16, rs, ranks);
    return cudaGetLastError();
}
