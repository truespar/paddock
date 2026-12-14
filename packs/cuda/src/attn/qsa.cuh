// QSA - the sparse attention of Qwen3.8-Flash-Next (qwen4_exp), part 1: the
// indexer's query and its compressed key cache.
//
// Per attention layer an indexer projects the layer's input to 4 query heads
// and 1 raw key of 128 each. Keys are pooled 4 tokens at a time: when the
// 4th token of block b = [4b, 4b+3] lands,
//     k_b = RoPE(k_norm(bf16(mean_f32(raw_k[4b..4b+3]))), pos = 4b)
// and a query at position i scores its floor((i+1)/4) complete blocks with
// sum_h relu(q_h . k_b), keeps the top 512 plus the tail (i+1) mod 4 tokens,
// and attends to those only. Semantics: HF transformers
// `modular_qwen4_exp.py` L368-475 (4b28d51d0d); the cache shape - compressed
// rows only, on the main page geometry, with a small ring of raw keys - is
// the one vLLM and SGLang serve (studied, not copied). The plan is the
// Flash-Next QSA design note.
//
// Rounding follows the reference where it is cheap to: raw keys and the
// pooled mean are bf16 values (the reference projects in bf16), the norm runs
// in f32 and its output is rounded to bf16, the stored key is bf16. The RoPE
// between runs in f32 through pd_mrope - the same launch the main attention
// rotates with, so both sides of every score share one rotary.
//
// Everything here takes a FIXED grid of all rows (CUDA-graph capture: which
// rows complete a block changes every tick, the launch shape must not).
// Rows of one slot inside a launch are contiguous and consecutive in position
// (a prompt run, a verify chunk, or a lone decode row) - the contract every
// walk of this lane already keeps.

static __device__ __forceinline__ float pd_qsa_bf16r(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Block-wide sum over blockDim.x (a multiple of 32, <= 1024) threads.
static __device__ __forceinline__ float pd_qsa_block_sum(float v, float* ws) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    float t = 0.0f;
    if (threadIdx.x == 0) {
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t i = 0; i < nw; ++i) t += ws[i];
        ws[32] = t;
    }
    __syncthreads();
    return ws[32];
}

// ---------------------------------------------------------------- query
//
// The indexer query, normalized: row r's q heads sit at src[r*ld + h*hd ..]
// (the fused q|k projection row), dst is [rows, heads, hd] contiguous for the
// pd_mrope that follows. Per head: f32 RMS, (1+w) in the FMA form every
// (1+w) norm of this family uses, rounded to bf16 (the reference's q is a
// bf16 tensor from here on). One CTA per (row, head), one thread per dim.
__global__ void pd_q4x_idx_q_kernel(const float* __restrict__ src,
                                    const float* __restrict__ w,
                                    float* __restrict__ dst, uint32_t heads,
                                    uint32_t hd, uint32_t ld, float eps) {
    __shared__ float ws[33];
    const uint32_t r = blockIdx.x / heads, h = blockIdx.x % heads, i = threadIdx.x;
    const float v = src[(size_t)r * ld + (size_t)h * hd + i];
    const float ss = pd_qsa_block_sum(v * v, ws);
    const float inv = 1.0f / sqrtf(ss / (float)hd + eps);
    const float xn = v * inv;
    dst[((size_t)r * heads + h) * hd + i] = pd_qsa_bf16r(xn + xn * w[i]);
}

PD_EXPORT
int pd_q4x_idx_q(const void* src, const void* w, void* dst, uint32_t rows,
                 uint32_t heads, uint32_t hd, uint32_t ld, float eps, void* stream) {
    if (rows == 0 || heads == 0) return 0;
    if (hd == 0 || hd > 1024 || (hd & 31u) != 0) return -1;
    pd_q4x_idx_q_kernel<<<rows * heads, hd, 0, (cudaStream_t)stream>>>(
        (const float*)src, (const float*)w, (float*)dst, heads, hd, ld, eps);
    return pd_launch_status();
}

// ---------------------------------------------------------------- pool
//
// For every row whose position p closes a block ((p+1) % cr == 0): gather the
// block's cr raw keys, mean them in f32, round to bf16, RMS-normalize with
// (1+w), round to bf16, and stage the result at stage[r] with its block's
// first position in spos ([4, rows] axis-major - the pd_mrope layout; text
// rotates every axis by the same position). Other rows write nothing.
//
// A block's raw keys come from THIS launch when their rows are in it (the
// run's own earlier rows: same slot, consecutive positions) and from the
// slot's ring otherwise - positions before this launch, written by an earlier
// pd_q4x_idx_store. The ring is read here and written only by the store,
// which runs after: a long run's late rows would otherwise overwrite ring
// entries its first rows are still reading.
__global__ void pd_q4x_idx_pool_kernel(const float* __restrict__ raw,
                                       const float* __restrict__ ring,
                                       const uint32_t* __restrict__ pos,
                                       const uint32_t* __restrict__ slots,
                                       const float* __restrict__ w,
                                       float* __restrict__ stage,
                                       uint32_t* __restrict__ spos, uint32_t rows,
                                       uint32_t hd, uint32_t ld, uint32_t koff,
                                       uint32_t ring_len, uint32_t cr, float eps) {
    __shared__ float ws[33];
    const uint32_t r = blockIdx.x, i = threadIdx.x;
    const uint32_t p = pos[r], s = slots[r];
    if ((p + 1u) % cr != 0u) return;   // uniform per CTA
    float sum = 0.0f;
    for (uint32_t j = 0; j < cr; ++j) {
        const uint32_t q = p + 1u - cr + j;   // this block's j-th token
        const uint32_t d = p - q;             // rows back, if it is in this launch
        const float* src;
        if (d <= r && slots[r - d] == s && pos[r - d] == q) {
            src = raw + (size_t)(r - d) * ld + koff;
        } else {
            src = ring + ((size_t)s * ring_len + q % ring_len) * hd;
        }
        sum += pd_qsa_bf16r(src[i]);
    }
    const float m = pd_qsa_bf16r(sum / (float)cr);
    const float ss = pd_qsa_block_sum(m * m, ws);
    const float inv = 1.0f / sqrtf(ss / (float)hd + eps);
    const float xn = m * inv;
    stage[(size_t)r * hd + i] = pd_qsa_bf16r(xn + xn * w[i]);
    if (i < 4u) spos[(size_t)i * rows + r] = p + 1u - cr;
}

PD_EXPORT
int pd_q4x_idx_pool(const void* raw, const void* ring, const void* pos, const void* slots,
                    const void* w, void* stage, void* spos, uint32_t rows, uint32_t hd,
                    uint32_t ld, uint32_t koff, uint32_t ring_len, uint32_t cr, float eps,
                    void* stream) {
    if (rows == 0) return 0;
    if (hd == 0 || hd > 1024 || (hd & 31u) != 0 || cr == 0 || ring_len < cr) return -1;
    pd_q4x_idx_pool_kernel<<<rows, hd, 0, (cudaStream_t)stream>>>(
        (const float*)raw, (const float*)ring, (const uint32_t*)pos, (const uint32_t*)slots,
        (const float*)w, (float*)stage, (uint32_t*)spos, rows, hd, ld, koff, ring_len, cr,
        eps);
    return pd_launch_status();
}

// ---------------------------------------------------------------- store
//
// After pd_mrope rotated the staged keys: a row that closed a block writes it
// (bf16) to the slot's compressed cache at block p / cr - `cap` blocks per
// slot, slot-major like the lane's KV. Then every row files its raw key in the
// slot's ring at p % ring_len, except a row a LATER row of this launch
// (ring_len rows on, same slot, position p + ring_len) would overwrite: only
// the last ring_len rows of a run land, so no two writers race for one entry.
// ring_len >= cr + the deepest verify chunk keeps a rejected draft's entry
// from ever aliasing a committed position the next pool still reads.
//
// PAGED (slot 692): the compressed cache rides the KV pool's block ids - a
// 16-token page holds 16/cr compressed rows, so block b of slot s is row
// block_tables[s*bps + b/(16/cr)]*(16/cr) + b%(16/cr) of a
// [n_blocks*16/cr, hd] plane. The ring stays per slot (it is not cache: a
// resume refills it from the rows it replays).
template <bool PAGED>
__device__ __forceinline__ size_t pd_qsa_idx_row(const uint32_t* __restrict__ block_tables,
                                                 uint32_t bps, uint32_t s, uint32_t cap,
                                                 uint32_t rpp, uint32_t b) {
    if constexpr (PAGED) {
        return (size_t)block_tables[(size_t)s * bps + b / rpp] * rpp + b % rpp;
    } else {
        return (size_t)s * cap + b;
    }
}

template <bool PAGED = false>
__global__ void pd_q4x_idx_store_kernel(const float* __restrict__ raw,
                                        const float* __restrict__ stage,
                                        const uint32_t* __restrict__ pos,
                                        const uint32_t* __restrict__ slots,
                                        __nv_bfloat16* __restrict__ cache,
                                        float* __restrict__ ring, uint32_t rows,
                                        uint32_t hd, uint32_t ld, uint32_t koff,
                                        uint32_t ring_len, uint32_t cr, uint32_t cap,
                                        const uint32_t* __restrict__ block_tables = nullptr,
                                        uint32_t bps = 0) {
    const uint32_t r = blockIdx.x, i = threadIdx.x;
    const uint32_t p = pos[r], s = slots[r];
    if ((p + 1u) % cr == 0u) {
        const size_t row = pd_qsa_idx_row<PAGED>(block_tables, bps, s, cap, 16u / cr, p / cr);
        cache[row * hd + i] = __float2bfloat16_rn(stage[(size_t)r * hd + i]);
    }
    const uint32_t later = r + ring_len;
    const bool shadowed = later < rows && slots[later] == s && pos[later] == p + ring_len;
    if (!shadowed) {
        ring[((size_t)s * ring_len + p % ring_len) * hd + i] = raw[(size_t)r * ld + koff + i];
    }
}

PD_EXPORT
int pd_q4x_idx_store(const void* raw, const void* stage, const void* pos, const void* slots,
                     void* cache, void* ring, uint32_t rows, uint32_t hd, uint32_t ld,
                     uint32_t koff, uint32_t ring_len, uint32_t cr, uint32_t cap,
                     void* stream) {
    if (rows == 0) return 0;
    if (hd == 0 || hd > 1024 || cr == 0 || ring_len < cr) return -1;
    pd_q4x_idx_store_kernel<false><<<rows, hd, 0, (cudaStream_t)stream>>>(
        (const float*)raw, (const float*)stage, (const uint32_t*)pos, (const uint32_t*)slots,
        (__nv_bfloat16*)cache, (float*)ring, rows, hd, ld, koff, ring_len, cr, cap);
    return pd_launch_status();
}

// slot 692: pd_q4x_idx_store into a paged compressed cache - `block_tables`
// + `blocks_per_slot` after `ring`, no cap. A page must hold whole blocks.
PD_EXPORT
int pd_q4x_idx_store_paged(const void* raw, const void* stage, const void* pos,
                           const void* slots, void* cache, void* ring, const void* block_tables,
                           uint32_t blocks_per_slot, uint32_t rows, uint32_t hd, uint32_t ld,
                           uint32_t koff, uint32_t ring_len, uint32_t cr, void* stream) {
    if (rows == 0) return 0;
    if (hd == 0 || hd > 1024 || cr == 0 || 16u % cr != 0u || ring_len < cr) return -1;
    pd_q4x_idx_store_kernel<true><<<rows, hd, 0, (cudaStream_t)stream>>>(
        (const float*)raw, (const float*)stage, (const uint32_t*)pos, (const uint32_t*)slots,
        (__nv_bfloat16*)cache, (float*)ring, rows, hd, ld, koff, ring_len, cr, 0u,
        (const uint32_t*)block_tables, blocks_per_slot);
    return pd_launch_status();
}

// =====================================================================
// Part 2: the selection - score every visible block, keep the top 512.
//
// Query i sees nb = floor((i+1)/cr) complete blocks. score_b = sum over the
// indexer heads of relu(q_h . k_b) (the reference's 1/sqrt(hd) is monotone
// and dropped); the top min(512, nb) blocks are selected, the tail tokens
// [cr*nb, i] always attend and are not listed. nb <= 512 selects everything
// (and needs no scores). Ties: the reference's topk leaves them unspecified;
// here the LOWEST block ids win, deterministically.

// Order-preserving float -> uint32 (larger float, larger key).
static __device__ __forceinline__ uint32_t pd_qsa_key(float s) {
    const uint32_t u = __float_as_uint(s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---------------------------------------------------------------- logits
//
// scores[b_row * cap + b] for b < nb of every row b_row of this batch
// (rows row0 .. row0+gridDim.x of the launch arrays). grid = (rows, cap/256)
// FIXED by the slot capacity - a decode graph replays across positions - and
// tiles past a row's nb exit at once; rows that select everything (nb <= k)
// write nothing. One thread per block: the key's 128 bf16 in 16-byte loads,
// the row's `heads` query vectors from shared memory. Each K row is read once
// per query row - at 128K a layer's compressed keys (8 MB) sit in GB10's L2,
// which is what makes that affordable for prefill rows; the tensor-core
// shared-tile form is the perf rung after this one.
// PAGED (slot 693): the key row of block b comes from the table
// (pd_qsa_idx_row) - one read per thread, only for a visible block.
template <bool PAGED = false>
__global__ void pd_q4x_qsa_logits_kernel(const float* __restrict__ q,
                                         const __nv_bfloat16* __restrict__ cache,
                                         const uint32_t* __restrict__ pos,
                                         const uint32_t* __restrict__ slots,
                                         float* __restrict__ scores, uint32_t row0,
                                         uint32_t heads, uint32_t hd, uint32_t cap,
                                         uint32_t cr, uint32_t k,
                                         const uint32_t* __restrict__ block_tables = nullptr,
                                         uint32_t bps = 0) {
    extern __shared__ float qs[];   // [heads][hd]
    const uint32_t br = blockIdx.x, r = row0 + br;
    const uint32_t nb = (pos[r] + 1u) / cr;
    const uint32_t tile0 = blockIdx.y * blockDim.x;
    if (nb <= k || tile0 >= nb) return;   // uniform per CTA
    for (uint32_t i = threadIdx.x; i < heads * hd; i += blockDim.x) {
        qs[i] = q[(size_t)r * heads * hd + i];
    }
    __syncthreads();
    const uint32_t b = tile0 + threadIdx.x;
    if (b >= nb) return;
    const size_t krow = pd_qsa_idx_row<PAGED>(block_tables, bps, slots[r], cap, 16u / cr, b);
    const uint4* kr = reinterpret_cast<const uint4*>(cache + krow * hd);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // heads <= 4
    for (uint32_t c = 0; c < hd / 8u; ++c) {
        const uint4 v = kr[c];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float kf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            kf[2 * j] = f.x;
            kf[2 * j + 1] = f.y;
        }
        for (uint32_t h = 0; h < heads; ++h) {
            const float* qh = qs + h * hd + c * 8u;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[h] = fmaf(qh[j], kf[j], acc[h]);
        }
    }
    float s = 0.0f;
    for (uint32_t h = 0; h < heads; ++h) s += fmaxf(acc[h], 0.0f);
    scores[(size_t)br * cap + b] = s;
}

PD_EXPORT
int pd_q4x_qsa_logits(const void* q, const void* cache, const void* pos, const void* slots,
                      void* scores, uint32_t row0, uint32_t rows, uint32_t heads,
                      uint32_t hd, uint32_t cap, uint32_t cr, uint32_t k, void* stream) {
    if (rows == 0 || cap == 0) return 0;
    if (heads == 0 || heads > 4 || hd == 0 || (hd & 7u) != 0 || cr == 0) return -1;
    dim3 grid(rows, (cap + 255u) / 256u);
    pd_q4x_qsa_logits_kernel<false>
        <<<grid, 256, heads * hd * sizeof(float), (cudaStream_t)stream>>>(
            (const float*)q, (const __nv_bfloat16*)cache, (const uint32_t*)pos,
            (const uint32_t*)slots, (float*)scores, row0, heads, hd, cap, cr, k);
    return pd_launch_status();
}

// slot 693: pd_q4x_qsa_logits over a paged compressed cache - `block_tables`
// + `blocks_per_slot` after `slots`; `cap` stays the scores' row stride and
// the grid's block extent (graph-fixed).
PD_EXPORT
int pd_q4x_qsa_logits_paged(const void* q, const void* cache, const void* pos,
                            const void* slots, const void* block_tables,
                            uint32_t blocks_per_slot, void* scores, uint32_t row0,
                            uint32_t rows, uint32_t heads, uint32_t hd, uint32_t cap,
                            uint32_t cr, uint32_t k, void* stream) {
    if (rows == 0 || cap == 0) return 0;
    if (heads == 0 || heads > 4 || hd == 0 || (hd & 7u) != 0 || cr == 0 || 16u % cr != 0u)
        return -1;
    dim3 grid(rows, (cap + 255u) / 256u);
    pd_q4x_qsa_logits_kernel<true>
        <<<grid, 256, heads * hd * sizeof(float), (cudaStream_t)stream>>>(
            (const float*)q, (const __nv_bfloat16*)cache, (const uint32_t*)pos,
            (const uint32_t*)slots, (float*)scores, row0, heads, hd, cap, cr, k,
            (const uint32_t*)block_tables, blocks_per_slot);
    return pd_launch_status();
}

// ---------------------------------------------------------------- logits (tensor cores)
//
// The same scores on bf16 mma.sync - the product is [query rows x 4 heads,
// 128] x [128, blocks], and its cost grows with rows x visible blocks, i.e.
// with the square of the context, so the SIMT form above (each query row
// re-reading every key) is what a 128K+ prefill would spend its time in.
// One CTA: 16 query rows (4 per warp: rows x 4 heads = one 16-row MMA tile,
// head-minor) x 64 blocks. Each warp keeps its A fragments (8 k-steps) in
// registers; the CTA stages one 64-block key tile (cp.async, padded rows)
// per distinct slot among its rows - a prefill walk is one slot, a decode
// batch loops - and every warp scores it against its rows. Epilogue: relu
// per head, then the 4 heads of a query sum across the lanes that hold them
// (lane bits 2-3 of the accumulator layout), (h0+h1)+(h2+h3). Rows that
// select everything (nb <= k) and blocks past a row's nb write nothing, as
// above. q is the rotated f32 indexer query, rounded to bf16 here - HF's is
// a bf16 tensor through the rotary, so this is one rounding closer to the
// reference, not further; the grid is fixed by the slot capacity for graph
// replay, exactly as the SIMT kernel's.
#define PD_QSA_LG_ROWS 16u
#define PD_QSA_LG_NB 64u

static __device__ __forceinline__ void pd_qsa_mma_bf16(float d[4], const uint32_t a[4],
                                                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// PAGED (slot 694): a slot's 64-block key tile is 16 pages. A pass stages
// only blocks below the deepest visible one of that slot's rows, from the
// pages of the row that reaches it (a table entry past a slot's context need
// not name a block it owns - the dense form stages to `cap`, reading rows no
// score is written for). Every row's pages for this tile are loaded in the
// prologue into registers, issued before the query staging and stored to
// shared after it (a load's first use stalls the warp, in-order issue), and
// each row's deepest same-slot row is found by warp 0's shuffles there too:
// a thread-0 scan per pass left 127 threads at the barrier (+15% / +23%
// alone). GB10, 32K, scrambled pool: 8 decode rows of 8 slots +7%, a 512-row
// chunk +2.9% against the dense form (bench/paged_modes_gb10_bench.cu).
template <bool PAGED = false>
__global__ void __launch_bounds__(128) pd_q4x_qsa_logits_mma_kernel(
    const float* __restrict__ q, const __nv_bfloat16* __restrict__ cache,
    const uint32_t* __restrict__ pos, const uint32_t* __restrict__ slots,
    float* __restrict__ scores, uint32_t row0, uint32_t rows, uint32_t cap, uint32_t k,
    const uint32_t* __restrict__ block_tables = nullptr, uint32_t bps = 0) {
#if PD_FA_OK
    constexpr uint32_t HD = 128u, H = 4u, KP = HD + 8u, KS = HD / 16u;
    constexpr uint32_t NR = PD_QSA_LG_ROWS, NB = PD_QSA_LG_NB;
    __shared__ __align__(16) __nv_bfloat16 s_a[NR * H * KP];
    __shared__ __align__(16) __nv_bfloat16 s_b[NB * KP];
    __shared__ uint32_t s_nb[NR], s_slot[NR];
    __shared__ uint32_t s_cur;
    // paged: the pass's deepest row, each row's deepest same-slot row, the
    // rows' pages under this tile
    __shared__ uint32_t s_curi, s_deep[NR], s_pg[PAGED ? NR : 1u][NB / 4u];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g0 = blockIdx.x * NR, tile0 = blockIdx.y * NB;
    if (tid < NR) {
        const uint32_t br = g0 + tid;
        uint32_t nb = 0u, sl = 0u;
        if (br < rows) {
            nb = (pos[row0 + br] + 1u) >> 2;
            sl = slots[row0 + br];
            if (nb <= k || tile0 >= nb) nb = 0u;   // nothing of this tile to score
        }
        s_nb[tid] = nb;
        s_slot[tid] = sl;
    }
    __syncthreads();
    uint32_t live = 0u;
#pragma unroll
    for (uint32_t i = 0; i < NR; ++i) live |= (s_nb[i] ? 1u : 0u) << i;
    if (live == 0u) return;   // uniform per CTA
    // paged: each live row's pages under this tile, clamped to its own last
    // visible block, into registers now and shared after the query staging;
    // warp 0 finds each row's deepest same-slot row
    static_assert(NR * (NB / 4u) == 2u * 128u, "two page ids a thread");
    uint32_t pr[2] = {0u, 0u};
    if constexpr (PAGED) {
#pragma unroll
        for (uint32_t u = 0; u < 2u; ++u) {
            const uint32_t i = tid + u * 128u, ri = i / (NB / 4u), pj = i % (NB / 4u);
            const uint32_t nbr = s_nb[ri], b = min(tile0 + 4u * pj, nbr - 1u);
            if (nbr) pr[u] = block_tables[(size_t)s_slot[ri] * bps + (b >> 2)];
        }
        if (warp == 0) {
            const uint32_t me = lane < NR ? lane : 0u;
            const uint32_t my_s = s_slot[me], my_nb = lane < NR ? s_nb[me] : 0u;
            uint32_t best = me, bnb = my_nb;
#pragma unroll
            for (uint32_t r = 0; r < NR; ++r) {
                const uint32_t rs = __shfl_sync(0xffffffffu, my_s, r);
                const uint32_t rn = __shfl_sync(0xffffffffu, my_nb, r);
                if (rs == my_s && rn > bnb) { bnb = rn; best = r; }
            }
            if (lane < NR) s_deep[lane] = best;
        }
    }

    for (uint32_t i = tid; i < NR * H * HD; i += 128u) {
        const uint32_t ra = i / HD, d = i % HD, br = g0 + ra / H;
        const float v = br < rows ? q[((size_t)(row0 + br) * H + ra % H) * HD + d] : 0.0f;
        s_a[ra * KP + d] = __float2bfloat16_rn(v);
    }
    if constexpr (PAGED) {
#pragma unroll
        for (uint32_t u = 0; u < 2u; ++u) {
            const uint32_t i = tid + u * 128u;
            s_pg[i / (NB / 4u)][i % (NB / 4u)] = pr[u];
        }
    }
    __syncthreads();
    uint32_t af[KS][4];
#pragma unroll
    for (uint32_t ks = 0; ks < KS; ++ks) {
        pd_ldm_x4(af[ks], (const unsigned char*)(s_a + (warp * 16u + (lane & 15u)) * KP +
                                                 ks * 16u + ((lane >> 4) ? 8u : 0u)));
    }

    uint32_t done = 0u;
    for (;;) {
        if (tid == 0) {
            s_cur = 0xffffffffu;
            for (uint32_t i = 0; i < NR; ++i) {
                if ((live >> i & 1u) && !(done >> i & 1u)) {
                    s_cur = s_slot[i];
                    if constexpr (PAGED) s_curi = s_deep[i];
                    break;
                }
            }
        }
        __syncthreads();
        const uint32_t sc = s_cur;
        if (sc == 0xffffffffu) break;
        const uint32_t ci = PAGED ? s_curi : 0u;
        const uint32_t lim = PAGED ? min(s_nb[ci], cap) : cap;
        // this slot's 64-block key tile; blocks past the capacity (paged: past
        // the visible extent) read as zero
        for (uint32_t i = tid; i < NB * (HD / 8u); i += 128u) {
            const uint32_t j = i / (HD / 8u), l = i % (HD / 8u);
            __nv_bfloat16* dst = s_b + j * KP + l * 8u;
            if (tile0 + j < lim) {
                const size_t row = PAGED ? (size_t)s_pg[ci][j >> 2] * 4u + (j & 3u)
                                         : (size_t)sc * cap + tile0 + j;
                pd_attn_cpa16(dst, cache + row * HD + l * 8u);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        pd_attn_cpa_commit();
        pd_attn_cpa_wait0();
        __syncthreads();
        // this warp's query rows: 4w + (lane>>4) holds rows (lane>>2)&~3 .. of
        // the accumulator's upper half, 4w + 2 + (lane>>4) the lower
        const uint32_t qa = warp * 4u + (lane >> 4), qb = qa + 2u;
        const bool wa = (live >> qa & 1u) && s_slot[qa] == sc;
        const bool wb = (live >> qb & 1u) && s_slot[qb] == sc;
        const uint32_t nba = s_nb[qa], nbb = s_nb[qb];
#pragma unroll
        for (uint32_t nt = 0; nt < NB / 8u; ++nt) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t ks = 0; ks < KS; ++ks) {
                uint32_t b0, b1;
                const __nv_bfloat16* bp = s_b + (nt * 8u + (lane & 7u)) * KP + ks * 16u +
                                          (((lane >> 3) & 1u) ? 8u : 0u);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1)
                             : "r"((unsigned)__cvta_generic_to_shared(bp)));
                pd_qsa_mma_bf16(d, af[ks], b0, b1);
            }
            // relu per head, then the query's 4 heads: lanes 4 and 8 apart
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                float v = fmaxf(d[e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                d[e] = v;
            }
            if (((lane >> 2) & 3u) == 0u) {
                const uint32_t b = tile0 + nt * 8u + 2u * (lane & 3u);
                if (wa) {
                    float* o = scores + (size_t)(g0 + qa) * cap;
                    if (b < nba) o[b] = d[0];
                    if (b + 1u < nba) o[b + 1u] = d[1];
                }
                if (wb) {
                    float* o = scores + (size_t)(g0 + qb) * cap;
                    if (b < nbb) o[b] = d[2];
                    if (b + 1u < nbb) o[b + 1u] = d[3];
                }
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < NR; ++i) done |= ((live >> i & 1u) && s_slot[i] == sc) << i;
        __syncthreads();   // the next slot's tile overwrites s_b
    }
#endif
}

// The same scores for a prefill batch (from PD_QSA_LR_MIN rows, both
// entries): a CTA keeps its query rows' A fragments for a run of
// PD_QSA_LR_TILES 64-block key tiles streamed through a two-stage cp.async
// ring, instead of restaging the queries (16 rows x 4 heads of f32) for every
// tile it scores - at 736K depth a 4096-row walk restaged ~24 GB of them a
// layer, and each one-tile CTA waited out its key load unhidden. A warp holds
// MT 16-row tiles (4 query rows x 4 heads each), so every B fragment it loads
// feeds MT MMAs and a staged key tile serves 16 * MT rows. Scores are staged
// in shared memory and leave as whole float4 rows. The MMA walk and the
// relu/head epilogue are the kernel's above, so every score is the same bits.
// A CTA whose rows span two slots (a run boundary) scores each tile once a
// slot, synchronously, as the kernel above does. With `gmax` (slot 1088) it
// also writes the largest key of every 16 blocks of a row (below its nb) -
// what lets the select read the scores once (slot 1089).
#define PD_QSA_LR_TILES 16u
#define PD_QSA_LR_MIN 64u
#ifndef PD_QSA_LR_MT
#define PD_QSA_LR_MT 2u   // 16-row tiles a warp: the measurement define
#endif

template <uint32_t MT>
static __device__ __forceinline__ void pd_qsa_tile_mma(const __nv_bfloat16* s_b,
                                                       const uint32_t (*af)[8][4], uint32_t nt,
                                                       uint32_t lane, float (*d)[4]) {
    constexpr uint32_t KP = 136u;
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) d[m][0] = d[m][1] = d[m][2] = d[m][3] = 0.0f;
#pragma unroll
    for (uint32_t ks = 0; ks < 8u; ++ks) {
        uint32_t b0, b1;
        const __nv_bfloat16* bp = s_b + (nt * 8u + (lane & 7u)) * KP + ks * 16u +
                                  (((lane >> 3) & 1u) ? 8u : 0u);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"((unsigned)__cvta_generic_to_shared(bp)));
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) pd_qsa_mma_bf16(d[m], af[m][ks], b0, b1);
    }
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
#pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) {
            float v = fmaxf(d[m][e], 0.0f);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            d[m][e] = v;
        }
    }
}

template <bool PAGED, uint32_t MT>
__global__ void __launch_bounds__(128) pd_q4x_qsa_logits_run_kernel(
    const float* __restrict__ q, const __nv_bfloat16* __restrict__ cache,
    const uint32_t* __restrict__ pos, const uint32_t* __restrict__ slots,
    float* __restrict__ scores, uint32_t row0, uint32_t rows, uint32_t cap, uint32_t k,
    const uint32_t* __restrict__ block_tables, uint32_t bps, uint32_t* __restrict__ gmax) {
#if PD_FA_OK
    constexpr uint32_t HD = 128u, H = 4u, KP = HD + 8u, KS = HD / 16u;
    constexpr uint32_t NR = 16u * MT, NB = PD_QSA_LG_NB;
    // two key stages; the queries stage through them before the run
    __shared__ __align__(16) __nv_bfloat16 s_b[2 * NB * KP];
    __shared__ __align__(16) float s_o[NR][NB + 4u];
    __shared__ uint32_t s_nb[NR], s_slot[NR], s_cur, s_lim, s_uni, s_top;
    static_assert(NR * H * KP <= 2u * NB * KP, "the queries fit the key stages");
    static_assert(NR <= 32u, "a 32-bit row mask");
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g0 = blockIdx.x * NR, t0 = blockIdx.y * PD_QSA_LR_TILES;
    if (tid < NR) {
        const uint32_t br = g0 + tid;
        uint32_t nb = 0u, sl = 0u;
        if (br < rows) {
            nb = (pos[row0 + br] + 1u) >> 2;
            sl = slots[row0 + br];
            if (nb <= k) nb = 0u;   // selects everything: nothing to score
        }
        s_nb[tid] = nb;
        s_slot[tid] = sl;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t top = 0u, s0 = 0xffffffffu, uni = 1u;
        for (uint32_t i = 0; i < NR; ++i) {
            if (!s_nb[i]) continue;
            if (s0 == 0xffffffffu) s0 = s_slot[i];
            else if (s_slot[i] != s0) uni = 0u;
            top = max(top, s_nb[i]);
        }
        s_top = top;
        s_uni = uni;
        s_cur = s0;
    }
    __syncthreads();
    const uint32_t top = min(s_top, cap);
    if (top == 0u || t0 * NB >= top) return;   // uniform per CTA
    const uint32_t t1 = min(t0 + PD_QSA_LR_TILES, (top + NB - 1u) / NB);
    __nv_bfloat16* s_a = s_b;
    for (uint32_t i = tid; i < NR * H * HD; i += 128u) {
        const uint32_t ra = i / HD, d = i % HD, br = g0 + ra / H;
        const float v = br < rows ? q[((size_t)(row0 + br) * H + ra % H) * HD + d] : 0.0f;
        s_a[ra * KP + d] = __float2bfloat16_rn(v);
    }
    __syncthreads();
    // warp w's tile m: query rows 4 (MT w + m) .. +4, as the kernel above
    uint32_t af[MT][KS][4];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
#pragma unroll
        for (uint32_t ks = 0; ks < KS; ++ks) {
            pd_ldm_x4(af[m][ks],
                      (const unsigned char*)(s_a + ((warp * MT + m) * 16u + (lane & 15u)) * KP +
                                             ks * 16u + ((lane >> 4) ? 8u : 0u)));
        }
    }
    __syncthreads();   // the key stages from here
    // one tile of slot `sl` (blocks below `lim`) into stage `st`
    auto stage = [&](uint32_t t, uint32_t st, uint32_t sl, uint32_t lim) {
        for (uint32_t i = tid; i < NB * (HD / 8u); i += 128u) {
            const uint32_t j = i / (HD / 8u), l = i % (HD / 8u), b = t * NB + j;
            __nv_bfloat16* dst = s_b + st * NB * KP + j * KP + l * 8u;
            if (b < lim) {
                const size_t row = PAGED ? (size_t)block_tables[(size_t)sl * bps + (b >> 2)] * 4u + (b & 3u)
                                         : (size_t)sl * cap + b;
                pd_attn_cpa16(dst, cache + row * HD + l * 8u);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    // tile t's scores out of s_o: whole float4 rows (a row's blocks past its
    // own nb are never read), and each row's group maxima below its nb
    auto emit = [&](uint32_t t) {
        const uint32_t b0 = t * NB;
        for (uint32_t i = tid; i < NR * (NB / 4u); i += 128u) {
            const uint32_t r = i / (NB / 4u), c4 = i % (NB / 4u), b = b0 + 4u * c4;
            if (s_nb[r] && b < s_nb[r]) {
                float* o = scores + (size_t)(g0 + r) * cap + b;
                if (b + 4u <= cap) {
                    *(float4*)o = *(const float4*)&s_o[r][4u * c4];
                } else {
                    for (uint32_t e = 0; b + e < cap; ++e) o[e] = s_o[r][4u * c4 + e];
                }
            }
        }
        if (gmax != nullptr) {
            const uint32_t gcap = (cap + 15u) / 16u;
            for (uint32_t i = tid; i < NR * (NB / 16u); i += 128u) {
                const uint32_t r = i / (NB / 16u), g = i % (NB / 16u), b = b0 + 16u * g;
                const uint32_t nbr = s_nb[r];
                if (nbr && b < nbr) {
                    const uint32_t lim = min(16u, nbr - b);
                    uint32_t best = 0u;
                    for (uint32_t e = 0; e < lim; ++e) best = max(best, pd_qsa_key(s_o[r][16u * g + e]));
                    gmax[(size_t)(g0 + r) * gcap + b / 16u] = best;
                }
            }
        }
    };
    if (s_uni) {
        const uint32_t sl = s_cur;
        stage(t0, 0u, sl, top);
        pd_attn_cpa_commit();
        for (uint32_t t = t0; t < t1; ++t) {
            const uint32_t cur = (t - t0) & 1u;
            const bool more = t + 1u < t1;
            if (more) {
                stage(t + 1u, cur ^ 1u, sl, top);
                pd_attn_cpa_commit();
                pd_attn_cpa_wait1();
            } else {
                pd_attn_cpa_wait0();
            }
            __syncthreads();
#pragma unroll
            for (uint32_t nt = 0; nt < NB / 8u; ++nt) {
                float d[MT][4];
                pd_qsa_tile_mma<MT>(s_b + cur * NB * KP, af, nt, lane, d);
                if (((lane >> 2) & 3u) == 0u) {
                    const uint32_t c = nt * 8u + 2u * (lane & 3u);
#pragma unroll
                    for (uint32_t m = 0; m < MT; ++m) {
                        const uint32_t qa = (warp * MT + m) * 4u + (lane >> 4), qb = qa + 2u;
                        s_o[qa][c] = d[m][0];
                        s_o[qa][c + 1u] = d[m][1];
                        s_o[qb][c] = d[m][2];
                        s_o[qb][c + 1u] = d[m][3];
                    }
                }
            }
            __syncthreads();
            emit(t);
            __syncthreads();   // s_o and stage `cur` are free again
        }
        return;
    }
    // rows of more than one slot: each tile once a slot, synchronously
    for (uint32_t t = t0; t < t1; ++t) {
        uint32_t done = 0u;
        for (;;) {
            if (tid == 0) {
                s_cur = 0xffffffffu;
                for (uint32_t i = 0; i < NR; ++i) {
                    if (s_nb[i] && !(done >> i & 1u)) {
                        s_cur = s_slot[i];
                        uint32_t lim = 0u;
                        for (uint32_t r = 0; r < NR; ++r)
                            if (s_nb[r] && s_slot[r] == s_cur) lim = max(lim, s_nb[r]);
                        s_lim = min(lim, cap);
                        break;
                    }
                }
            }
            __syncthreads();
            const uint32_t sl = s_cur;
            if (sl == 0xffffffffu) break;
            stage(t, 0u, sl, s_lim);
            pd_attn_cpa_commit();
            pd_attn_cpa_wait0();
            __syncthreads();
#pragma unroll
            for (uint32_t nt = 0; nt < NB / 8u; ++nt) {
                float d[MT][4];
                pd_qsa_tile_mma<MT>(s_b, af, nt, lane, d);
                if (((lane >> 2) & 3u) == 0u) {
                    const uint32_t c = nt * 8u + 2u * (lane & 3u);
#pragma unroll
                    for (uint32_t m = 0; m < MT; ++m) {
                        const uint32_t qa = (warp * MT + m) * 4u + (lane >> 4), qb = qa + 2u;
                        if (s_nb[qa] && s_slot[qa] == sl) {
                            s_o[qa][c] = d[m][0];
                            s_o[qa][c + 1u] = d[m][1];
                        }
                        if (s_nb[qb] && s_slot[qb] == sl) {
                            s_o[qb][c] = d[m][2];
                            s_o[qb][c + 1u] = d[m][3];
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t i = 0; i < NR; ++i) done |= (uint32_t)(s_nb[i] && s_slot[i] == sl) << i;
            __syncthreads();
        }
        emit(t);   // every live row's scores of this tile are in s_o now
        __syncthreads();
    }
#endif
}

template <bool PAGED, uint32_t MT = PD_QSA_LR_MT>
static int pd_qsa_logits_run_launch(const void* q, const void* cache, const void* pos,
                                    const void* slots, const void* block_tables,
                                    uint32_t bps, void* scores, uint32_t row0, uint32_t rows,
                                    uint32_t cap, uint32_t k, cudaStream_t stream,
                                    uint32_t* gmax = nullptr) {
    const uint32_t tiles = (cap + PD_QSA_LG_NB - 1u) / PD_QSA_LG_NB;
    dim3 grid((rows + 16u * MT - 1u) / (16u * MT),
              (tiles + PD_QSA_LR_TILES - 1u) / PD_QSA_LR_TILES);
    pd_q4x_qsa_logits_run_kernel<PAGED, MT><<<grid, 128, 0, stream>>>(
        (const float*)q, (const __nv_bfloat16*)cache, (const uint32_t*)pos,
        (const uint32_t*)slots, (float*)scores, row0, rows, cap, k,
        (const uint32_t*)block_tables, bps, gmax);
    return pd_launch_status();
}

// PADDOCK_QSA_LG_TILE=1 pins the one-tile kernel at every width (A/B; the
// same scores either way)
static bool pd_qsa_lr_on(uint32_t rows, uint32_t cap) {
    static const bool off = pd_env("PADDOCK_QSA_LG_TILE") != nullptr;
    return !off && rows >= PD_QSA_LR_MIN && (cap & 3u) == 0u;   // float4 rows
}

PD_EXPORT
int pd_q4x_qsa_logits_mma(const void* q, const void* cache, const void* pos, const void* slots,
                          void* scores, uint32_t row0, uint32_t rows, uint32_t heads,
                          uint32_t hd, uint32_t cap, uint32_t cr, uint32_t k, void* stream) {
    if (rows == 0 || cap == 0) return 0;
    // the model's indexer: 4 heads x 128, 4-token blocks
    if (heads != 4u || hd != 128u || cr != 4u) return -1;
    if (pd_qsa_lr_on(rows, cap))
        return pd_qsa_logits_run_launch<false>(q, cache, pos, slots, nullptr, 0u, scores, row0,
                                               rows, cap, k, (cudaStream_t)stream);
    dim3 grid((rows + PD_QSA_LG_ROWS - 1u) / PD_QSA_LG_ROWS,
              (cap + PD_QSA_LG_NB - 1u) / PD_QSA_LG_NB);
    pd_q4x_qsa_logits_mma_kernel<false><<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const float*)q, (const __nv_bfloat16*)cache, (const uint32_t*)pos,
        (const uint32_t*)slots, (float*)scores, row0, rows, cap, k);
    return pd_launch_status();
}

// slot 694: pd_q4x_qsa_logits_mma over a paged compressed cache - slot 693's
// arguments.
PD_EXPORT
int pd_q4x_qsa_logits_mma_paged(const void* q, const void* cache, const void* pos,
                                const void* slots, const void* block_tables,
                                uint32_t blocks_per_slot, void* scores, uint32_t row0,
                                uint32_t rows, uint32_t heads, uint32_t hd, uint32_t cap,
                                uint32_t cr, uint32_t k, void* stream) {
    if (rows == 0 || cap == 0) return 0;
    if (heads != 4u || hd != 128u || cr != 4u) return -1;
    if (pd_qsa_lr_on(rows, cap))
        return pd_qsa_logits_run_launch<true>(q, cache, pos, slots, block_tables, blocks_per_slot,
                                              scores, row0, rows, cap, k, (cudaStream_t)stream);
    dim3 grid((rows + PD_QSA_LG_ROWS - 1u) / PD_QSA_LG_ROWS,
              (cap + PD_QSA_LG_NB - 1u) / PD_QSA_LG_NB);
    pd_q4x_qsa_logits_mma_kernel<true><<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const float*)q, (const __nv_bfloat16*)cache, (const uint32_t*)pos,
        (const uint32_t*)slots, (float*)scores, row0, rows, cap, k,
        (const uint32_t*)block_tables, blocks_per_slot);
    return pd_launch_status();
}

// slot 1088: slot 694 on the streaming kernel at any row count, also
// writing each row's group maxima: gmax[br * ceil(cap/16) + g] = the largest
// order-preserving key among blocks [16 g, 16 g + 16) below the row's nb
// (rows that select everything write none). Slot 1089 reads them.
PD_EXPORT
int pd_q4x_qsa_logits_gmax_paged(const void* q, const void* cache, const void* pos,
                                 const void* slots, const void* block_tables,
                                 uint32_t blocks_per_slot, void* scores, void* gmax,
                                 uint32_t row0, uint32_t rows, uint32_t heads, uint32_t hd,
                                 uint32_t cap, uint32_t cr, uint32_t k, void* stream) {
    if (rows == 0 || cap == 0) return 0;
    if (heads != 4u || hd != 128u || cr != 4u || (cap & 3u) != 0u || gmax == nullptr) return -1;
    return pd_qsa_logits_run_launch<true>(q, cache, pos, slots, block_tables, blocks_per_slot,
                                          scores, row0, rows, cap, k, (cudaStream_t)stream,
                                          (uint32_t*)gmax);
}

// ---------------------------------------------------------------- top-k
//
// One CTA per row: exact radix select of the k largest of scores[0, nb) -
// four 8-bit passes over the order-preserving keys find the k-th key T and
// how many keys equal to it are still wanted, then one ordered pass writes
// every key > T and the first wanted keys == T, in ascending block order
// (block-wide scans give each its slot) - so the list comes out sorted, the
// order the attention gather walks the cache in. sel[r*k ..], cnt[r].
// Since 2026-12-11 this is the fallback and A/B arm of the two-read select
// below, which picks the same blocks in the same order.
#define PD_QSA_TOPK_THREADS 256u

template <uint32_t NT = PD_QSA_TOPK_THREADS>
static __device__ __forceinline__ uint32_t pd_qsa_scan_excl(uint32_t v, uint32_t* ws,
                                                            uint32_t* total) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    uint32_t x = v;
#pragma unroll
    for (uint32_t o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t run = 0;
        for (uint32_t w = 0; w < NT / 32u; ++w) {
            const uint32_t t = ws[w];
            ws[w] = run;
            run += t;
        }
        ws[NT / 32u] = run;
    }
    __syncthreads();
    const uint32_t r = ws[warp] + x - v;
    *total = ws[NT / 32u];
    __syncthreads();
    return r;
}

// The ordered pass: every key > `t` and the first `want` keys == `t`, in
// ascending block order, into out[0, k).
template <uint32_t NT>
static __device__ void pd_qsa_select_ordered(const float* __restrict__ sc, uint32_t nb,
                                             uint32_t t, uint32_t want, uint32_t* __restrict__ out,
                                             uint32_t* ws) {
    const uint32_t tid = threadIdx.x;
    uint32_t base = 0, eq_seen = 0;
    for (uint32_t c0 = 0; c0 < nb; c0 += NT) {
        const uint32_t i = c0 + tid;
        const uint32_t u = i < nb ? pd_qsa_key(sc[i]) : 0u;
        const uint32_t gt = (i < nb && u > t) ? 1u : 0u;
        const uint32_t eq = (i < nb && u == t) ? 1u : 0u;
        uint32_t eq_total, take_total;
        const uint32_t eq_rank = eq_seen + pd_qsa_scan_excl<NT>(eq, ws, &eq_total);
        const uint32_t take = gt | ((eq && eq_rank < want) ? 1u : 0u);
        const uint32_t slot = base + pd_qsa_scan_excl<NT>(take, ws, &take_total);
        if (take) out[slot] = i;
        base += take_total;
        eq_seen += eq_total;
    }
}

__global__ __launch_bounds__(PD_QSA_TOPK_THREADS) void pd_q4x_qsa_topk_kernel(
    const float* __restrict__ scores, const uint32_t* __restrict__ pos,
    uint32_t* __restrict__ sel, uint32_t* __restrict__ cnt, uint32_t row0, uint32_t cap,
    uint32_t cr, uint32_t k) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t ws[PD_QSA_TOPK_THREADS / 32u + 1u];
    __shared__ uint32_t s_prefix, s_want;
    const uint32_t br = blockIdx.x, r = row0 + br, tid = threadIdx.x;
    const uint32_t nb = (pos[r] + 1u) / cr;
    uint32_t* out = sel + (size_t)r * k;
    if (nb <= k) {   // everything is selected
        for (uint32_t i = tid; i < nb; i += PD_QSA_TOPK_THREADS) out[i] = i;
        if (tid == 0) cnt[r] = nb;
        return;
    }
    const float* sc = scores + (size_t)br * cap;
    uint32_t prefix = 0, mask = 0, want = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t i = tid; i < 256u; i += PD_QSA_TOPK_THREADS) hist[i] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < nb; i += PD_QSA_TOPK_THREADS) {
            const uint32_t u = pd_qsa_key(sc[i]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t above = 0, d = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const uint32_t h = hist[bin];
                if (above + h >= want) {
                    d = (uint32_t)bin;
                    break;
                }
                above += h;
            }
            s_prefix = prefix | (d << shift);
            s_want = want - above;
        }
        __syncthreads();
        prefix = s_prefix;
        want = s_want;
        mask |= 0xffu << shift;
        __syncthreads();
    }
    // prefix = the k-th largest key; `want` of the keys equal to it are taken
    pd_qsa_select_ordered<PD_QSA_TOPK_THREADS>(sc, nb, prefix, want, out, ws);
    if (tid == 0) cnt[r] = k;
}

// ---------------------------------------------------------------- top-k, two reads
//
// The same selection reading a row's scores twice instead of five times -
// the scores of a deep walk are the plane's whole width (at 1M context a
// row is 737 KB of them, 64 rows to a batch: far past L2), so the radix
// select above streamed ~15 GB a layer of a 4096-row walk at 736K and was
// 60% of its QSA cost. Read 1: a 12-bit histogram of the keys (lanes that
// share a bin add once, `__match_any_sync` - the keys of a row crowd a few
// dozen bins). The bin holding the k-th largest key, `b`, and what lies
// above it are then known; while that bin plus what is above would overflow
// the shared buffer, another read refines it by 8 more bits. Read 2: every
// key at or above the bin is appended to shared memory with its block id
// (~k of them plus the bin's). The rest happens there: the remaining bits
// pick the exact k-th key T and how many keys == T are wanted (the lowest
// ids among them, as the radix select's ordered pass), the k taken ids sort
// ascending (bitonic), and they are written. Same blocks, same order, bit
// for bit. A row whose ties overflow even with every bit fixed (masses of
// equal scores) finishes on the ordered pass instead.
#define PD_QSA_SEL_THREADS 512u
#define PD_QSA_SEL_BINS 4096u   // the first digit: the keys' top 12 bits
#define PD_QSA_SEL_CAP 3072u    // (key, id) pairs a row holds in shared memory
#define PD_QSA_SEL_SORT 512u    // the taken ids' bitonic width: k <= this

static __device__ __forceinline__ void pd_qsa_hist_add(uint32_t* hist, uint32_t bin, bool on) {
    const uint32_t act = __ballot_sync(0xffffffffu, on);
    if (!on) return;
    const uint32_t peers = __match_any_sync(act, bin);
    if ((uint32_t)(__ffs(peers) - 1) == (threadIdx.x & 31u)) atomicAdd(&hist[bin], __popc(peers));
}

// The bin of `hist[0, nbins)` (from the top) where `want` more keys are
// reached: *bin, and how many keys lie in the bins above it. Every thread
// returns the same answer.
template <uint32_t NT>
static __device__ void pd_qsa_bin_from_top(const uint32_t* hist, uint32_t nbins, uint32_t want,
                                           uint32_t* ws, uint32_t* s_bin, uint32_t* s_above) {
    const uint32_t tid = threadIdx.x, per = (nbins + NT - 1u) / NT;
    // thread t owns bins counted from the top: [t*per, t*per + per)
    uint32_t mine = 0;
    for (uint32_t j = 0; j < per; ++j) {
        const uint32_t q = tid * per + j;
        if (q < nbins) mine += hist[nbins - 1u - q];
    }
    uint32_t total;
    uint32_t run = pd_qsa_scan_excl<NT>(mine, ws, &total);
    if (run < want && run + mine >= want) {
        for (uint32_t j = 0; j < per; ++j) {
            const uint32_t q = tid * per + j;
            const uint32_t h = hist[nbins - 1u - q];
            if (run + h >= want) {
                *s_bin = nbins - 1u - q;
                *s_above = run;
                break;
            }
            run += h;
        }
    }
    __syncthreads();
}

// A select CTA's shared state.
struct PdQsaSel {
    uint32_t hist[PD_QSA_SEL_BINS];
    uint32_t ekey[PD_QSA_SEL_CAP], eid[PD_QSA_SEL_CAP];
    uint32_t ws[PD_QSA_SEL_THREADS / 32u + 1u];
    uint32_t bin, above, n, m;
};

// The k taken of a row's collected keys, into out[0, k). sm.ekey / sm.eid
// [0, n) hold every key whose bits above `shift` are >= `prefix`: those
// above it are taken, `want` more come from those equal to it - the rest of
// their key picks the exact k-th key T, the lowest ids win its ties, and
// the taken ids leave sorted. shift == 32: every collected key is a
// candidate. Masses of exact ties at T finish on the ordered pass over the
// row's scores `sc[0, nb)`.
static __device__ void pd_qsa_sel_finish(PdQsaSel& sm, uint32_t n, uint32_t prefix,
                                         uint32_t shift, uint32_t want, uint32_t k,
                                         const float* __restrict__ sc, uint32_t nb,
                                         uint32_t* __restrict__ out) {
    constexpr uint32_t NT = PD_QSA_SEL_THREADS;
    const uint32_t tid = threadIdx.x;
    while (shift > 0) {
        const uint32_t step = shift >= 8u ? 8u : shift;
        const uint32_t nd = 1u << step;
        for (uint32_t i = tid; i < nd; i += NT) sm.hist[i] = 0;
        __syncthreads();
        for (uint32_t j = tid; j < n; j += NT) {
            const uint32_t u = sm.ekey[j];
            if (shift >= 32u || (u >> shift) == prefix)
                atomicAdd(&sm.hist[(u >> (shift - step)) & (nd - 1u)], 1u);
        }
        __syncthreads();
        pd_qsa_bin_from_top<NT>(sm.hist, nd, want, sm.ws, &sm.bin, &sm.above);
        want -= sm.above;
        prefix = (prefix << step) | sm.bin;
        shift -= step;
        __syncthreads();
    }
    // prefix = T, the k-th largest key; take every key > T and the `want`
    // keys == T of the lowest ids
    const uint32_t t = prefix;
    if (tid == 0) sm.m = 0;
    __syncthreads();
    for (uint32_t j = tid; j < n; j += NT) {
        if (sm.ekey[j] == t) atomicAdd(&sm.m, 1u);
    }
    __syncthreads();
    const uint32_t m = sm.m;
    if (m > want && m > 64u) {
        // many exact ties at T: the ordered pass ranks them by id
        pd_qsa_select_ordered<NT>(sc, nb, t, want, out, sm.ws);
        return;
    }
    // the taken ids, compacted (exactly k) - hist doubles as the sort buffer
    uint32_t* srt = sm.hist;
    if (tid == 0) sm.n = 0;
    __syncthreads();
    for (uint32_t j = tid; j < n; j += NT) {
        const uint32_t u = sm.ekey[j];
        bool take = u > t;
        if (u == t) {
            uint32_t rank = 0;   // ties at T below this id
            for (uint32_t q = 0; q < n; ++q) rank += (sm.ekey[q] == t && sm.eid[q] < sm.eid[j]) ? 1u : 0u;
            take = rank < want;
        }
        if (take) srt[atomicAdd(&sm.n, 1u)] = sm.eid[j];
    }
    __syncthreads();
    for (uint32_t i = k + tid; i < PD_QSA_SEL_SORT; i += NT) srt[i] = 0xffffffffu;
    __syncthreads();
    // ascending block ids: bitonic over PD_QSA_SEL_SORT
    for (uint32_t size = 2; size <= PD_QSA_SEL_SORT; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint32_t i = tid; i < PD_QSA_SEL_SORT / 2u; i += NT) {
                const uint32_t lo = 2u * i - (i & (stride - 1u));
                const uint32_t hi2 = lo + stride;
                const bool up = (lo & size) == 0;
                const uint32_t a = srt[lo], b2 = srt[hi2];
                if ((a > b2) == up) {
                    srt[lo] = b2;
                    srt[hi2] = a;
                }
            }
            __syncthreads();
        }
    }
    for (uint32_t i = tid; i < k; i += NT) out[i] = srt[i];
}

// The two-read select of one row (nb > k): see the comment above.
static __device__ void pd_qsa_sel_row(PdQsaSel& sm, const float* __restrict__ sc, uint32_t nb,
                                      uint32_t k, uint32_t* __restrict__ out) {
    constexpr uint32_t NT = PD_QSA_SEL_THREADS;
    const uint32_t tid = threadIdx.x;
    const bool vec = (((uintptr_t)sc) & 15u) == 0;
    const uint32_t n4 = vec ? nb / 4u : 0u;
    // Read 1 (and refinements): the keys matching `prefix` above `shift`
    // counted by their next digit. Level 0 is the top 12 bits.
    uint32_t prefix = 0, shift = 20, bits = 12, want = k, above = 0;
    for (;;) {
        const uint32_t digits = 1u << bits;
        for (uint32_t i = tid; i < digits; i += NT) sm.hist[i] = 0;
        __syncthreads();
        const uint32_t hi = shift + bits;   // prefix holds the key above hi
        auto count = [&](uint32_t u, bool on) {
            const bool match = on && (hi >= 32u || (u >> hi) == prefix);
            pd_qsa_hist_add(sm.hist, (u >> shift) & (digits - 1u), match);
        };
        for (uint32_t c = 0; c < n4; c += NT) {
            const uint32_t i = c + tid;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i < n4) v = reinterpret_cast<const float4*>(sc)[i];
            const bool on = i < n4;
            count(pd_qsa_key(v.x), on);
            count(pd_qsa_key(v.y), on);
            count(pd_qsa_key(v.z), on);
            count(pd_qsa_key(v.w), on);
        }
        for (uint32_t c = 4u * n4; c < nb; c += NT) {
            const uint32_t i = c + tid;
            count(i < nb ? pd_qsa_key(sc[i]) : 0u, i < nb);
        }
        __syncthreads();
        pd_qsa_bin_from_top<NT>(sm.hist, digits, want, sm.ws, &sm.bin, &sm.above);
        const uint32_t b = sm.bin;
        const uint32_t in_bin = sm.hist[b];
        above += sm.above;
        want -= sm.above;
        prefix = (hi >= 32u ? 0u : prefix << (hi - shift)) | b;
        __syncthreads();
        if (above + in_bin <= PD_QSA_SEL_CAP) break;
        if (shift == 0) {
            // every bit fixed and the ties still overflow: the key is T
            pd_qsa_select_ordered<NT>(sc, nb, prefix, want, out, sm.ws);
            return;
        }
        bits = shift >= 8u ? 8u : shift;
        shift -= bits;
    }
    // Read 2: every key above the bin (taken) or in it (a candidate).
    if (tid == 0) sm.n = 0;
    __syncthreads();
    auto keep = [&](uint32_t u, uint32_t i) {
        if ((u >> shift) >= prefix) {
            const uint32_t at = atomicAdd(&sm.n, 1u);
            sm.ekey[at] = u;
            sm.eid[at] = i;
        }
    };
    for (uint32_t c = 0; c < n4; c += NT) {
        const uint32_t i = c + tid;
        if (i < n4) {
            const float4 v = reinterpret_cast<const float4*>(sc)[i];
            keep(pd_qsa_key(v.x), 4u * i);
            keep(pd_qsa_key(v.y), 4u * i + 1u);
            keep(pd_qsa_key(v.z), 4u * i + 2u);
            keep(pd_qsa_key(v.w), 4u * i + 3u);
        }
    }
    for (uint32_t i = 4u * n4 + tid; i < nb; i += NT) keep(pd_qsa_key(sc[i]), i);
    __syncthreads();
    const uint32_t n = sm.n;
    __syncthreads();
    pd_qsa_sel_finish(sm, n, prefix, shift, want, k, sc, nb, out);
}

__global__ __launch_bounds__(PD_QSA_SEL_THREADS) void pd_q4x_qsa_select_kernel(
    const float* __restrict__ scores, const uint32_t* __restrict__ pos,
    uint32_t* __restrict__ sel, uint32_t* __restrict__ cnt, uint32_t row0, uint32_t cap,
    uint32_t cr, uint32_t k) {
    __shared__ PdQsaSel sm;
    const uint32_t br = blockIdx.x, r = row0 + br, tid = threadIdx.x;
    const uint32_t nb = (pos[r] + 1u) / cr;
    uint32_t* out = sel + (size_t)r * k;
    if (nb <= k) {   // everything is selected
        for (uint32_t i = tid; i < nb; i += PD_QSA_SEL_THREADS) out[i] = i;
        if (tid == 0) cnt[r] = nb;
        return;
    }
    pd_qsa_sel_row(sm, scores + (size_t)br * cap, nb, k, out);
    if (tid == 0) cnt[r] = k;
}

// ---------------------------------------------------------------- top-k, one read
//
// With the scorer's group maxima (slot 1088: the largest key of every 16
// blocks of a row, `gmax[br * ceil(cap/16) + g]`) the select reads a row's
// scores once. The k-th largest maximum's 12-bit bin `lo` bounds T from
// below: at least k groups reach it, each by its own largest key, so at
// least k keys lie in bins >= lo, and the k largest are among them. One read
// appends every such key to shared memory and the rest is
// `pd_qsa_sel_finish` over all of them - exact by construction. The maxima
// are 1/16 of the scores; a row that collects more than the buffer holds
// (a long stretch of uniformly high scores) or has fewer than k groups takes
// the two-read select.
__global__ __launch_bounds__(PD_QSA_SEL_THREADS) void pd_q4x_qsa_select_gmax_kernel(
    const float* __restrict__ scores, const uint32_t* __restrict__ gmax,
    const uint32_t* __restrict__ pos, uint32_t* __restrict__ sel, uint32_t* __restrict__ cnt,
    uint32_t row0, uint32_t cap, uint32_t cr, uint32_t k) {
    constexpr uint32_t NT = PD_QSA_SEL_THREADS;
    __shared__ PdQsaSel sm;
    const uint32_t br = blockIdx.x, r = row0 + br, tid = threadIdx.x;
    const uint32_t nb = (pos[r] + 1u) / cr;
    uint32_t* out = sel + (size_t)r * k;
    if (nb <= k) {   // everything is selected
        for (uint32_t i = tid; i < nb; i += NT) out[i] = i;
        if (tid == 0) cnt[r] = nb;
        return;
    }
    const float* sc = scores + (size_t)br * cap;
    const uint32_t m = (nb + 15u) / 16u;
    if (m < k) {
        pd_qsa_sel_row(sm, sc, nb, k, out);
        if (tid == 0) cnt[r] = k;
        return;
    }
    const uint32_t* gm = gmax + (size_t)br * ((cap + 15u) / 16u);
    for (uint32_t i = tid; i < PD_QSA_SEL_BINS; i += NT) sm.hist[i] = 0;
    if (tid == 0) sm.n = 0;
    __syncthreads();
    for (uint32_t c = 0; c < m; c += NT) {
        const uint32_t i = c + tid;
        const bool on = i < m;
        pd_qsa_hist_add(sm.hist, on ? gm[i] >> 20 : 0u, on);
    }
    __syncthreads();
    pd_qsa_bin_from_top<NT>(sm.hist, PD_QSA_SEL_BINS, k, sm.ws, &sm.bin, &sm.above);
    const uint32_t lo = sm.bin;
    // the one read: every key in a bin >= lo
    auto keep = [&](uint32_t u, uint32_t i) {
        if ((u >> 20) >= lo) {
            const uint32_t at = atomicAdd(&sm.n, 1u);
            if (at < PD_QSA_SEL_CAP) {
                sm.ekey[at] = u;
                sm.eid[at] = i;
            }
        }
    };
    const bool vec = (((uintptr_t)sc) & 15u) == 0;
    const uint32_t n4 = vec ? nb / 4u : 0u;
    for (uint32_t c = 0; c < n4; c += NT) {
        const uint32_t i = c + tid;
        if (i < n4) {
            const float4 v = reinterpret_cast<const float4*>(sc)[i];
            keep(pd_qsa_key(v.x), 4u * i);
            keep(pd_qsa_key(v.y), 4u * i + 1u);
            keep(pd_qsa_key(v.z), 4u * i + 2u);
            keep(pd_qsa_key(v.w), 4u * i + 3u);
        }
    }
    for (uint32_t i = 4u * n4 + tid; i < nb; i += NT) keep(pd_qsa_key(sc[i]), i);
    __syncthreads();
    const uint32_t n = sm.n;
    __syncthreads();
    if (n > PD_QSA_SEL_CAP) {
        pd_qsa_sel_row(sm, sc, nb, k, out);
    } else {
        pd_qsa_sel_finish(sm, n, 0u, 32u, k, k, sc, nb, out);
    }
    if (tid == 0) cnt[r] = k;
}

PD_EXPORT
int pd_q4x_qsa_topk(const void* scores, const void* pos, void* sel, void* cnt, uint32_t row0,
                    uint32_t rows, uint32_t cap, uint32_t cr, uint32_t k, void* stream) {
    if (rows == 0) return 0;
    if (cr == 0 || k == 0) return -1;
    // PADDOCK_QSA_SEL_RADIX=1 pins the five-read radix select (A/B; the
    // same blocks either way)
    static const bool radix = pd_env("PADDOCK_QSA_SEL_RADIX") != nullptr;
    if (!radix && k <= PD_QSA_SEL_SORT && k <= PD_QSA_SEL_CAP) {
        pd_q4x_qsa_select_kernel<<<rows, PD_QSA_SEL_THREADS, 0, (cudaStream_t)stream>>>(
            (const float*)scores, (const uint32_t*)pos, (uint32_t*)sel, (uint32_t*)cnt, row0, cap,
            cr, k);
        return pd_launch_status();
    }
    pd_q4x_qsa_topk_kernel<<<rows, PD_QSA_TOPK_THREADS, 0, (cudaStream_t)stream>>>(
        (const float*)scores, (const uint32_t*)pos, (uint32_t*)sel, (uint32_t*)cnt, row0, cap,
        cr, k);
    return pd_launch_status();
}

// slot 1089: slot 665 with the scorer's group maxima (slot 1088's `gmax`):
// the one-read select, the same blocks in the same order. The radix pin and
// a k past the shared buffers take slot 665's kernels as they are.
PD_EXPORT
int pd_q4x_qsa_topk_gmax(const void* scores, const void* gmax, const void* pos, void* sel,
                         void* cnt, uint32_t row0, uint32_t rows, uint32_t cap, uint32_t cr,
                         uint32_t k, void* stream) {
    if (rows == 0) return 0;
    if (cr == 0 || k == 0) return -1;
    static const bool radix = pd_env("PADDOCK_QSA_SEL_RADIX") != nullptr;
    if (radix || k > PD_QSA_SEL_SORT || k > PD_QSA_SEL_CAP)
        return pd_q4x_qsa_topk(scores, pos, sel, cnt, row0, rows, cap, cr, k, stream);
    pd_q4x_qsa_select_gmax_kernel<<<rows, PD_QSA_SEL_THREADS, 0, (cudaStream_t)stream>>>(
        (const float*)scores, (const uint32_t*)gmax, (const uint32_t*)pos, (uint32_t*)sel,
        (uint32_t*)cnt, row0, cap, cr, k);
    return pd_launch_status();
}

// =====================================================================
// Part 3: attention over the selection.
//
// Row r (a query at position p, slot s) attends to the tokens of its
// selected blocks - sel[r*k .. r*k+cnt[r]], ascending, 4 tokens each - then
// its tail [cr*nb, p], nb = (p+1)/cr. With nb <= k the selection is every
// block and this is exactly causal dense attention. All heads of a kv group
// share the selection (one per token per layer, as the reference).
//
// SIMT gather, correctness-first: grid (rows, kv heads, splits), one CTA per
// kv head's G query heads, a split's share of the row's tokens walked in
// tiles of 16 through shared memory (K rows padded one float against bank
// conflicts), f32 online softmax per head, each thread one output dim for
// all G heads. Split partials (acc, m, l) merge in pd_q4x_qsa_combine. The
// KV is the lane's slot-major cache (row = slot*max_ctx + position), f16 or
// unscaled e4m3 read through pd_kv_load. The tensor-core form is its own
// perf rung; this one is the parity anchor.
#define PD_QSA_TT 16u
#define PD_QSA_G_MAX 16u

//
// PAGED (slot 695): K/V in a block pool [n_blocks, 16, kv_dim]; token tp of
// slot s is row block_tables[s*bps + tp/16]*16 + tp%16, resolved once per
// token per tile into the row list the staging already reads.
template <typename KV, bool PAGED = false>
__global__ __launch_bounds__(256) void pd_q4x_qsa_attn_kernel(
    const float* __restrict__ q, const KV* __restrict__ kc, const KV* __restrict__ vc,
    const uint32_t* __restrict__ pos, const uint32_t* __restrict__ slots,
    const uint32_t* __restrict__ sel, const uint32_t* __restrict__ cnt,
    float* __restrict__ part_o, float* __restrict__ part_ml, uint32_t nh, uint32_t nkv,
    uint32_t hd, uint32_t max_ctx, uint32_t k, uint32_t cr, float scale,
    const uint32_t* __restrict__ block_tables = nullptr, uint32_t bps = 0) {
    extern __shared__ float sm[];
    const uint32_t G = nh / nkv;
    const uint32_t r = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, ns = gridDim.z;
    const uint32_t tid = threadIdx.x;
    float* qs = sm;                                // [G][hd]
    float* ks = qs + G * hd;                       // [TT][hd+1]
    float* vs = ks + PD_QSA_TT * (hd + 1u);        // [TT][hd]
    float* ps = vs + PD_QSA_TT * hd;               // [G][TT]
    float* hs = ps + G * PD_QSA_TT;                // [G]: this tile's rescale
    uint32_t* ts = reinterpret_cast<uint32_t*>(hs + PD_QSA_G_MAX);   // [TT] kv rows

    const uint32_t p = pos[r], s = slots[r];
    const uint32_t nb = (p + 1u) / cr;
    const uint32_t c = cnt[r];
    const uint32_t ntok = c * cr + (p + 1u - nb * cr);
    const uint32_t per = (ntok + ns - 1u) / ns;
    const uint32_t t0 = sp * per, t1 = min(ntok, t0 + per);
    const uint32_t* rs = sel + (size_t)r * k;
    const size_t kvw = (size_t)nkv * hd;           // one cache row, elements

    for (uint32_t i = tid; i < G * hd; i += blockDim.x) {
        qs[i] = q[((size_t)r * nh + kvh * G) * hd + i] * scale;
    }
    float m_run = -3.0e38f, l_run = 0.0f;          // per head, in thread h < G
    float acc[PD_QSA_G_MAX];
#pragma unroll
    for (uint32_t g = 0; g < PD_QSA_G_MAX; ++g) acc[g] = 0.0f;
    __syncthreads();

    for (uint32_t tb = t0; tb < t1; tb += PD_QSA_TT) {
        const uint32_t nt = min(PD_QSA_TT, t1 - tb);
        if (tid < nt) {
            const uint32_t t = tb + tid;           // this row's t-th token
            const uint32_t tp = t < c * cr ? rs[t / cr] * cr + t % cr : nb * cr + (t - c * cr);
            if constexpr (PAGED) {
                ts[tid] = block_tables[(size_t)s * bps + (tp >> 4)] * 16u + (tp & 15u);
            } else {
                ts[tid] = s * max_ctx + tp;
            }
        }
        __syncthreads();
        for (uint32_t i = tid; i < nt * hd; i += blockDim.x) {
            const uint32_t j = i / hd, d = i % hd;
            if constexpr (pd_is_kv4<KV>::v) {
                // NVFP4 head rows (attn/kv_nvf4.cuh): hd is 256 here
                const size_t row = ((size_t)ts[j] * nkv + kvh) * PD_KV4_ROW;
                ks[j * (hd + 1u) + d] = pd_kv4_val((const unsigned char*)kc + row, d);
                vs[j * hd + d] = pd_kv4_val((const unsigned char*)vc + row, d);
            } else {
                const size_t off = (size_t)ts[j] * kvw + (size_t)kvh * hd + d;
                ks[j * (hd + 1u) + d] = pd_kv_load(kc[off]);
                vs[j * hd + d] = pd_kv_load(vc[off]);
            }
        }
        __syncthreads();
        // scores: one thread per (head, token)
        for (uint32_t i = tid; i < G * PD_QSA_TT; i += blockDim.x) {
            const uint32_t g = i / PD_QSA_TT, j = i % PD_QSA_TT;
            float d0 = -3.0e38f;
            if (j < nt) {
                const float* qg = qs + g * hd;
                const float* kj = ks + j * (hd + 1u);
                float a = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) a = fmaf(qg[d], kj[d], a);
                d0 = a;
            }
            ps[g * PD_QSA_TT + j] = d0;
        }
        __syncthreads();
        // online softmax: thread g owns head g's running (m, l)
        if (tid < G) {
            float mx = m_run;
            for (uint32_t j = 0; j < nt; ++j) mx = fmaxf(mx, ps[tid * PD_QSA_TT + j]);
            const float alpha = __expf(m_run - mx);
            float sum = 0.0f;
            for (uint32_t j = 0; j < PD_QSA_TT; ++j) {
                const float e = j < nt ? __expf(ps[tid * PD_QSA_TT + j] - mx) : 0.0f;
                ps[tid * PD_QSA_TT + j] = e;
                sum += e;
            }
            l_run = l_run * alpha + sum;
            m_run = mx;
            hs[tid] = alpha;
        }
        __syncthreads();
        // P.V: thread d owns output dim d of every head
        for (uint32_t d = tid; d < hd; d += blockDim.x) {
            for (uint32_t g = 0; g < G; ++g) {
                float a = acc[g] * hs[g];
                for (uint32_t j = 0; j < nt; ++j) a = fmaf(ps[g * PD_QSA_TT + j], vs[j * hd + d], a);
                acc[g] = a;
            }
        }
        __syncthreads();
    }
    const size_t pbase = (((size_t)r * nkv + kvh) * ns + sp) * G;
    for (uint32_t d = tid; d < hd; d += blockDim.x) {
        for (uint32_t g = 0; g < G; ++g) part_o[(pbase + g) * hd + d] = acc[g];
    }
    if (tid < G) {
        part_ml[(pbase + tid) * 2u] = m_run;
        part_ml[(pbase + tid) * 2u + 1u] = l_run;
    }
}

template <bool PAGED>
static int pd_q4x_qsa_attn_go(const void* q, const void* kc, const void* vc, const void* pos,
                              const void* slots, const void* block_tables, uint32_t bps,
                              const void* sel, const void* cnt, void* part_o, void* part_ml,
                              uint32_t rows, uint32_t nh, uint32_t nkv, uint32_t hd,
                              uint32_t max_ctx, uint32_t k, uint32_t cr, uint32_t splits,
                              float scale, uint32_t kv_dtype, void* stream) {
    if (rows == 0) return 0;
    if (nkv == 0 || nh % nkv != 0 || nh / nkv > PD_QSA_G_MAX || hd == 0 || hd > 256 ||
        cr == 0 || splits == 0)
        return -1;
    const uint32_t G = nh / nkv;
    // an f32 accumulator per head per thread covers hd <= blockDim
    const size_t smem = sizeof(float) * ((size_t)G * hd + PD_QSA_TT * (hd + 1u) +
                                         PD_QSA_TT * hd + G * PD_QSA_TT + PD_QSA_G_MAX) +
                        sizeof(uint32_t) * PD_QSA_TT;
    dim3 grid(rows, nkv, splits);
    const auto bt = (const uint32_t*)block_tables;
    if (kv_dtype == PD_KV4_TAG) {
        if (hd != PD_KV4_HD) return -1;
        cudaFuncSetAttribute(pd_q4x_qsa_attn_kernel<pd_kv4_t, PAGED>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        pd_q4x_qsa_attn_kernel<pd_kv4_t, PAGED><<<grid, 256, smem, (cudaStream_t)stream>>>(
            (const float*)q, (const pd_kv4_t*)kc, (const pd_kv4_t*)vc, (const uint32_t*)pos,
            (const uint32_t*)slots, (const uint32_t*)sel, (const uint32_t*)cnt,
            (float*)part_o, (float*)part_ml, nh, nkv, hd, max_ctx, k, cr, scale, bt, bps);
    } else if (kv_dtype == PD_KV_FP8_E4M3) {
        cudaFuncSetAttribute(pd_q4x_qsa_attn_kernel<__nv_fp8_e4m3, PAGED>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        pd_q4x_qsa_attn_kernel<__nv_fp8_e4m3, PAGED><<<grid, 256, smem, (cudaStream_t)stream>>>(
            (const float*)q, (const __nv_fp8_e4m3*)kc, (const __nv_fp8_e4m3*)vc,
            (const uint32_t*)pos, (const uint32_t*)slots, (const uint32_t*)sel,
            (const uint32_t*)cnt, (float*)part_o, (float*)part_ml, nh, nkv, hd, max_ctx, k, cr,
            scale, bt, bps);
    } else {
        cudaFuncSetAttribute(pd_q4x_qsa_attn_kernel<__half, PAGED>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        pd_q4x_qsa_attn_kernel<__half, PAGED><<<grid, 256, smem, (cudaStream_t)stream>>>(
            (const float*)q, (const __half*)kc, (const __half*)vc, (const uint32_t*)pos,
            (const uint32_t*)slots, (const uint32_t*)sel, (const uint32_t*)cnt,
            (float*)part_o, (float*)part_ml, nh, nkv, hd, max_ctx, k, cr, scale, bt, bps);
    }
    return pd_launch_status();
}

PD_EXPORT
int pd_q4x_qsa_attn(const void* q, const void* kc, const void* vc, const void* pos,
                    const void* slots, const void* sel, const void* cnt, void* part_o,
                    void* part_ml, uint32_t rows, uint32_t nh, uint32_t nkv, uint32_t hd,
                    uint32_t max_ctx, uint32_t k, uint32_t cr, uint32_t splits, float scale,
                    uint32_t kv_dtype, void* stream) {
    if (kv_dtype > PD_KV_FP8_E4M3) return -1;   // NVFP4 pools take slot 1049
    return pd_q4x_qsa_attn_go<false>(q, kc, vc, pos, slots, nullptr, 0u, sel, cnt, part_o,
                                     part_ml, rows, nh, nkv, hd, max_ctx, k, cr, splits, scale,
                                     kv_dtype, stream);
}

// slot 695: pd_q4x_qsa_attn over a paged pool - `block_tables` +
// `blocks_per_slot` after `slots`, no max_ctx. Bit-identical to the dense
// entry over the same keys.
PD_EXPORT
int pd_q4x_qsa_attn_paged(const void* q, const void* pool_k, const void* pool_v,
                          const void* pos, const void* slots, const void* block_tables,
                          uint32_t blocks_per_slot, const void* sel, const void* cnt,
                          void* part_o, void* part_ml, uint32_t rows, uint32_t nh, uint32_t nkv,
                          uint32_t hd, uint32_t k, uint32_t cr, uint32_t splits, float scale,
                          uint32_t kv_dtype, void* stream) {
    if (kv_dtype > PD_KV_FP8_E4M3) return -1;   // NVFP4 pools take slot 1049
    return pd_q4x_qsa_attn_go<true>(q, pool_k, pool_v, pos, slots, block_tables,
                                    blocks_per_slot, sel, cnt, part_o, part_ml, rows, nh, nkv,
                                    hd, 0u, k, cr, splits, scale, kv_dtype, stream);
}

// Merge the split partials: per (row, head), out = sum_s acc_s e^(m_s-M) /
// sum_s l_s e^(m_s-M). grid (rows, nh), one thread per dim.
__global__ void pd_q4x_qsa_combine_kernel(const float* __restrict__ part_o,
                                          const float* __restrict__ part_ml,
                                          float* __restrict__ out, uint32_t nh, uint32_t nkv,
                                          uint32_t hd, uint32_t ns) {
    const uint32_t r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const uint32_t G = nh / nkv, kvh = h / G, g = h % G;
    const size_t base = ((size_t)r * nkv + kvh) * ns;
    float M = -3.0e38f;
    for (uint32_t s = 0; s < ns; ++s) M = fmaxf(M, part_ml[((base + s) * G + g) * 2u]);
    float L = 0.0f, a = 0.0f;
    for (uint32_t s = 0; s < ns; ++s) {
        const size_t e = (base + s) * G + g;
        const float w = __expf(part_ml[e * 2u] - M);
        L += part_ml[e * 2u + 1u] * w;
        a += part_o[e * hd + d] * w;
    }
    out[((size_t)r * nh + h) * hd + d] = a / L;
}

PD_EXPORT
int pd_q4x_qsa_combine(const void* part_o, const void* part_ml, void* out, uint32_t rows,
                       uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t splits, void* stream) {
    if (rows == 0) return 0;
    if (nkv == 0 || nh % nkv != 0 || hd == 0 || hd > 1024 || splits == 0) return -1;
    pd_q4x_qsa_combine_kernel<<<dim3(rows, nh), hd, 0, (cudaStream_t)stream>>>(
        (const float*)part_o, (const float*)part_ml, (float*)out, nh, nkv, hd, splits);
    return pd_launch_status();
}

// =====================================================================
// Part 3b: attention over the selection on tensor cores.
//
// The same contract as pd_q4x_qsa_attn (split partials + (m, l) per head of
// the kv group, one CTA per (row, kv head, split), consumed by
// pd_q4x_qsa_combine) on f16 mma.sync. A kv group's G <= 16 query heads are
// ONE 16-row MMA tile - the shape SGLang's SM121 decode kernel for this
// model uses (studied, not copied) - so the whole walk is:
//   - Q (f16) staged once; every warp keeps its A fragments for all HD/16
//     k-steps in registers for the whole walk;
//   - PT gathered tokens per tile: each token's K and V row (HD f16 = one
//     contiguous 2*HD-byte run of the slot-major cache) cp.async'd into a
//     double-buffered stage - a selected block is 4 consecutive rows, the
//     tail follows - the next tile's gather in flight behind this tile's math;
//   - scores Q.K^T: warp w takes the tile's 8-token column subtiles w, w+4..;
//   - online softmax warp-parallel over the tile's rows (lane = position);
//   - P.V: A = the f16 weights, B = V via ldmatrix.trans, f32 accumulators;
//     warp w owns output dims [64w, 64w+64).
// The skeleton is the pack's FA-lite spec-verify tile (attn/decode_spec.cuh:
// pads, fragment addressing, the in-place e4m3 widening), with the walk's
// contiguous position range replaced by the row's gathered token list and
// 4 warps per CTA - one 16-row tile has no work for 8. Padded Q rows are
// zero queries: finite scores, their outputs never written.
//
// Numerics: the dense f16 attention kernels' class (f16 Q/K/P operands, f32
// accumulate and softmax state); the SIMT kernel above stays the f32 parity
// anchor and the fallback for shapes this one does not take.
#define PD_QSA_MMA_WARPS 4u
#ifndef PD_QSA_MMA_PT
#define PD_QSA_MMA_PT 16u
#endif

//
// PAGED (slot 696): K/V in a block pool [n_blocks, 16, kv_dim]. A selected
// block's 4 tokens sit in one 16-token page, and so does the tail (under 4
// tokens, inside one block), so the selection list is translated once at
// entry - each block's pool row, not its id - plus one tail row, and the
// gather's per-line address stays the dense form's add.
template <typename KV, uint32_t HD, uint32_t PT, bool PAGED = false>
__global__ void __launch_bounds__(PD_QSA_MMA_WARPS * 32u) pd_q4x_qsa_attn_mma_kernel(
    const float* __restrict__ q, const KV* __restrict__ kc, const KV* __restrict__ vc,
    const uint32_t* __restrict__ pos, const uint32_t* __restrict__ slots,
    const uint32_t* __restrict__ sel, const uint32_t* __restrict__ cnt,
    float* __restrict__ part_o, float* __restrict__ part_ml, uint32_t nh, uint32_t nkv,
    uint32_t max_ctx, uint32_t k, float scale,
    const uint32_t* __restrict__ block_tables = nullptr, uint32_t bps = 0) {
#if PD_FA_OK
    // the 1-byte classes stage their raw rows and widen them in shared
    // memory: e4m3 (F8) by element, NVFP4 (NV4, attn/kv_nvf4.cuh) by
    // 144-byte head row - 8 code lines then 1 scale line
    constexpr bool NV4 = pd_is_kv4<KV>::v;
    constexpr bool RAW = sizeof(KV) == 1;
    constexpr bool F8 = RAW && !NV4;
    constexpr uint32_t NT = PD_QSA_MMA_WARPS * 32u;
    constexpr uint32_t KP = HD + 8u;       // half row stride: ldmatrix rows off the bank period
    constexpr uint32_t PP = PT + 1u;       // f32 score row stride
    constexpr uint32_t FP = PT + 8u;       // f16 weight row stride
    constexpr uint32_t KS = HD / 16u;      // k-steps of one score
    constexpr uint32_t SL = HD / 64u;      // 64-dim output slices
    constexpr uint32_t SPW = (SL + PD_QSA_MMA_WARPS - 1u) / PD_QSA_MMA_WARPS;
    // a staged head row: its bytes and 16-byte lines; the widening takes
    // WL chunks a row (NV4: one per code line, its two scale bytes beside it)
    constexpr uint32_t RB = NV4 ? PD_KV4_ROW : F8 ? HD : HD * 2u;
    constexpr uint32_t LINES = RB / 16u;
    constexpr uint32_t WL = NV4 ? PD_KV4_CODES / 16u : LINES;
    constexpr uint32_t CH = PT * WL / NT;                 // widening chunks per thread
    static_assert(PT % 16u == 0u && PT <= 32u, "one lane per tile position");
    static_assert(HD % 64u == 0u && HD <= 256u, "64-dim output slices");
    static_assert(!NV4 || HD == PD_KV4_HD, "NVFP4 rows are 256 wide");
    static_assert(!RAW || (PT * WL) % NT == 0u, "whole widening chunks per thread");

    const uint32_t r = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, ns = gridDim.z;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t G = nh / nkv;
    const uint32_t p = pos[r], s = slots[r];
    const uint32_t nb = (p + 1u) >> 2;
    const uint32_t c = cnt[r];
    const uint32_t ntok = c * 4u + (p + 1u - nb * 4u);
    // splits own whole tiles where they can: fewer partial tiles
    const uint32_t per = ((ntok + ns - 1u) / ns + PT - 1u) / PT * PT;
    const uint32_t t0 = min(ntok, sp * per), t1 = min(ntok, t0 + per);
    const size_t kvw = (size_t)nkv * HD;

    extern __shared__ __align__(16) unsigned char qsa_sm[];
    __half* s_q = (__half*)qsa_sm;                           // [16][KP]
    __half* s_kv = s_q + 16u * KP;                           // [2 buf][K,V][PT][KP]
    float* s_p = (float*)(s_kv + 4u * PT * KP);              // [16][PP]
    float* s_m = s_p + 16u * PP;                             // [16] x3
    float* s_l = s_m + 16u;
    float* s_corr = s_l + 16u;
    __half* s_pf = (__half*)(s_corr + 16u);                  // [16][FP]
    uint32_t* s_blk = (uint32_t*)(s_pf + 16u * FP);          // [k]

    for (uint32_t i = tid; i < c; i += NT) {
        const uint32_t b = sel[(size_t)r * k + i];
        if constexpr (PAGED) {
            s_blk[i] = block_tables[(size_t)s * bps + (b >> 2)] * 16u + (b & 3u) * 4u;
        } else {
            s_blk[i] = b;
        }
    }
    for (uint32_t i = tid; i < 16u * HD; i += NT) {
        const uint32_t g = i / HD, d = i % HD;
        s_q[g * KP + d] = g < G ? __float2half(q[((size_t)r * nh + kvh * G + g) * HD + d])
                                : __half(0.0f);
    }
    if (tid < 16u) { s_m[tid] = -INFINITY; s_l[tid] = 0.0f; }
    __syncthreads();

    uint32_t af[KS][4];
#pragma unroll
    for (uint32_t ks = 0; ks < KS; ++ks) {
        pd_ldm_x4(af[ks], (const unsigned char*)(s_q + (lane & 15u) * KP + ks * 16u +
                                                 ((lane >> 4) ? 8u : 0u)));
    }
    float o_acc[SPW][8][4];
#pragma unroll
    for (uint32_t a = 0; a < SPW; ++a)
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b)
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) o_acc[a][b][e] = 0.0f;

    // the token list: selected blocks' 4 rows each, then the tail
    const uint32_t c4 = c * 4u, nb4 = nb * 4u;
    uint32_t tail0 = 0u;   // paged: the tail's first pool row (only when there is a tail)
    if constexpr (PAGED) {
        if (p + 1u > nb4)
            tail0 = block_tables[(size_t)s * bps + (nb4 >> 4)] * 16u + (nb4 & 15u);
    }
    auto cache_row = [&](uint32_t t) -> size_t {
        if constexpr (PAGED) {
            return t < c4 ? (size_t)s_blk[t >> 2] + (t & 3u) : (size_t)tail0 + (t - c4);
        } else {
            const uint32_t tp = t < c4 ? s_blk[t >> 2] * 4u + (t & 3u) : nb4 + (t - c4);
            return (size_t)s * max_ctx + tp;
        }
    };
    // issue tile [tb, tb+n) into buffer bf. f16: each 16-byte line straight
    // to its half row. e4m3 / NVFP4: the raw byte row into the region's upper
    // byte strip, widened in place after the wait. f16 V rows past n are
    // zeroed here (a stale or never-written half can be Inf/NaN, and 0-weight
    // x NaN poisons the accumulator); the raw classes zero them in the
    // widening.
    auto stage = [&](uint32_t bf, uint32_t tb) {
        const uint32_t n = min(PT, t1 - tb);
        for (uint32_t i = tid; i < 2u * n * LINES; i += NT) {
            const uint32_t kvsel = i / (n * LINES), j = i - kvsel * n * LINES;
            const uint32_t pp = j / LINES, l = j - pp * LINES;
            const char* src =
                NV4 ? (const char*)(kvsel ? vc : kc) +
                          (cache_row(tb + pp) * nkv + kvh) * (size_t)PD_KV4_ROW
                    : (const char*)((kvsel ? vc : kc) + cache_row(tb + pp) * kvw +
                                    (size_t)kvh * HD);
            __half* region = s_kv + (size_t)(bf * 2u + kvsel) * PT * KP;
            if (RAW) {
                char* strip = (char*)region + (size_t)PT * KP + (size_t)pp * RB;
                pd_attn_cpa16(strip + l * 16u, src + l * 16u);
            } else {
                pd_attn_cpa16((char*)(region + (size_t)pp * KP) + l * 16u,
                              (const char*)src + l * 16u);
            }
        }
        pd_attn_cpa_commit();
        if (!RAW && n < PT) {
            __half* vreg = s_kv + (size_t)(bf * 2u + 1u) * PT * KP;
            for (uint32_t i = tid; i < (PT - n) * (HD / 8u); i += NT) {
                const uint32_t pp = n + i / (HD / 8u), l = i % (HD / 8u);
                *(uint4*)(vreg + (size_t)pp * KP + l * 8u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if (t0 < t1) stage(0u, t0);
    uint32_t bf = 0;
    for (uint32_t tb = t0; tb < t1; tb += PT, bf ^= 1u) {
        const uint32_t n_t = min(PT, t1 - tb);
        const bool more = tb + PT < t1;
        if (more) stage(bf ^ 1u, tb + PT);
        if (more) pd_attn_cpa_wait1(); else pd_attn_cpa_wait0();
        __syncthreads();
        const __half* kbuf = s_kv + (size_t)(bf * 2u) * PT * KP;
        const __half* vbuf = kbuf + (size_t)PT * KP;

        if constexpr (NV4) {
            // widen the staged NVFP4 rows in place, K then V: each chunk is
            // one code line (32 values) and its two scale bytes, read to
            // registers before the barrier, then 32 exact halves written
            // over the strip. Rows >= n_t read as zero codes and scales.
#pragma unroll
            for (uint32_t kvsel = 0; kvsel < 2u; ++kvsel) {
                __half* region = s_kv + (size_t)(bf * 2u + kvsel) * PT * KP;
                const char* strip = (const char*)region + (size_t)PT * KP;
                uint4 rg[CH];
                uint32_t sg[CH];
#pragma unroll
                for (uint32_t ci = 0; ci < CH; ++ci) {
                    const uint32_t ch = tid + ci * NT, pp = ch / WL, l = ch - pp * WL;
                    const char* row = strip + (size_t)pp * RB;
                    rg[ci] = pp < n_t ? *(const uint4*)(row + l * 16u) : make_uint4(0u, 0u, 0u, 0u);
                    sg[ci] = pp < n_t ? (uint32_t)*(const unsigned short*)(row + PD_KV4_CODES + 2u * l)
                                      : 0u;
                }
                __syncthreads();
#pragma unroll
                for (uint32_t ci = 0; ci < CH; ++ci) {
                    const uint32_t ch = tid + ci * NT, pp = ch / WL, l = ch - pp * WL;
                    pd_kv4_widen32(rg[ci], sg[ci], (__half2*)(region + (size_t)pp * KP + l * 32u));
                }
            }
            __syncthreads();
        } else if constexpr (F8) {
            // widen the staged byte strips in place, K then V (FA-lite's
            // recipe): every chunk read to registers, a barrier, then the
            // half writes that cover the strip. Rows >= n_t are zeroed.
#pragma unroll
            for (uint32_t kvsel = 0; kvsel < 2u; ++kvsel) {
                __half* region = s_kv + (size_t)(bf * 2u + kvsel) * PT * KP;
                const char* strip = (const char*)region + (size_t)PT * KP;
                uint4 rg[CH];
#pragma unroll
                for (uint32_t ci = 0; ci < CH; ++ci) {
                    const uint32_t ch = tid + ci * NT, pp = ch / LINES;
                    rg[ci] = pp < n_t ? *(const uint4*)(strip + (size_t)ch * 16u)
                                      : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
#pragma unroll
                for (uint32_t ci = 0; ci < CH; ++ci) {
                    const uint32_t ch = tid + ci * NT, pp = ch / LINES, l = ch - pp * LINES;
                    __half2* dst = (__half2*)(region + (size_t)pp * KP + l * 16u);
                    const uint32_t* w = (const uint32_t*)&rg[ci];
#pragma unroll
                    for (uint32_t qd = 0; qd < 4u; ++qd) {
                        dst[qd * 2u] = __half2(__nv_cvt_fp8x2_to_halfraw2(
                            (__nv_fp8x2_storage_t)(w[qd] & 0xffffu), __NV_E4M3));
                        dst[qd * 2u + 1u] = __half2(__nv_cvt_fp8x2_to_halfraw2(
                            (__nv_fp8x2_storage_t)(w[qd] >> 16), __NV_E4M3));
                    }
                }
            }
            __syncthreads();
        }

        // scores: 16 rows x PT positions, warp w on column subtiles w, w+4, ..
        for (uint32_t cs = warp; cs < PT / 8u; cs += PD_QSA_MMA_WARPS) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t ks = 0; ks < KS; ++ks) {
                uint32_t b0, b1;
                const __half* bp = kbuf + (size_t)(cs * 8u + (lane & 7u)) * KP + ks * 16u +
                                   (((lane >> 3) & 1u) ? 8u : 0u);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1)
                             : "r"((unsigned)__cvta_generic_to_shared(bp)));
                pd_fa_mma16(d, af[ks][0], af[ks][1], af[ks][2], af[ks][3], b0, b1);
            }
#pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t rr = (lane >> 2) + h * 8u;
#pragma unroll
                for (uint32_t cc = 0; cc < 2u; ++cc) {
                    const uint32_t pp = cs * 8u + 2u * (lane & 3u) + cc;
                    // scaled here, as the SIMT kernel's q is: one (m, l) domain
                    s_p[rr * PP + pp] = pp < n_t ? d[h * 2u + cc] * scale : -INFINITY;
                }
            }
        }
        __syncthreads();
        // online softmax: warp w on rows w, w+4, ..; lane = tile position
        for (uint32_t rr = warp; rr < 16u; rr += PD_QSA_MMA_WARPS) {
            const float v = lane < PT ? s_p[rr * PP + lane] : -INFINITY;
            float mx = v;
#pragma unroll
            for (uint32_t o = 16u; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = s_m[rr];
            mx = fmaxf(mx, m_old);
            const float corr = mx == -INFINITY ? 1.0f : __expf(m_old - mx);
            const float w = v == -INFINITY ? 0.0f : __expf(v - mx);
            if (lane < PT) s_pf[rr * FP + lane] = __float2half(w);
            float ls = w;
#pragma unroll
            for (uint32_t o = 16u; o; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
            if (lane == 0u) {
                s_corr[rr] = corr;
                s_l[rr] = s_l[rr] * corr + ls;
                s_m[rr] = mx;
            }
        }
        __syncthreads();
        // P.V: warp w's 64-dim slices; rows past n_t carry zero weight and
        // zeroed V, so a partial tile's last 16-position step is exact
#pragma unroll
        for (uint32_t i = 0; i < SPW; ++i) {
            const uint32_t sl = warp + i * PD_QSA_MMA_WARPS;
            if (sl >= SL) break;
#pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const float corr = s_corr[(lane >> 2) + h * 8u];
#pragma unroll
                for (uint32_t sub = 0; sub < 8u; ++sub) {
                    o_acc[i][sub][h * 2u] *= corr;
                    o_acc[i][sub][h * 2u + 1u] *= corr;
                }
            }
            for (uint32_t kk = 0; kk < n_t; kk += 16u) {
                uint32_t pa[4];
                pd_ldm_x4(pa, (const unsigned char*)(s_pf + (lane & 15u) * FP + kk +
                                                     ((lane >> 4) ? 8u : 0u)));
#pragma unroll
                for (uint32_t sub = 0; sub < 8u; ++sub) {
                    uint32_t b0, b1;
                    const __half* bp = vbuf + (size_t)(kk + (lane & 15u)) * KP + sl * 64u + sub * 8u;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1)
                                 : "r"((unsigned)__cvta_generic_to_shared(bp)));
                    pd_fa_mma16(o_acc[i][sub], pa[0], pa[1], pa[2], pa[3], b0, b1);
                }
            }
        }
        __syncthreads();   // the next tile's stage writes the buffer read here
    }

    const size_t pbase = (((size_t)r * nkv + kvh) * ns + sp) * G;
#pragma unroll
    for (uint32_t i = 0; i < SPW; ++i) {
        const uint32_t sl = warp + i * PD_QSA_MMA_WARPS;
        if (sl >= SL) break;
#pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t g = (lane >> 2) + h * 8u;
            if (g >= G) continue;
#pragma unroll
            for (uint32_t sub = 0; sub < 8u; ++sub) {
                const uint32_t d = sl * 64u + sub * 8u + 2u * (lane & 3u);
                *(float2*)(part_o + (pbase + g) * HD + d) =
                    make_float2(o_acc[i][sub][h * 2u], o_acc[i][sub][h * 2u + 1u]);
            }
        }
    }
    if (tid < G) {
        part_ml[(pbase + tid) * 2u] = s_m[tid];
        part_ml[(pbase + tid) * 2u + 1u] = s_l[tid];
    }
#endif
}

template <typename KV, uint32_t HD, bool PAGED = false>
static int pd_q4x_qsa_attn_mma_go(const void* q, const void* kc, const void* vc,
                                  const void* pos, const void* slots, const void* sel,
                                  const void* cnt, void* part_o, void* part_ml, uint32_t rows,
                                  uint32_t nh, uint32_t nkv, uint32_t max_ctx, uint32_t k,
                                  uint32_t splits, float scale, cudaStream_t st,
                                  const void* block_tables = nullptr, uint32_t bps = 0) {
    constexpr uint32_t PT = PD_QSA_MMA_PT;
    constexpr uint32_t KP = HD + 8u;
    const size_t smem = sizeof(__half) * (16u * KP + 4u * PT * KP) +
                        sizeof(float) * (16u * (PT + 1u) + 48u) +
                        sizeof(__half) * 16u * (PT + 8u) + sizeof(uint32_t) * k;
    auto kern = pd_q4x_qsa_attn_mma_kernel<KV, HD, PT, PAGED>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    kern<<<dim3(rows, nkv, splits), PD_QSA_MMA_WARPS * 32u, smem, st>>>(
        (const float*)q, (const KV*)kc, (const KV*)vc, (const uint32_t*)pos,
        (const uint32_t*)slots, (const uint32_t*)sel, (const uint32_t*)cnt, (float*)part_o,
        (float*)part_ml, nh, nkv, max_ctx, k, scale, (const uint32_t*)block_tables, bps);
    return pd_launch_status();
}

// Same arguments as pd_q4x_qsa_attn; -1 for a shape it does not take (the
// caller keeps the SIMT kernel for those).
PD_EXPORT
int pd_q4x_qsa_attn_mma(const void* q, const void* kc, const void* vc, const void* pos,
                        const void* slots, const void* sel, const void* cnt, void* part_o,
                        void* part_ml, uint32_t rows, uint32_t nh, uint32_t nkv, uint32_t hd,
                        uint32_t max_ctx, uint32_t k, uint32_t cr, uint32_t splits,
                        float scale, uint32_t kv_dtype, void* stream) {
    if (rows == 0) return 0;
    if (kv_dtype > PD_KV_FP8_E4M3) return -1;   // NVFP4 pools take slot 1049
    // 4-token blocks, a kv group in one 16-row tile, 128/256-dim heads
    if (cr != 4u || nkv == 0 || nh % nkv != 0 || nh / nkv > 16u || splits == 0 ||
        (hd != 128u && hd != 256u))
        return -1;
    const cudaStream_t st = (cudaStream_t)stream;
    const bool f8 = kv_dtype == PD_KV_FP8_E4M3;
    if (hd == 256u) {
        return f8 ? pd_q4x_qsa_attn_mma_go<__nv_fp8_e4m3, 256u>(q, kc, vc, pos, slots, sel, cnt,
                                                               part_o, part_ml, rows, nh, nkv,
                                                               max_ctx, k, splits, scale, st)
                  : pd_q4x_qsa_attn_mma_go<__half, 256u>(q, kc, vc, pos, slots, sel, cnt, part_o,
                                                        part_ml, rows, nh, nkv, max_ctx, k,
                                                        splits, scale, st);
    }
    return f8 ? pd_q4x_qsa_attn_mma_go<__nv_fp8_e4m3, 128u>(q, kc, vc, pos, slots, sel, cnt,
                                                           part_o, part_ml, rows, nh, nkv,
                                                           max_ctx, k, splits, scale, st)
              : pd_q4x_qsa_attn_mma_go<__half, 128u>(q, kc, vc, pos, slots, sel, cnt, part_o,
                                                    part_ml, rows, nh, nkv, max_ctx, k, splits,
                                                    scale, st);
}

// slot 696: pd_q4x_qsa_attn_mma over a paged pool - slot 695's arguments; -1
// for a shape it does not take.
PD_EXPORT
int pd_q4x_qsa_attn_mma_paged(const void* q, const void* pool_k, const void* pool_v,
                              const void* pos, const void* slots, const void* block_tables,
                              uint32_t blocks_per_slot, const void* sel, const void* cnt,
                              void* part_o, void* part_ml, uint32_t rows, uint32_t nh,
                              uint32_t nkv, uint32_t hd, uint32_t k, uint32_t cr,
                              uint32_t splits, float scale, uint32_t kv_dtype, void* stream) {
    if (rows == 0) return 0;
    if (kv_dtype > PD_KV_FP8_E4M3) return -1;   // NVFP4 pools take slot 1049
    if (cr != 4u || nkv == 0 || nh % nkv != 0 || nh / nkv > 16u || splits == 0 ||
        (hd != 128u && hd != 256u))
        return -1;
    const cudaStream_t st = (cudaStream_t)stream;
#define PD_QSAMP(KVT, HDV)                                                                 \
    pd_q4x_qsa_attn_mma_go<KVT, HDV, true>(q, pool_k, pool_v, pos, slots, sel, cnt, part_o, \
                                           part_ml, rows, nh, nkv, 0u, k, splits, scale, st, \
                                           block_tables, blocks_per_slot)
    if (kv_dtype == PD_KV_FP8_E4M3)
        return hd == 256u ? PD_QSAMP(__nv_fp8_e4m3, 256u) : PD_QSAMP(__nv_fp8_e4m3, 128u);
    return hd == 256u ? PD_QSAMP(__half, 256u) : PD_QSAMP(__half, 128u);
#undef PD_QSAMP
}

// slot 1049: QSA attention over an NVFP4 pool (attn/kv_nvf4.cuh) - slot
// 695's arguments without kv_dtype, plus `mma`: 1 the tensor-core kernel
// (slot 696's), 0 the f32 SIMT parity anchor (slot 695's). -1 for a shape it
// does not take: 4-token blocks, 256-wide heads, a kv group of at most 16.
PD_EXPORT
int pd_q4x_qsa_attn_nvf4_paged(const void* q, const void* pool_k, const void* pool_v,
                               const void* pos, const void* slots, const void* block_tables,
                               uint32_t blocks_per_slot, const void* sel, const void* cnt,
                               void* part_o, void* part_ml, uint32_t rows, uint32_t nh,
                               uint32_t nkv, uint32_t hd, uint32_t k, uint32_t cr,
                               uint32_t splits, float scale, uint32_t mma, void* stream) {
    if (rows == 0) return 0;
    if (cr != 4u || hd != PD_KV4_HD || nkv == 0 || nh % nkv != 0 || nh / nkv > 16u ||
        splits == 0)
        return -1;
    if (mma)
        return pd_q4x_qsa_attn_mma_go<pd_kv4_t, PD_KV4_HD, true>(
            q, pool_k, pool_v, pos, slots, sel, cnt, part_o, part_ml, rows, nh, nkv, 0u, k,
            splits, scale, (cudaStream_t)stream, block_tables, blocks_per_slot);
    return pd_q4x_qsa_attn_go<true>(q, pool_k, pool_v, pos, slots, block_tables,
                                    blocks_per_slot, sel, cnt, part_o, part_ml, rows, nh, nkv,
                                    hd, 0u, k, cr, splits, scale, PD_KV4_TAG, stream);
}
