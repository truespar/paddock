// deltanet/sample_t2.cuh - the mode-5 chunked head build (pd_sample_rows_t2a /
// t2f) of the device sampler, split out of deltanet/stage2_sample.cuh (its one
// include site, which keeps the order: PdSampleRow, pd_okey, the pd_sr_*
// scratch and PD_TOPK_HEAD come before, the launcher after).

// ── mode-5 chunked build (the c8 fix) ────────────────────────────────────
// The one-block-per-row head build above is DRAM-latency-bound: at c8 it is
// 8 blocks on a 188-SM die, each streaming its full 604 KB logits row at
// single-block bandwidth - 226 us/launch in the c8 profile, 0.9% of the
// step, and it dominated the qwen3.8-27b c8 cell. Same
// disease the categorical chain already cured with its a/b/c split. Cure is
// the same shape: fan the row scan out over PD_T2_C chunk blocks, each
// finding its chunk-local top-64 exactly (the global top-K of K <= 64 is a
// subset of the union of chunk-local top-64s), then one small finisher
// block per row merges 2048 candidates and runs the verbatim trunc tail.
// Static device scratch keeps the export ABI unchanged (single stream, no
// cross-call races - the pd_sr_* precedent above). Candidates travel as
// (okey << 32 | ~id) composites: u64 desc order == (value desc, index asc),
// the host tie rule, so the merge needs no tie logic at all. Per-chunk
// boundary buckets keep the ECAP ties-class of the one-block kernel
// (degenerate distributions only, documented there).
#define PD_T2_C 32u
#define PD_T2_ECAP 256u
__device__ unsigned long long pd_t2_cand[PD_SR_MAXROWS * PD_T2_C * PD_TOPK_HEAD];
static_assert(PD_T2_C == 32u && PD_TOPK_HEAD == 64u, "pd_sr_scr sizes the per-stream t2 plane for 32 x 64");
// the per-stream t2 plane, or the legacy global for a capturing stream
static unsigned long long* pd_t2_plane(cudaStream_t st) {
    unsigned long long* p = pd_sr_scr(st).t2;
    if (p == nullptr) cudaGetSymbolAddress((void**)&p, pd_t2_cand);
    return p;
}

__device__ __forceinline__ void pd_t2_bitonic(unsigned long long* v,
                                              uint32_t len, uint32_t tid,
                                              uint32_t nthreads) {
    // descending bitonic sort, len a power of two, one CE per thread per step
    for (uint32_t k = 2; k <= len; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t i = tid; i < len; i += nthreads) {
                const uint32_t p = i ^ j;
                if (p > i) {
                    const bool up = (i & k) == 0u; // descending region
                    unsigned long long a = v[i], b = v[p];
                    if ((a < b) == up) { v[i] = b; v[p] = a; }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) pd_sample_rows_t2a_kernel(
    const float* __restrict__ logits, const PdSampleRow* __restrict__ ps,
    uint32_t n, unsigned long long* __restrict__ t2) {
    const uint32_t row = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    if (ps[row].mode != 5u) return;
    const float* x = logits + (size_t)row * n;
    const uint32_t clen = (n + PD_T2_C - 1u) / PD_T2_C;
    const uint32_t lo = c * clen, hi = min(lo + clen, n);
    unsigned long long* cand = t2 + ((size_t)row * PD_T2_C + c) * PD_TOPK_HEAD;
    if (lo >= hi) { // short-tail empty chunk: all-sentinel, whole block exits
        for (uint32_t j = tid; j < PD_TOPK_HEAD; j += blockDim.x) cand[j] = 0ull;
        return;
    }
    // chunk-local head, same two-level 11-bit histogram as the one-block
    // kernel, K' = 64 regardless of the row's k (superset for any K <= 64)
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_b1, s_b2, s_cg;
    for (uint32_t i = tid; i < 2048u; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    for (uint32_t i = lo + tid; i < hi; i += blockDim.x)
        atomicAdd(&s_hist[pd_okey(x[i]) >> 21], 1u);
    __syncthreads();
    if (tid == 0) {
        uint32_t above = 0, b = 2047;
        for (;; --b) {
            if (above + s_hist[b] >= PD_TOPK_HEAD || b == 0) break;
            above += s_hist[b];
        }
        s_b1 = b;
        s_cg = above;
    }
    __syncthreads();
    const uint32_t b1 = s_b1;
    const uint32_t cg1 = s_cg;
    for (uint32_t i = tid; i < 2048u; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    for (uint32_t i = lo + tid; i < hi; i += blockDim.x) {
        const uint32_t key = pd_okey(x[i]);
        if ((key >> 21) == b1) atomicAdd(&s_hist[(key >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t above = cg1, b = 2047;
        for (;; --b) {
            if (above + s_hist[b] >= PD_TOPK_HEAD || b == 0) break;
            above += s_hist[b];
        }
        s_b2 = b;
    }
    __syncthreads();
    const uint32_t bfloor = (b1 << 11) | s_b2;
    // gather strict G (< 64 by construction) + boundary bucket E (ECAP) as
    // composites, zero-padded, sort desc, emit the chunk-local top-64
    __shared__ unsigned long long s_comp[PD_TOPK_HEAD + PD_T2_ECAP + 192u]; // 512
    __shared__ uint32_t s_gn, s_en;
    for (uint32_t i = tid; i < 512u; i += blockDim.x) s_comp[i] = 0ull;
    if (tid == 0) { s_gn = 0; s_en = 0; }
    __syncthreads();
    for (uint32_t i = lo + tid; i < hi; i += blockDim.x) {
        const uint32_t key = pd_okey(x[i]);
        const uint32_t top22 = key >> 10;
        if (top22 > bfloor) {
            const uint32_t p = atomicAdd(&s_gn, 1u);
            if (p < PD_TOPK_HEAD)
                s_comp[p] = ((unsigned long long)key << 32) | (uint32_t)~i;
        } else if (top22 == bfloor) {
            const uint32_t p = atomicAdd(&s_en, 1u);
            if (p < PD_T2_ECAP)
                s_comp[PD_TOPK_HEAD + p] =
                    ((unsigned long long)key << 32) | (uint32_t)~i;
        }
    }
    __syncthreads();
    pd_t2_bitonic(s_comp, 512u, tid, blockDim.x);
    for (uint32_t j = tid; j < PD_TOPK_HEAD; j += blockDim.x) cand[j] = s_comp[j];
}

// EP: the head's values through the logit epilogue (pd_sr_ep) as they load -
// the raw-logit twin of a plane slot 1110 wrote back (slot 1119)
template <bool EP = false>
__global__ void __launch_bounds__(1024) pd_sample_rows_t2f_kernel(
    const float* __restrict__ logits, const PdSampleRow* __restrict__ ps,
    const PdSampleTrunc* __restrict__ pt, unsigned int* __restrict__ out,
    uint32_t n, const unsigned long long* __restrict__ t2, float es = 1.0f,
    float ecap = 0.0f) {
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    if (ps[row].mode != 5u) return;
    const float* x = logits + (size_t)row * n;
    const uint32_t k = min(max(pt[row].k, 1u), PD_TOPK_HEAD);
    const uint32_t K = min(k, n);
    __shared__ unsigned long long s_comp[PD_T2_C * PD_TOPK_HEAD]; // 2048
    const unsigned long long* cand = t2 + (size_t)row * PD_T2_C * PD_TOPK_HEAD;
    for (uint32_t i = tid; i < PD_T2_C * PD_TOPK_HEAD; i += blockDim.x)
        s_comp[i] = cand[i];
    __syncthreads();
    pd_t2_bitonic(s_comp, PD_T2_C * PD_TOPK_HEAD, tid, blockDim.x);
    if (tid != 0) return;
    // top-K head is the first K non-sentinel composites; tail below is the
    // one-block kernel's verbatim (host sample_trunc_head port)
    uint32_t cid[PD_TOPK_HEAD];
    float cval[PD_TOPK_HEAD];
    uint32_t cn = 0;
    for (; cn < K; ++cn) {
        const unsigned long long comp = s_comp[cn];
        if (comp == 0ull) break;
        cid[cn] = (uint32_t)~(uint32_t)(comp & 0xFFFFFFFFull);
        cval[cn] = EP ? pd_sr_ep(x[cid[cn]], es, ecap) : x[cid[cn]];
    }
    if (cn == 0) { out[row] = 0; return; }
    const float inv_t = ps[row].inv_t;
    const float m = cval[0] * inv_t;
    if (!isfinite(m)) { out[row] = cid[0]; return; }
    float p[PD_TOPK_HEAD];
    float head_sum = 0.0f;
    for (uint32_t a = 0; a < cn; ++a) {
        p[a] = expf(cval[a] * inv_t - m);
        head_sum += p[a];
    }
    if (!(head_sum > 0.0f)) { out[row] = cid[0]; return; }
    for (uint32_t a = 0; a < cn; ++a) p[a] /= head_sum;
    uint32_t keep = cn;
    const float min_p = pt[row].min_p;
    if (min_p > 0.0f) {
        const float thresh = min_p * p[0];
        uint32_t s = 0;
        while (s < cn && p[s] >= thresh) ++s;
        keep = s;
    }
    const float top_p = pt[row].top_p;
    if (top_p < 1.0f) {
        float cum = 0.0f;
        uint32_t kp = keep;
        for (uint32_t a = 0; a < keep; ++a) {
            cum += p[a];
            if (cum >= top_p) { kp = a + 1u; break; }
        }
        keep = kp;
    }
    if (keep == 0u) keep = 1u;
    float total = 0.0f;
    for (uint32_t a = 0; a < keep; ++a) total += p[a];
    float r = ps[row].u * total;
    uint32_t pick = cid[keep - 1u];
    for (uint32_t a = 0; a < keep; ++a) {
        r -= p[a];
        if (r <= 0.0f) { pick = cid[a]; break; }
    }
    out[row] = pick;
}

// t2a's launch (the launcher in deltanet/stage2_sample.cuh)
static inline void pd_t2a_go(dim3 grid, cudaStream_t st, const float* logits,
                             const PdSampleRow* params, uint32_t n, unsigned long long* t2) {
    pd_sample_rows_t2a_kernel<<<grid, 256u, 0, st>>>(logits, params, n, t2);
}

// Slot 1110: the logit epilogue in one pass - x = cap * tanh((x * s) / cap)
// (cap 0: x * s only), pd_scale_kernel then pd_softcap_kernel's expression in
// their order, so the bits are theirs; one read and one write of the logits
// plane where the two kernels made two of each (a c8 verify round's 128 x
// 202048 logits: 0.80 + 0.83 ms on GB10). Vector form on n % 4, 16 B aligned.
__global__ void pd_scale_softcap_kernel(float* __restrict__ x, uint32_t n, float s, float cap) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * s;
    if (cap != 0.0f) v = cap * tanhf(v / cap);
    x[i] = v;
}
__global__ void pd_scale_softcap4_kernel(float4* __restrict__ x, uint32_t n4, float s, float cap) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = x[i];
    v.x *= s; v.y *= s; v.z *= s; v.w *= s;
    if (cap != 0.0f) {
        v.x = cap * tanhf(v.x / cap);
        v.y = cap * tanhf(v.y / cap);
        v.z = cap * tanhf(v.z / cap);
        v.w = cap * tanhf(v.w / cap);
    }
    x[i] = v;
}

PD_EXPORT
int pd_scale_softcap(void* x, uint32_t n, float s, float cap, void* stream) {
    if (n == 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if ((n & 3u) == 0u && (((uintptr_t)x) & 15u) == 0u) {
        const uint32_t n4 = n >> 2;
        pd_scale_softcap4_kernel<<<(n4 + 255u) / 256u, 256u, 0, st>>>((float4*)x, n4, s, cap);
    } else {
        pd_scale_softcap_kernel<<<(n + 255u) / 256u, 256u, 0, st>>>((float*)x, n, s, cap);
    }
    return pd_launch_status();
}

// Slot 1117: the logit epilogue and sample_rows in one read of the logits for
// the device-sampled rows. Greedy (mode 1) and categorical (mode 2) rows read
// the raw logits and apply the epilogue in registers (pd_sr_ep: slot 1110's
// operations in its order, so the same argmax and the same draws); every
// other row - the truncation samplers (5 / 6), the top-K prefilter (4), host
// and resolve rows (0) that read the plane after the tick - gets the epilogue
// written back as before. An all-greedy verify round reads the plane once
// instead of read + write + read (128 x 202048 logits on GB10: 0.81 ms pass +
// 0.52 ms sample). -2 off the chunked sampler's shapes (rows <= 256, n >=
// 32768, n % 4) - the caller runs slot 1110 + sample_rows.
// SKIP5: the top-k rows (mode 5) apply it inline too (slot 1119)
template <bool SKIP5>
__global__ void pd_scale_softcap_rows_kernel(float4* __restrict__ x,
                                             const PdSampleRow* __restrict__ ps, uint32_t n4,
                                             float s, float cap) {
    const uint32_t row = blockIdx.y;
    const uint32_t mode = ps[row].mode;
    if (mode == 1u || mode == 2u || (SKIP5 && mode == 5u)) return;   // applied inline
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4* r = x + (size_t)row * n4;
    float4 v = r[i];
    v.x *= s; v.y *= s; v.z *= s; v.w *= s;
    if (cap != 0.0f) {
        v.x = cap * tanhf(v.x / cap);
        v.y = cap * tanhf(v.y / cap);
        v.z = cap * tanhf(v.z / cap);
        v.w = cap * tanhf(v.w / cap);
    }
    r[i] = v;
}

PD_EXPORT
int pd_sample_rows_ep(void* logits, const void* params, void* out, uint32_t rows, uint32_t n,
                      float s, float cap, void* stream) {
    if (rows == 0 || n == 0) return 0;
    if (rows > PD_SR_MAXROWS || n < 32768u || (n & 3u) != 0u || (((uintptr_t)logits) & 15u) != 0u)
        return -2;
    auto st = (cudaStream_t)stream;
    const uint32_t n4 = n >> 2;
    pd_scale_softcap_rows_kernel<false><<<dim3((n4 + 255u) / 256u, rows), 256u, 0, st>>>(
        (float4*)logits, (const PdSampleRow*)params, n4, s, cap);
    const PdSrScr sc = pd_sr_scr(st);
    dim3 gab(rows, PD_SR_C);
    pd_sample_rows_a_kernel<true><<<gab, PD_SAMPLE_TPB, 0, st>>>(
        (const float*)logits, (const PdSampleRow*)params, n, sc, s, cap);
    pd_sample_rows_b_kernel<true><<<gab, PD_SAMPLE_TPB, 0, st>>>(
        (const float*)logits, (const PdSampleRow*)params, (unsigned int*)out, n, sc, s, cap);
    pd_sample_rows_c_kernel<true><<<rows, PD_SAMPLE_TPB, 0, st>>>(
        (const float*)logits, (const PdSampleRow*)params, (unsigned int*)out, n, sc, s, cap);
    return pd_launch_status();
}
