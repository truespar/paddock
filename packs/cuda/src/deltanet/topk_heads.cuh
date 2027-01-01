// deltanet/topk_heads.cuh - the device top-K head builds behind pd_topk_rows and
// the truncation samplers: the P71b multi-block two-level build and the
// segmented build for wide row counts. Textually-included segment of the
// single pack translation unit, from deltanet/stage2_sample.cuh just before
// pd_topk_rows (which dispatches to them); needs that file's PdSampleRow,
// pd_okey and PD_TOPK_HEAD.

// ── P71b: multi-block head build (modes 4/5), v2 two-level ───────────────
// The one-block-per-row head build is a per-CTA DRAM-latency wall: 162 us
// at rows=1 rising only to 219 at rows=32 (three full 993KB scans from
// 8-32 CTAs on a 148-SM die). Split each row's scans across SEG blocks:
// K1 merges per-segment level-1 (top-11-bit) histograms; K1b merges the
// level-2 histogram within the boundary bin b1; K2 re-derives (b1, b2)
// per block (parallel suffix scans, ~2us each) and gathers the strict-
// above set G plus the 22-BIT boundary bucket E into global lists; K3
// bitonic-sorts both into canonical (okey desc, id asc) order and emits
// the head (mode 4) or runs the draw tail (mode 5, verbatim port of the
// one-block tail). No G/E merge is needed: every G key's top-22 bits
// exceed bfloor and every E key's equal it.
//
// v2 lesson (c32 regression): the v1 single-level gather
// bounded E at 11-bit granularity - Real decode rows include flat
// (high-entropy) distributions whose boundary bucket holds thousands, so
// v1's in-block full-row fallback (~170us serial while 31 blocks idle)
// fired per ROW and c32 paid ~2 rows/tick (+0.33 ms itl, +99 ms ttft
// bisect). At 22-bit granularity a flat row's bucket is ~n/4M-dense
// (~121 avg at the serve vocab) and E-overflow collapses to the legacy
// ties class - handled by TRUNCATION exactly like the one-block kernel's
// ECAP (ours 512 vs legacy 256, strictly roomier), so the fallback and
// its cliff are DELETED, at every width.
//
// Head is top-K by VALUE exactly while |E22| <= 512. Scratch is
// self-cleaning (K3 zeroes its row's histograms + counters), so graph
// replays never need a memset; it is allocated at f8-plane repack (load
// time) or lazily by the wrapper when the stream is not capturing
// (cudaMalloc invalidates capture). Falls back to the one-block kernels
// when scratch is unavailable. Kill: PADDOCK_NO_TOPK_MB.
#define PD_TOPK_MB_SEG 32u
#define PD_TOPK_MB_ECAP 512u
#define PD_TOPK_MB_MAXR 64u
// per-row u32 scratch layout:
//   [0..2047] hist1 | [2048..4095] hist2 | [4096] gcnt | [4097] ecnt |
//   [4098..4161] gids | [4162..4225] gkeys | [4226..4737] eids |
//   [4738..5249] ekeys
#define PD_TOPK_MB_H2 2048u
#define PD_TOPK_MB_GC 4096u
#define PD_TOPK_MB_EC 4097u
#define PD_TOPK_MB_GI 4098u
#define PD_TOPK_MB_GK 4162u
#define PD_TOPK_MB_EI 4226u
#define PD_TOPK_MB_EK 4738u
#define PD_TOPK_MB_STRIDE 5312u

// per stream (the rule is at pd_sr_scr): two lanes sampling at once must not
// share one multi-block scratch
static uint32_t* pd_smp_scr(cudaStream_t st, bool make = false) {
    struct Ent { cudaStream_t st; uint32_t* p; };
    PD_DEV_STATIC_ARR(Ent, live, 8);
    PD_DEV_STATIC(int, used, 0);
    for (int i = 0; i < used; ++i)
        if (live[i].st == st) return live[i].p;
    if (!make || used >= 8) return nullptr;
    const size_t bytes = (size_t)PD_TOPK_MB_MAXR * PD_TOPK_MB_STRIDE * 4u;
    uint32_t* scr = nullptr;
    if (cudaMalloc(&scr, bytes) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    cudaMemset(scr, 0, bytes);
    live[used++] = Ent{st, scr};
    return scr;
}

template <int MODE>
__global__ void __launch_bounds__(1024) pd_topk_mb_hist_kernel(
    const float* __restrict__ logits, const PdSampleRow* __restrict__ ps,
    uint32_t* __restrict__ scr, uint32_t n) {
    const uint32_t row = blockIdx.x, seg = blockIdx.y, tid = threadIdx.x;
    if (ps[row].mode != (uint32_t)MODE) return;
    const float* x = logits + (size_t)row * n;
    const uint32_t seglen = (n + gridDim.y - 1u) / gridDim.y;
    const uint32_t i0 = seg * seglen, i1 = min(n, i0 + seglen);
    __shared__ uint32_t s_hist[2048];
    for (uint32_t i = tid; i < 2048u; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    for (uint32_t i = i0 + tid; i < i1; i += blockDim.x)
        atomicAdd(&s_hist[pd_okey(x[i]) >> 21], 1u);
    __syncthreads();
    uint32_t* h = scr + (size_t)row * PD_TOPK_MB_STRIDE;
    for (uint32_t i = tid; i < 2048u; i += blockDim.x)
        if (s_hist[i]) atomicAdd(&h[i], s_hist[i]);
}

// parallel boundary-bin from a merged 2048-bin histogram: T[b] = suffix-
// inclusive counts (Hillis-Steele scan into s_t); returns max{b : T[b] >=
// thresh} - exactly the serial top-down walk's stop (0 when never met,
// the b==0 stop). s_t holds T[] on return (caller may read, then must
// barrier before any reuse).
__device__ __forceinline__ uint32_t pd_topk_mb_bsel(const uint32_t* h,
                                                    uint32_t* s_t,
                                                    uint32_t* s_b,
                                                    uint32_t thresh,
                                                    uint32_t tid) {
    for (uint32_t i = tid; i < 2048u; i += 1024u) s_t[i] = h[i];
    if (tid == 0) *s_b = 0u;
    __syncthreads();
    for (uint32_t off = 1u; off < 2048u; off <<= 1) {
        const uint32_t a0 = tid, a1 = tid + 1024u;
        uint32_t v0 = 0, v1 = 0;
        if (a0 + off < 2048u) v0 = s_t[a0 + off];
        if (a1 + off < 2048u) v1 = s_t[a1 + off];
        __syncthreads();
        s_t[a0] += v0;
        s_t[a1] += v1;
        __syncthreads();
    }
    for (uint32_t i = tid; i < 2048u; i += 1024u)
        if (s_t[i] >= thresh) atomicMax(s_b, i);
    __syncthreads();
    return *s_b;
}

// K1b: level-2 histogram of the boundary bin b1 (next 11 okey bits).
template <int MODE>
__global__ void __launch_bounds__(1024) pd_topk_mb_hist2_kernel(
    const float* __restrict__ logits, const PdSampleRow* __restrict__ ps,
    const PdSampleTrunc* __restrict__ pt, uint32_t* __restrict__ scr,
    uint32_t n, uint32_t k) {
    const uint32_t row = blockIdx.x, seg = blockIdx.y, tid = threadIdx.x;
    if (ps[row].mode != (uint32_t)MODE) return;
    uint32_t kk = k;
    if (MODE == 5) kk = min(max(pt[row].k, 1u), (uint32_t)PD_TOPK_HEAD);
    const uint32_t K = min(kk, n);
    uint32_t* h = scr + (size_t)row * PD_TOPK_MB_STRIDE;
    __shared__ uint32_t s_t[2048];
    __shared__ uint32_t s_b1;
    const uint32_t b1 = pd_topk_mb_bsel(h, s_t, &s_b1, K, tid);
    __syncthreads(); // T[] reads done; s_t reused as the local histogram
    for (uint32_t i = tid; i < 2048u; i += blockDim.x) s_t[i] = 0;
    __syncthreads();
    const uint32_t seglen = (n + gridDim.y - 1u) / gridDim.y;
    const uint32_t i0 = seg * seglen, i1 = min(n, i0 + seglen);
    const float* x = logits + (size_t)row * n;
    for (uint32_t i = i0 + tid; i < i1; i += blockDim.x) {
        const uint32_t key = pd_okey(x[i]);
        if ((key >> 21) == b1) atomicAdd(&s_t[(key >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    for (uint32_t i = tid; i < 2048u; i += blockDim.x)
        if (s_t[i]) atomicAdd(&h[PD_TOPK_MB_H2 + i], s_t[i]);
}

template <int MODE>
__global__ void __launch_bounds__(1024) pd_topk_mb_gather_kernel(
    const float* __restrict__ logits, const PdSampleRow* __restrict__ ps,
    const PdSampleTrunc* __restrict__ pt, uint32_t* __restrict__ scr,
    uint32_t n, uint32_t k) {
    const uint32_t row = blockIdx.x, seg = blockIdx.y, tid = threadIdx.x;
    if (ps[row].mode != (uint32_t)MODE) return;
    uint32_t kk = k;
    if (MODE == 5) kk = min(max(pt[row].k, 1u), (uint32_t)PD_TOPK_HEAD);
    const uint32_t K = min(kk, n);
    uint32_t* h = scr + (size_t)row * PD_TOPK_MB_STRIDE;
    __shared__ uint32_t s_t[2048];
    __shared__ uint32_t s_b;
    const uint32_t b1 = pd_topk_mb_bsel(h, s_t, &s_b, K, tid);
    // cg1 = strict-above count at 11 bits (T[b1+1]); every thread reads
    // the same value, then the helper's next scan may reuse s_t
    const uint32_t cg1 = b1 < 2047u ? s_t[b1 + 1u] : 0u;
    __syncthreads();
    // b2: the serial walk continues with above = cg1, so the threshold on
    // hist2's suffix counts is K - cg1 (cg1 < K by b1's maximality)
    const uint32_t b2 =
        pd_topk_mb_bsel(h + PD_TOPK_MB_H2, s_t, &s_b, K - cg1, tid);
    const uint32_t bfloor = (b1 << 11) | b2;
    // gather this segment at 22-bit granularity: G is bounded by
    // construction (strict-above count < K <= 64); E counts past its cap
    // so K3 can apply the ties-class truncation knowingly
    const uint32_t seglen = (n + gridDim.y - 1u) / gridDim.y;
    const uint32_t i0 = seg * seglen, i1 = min(n, i0 + seglen);
    const float* x = logits + (size_t)row * n;
    for (uint32_t i = i0 + tid; i < i1; i += blockDim.x) {
        const uint32_t key = pd_okey(x[i]);
        const uint32_t top22 = key >> 10;
        if (top22 > bfloor) {
            const uint32_t p = atomicAdd(&h[PD_TOPK_MB_GC], 1u);
            if (p < PD_TOPK_HEAD) {
                h[PD_TOPK_MB_GI + p] = i;
                h[PD_TOPK_MB_GK + p] = key;
            }
        } else if (top22 == bfloor) {
            const uint32_t p = atomicAdd(&h[PD_TOPK_MB_EC], 1u);
            if (p < PD_TOPK_MB_ECAP) {
                h[PD_TOPK_MB_EI + p] = i;
                h[PD_TOPK_MB_EK + p] = key;
            }
        }
    }
}

// canonical (okey desc, id asc) bitonic over u64 composites (key<<32 | ~id);
// pad 0ull sorts last (a real entry's low word is ~id with id < n). len must
// be a power of two.
__device__ __forceinline__ void pd_topk_mb_sortd(unsigned long long* a,
                                                 uint32_t len, uint32_t tid) {
    for (uint32_t ksz = 2; ksz <= len; ksz <<= 1)
        for (uint32_t j = ksz >> 1; j > 0; j >>= 1) {
            for (uint32_t i = tid; i < len; i += 1024u) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const bool up = (i & ksz) == 0u; // DESC overall
                    const unsigned long long x0 = a[i], x1 = a[ixj];
                    if (up ? (x0 < x1) : (x0 > x1)) { a[i] = x1; a[ixj] = x0; }
                }
            }
            __syncthreads();
        }
}

template <int MODE>
__global__ void __launch_bounds__(1024) pd_topk_mb_fin_kernel(
    const float* __restrict__ logits, const PdSampleRow* __restrict__ ps,
    const PdSampleTrunc* __restrict__ pt, unsigned int* __restrict__ out,
    uint32_t* __restrict__ scr, uint32_t n, uint32_t k) {
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    if (ps[row].mode != (uint32_t)MODE) return;
    uint32_t kk = k;
    if (MODE == 5) kk = min(max(pt[row].k, 1u), (uint32_t)PD_TOPK_HEAD);
    const uint32_t K = min(kk, n);
    uint32_t* h = scr + (size_t)row * PD_TOPK_MB_STRIDE;
    const float* x = logits + (size_t)row * n;
    const uint32_t gn = min(h[PD_TOPK_MB_GC], (uint32_t)PD_TOPK_HEAD);
    // >ECAP members sharing 22 top bits is the legacy ties class: the
    // gathered 512 are an arbitrary subset exactly like the one-block
    // kernel's first-256 (ours roomier) - truncate and proceed
    const uint32_t en = min(h[PD_TOPK_MB_EC], (uint32_t)PD_TOPK_MB_ECAP);
    __shared__ unsigned long long s_g[PD_TOPK_HEAD];
    __shared__ unsigned long long s_e[PD_TOPK_MB_ECAP];
    __shared__ uint32_t s_hid[PD_TOPK_HEAD];
    __shared__ float s_hval[PD_TOPK_HEAD];
    __shared__ uint32_t s_hn;
    for (uint32_t i = tid; i < PD_TOPK_HEAD; i += blockDim.x)
        s_g[i] = i < gn
            ? (((unsigned long long)h[PD_TOPK_MB_GK + i] << 32)
               | (uint32_t)(h[PD_TOPK_MB_GI + i] ^ 0xFFFFFFFFu))
            : 0ull;
    for (uint32_t i = tid; i < PD_TOPK_MB_ECAP; i += blockDim.x)
        s_e[i] = i < en
            ? (((unsigned long long)h[PD_TOPK_MB_EK + i] << 32)
               | (uint32_t)(h[PD_TOPK_MB_EI + i] ^ 0xFFFFFFFFu))
            : 0ull;
    __syncthreads();
    // every G key exceeds every E key (strictly-above vs boundary bucket),
    // so the head is sorted-G ++ sorted-E - no merge
    pd_topk_mb_sortd(s_g, PD_TOPK_HEAD, tid);
    pd_topk_mb_sortd(s_e, PD_TOPK_MB_ECAP, tid);
    if (tid == 0) s_hn = min(K, gn + en);
    __syncthreads();
    const uint32_t hn = s_hn;
    for (uint32_t i = tid; i < hn; i += blockDim.x) {
        const unsigned long long c = i < gn ? s_g[i] : s_e[i - gn];
        const uint32_t id = (uint32_t)(c & 0xFFFFFFFFull) ^ 0xFFFFFFFFu;
        s_hid[i] = id;
        s_hval[i] = x[id]; // parallel value fetch (the tails are serial)
    }
    __syncthreads();
    if (MODE == 4) {
        for (uint32_t i = tid; i < k; i += blockDim.x) {
            if (i < hn && i < K) {
                out[((size_t)row * k + i) * 2u] = s_hid[i];
                out[((size_t)row * k + i) * 2u + 1u] =
                    __float_as_uint(s_hval[i]);
            } else {
                out[((size_t)row * k + i) * 2u] = 0xFFFFFFFFu;
                out[((size_t)row * k + i) * 2u + 1u] =
                    __float_as_uint(-INFINITY);
            }
        }
    } else if (tid == 0) {
        // mode 5 draw tail - verbatim pd_sample_rows_t_kernel semantics
        const uint32_t cn = min(hn, K);
        if (cn == 0) {
            out[row] = 0;
        } else {
            const float inv_t = ps[row].inv_t;
            const float m = s_hval[0] * inv_t;
            if (!isfinite(m)) {
                out[row] = s_hid[0];
            } else {
                float p[PD_TOPK_HEAD];
                float head_sum = 0.0f;
                for (uint32_t a = 0; a < cn; ++a) {
                    p[a] = expf(s_hval[a] * inv_t - m);
                    head_sum += p[a];
                }
                if (!(head_sum > 0.0f)) {
                    out[row] = s_hid[0];
                } else {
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
                    uint32_t pick = s_hid[keep - 1u];
                    for (uint32_t a = 0; a < keep; ++a) {
                        r -= p[a];
                        if (r <= 0.0f) { pick = s_hid[a]; break; }
                    }
                    out[row] = pick;
                }
            }
        }
    }
    __syncthreads();
    // self-clean: next launch's K1/K1b atomics need zero histograms
    for (uint32_t i = tid; i < 4096u; i += blockDim.x) h[i] = 0;
    if (tid == 0) { h[PD_TOPK_MB_GC] = 0; h[PD_TOPK_MB_EC] = 0; }
}

// mb dispatch: rows 1..MAXR with real vocab widths; scratch comes from the
// load-time repack hook or a lazy alloc when the stream is not capturing
// (cudaMalloc invalidates capture). Falls back to the one-block kernels.
// FLOOR HISTORY: the floor was rows < 3 - an
// UNMEASURED boundary, not a verdict (the sm_100 reconciliation note below
// says mb "never dispatched" at rows 1-2). A rows-small one-CTA fused arm
// (t2s: global two-level hist + inline tail, one launch) was built first
// and FALSIFIED by a serve capture at rows=1: 232us/launch vs the t2
// pair's 122 - the one-CTA full-row scan is the same per-CTA DRAM-latency
// wall the mb comment already records at 162us; consolidation cannot beat
// fan-out here. Dead: rows-small single-launch head build (any shape whose
// row scan is one CTA). The floor drop below is the surviving experiment
// and it PAYS, measured on the same serve protocol (A3B fp8 c1, sm_120a):
// mb at rows=1 is 31.7us of kernel time (hist 5.3 + hist2 6.9 + gather 9.0
// + fin 10.5) vs the t2 pair's 122.5 (98.9 + 23.6), and e2e the elected-
// sampling gap vs the top_k=0/top_p=1 control halves, +3.05% -> +1.54%
// (ctl invariant at 179.1-179.3 across all three serves = clean control).
// The residual ~1.5% is four launch slots + PDL waits on the serial pipe's
// critical path - recorded, not chased.
static uint32_t* pd_topk_mb_scr(uint32_t rows, uint32_t n, void* stream) {
    PD_DEV_STATIC(int, no_mb, -1);
    if (no_mb < 0) no_mb = pd_env("PADDOCK_NO_TOPK_MB") ? 1 : 0;
    if (no_mb || rows == 0u || rows > PD_TOPK_MB_MAXR || n < 4096u)
        return nullptr;
    uint32_t* scr = pd_smp_scr((cudaStream_t)stream);
    if (!scr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing((cudaStream_t)stream, &cs);
        if (cs == cudaStreamCaptureStatusNone) scr = pd_smp_scr((cudaStream_t)stream, true);
    }
    PD_DEV_STATIC(bool, said, false);
    if (scr && !said) {
        said = true;
        puts("[topk-mb] engaged (multi-block head build, two-level)");
        fflush(stdout); // serve logs are block-buffered; don't lose the witness
    }
    return scr;
}

// ── segmented head build for wide row counts (mode 4, k <= 32) ──────────
// The one-block build (pd_topk_rows_kernel) and the multi-block one both
// read a row three times (two histogram levels, then the gather) - at
// DFlash2's selector width (8 blocks x 16 rows = 128 rows of 202,048 logits
// on GB10) that is ~1.4 ms one-block and ~2.3 multi-block (4096 CTAs x
// 1024 threads x three passes). Here each CTA loads one SEGMENT of a row
// into shared memory ONCE and selects the segment's exact top-K there (the
// two histogram levels over its own keys, then a sort of every key at or
// above the 22-bit boundary bucket by (okey desc, id asc)); a per-row merge
// sorts the SEG x k candidates the same way. The global top-K lies in the
// union of the segments' top-Ks, so the head is top-K by VALUE exactly with
// the same lowest-id tie rule, in canonical order - while a segment's
// boundary set fits PD_TOPK_SG_CCAP (more keys sharing 22 top bits is the
// documented ties class, as ECAP is for the other builds).
#define PD_TOPK_SG_SEG 32u
#define PD_TOPK_SG_MAXK 32u
#define PD_TOPK_SG_MAXR 256u
#define PD_TOPK_SG_CCAP 256u
static_assert(PD_TOPK_SG_SEG == PD_T2_C, "the mode-5 head build rides the t2 plane's chunks");
// the process-wide candidate plane: the fallback when no per-stream one
// exists at capture (correct while one stream samples, as pd_sr_scr's)
__device__ unsigned long long pd_topk_sg_glob[PD_TOPK_SG_MAXR * PD_TOPK_SG_SEG * PD_TOPK_SG_MAXK];

// the bin b with (count above b) < kt <= (count above b) + h[b], over 2048
// bins scanned from the top: 256 threads, 8 bins each (thread 0 the top 8)
__device__ __forceinline__ void pd_topk_sg_bsel(const uint32_t* h, uint32_t kt, uint32_t* s_b,
                                                uint32_t* s_above, uint32_t tid) {
    __shared__ uint32_t s_ws[8];
    const uint32_t top = 2047u - 8u * tid, lane = tid & 31u, warp = tid >> 5;
    uint32_t v[8], sum = 0;
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) { v[j] = h[top - j]; sum += v[j]; }
    uint32_t inc = sum;
#pragma unroll
    for (uint32_t o = 1; o < 32u; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    if (lane == 31u) s_ws[warp] = inc;
    __syncthreads();
    uint32_t pre = 0;
    for (uint32_t w = 0; w < warp; ++w) pre += s_ws[w];
    uint32_t above = pre + inc - sum;   // keys in bins above this thread's 8
    if (above < kt && above + sum >= kt) {
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            if (above + v[j] >= kt) { *s_b = top - j; *s_above = above; break; }
            above += v[j];
        }
    }
    __syncthreads();
}

// descending bitonic sort of n (a power of two) u64 keys in shared memory
__device__ __forceinline__ void pd_topk_sg_sortd(unsigned long long* a, uint32_t n, uint32_t tid,
                                                 uint32_t nth) {
    for (uint32_t size = 2u; size <= n; size <<= 1)
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            for (uint32_t i = tid; i < n; i += nth) {
                const uint32_t j = i ^ stride;
                if (j > i) {
                    const unsigned long long x = a[i], y = a[j];
                    if (((i & size) == 0u) == (x < y)) { a[i] = y; a[j] = x; }
                }
            }
            __syncthreads();
        }
}

// one CTA a (row, segment) of the rows in MODE: the segment's top-K as
// (okey << 32 | ~id) keys (0 = none) into cand[row][seg][k]. CCAP bounds the
// boundary set (keys at or above the 22-bit bucket); EP: the row's raw logits
// with the logit epilogue applied as they load (pd_sr_ep - the order and
// values of the written-back plane, so the same head)
template <uint32_t MODE, uint32_t CCAP, bool EP>
__global__ void __launch_bounds__(256) pd_topk_sg_seg_kernel(const float* __restrict__ logits,
                                                             const PdSampleRow* __restrict__ ps,
                                                             unsigned long long* __restrict__ cand,
                                                             uint32_t n, uint32_t k,
                                                             uint32_t seg_len, float es,
                                                             float ecap) {
    const uint32_t row = blockIdx.x, sg = blockIdx.y, tid = threadIdx.x;
    if (ps[row].mode != MODE) return;
    extern __shared__ uint32_t s_key[];
    __shared__ uint32_t s_hist[2048];
    __shared__ unsigned long long s_c[CCAP];
    __shared__ uint32_t s_b, s_above, s_cn;
    const uint32_t lo = sg * seg_len, hi = min(lo + seg_len, n), cnt = hi > lo ? hi - lo : 0u;
    const uint32_t K = min(k, cnt);
    unsigned long long* o = cand + ((size_t)row * PD_TOPK_SG_SEG + sg) * k;
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    if (tid == 0) { s_cn = 0u; s_b = 0u; s_above = 0u; }
    __syncthreads();
    const float* x = logits + (size_t)row * n + lo;
    for (uint32_t i = tid; i < cnt; i += 256u) {
        const uint32_t key = pd_okey(EP ? pd_sr_ep(x[i], es, ecap) : x[i]);
        s_key[i] = key;
        atomicAdd(&s_hist[key >> 21], 1u);
    }
    __syncthreads();
    if (K == 0u) {
        for (uint32_t c = tid; c < k; c += 256u) o[c] = 0ull;
        return;
    }
    pd_topk_sg_bsel(s_hist, K, &s_b, &s_above, tid);
    const uint32_t b1 = s_b, a1 = s_above;
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < cnt; i += 256u)
        if ((s_key[i] >> 21) == b1) atomicAdd(&s_hist[(s_key[i] >> 10) & 0x7FFu], 1u);
    __syncthreads();
    pd_topk_sg_bsel(s_hist, K - a1, &s_b, &s_above, tid);
    const uint32_t bfloor = (b1 << 11) | s_b;   // the 22-bit boundary bucket
    for (uint32_t i = tid; i < cnt; i += 256u)
        if ((s_key[i] >> 10) >= bfloor) {
            const uint32_t p = atomicAdd(&s_cn, 1u);
            if (p < CCAP) s_c[p] = ((unsigned long long)s_key[i] << 32) | (0xFFFFFFFFu - (lo + i));
        }
    __syncthreads();
    for (uint32_t i = min(s_cn, CCAP) + tid; i < CCAP; i += 256u) s_c[i] = 0ull;
    __syncthreads();
    pd_topk_sg_sortd(s_c, CCAP, tid, 256u);
    for (uint32_t c = tid; c < k; c += 256u) o[c] = c < K ? s_c[c] : 0ull;
}

// one CTA a row: the SEG x k candidates sorted the same way, the first k out
// as (id, logit bits) - pd_topk_rows_kernel's layout
__global__ void __launch_bounds__(256) pd_topk_sg_fin_kernel(const float* __restrict__ logits,
                                                             const PdSampleRow* __restrict__ ps,
                                                             const unsigned long long* __restrict__ cand,
                                                             unsigned int* __restrict__ out,
                                                             uint32_t n, uint32_t k) {
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    if (ps[row].mode != 4u) return;
    __shared__ unsigned long long s[PD_TOPK_SG_SEG * PD_TOPK_SG_MAXK];
    const uint32_t tot = PD_TOPK_SG_SEG * k;
    uint32_t p2 = 1u;
    while (p2 < tot) p2 <<= 1;
    const unsigned long long* c = cand + (size_t)row * tot;
    for (uint32_t i = tid; i < p2; i += 256u) s[i] = i < tot ? c[i] : 0ull;
    __syncthreads();
    pd_topk_sg_sortd(s, p2, tid, 256u);
    for (uint32_t j = tid; j < k; j += 256u) {
        const unsigned long long v = s[j];
        const uint32_t id = v ? 0xFFFFFFFFu - (uint32_t)v : 0xFFFFFFFFu;
        out[((size_t)row * k + j) * 2u] = id;
        out[((size_t)row * k + j) * 2u + 1u] =
            v ? __float_as_uint(logits[(size_t)row * n + id]) : __float_as_uint(-INFINITY);
    }
}

// the per-stream candidate plane (the rule is at pd_sr_scr), made outside a
// capture; the process-wide one otherwise
static unsigned long long* pd_topk_sg_scr(cudaStream_t st) {
    struct Ent { cudaStream_t st; unsigned long long* p; };
    PD_DEV_STATIC_ARR(Ent, live, 8);
    PD_DEV_STATIC(int, used, 0);
    for (int i = 0; i < used; ++i)
        if (live[i].st == st) return live[i].p;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (used < 8 && cudaStreamIsCapturing(st, &cs) == cudaSuccess
        && cs == cudaStreamCaptureStatusNone) {
        unsigned long long* p = nullptr;
        const size_t bytes = (size_t)PD_TOPK_SG_MAXR * PD_TOPK_SG_SEG * PD_TOPK_SG_MAXK * 8u;
        if (cudaMalloc((void**)&p, bytes) == cudaSuccess) {
            live[used++] = Ent{st, p};
            return p;
        }
        cudaGetLastError();
    }
    unsigned long long* g = nullptr;
    cudaGetSymbolAddress((void**)&g, pd_topk_sg_glob);
    return g;
}

// pd_topk_rows' segmented arm (mode 4) past the multi-block build's rows;
// false where it does not apply. Kill: PADDOCK_NO_TOPK_SG
static inline bool pd_topk_sg_go(const void* logits, const void* params, void* out, uint32_t rows,
                                 uint32_t n, uint32_t k, cudaStream_t st) {
    static const bool no_sg = pd_env("PADDOCK_NO_TOPK_SG") != nullptr;
    const uint32_t seg_len = (n + PD_TOPK_SG_SEG - 1u) / PD_TOPK_SG_SEG;
    if (no_sg || rows <= PD_TOPK_MB_MAXR || rows > PD_TOPK_SG_MAXR || k > PD_TOPK_SG_MAXK
        || n < 32768u || seg_len * 4u > 40960u)
        return false;
    unsigned long long* cand = pd_topk_sg_scr(st);
    pd_topk_sg_seg_kernel<4u, PD_TOPK_SG_CCAP, false>
        <<<dim3(rows, PD_TOPK_SG_SEG), 256u, seg_len * 4u, st>>>(
            (const float*)logits, (const PdSampleRow*)params, cand, n, k, seg_len, 1.0f, 0.0f);
    pd_topk_sg_fin_kernel<<<rows, 256u, 0, st>>>((const float*)logits, (const PdSampleRow*)params,
                                                 cand, (unsigned int*)out, n, k);
    return true;
}

// the mode-5 chunk heads into the t2 plane: the segmented build (one
// shared-memory read a chunk) - t2a's heads; PADDOCK_NO_TOPK_SG: t2a
static inline void pd_t2_heads_go(dim3 grid, cudaStream_t st, const float* logits,
                                  const PdSampleRow* params, uint32_t n,
                                  unsigned long long* t2) {
    static const bool no_sg = pd_env("PADDOCK_NO_TOPK_SG") != nullptr;
    const uint32_t clen = (n + PD_T2_C - 1u) / PD_T2_C;
    if (!no_sg && clen * 4u <= 40960u)
        pd_topk_sg_seg_kernel<5u, 512u, false><<<grid, 256u, clen * 4u, st>>>(
            logits, params, t2, n, PD_TOPK_HEAD, clen, 1.0f, 0.0f);
    else
        pd_t2a_go(grid, st, logits, params, n, t2);
}

// Slot 1119: slot 1117 with the top-k rows (mode 5) in it - every device-
// sampled row reads the RAW logits once with the epilogue applied inline:
// greedy / categorical through sample_rows' chains, mode 5 through the
// segmented chunk heads and t2f's tail (the epilogued values in both, so the
// same head and the same draw); every other row - top-p / min-p alone (6),
// the top-K prefilter (4), host and RS-resolve rows (0) - gets the plane
// written back epilogued. The board's sampling (the checkpoint's top-k 64 /
// top-p 0.95) paid the epilogue pass and t2a's three reads a chunk every
// verify round. -2 off the shapes; the caller runs slot 1117 or 1110 and
// sample_rows_t.
PD_EXPORT
int pd_sample_rows_ept(void* logits, const void* params, const void* trunc, void* out,
                       uint32_t rows, uint32_t n, float s, float cap, void* stream) {
    if (rows == 0 || n == 0) return 0;
    const uint32_t clen = (n + PD_T2_C - 1u) / PD_T2_C;
    if (rows > PD_SR_MAXROWS || n < 32768u || (n & 3u) != 0u || (((uintptr_t)logits) & 15u) != 0u
        || clen * 4u > 40960u || !trunc)
        return -2;
    auto st = (cudaStream_t)stream;
    const uint32_t n4 = n >> 2;
    pd_scale_softcap_rows_kernel<true><<<dim3((n4 + 255u) / 256u, rows), 256u, 0, st>>>(
        (float4*)logits, (const PdSampleRow*)params, n4, s, cap);
    const PdSrScr sc = pd_sr_scr(st);
    dim3 gab(rows, PD_SR_C);
    pd_sample_rows_a_kernel<true><<<gab, PD_SAMPLE_TPB, 0, st>>>(
        (const float*)logits, (const PdSampleRow*)params, n, sc, s, cap);
    pd_sample_rows_b_kernel<true><<<gab, PD_SAMPLE_TPB, 0, st>>>(
        (const float*)logits, (const PdSampleRow*)params, (unsigned int*)out, n, sc, s, cap);
    pd_sample_rows_c_kernel<true><<<rows, PD_SAMPLE_TPB, 0, st>>>(
        (const float*)logits, (const PdSampleRow*)params, (unsigned int*)out, n, sc, s, cap);
    unsigned long long* t2 = pd_t2_plane(st);
    pd_topk_sg_seg_kernel<5u, 512u, true><<<dim3(rows, PD_T2_C), 256u, clen * 4u, st>>>(
        (const float*)logits, (const PdSampleRow*)params, t2, n, PD_TOPK_HEAD, clen, s, cap);
    pd_sample_rows_t2f_kernel<true><<<rows, 1024u, 0, st>>>(
        (const float*)logits, (const PdSampleRow*)params, (const PdSampleTrunc*)trunc,
        (unsigned int*)out, n, t2, s, cap);
    return pd_launch_status();
}
