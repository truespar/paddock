// BF16 dense weight planes - the "read the tensor in the class the FILE ships
// it in" lane.
//
// Why this exists: UD quant files are MIXED. muse-glimmer's UD-Q8_K_XL keeps
// token_embd / output / attn_k / attn_v at BF16 while attn_q / attn_gate /
// attn_output / ffn_* are Q8_0 - the quantizer deliberately spends bytes on
// the planes it judges sensitive. The engine's rule for that is
// per-TENSOR dispatch, not a per-model switch, and the correctness spine is
// same-weights parity against llama.cpp on the identical GGUF. Down-quantizing
// a bf16 plane to Q8_0 at load would break both: different weights, no exact
// greedy target, and a quality choice silently overridden.
//
// So: keep the bytes, widen in-register. Weights stay bf16 in DRAM (file
// bytes, no 2x f32 inflation - the 202048-row LM head would otherwise cost
// 5.4 GB and 2x the decode read), activations stay f32, accumulation is f32.
// That is the same arithmetic class the Q8_0 lane runs and strictly more
// precise than it, so nothing downstream has to know which class a plane came
// from beyond picking the launcher.
//
// Layout is the same convention as the repacked Q8_0 planes: a GGUF [in, out]
// tensor is out rows of in contiguous elements, row-major, so `w + o*in_dim`
// is output row o. That is what makes these drop-in twins of
// pd_q8_0_gemv_repacked / pd_q8_0_gemm_repacked at the call site.
//
// The prefill arm is the mma.sync one (pd_bf16_gemm_mma below):
// paddleocr-vl serves bf16 as its PRIMARY class (official-GGUF planes verbatim,
// no quant ladder), which is exactly the condition this file's original header
// reserved the tensor-core arm for. It stages the f32 activations to bf16 in
// shared memory - the same class the parity reference computes: llama.cpp's
// batched BF16 path converts src1 to bf16 and runs cublasGemmEx bf16xbf16 with
// CUBLAS_COMPUTE_32F (ggml-cuda.cu batched_mul_mat_traits<GGML_TYPE_BF16>), and
// the greedy gate holds byte-exact against it. Weights are exact in
// bf16, so only the activation cast (~2^-8 relative) separates it from the
// f32-FMA tile; the correctness battery gates the switch. The f32-FMA tile
// GEMM stays as the fallback for older packs and ragged in_dim.

// The bf16 decode GEMVs' row prefetch election: the pack's small-die rule
// (pd_gemv_pf_elect) for the one-row kernel, PADDOCK_BF16_GEMV_PF=0|1 pins
// it. GB10, Kolibri NVFP4 decode tick: r=1 25.09 -> 24.45 ms. The multi-row
// arms carry it but do NOT elect it (PADDOCK_BF16_MR_PF=1 opts in): an
// 8-row block's span is up to ~98 KB, and the 4-row tick went 37.26 ->
// 38.35 ms with it on.
static inline bool pd_bf16_gemv_pf() {
    static const bool on = pd_gemv_pf_elect(pd_env("PADDOCK_BF16_GEMV_PF"));
    return on;
}
static inline bool pd_bf16_mr_pf() {
    static const bool on = pd_env("PADDOCK_BF16_MR_PF") != nullptr &&
                           pd_gemv_pf_elect(pd_env("PADDOCK_BF16_MR_PF"));
    return on;
}

// The dies the verify twins' shapes below were measured on: GB10 (cc 12.1) and
// the RTX PRO 6000 (12.0; eight Qwen4 streams with speculation on, 402 -> 442
// tok/s). Other dies keep the shapes they had before until measured.
static inline bool pd_bf16_mr_die() {
    static const bool v = [] {
        int dev = 0, cma = 0, cmi = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cma, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cmi, cudaDevAttrComputeCapabilityMinor, dev);
        return cma == 12 && cmi <= 1;
    }();
    return v;
}

// GB10 (cc 12.1) alone: the twins' shapes timed there and nowhere else - slot
// 522's staged tail to 32 rows, the one-step twin past 16, the prefetch past
// 4 rows, the deep narrow planes' four-row blocks. Every die keeps the same
// bits either way.
static inline bool pd_bf16_gb10() {
    PD_DEV_STATIC(int, on, -1);
    if (on < 0) {
        int dev = 0, cma = 0, cmi = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cma, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cmi, cudaDevAttrComputeCapabilityMinor, dev);
        on = cma == 12 && cmi == 1;
    }
    return on != 0;
}

// The RTX PRO 6000 (cc 12.0) alone: the shapes for 2 to 4 rows below
// (pd_bf16_gemv_nk_mrp_f32_kernel, the mrow_x kernel's loads-first walk) were
// timed there and nowhere else. PADDOCK_BF16_ROWS4=1 takes them on any die, =0
// on none: the same bits.
static inline bool pd_bf16_rows4() {
    PD_DEV_STATIC(int, on, -1);
    if (on < 0) {
        const char* e = pd_env("PADDOCK_BF16_ROWS4");
        int dev = 0, cma = 0, cmi = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cma, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cmi, cudaDevAttrComputeCapabilityMinor, dev);
        on = e && e[0] ? e[0] != '0' : (cma == 12 && cmi == 0);
    }
    return on != 0;
}

// Whether the verify twins take their wide launches below (slot 522's staged
// and WR arms, slot 1059's row blocks): on the dies above. Another keeps the
// kernels it had, at every width, until measured. PADDOCK_BF16_MR_TWINS=1
// takes the wide launches on any die and =0 on none (the same bits either
// way); set, it reads as pd_env_on does.
static inline bool pd_bf16_mr_twins() {
    static const bool on = [] {
        const char* e = pd_env("PADDOCK_BF16_MR_TWINS");
        if (e != nullptr && e[0] != '\0') return !(e[0] == '0' && e[1] == '\0');
        return pd_bf16_mr_die();
    }();
    return on;
}

// One block per output row, 16 elements per thread: one 32-byte weight load
// (two int4) plus four float4 activation loads, so a warp issues fully
// coalesced 512-byte transactions. 128 threads, not 256, for the same reason
// pd_q8_0_gemv_repacked uses 128 - this die's maxThreadsPerMultiProcessor is
// 1536, so 128 gets 12 resident blocks/SM against 256's 6, and this kernel is
// bandwidth-bound end to end.
//
// PF (small dies, pd_gemv_pf_elect): thread 0 hands the block's weight row to
// L2 as one bulk prefetch ahead of everything, the PDL wait included - the
// weights are no predecessor's output. A hint: no numerics move.
template <bool PF = false>
__global__ void pd_bf16_gemv_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim) {
    uint32_t o = blockIdx.x;
    if (o >= out_dim) return;
    if (PF && threadIdx.x == 0) pd_l2_prefetch_bulk(w + (size_t)o * in_dim, in_dim * 2u);
    uint32_t tid = threadIdx.x, nth = blockDim.x;
    // dep-free prologue: nothing above touches chain data, so the wait gates
    // only the x reads below. No-op under plain launches.
    PD_PDL_ARM();
    __shared__ float wsum[32];
    const __nv_bfloat16* row = w + (size_t)o * in_dim;
    float acc = 0.0f;
    if ((in_dim & 15u) == 0u) {
        for (uint32_t base = tid * 16u; base < in_dim; base += nth * 16u) {
            int4 w0 = *reinterpret_cast<const int4*>(row + base);
            int4 w1 = *reinterpret_cast<const int4*>(row + base + 8);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&w0);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w1);
            float4 x0 = *reinterpret_cast<const float4*>(x + base);
            float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
            float4 x2 = *reinterpret_cast<const float4*>(x + base + 8);
            float4 x3 = *reinterpret_cast<const float4*>(x + base + 12);
            acc += __bfloat162float(wa[0]) * x0.x + __bfloat162float(wa[1]) * x0.y
                 + __bfloat162float(wa[2]) * x0.z + __bfloat162float(wa[3]) * x0.w
                 + __bfloat162float(wa[4]) * x1.x + __bfloat162float(wa[5]) * x1.y
                 + __bfloat162float(wa[6]) * x1.z + __bfloat162float(wa[7]) * x1.w
                 + __bfloat162float(wb[0]) * x2.x + __bfloat162float(wb[1]) * x2.y
                 + __bfloat162float(wb[2]) * x2.z + __bfloat162float(wb[3]) * x2.w
                 + __bfloat162float(wb[4]) * x3.x + __bfloat162float(wb[5]) * x3.y
                 + __bfloat162float(wb[6]) * x3.z + __bfloat162float(wb[7]) * x3.w;
        }
    } else {
        // ragged in_dim: scalar walk. No plane in any elected file lands here
        // (every in_dim is a multiple of 128), but a silent wrong answer on
        // one that did would be far worse than the slow path.
        for (uint32_t i = tid; i < in_dim; i += nth)
            acc += __bfloat162float(row[i]) * x[i];
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    uint32_t warp = tid >> 5, lane = tid & 31u;
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
        uint32_t nwarps = (nth + 31u) >> 5;
        for (uint32_t w2 = 0; w2 < nwarps; ++w2) v += wsum[w2];
        if (bias) v += bias[o];
        y[o] = v;
    }
}

PD_EXPORT
int pd_bf16_gemv_f32(const void* w, const void* bias, const void* x, void* y,
                     uint32_t in_dim, uint32_t out_dim, void* stream) {
    if (out_dim == 0 || in_dim == 0) return 0;
    if (pd_bf16_gemv_pf())
        pd_pdl_go(pd_bf16_gemv_f32_kernel<true>, out_dim, 128u, 0u, (cudaStream_t)stream,
                  (const __nv_bfloat16*)w, (const float*)bias, (const float*)x,
                  (float*)y, in_dim, out_dim);
    else
        pd_pdl_go(pd_bf16_gemv_f32_kernel<false>, out_dim, 128u, 0u, (cudaStream_t)stream,
                  (const __nv_bfloat16*)w, (const float*)bias, (const float*)x,
                  (float*)y, in_dim, out_dim);
    return pd_launch_status();
}

// ---------------------------------------------------------------------------
// Dual-plane swiglu GEMV (slot 546): one launch computes both dots of the
// shared-expert gate|up pair against the same x and stores silu(g)*u - the
// n=1 sh chain was 4 launches/pass (gate GEMV, up GEMV, a 15us swiglu over
// 640 floats, down GEMV); this folds the first three into one launch and
// AMORTISES the x reads across both planes. Same block-per-row shape as
// pd_bf16_gemv_f32 (sh planes are [2560 -> 640], below the nk arm's grid
// floor). Values: identical dot order per plane + the swiglu kernel's exact
// silu expression => same numeric class as the 3-launch path per plane,
// battery-judged.
__global__ void pd_bf16_gemv2_swiglu_kernel(
    const __nv_bfloat16* __restrict__ wg, const __nv_bfloat16* __restrict__ wu,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim) {
    uint32_t o = blockIdx.x;
    if (o >= out_dim) return;
    uint32_t tid = threadIdx.x, nth = blockDim.x;
    PD_PDL_ARM();
    __shared__ float wsum[64];
    const __nv_bfloat16* rg = wg + (size_t)o * in_dim;
    const __nv_bfloat16* ru = wu + (size_t)o * in_dim;
    float accg = 0.0f, accu = 0.0f;
    for (uint32_t base = tid * 16u; base < in_dim; base += nth * 16u) {
        int4 g0 = *reinterpret_cast<const int4*>(rg + base);
        int4 g1 = *reinterpret_cast<const int4*>(rg + base + 8);
        int4 u0 = *reinterpret_cast<const int4*>(ru + base);
        int4 u1 = *reinterpret_cast<const int4*>(ru + base + 8);
        const __nv_bfloat16* ga = reinterpret_cast<const __nv_bfloat16*>(&g0);
        const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&g1);
        const __nv_bfloat16* ua = reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&u1);
        float4 x0 = *reinterpret_cast<const float4*>(x + base);
        float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
        float4 x2 = *reinterpret_cast<const float4*>(x + base + 8);
        float4 x3 = *reinterpret_cast<const float4*>(x + base + 12);
        accg += __bfloat162float(ga[0]) * x0.x + __bfloat162float(ga[1]) * x0.y
              + __bfloat162float(ga[2]) * x0.z + __bfloat162float(ga[3]) * x0.w
              + __bfloat162float(ga[4]) * x1.x + __bfloat162float(ga[5]) * x1.y
              + __bfloat162float(ga[6]) * x1.z + __bfloat162float(ga[7]) * x1.w
              + __bfloat162float(gb[0]) * x2.x + __bfloat162float(gb[1]) * x2.y
              + __bfloat162float(gb[2]) * x2.z + __bfloat162float(gb[3]) * x2.w
              + __bfloat162float(gb[4]) * x3.x + __bfloat162float(gb[5]) * x3.y
              + __bfloat162float(gb[6]) * x3.z + __bfloat162float(gb[7]) * x3.w;
        accu += __bfloat162float(ua[0]) * x0.x + __bfloat162float(ua[1]) * x0.y
              + __bfloat162float(ua[2]) * x0.z + __bfloat162float(ua[3]) * x0.w
              + __bfloat162float(ua[4]) * x1.x + __bfloat162float(ua[5]) * x1.y
              + __bfloat162float(ua[6]) * x1.z + __bfloat162float(ua[7]) * x1.w
              + __bfloat162float(ub[0]) * x2.x + __bfloat162float(ub[1]) * x2.y
              + __bfloat162float(ub[2]) * x2.z + __bfloat162float(ub[3]) * x2.w
              + __bfloat162float(ub[4]) * x3.x + __bfloat162float(ub[5]) * x3.y
              + __bfloat162float(ub[6]) * x3.z + __bfloat162float(ub[7]) * x3.w;
    }
    for (uint32_t sh = 16; sh > 0; sh >>= 1) {
        accg += __shfl_down_sync(0xffffffffu, accg, sh);
        accu += __shfl_down_sync(0xffffffffu, accu, sh);
    }
    uint32_t warp = tid >> 5, lane = tid & 31u;
    if (lane == 0) { wsum[warp] = accg; wsum[32u + warp] = accu; }
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f, u = 0.0f;
        uint32_t nwarps = (nth + 31u) >> 5;
        for (uint32_t w2 = 0; w2 < nwarps; ++w2) { g += wsum[w2]; u += wsum[32u + w2]; }
        y[o] = (g / (1.0f + expf(-g))) * u;
    }
}

PD_EXPORT
int pd_bf16_gemv2_swiglu(const void* wg, const void* wu, const void* x, void* y,
                         uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                         void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    if (batch != 1u || (in_dim & 15u)) return 1;   // decline: caller keeps 3-launch
    pd_pdl_go(pd_bf16_gemv2_swiglu_kernel, out_dim, 128u, 0u, (cudaStream_t)stream,
              (const __nv_bfloat16*)wg, (const __nv_bfloat16*)wu, (const float*)x,
              (float*)y, in_dim, out_dim);
    return pd_launch_status();
}

// ---------------------------------------------------------------------------
// Fused silu epilogue (slot 520). The qwen4_exp hyper-connection down plane is
// immediately followed by `m = silu(m * (1/hc))` over the low-rank rows only -
// the plane's tail rows are the folded inject logits and must pass through
// untouched. That elementwise pass is 95 launches/token of a kernel doing
// 320 elements of work, sitting on the critical path. Folding it into this
// epilogue is BIT-IDENTICAL: the dot is unchanged and the same two f32 ops run
// on the same value, just before the store instead of after the load.
__global__ void pd_bf16_gemv_silu_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    __nv_bfloat16* __restrict__ y16,
    uint32_t in_dim, uint32_t out_dim, uint32_t silu_rows, float inv) {
    uint32_t o = blockIdx.x;
    if (o >= out_dim) return;
    uint32_t tid = threadIdx.x, nth = blockDim.x;
    PD_PDL_ARM();
    __shared__ float wsum[32];
    const __nv_bfloat16* row = w + (size_t)o * in_dim;
    float acc = 0.0f;
    if ((in_dim & 15u) == 0u) {
        for (uint32_t base = tid * 16u; base < in_dim; base += nth * 16u) {
            int4 w0 = *reinterpret_cast<const int4*>(row + base);
            int4 w1 = *reinterpret_cast<const int4*>(row + base + 8);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&w0);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w1);
            float4 x0 = *reinterpret_cast<const float4*>(x + base);
            float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
            float4 x2 = *reinterpret_cast<const float4*>(x + base + 8);
            float4 x3 = *reinterpret_cast<const float4*>(x + base + 12);
            acc += __bfloat162float(wa[0]) * x0.x + __bfloat162float(wa[1]) * x0.y
                 + __bfloat162float(wa[2]) * x0.z + __bfloat162float(wa[3]) * x0.w
                 + __bfloat162float(wa[4]) * x1.x + __bfloat162float(wa[5]) * x1.y
                 + __bfloat162float(wa[6]) * x1.z + __bfloat162float(wa[7]) * x1.w
                 + __bfloat162float(wb[0]) * x2.x + __bfloat162float(wb[1]) * x2.y
                 + __bfloat162float(wb[2]) * x2.z + __bfloat162float(wb[3]) * x2.w
                 + __bfloat162float(wb[4]) * x3.x + __bfloat162float(wb[5]) * x3.y
                 + __bfloat162float(wb[6]) * x3.z + __bfloat162float(wb[7]) * x3.w;
        }
    } else {
        for (uint32_t i = tid; i < in_dim; i += nth)
            acc += __bfloat162float(row[i]) * x[i];
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    uint32_t warp = tid >> 5, lane = tid & 31u;
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
        uint32_t nwarps = (nth + 31u) >> 5;
        for (uint32_t w2 = 0; w2 < nwarps; ++w2) v += wsum[w2];
        if (bias) v += bias[o];
        if (o < silu_rows) {
            const float t = v * inv;
            v = t * (1.0f / (1.0f + __expf(-t)));
        }
        y[o] = v;
        // bf16 MIRROR for the slot-547 TGV feed (writers mirror at the
        // store; per-call casts were eating the TGV win)
        if (y16) y16[o] = __float2bfloat16(v);
    }
}

PD_EXPORT
int pd_bf16_gemv_silu_f32(const void* w, const void* bias, const void* x, void* y,
                          void* y16, uint32_t in_dim, uint32_t out_dim,
                          uint32_t silu_rows, float inv, void* stream) {
    if (out_dim == 0 || in_dim == 0) return 0;
    // 128 threads means 5 serial int4 steps per thread on the HC down plane
    // (in=10240); the probe (bench/hcgemv_probe.cu) puts 256 at 4.39 us a
    // graph node vs 5.09 at 128, and 512/1024 back off again.
    PD_DEV_STATIC(int, nth_env, -2);
    if (nth_env == -2) {
        const char* e = getenv("PADDOCK_Q38FN_HCDN_THREADS");
        nth_env = (e && *e) ? atoi(e) : 0;
    }
    uint32_t nth_s = 256u;
    if (nth_env >= 32 && nth_env <= 1024) nth_s = (uint32_t)nth_env;
    pd_pdl_go(pd_bf16_gemv_silu_f32_kernel, out_dim, nth_s, 0u, (cudaStream_t)stream,
              (const __nv_bfloat16*)w, (const float*)bias, (const float*)x,
              (float*)y, (__nv_bfloat16*)y16, in_dim, out_dim, silu_rows, inv);
    return pd_launch_status();
}

// ---------------------------------------------------------------------------
// NARROW-K arm (slot 518). The stock gemv above gives every output row its own
// 128-thread block and walks it as `base = tid*16`, which assumes
// in_dim >= 128*16 = 2048. Below that the block is mostly idle AND the launch
// degenerates into one tiny block per row: the qwen4_exp hyper-connection up
// plane [in=320, out=10240] leaves 20 of 128 threads loading and issues 10240
// blocks that read 640 B each - measured 11.5 us for 6.55 MB = 570 GB/s, 7% of
// the B200 roof, on a die where this same kernel reaches 3199 GB/s on the
// lm_head. This arm gives each output row one WARP and packs WPB rows per
// block, so the grid collapses to out_dim/WPB and each warp reads 512 B
// contiguous per step.
//
// Kept as its own export rather than a shape branch inside pd_bf16_gemv_f32:
// the reduction order differs (32-lane shuffle vs the 128-thread two-level
// tree), so folding it into the stock entry would move every other lane's
// numerics for a plane shape they never hit.
template <uint32_t WPB>
__global__ __launch_bounds__(WPB * 32u) void pd_bf16_gemv_nk_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim) {
    PD_PDL_ARM();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o = blockIdx.x * WPB + warp;
    if (o >= out_dim) return;
    const __nv_bfloat16* __restrict__ row = w + (size_t)o * in_dim;
    float acc = 0.0f;
    if ((in_dim & 7u) == 0u) {
        // one int4 (8 bf16) per lane per step => 32 lanes cover 256 contiguous
        // elements = 512 B of W per warp per step, fully coalesced.
        for (uint32_t base = lane * 8u; base < in_dim; base += 256u) {
            int4 wv = *reinterpret_cast<const int4*>(row + base);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&wv);
            float4 x0 = *reinterpret_cast<const float4*>(x + base);
            float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
            acc += __bfloat162float(wa[0]) * x0.x + __bfloat162float(wa[1]) * x0.y
                 + __bfloat162float(wa[2]) * x0.z + __bfloat162float(wa[3]) * x0.w
                 + __bfloat162float(wa[4]) * x1.x + __bfloat162float(wa[5]) * x1.y
                 + __bfloat162float(wa[6]) * x1.z + __bfloat162float(wa[7]) * x1.w;
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u)
            acc += __bfloat162float(row[i]) * x[i];
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) {
        float v = acc;
        if (bias) v += bias[o];
        y[o] = v;
    }
}

// Multi-row twin of the narrow-K arm (slot 522). The arm above is batch-1 only,
// so a batched decode falls back to `pd_bf16_gemv_mr_f32` - measured 39 us a
// launch against this decomposition's 5-13. Here one warp still owns one output
// row, but it carries BT accumulators and multiplies each weight it loads
// against BT activation rows: the WEIGHT read (which is what a decode plane is
// bound by) is amortised BT ways, and `y` comes out row-major [batch, out_dim]
// like every other batched entry.
//
// grid = (ceil(out_dim/WPB), ceil(batch/BT)).
template <uint32_t WPB, uint32_t BT>
__global__ __launch_bounds__(WPB * 32u) void pd_bf16_gemv_nk_mr_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    PD_PDL_ARM();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o = blockIdx.x * WPB + warp;
    if (o >= out_dim) return;
    const uint32_t t0 = blockIdx.y * BT;
    const __nv_bfloat16* __restrict__ row = w + (size_t)o * in_dim;
    float acc[BT];
    #pragma unroll
    for (uint32_t b = 0; b < BT; ++b) acc[b] = 0.0f;
    if ((in_dim & 7u) == 0u) {
        for (uint32_t base = lane * 8u; base < in_dim; base += 256u) {
            int4 wv = *reinterpret_cast<const int4*>(row + base);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&wv);
            float wf[8];
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) wf[i] = __bfloat162float(wa[i]);
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b) {
                if (t0 + b >= batch) continue;
                const float* xr = x + (size_t)(t0 + b) * in_dim + base;
                float4 x0 = *reinterpret_cast<const float4*>(xr);
                float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
                acc[b] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w
                        + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w;
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            const float wf = __bfloat162float(row[i]);
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b)
                if (t0 + b < batch) acc[b] += wf * x[(size_t)(t0 + b) * in_dim + i];
        }
    }
    #pragma unroll
    for (uint32_t b = 0; b < BT; ++b) {
        float v = acc[b];
        for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
        if (lane == 0 && t0 + b < batch) {
            if (bias) v += bias[o];
            y[(size_t)(t0 + b) * out_dim + o] = v;
        }
    }
}

// The same twin for a verify of 2 to 4 rows: D steps of weights are asked for
// at once, then x for XD of those steps and every row, and only then is
// anything multiplied. The kernel above waits for each step's weights before
// it asks for the next, and does so once a row of x: with one row the warps
// of a die hold enough reads in flight between them, with four they spend
// their time on the arithmetic's stalls instead and the plane's read falls
// behind. The lane walk, the step's expression and the shuffle tree are the
// kernel above's, so every row keeps its bits.
//
// RTX PRO 6000 (cc 12.0), launches back to back, each on another plane, us a
// launch at 4 rows, the kernel above -> this one (one row alone):
//   [2048 -> 8192] 27.3 -> 22.6 (22.3)   [4096 -> 2048] 21.8 -> 12.3 (11.9)
//   [2048 -> 4096] 14.2 -> 12.5 (11.6)   [2048 -> 1024]  8.1 ->  4.8  (4.2)
// XD = D (all of x at once too) is far slower, 36.5 on the first plane, and
// weights read ahead of the PDL wait gain nothing: the wait is short where
// the walk is long. x is what the predecessor writes, so it is read through
// pd_pdl_after.
template <uint32_t WPB, uint32_t BT, uint32_t D, uint32_t XD>
__global__ __launch_bounds__(WPB * 32u) void pd_bf16_gemv_nk_mrp_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x_, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    PD_PDL_ARM();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o = blockIdx.x * WPB + warp;
    if (o >= out_dim) return;
    const float* x = pd_pdl_after(x_) + lane * 8u;
    const __nv_bfloat16* __restrict__ row = w + (size_t)o * in_dim + lane * 8u;
    float acc[BT];
    #pragma unroll
    for (uint32_t b = 0; b < BT; ++b) acc[b] = 0.0f;
    for (uint32_t base = 0; base < in_dim; base += 256u * D) {
        int4 wv[D];
        #pragma unroll
        for (uint32_t d = 0; d < D; ++d)
            wv[d] = *reinterpret_cast<const int4*>(row + base + 256u * d);
        #pragma unroll
        for (uint32_t e = 0; e < D; e += XD) {
            float4 xv[XD][BT][2];
            #pragma unroll
            for (uint32_t d = 0; d < XD; ++d)
                #pragma unroll
                for (uint32_t b = 0; b < BT; ++b)
                    if (b < batch) {
                        const float4* xr = reinterpret_cast<const float4*>(
                            x + (size_t)b * in_dim + base + 256u * (e + d));
                        xv[d][b][0] = xr[0];
                        xv[d][b][1] = xr[1];
                    }
            #pragma unroll
            for (uint32_t d = 0; d < XD; ++d) {
                const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&wv[e + d]);
                float wf[8];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) wf[i] = __bfloat162float(wa[i]);
                #pragma unroll
                for (uint32_t b = 0; b < BT; ++b)
                    if (b < batch) {
                        const float4 x0 = xv[d][b][0], x1 = xv[d][b][1];
                        acc[b] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w
                                + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w;
                    }
            }
        }
    }
    #pragma unroll
    for (uint32_t b = 0; b < BT; ++b) {
        float v = acc[b];
        for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
        if (lane == 0 && b < batch) {
            if (bias) v += bias[o];
            y[(size_t)b * out_dim + o] = v;
        }
    }
}

template <uint32_t WPB, uint32_t D, uint32_t XD>
static int pd_bf16_gemv_nk_mrp_go(const void* w, const void* bias, const void* x, void* y,
                                  uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                                  cudaStream_t st) {
    const dim3 grid((out_dim + WPB - 1u) / WPB);
    if (batch <= 2u)
        pd_pdl_go(pd_bf16_gemv_nk_mrp_f32_kernel<WPB, 2u, D, XD>, grid, WPB * 32u, 0u, st,
                  (const __nv_bfloat16*)w, (const float*)bias, (const float*)x, (float*)y,
                  in_dim, out_dim, batch);
    else
        pd_pdl_go(pd_bf16_gemv_nk_mrp_f32_kernel<WPB, 4u, D, XD>, grid, WPB * 32u, 0u, st,
                  (const __nv_bfloat16*)w, (const float*)bias, (const float*)x, (float*)y,
                  in_dim, out_dim, batch);
    return pd_launch_status();
}

// The same twin with WR output rows a warp, for verify widths past 8 rows.
// There the kernel above reads the plane again for every 8-row group
// (grid.y), and each of its warps walks all of x for its one output row. Here
// one launch carries BT rows a weight read, and a lane loads its x slice once
// a step for all of its warp's WR weight rows. Every row keeps the kernel
// above's lane walk (base = lane*8 + 256*i, ascending), its per-step
// expression and its shuffle tree, so a row's value depends on neither WR, BT
// nor the batch width: it is the one-row pd_bf16_gemv_nk_f32's, bit for bit
// (crates/paddock-engine/tests/gpu_bf16_rows_exact.rs).
//
// grid = (ceil(out_dim / (WPB*WR)), ceil(batch / BT)).
template <uint32_t WPB, uint32_t BT, uint32_t WR>
__global__ __launch_bounds__(WPB * 32u) void pd_bf16_gemv_nk_mrw_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    PD_PDL_ARM();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o0 = (blockIdx.x * WPB + warp) * WR;
    if (o0 >= out_dim) return;
    const uint32_t t0 = blockIdx.y * BT;
    const uint32_t nb = batch - t0 < BT ? batch - t0 : BT;
    // x is the predecessor's output: read it only through the laundered
    // pointer, never the __restrict__ parameter (abi.cuh, pd_pdl_after)
    const float* xt = pd_pdl_after(x) + (size_t)t0 * in_dim;
    // a ragged last group re-reads the plane's last row (in bounds, never
    // stored), so the step body stays branch-free
    const __nv_bfloat16* __restrict__ rows[WR];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        rows[r] = w + (size_t)(o0 + r < out_dim ? o0 + r : out_dim - 1u) * in_dim;
    float acc[WR][BT];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) acc[r][b] = 0.0f;
    for (uint32_t base = lane * 8u; base < in_dim; base += 256u) {
        float wf[WR][8];
        #pragma unroll
        for (uint32_t r = 0; r < WR; ++r) {
            const int4 wv = *reinterpret_cast<const int4*>(rows[r] + base);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&wv);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) wf[r][i] = __bfloat162float(wa[i]);
        }
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            if (b >= nb) continue;
            const float* xr = xt + (size_t)b * in_dim + base;
            const float4 x0 = *reinterpret_cast<const float4*>(xr);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
            #pragma unroll
            for (uint32_t r = 0; r < WR; ++r)
                acc[r][b] += wf[r][0] * x0.x + wf[r][1] * x0.y + wf[r][2] * x0.z + wf[r][3] * x0.w
                           + wf[r][4] * x1.x + wf[r][5] * x1.y + wf[r][6] * x1.z + wf[r][7] * x1.w;
        }
    }
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r) {
        const uint32_t o = o0 + r;
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            float v = acc[r][b];
            for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
            if (lane == 0 && b < nb && o < out_dim) {
                if (bias) v += bias[o];
                y[(size_t)(t0 + b) * out_dim + o] = v;
            }
        }
    }
}

// One level of the transposed butterfly below: C values a lane in, C/2 out.
// The lanes whose bit M is set keep the upper half of their values and send
// the lower; their partners (lane ^ M) keep the lower and send the upper; each
// adds what it receives to what it kept. So every kept value is one node of
// the shuffle tree `v += __shfl_down_sync(.., v, M)` builds at lane 0 for the
// same output - (lane, lane ^ M)'s partials, one fp add (commutative) - and
// after the five levels (M = 16 .. 1) lane l holds output l's lane-0 value.
template <uint32_t C, uint32_t M>
__device__ __forceinline__ void pd_nk_xpose_level(float* v, uint32_t lane) {
    const bool up = (lane & M) != 0u;
    #pragma unroll
    for (uint32_t j = 0; j < C / 2u; ++j) {
        const float keep = up ? v[j + C / 2u] : v[j];
        const float send = up ? v[j] : v[j + C / 2u];
        v[j] = keep + __shfl_xor_sync(0xffffffffu, send, M);
    }
}

// The WR twin for planes one step deep (in <= 256: Qwen4-35B-A3B's
// hyper-connection up, [256 -> 8192]). There a lane's whole walk is one step,
// eight FMAs an output, and the twins above then spend their time on the tail:
// five shuffles and adds an output, and a lane-0 store each - 320 shuffles a
// warp for its 64 outputs at 16 rows, against 512 FMAs. Here a warp owns WR
// rows x BT tokens = 32 outputs and reduces them TRANSPOSED
// (pd_nk_xpose_level): 31 shuffles for all 32, after which lane l holds output
// l and one store instruction writes them all. Each output keeps the one-row
// kernel's lane walk, step expression and (as the level note shows) shuffle
// tree, so its value is pd_bf16_gemv_nk_f32's, bit for bit
// (crates/paddock-engine/tests/gpu_bf16_rows_exact.rs).
//
// grid = (ceil(out_dim / (WPB*WR)), ceil(batch / BT)).
template <uint32_t WPB, uint32_t WR, uint32_t BT>
__global__ __launch_bounds__(WPB * 32u) void pd_bf16_gemv_nk_mrt_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    static_assert(WR * BT == 32u, "one output a lane");
    PD_PDL_ARM();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o0 = (blockIdx.x * WPB + warp) * WR;
    if (o0 >= out_dim) return;  // the whole warp: no barrier below
    const uint32_t t0 = blockIdx.y * BT;
    const uint32_t nb = batch - t0 < BT ? batch - t0 : BT;
    const float* xt = pd_pdl_after(x) + (size_t)t0 * in_dim;
    // a ragged last warp walks the plane's last row again (in bounds, never
    // stored), so the step body stays branch-free
    const __nv_bfloat16* __restrict__ rows[WR];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        rows[r] = w + (size_t)(o0 + r < out_dim ? o0 + r : out_dim - 1u) * in_dim;
    float v[32];  // output k = r * BT + b
    #pragma unroll
    for (uint32_t k = 0; k < 32u; ++k) v[k] = 0.0f;
    for (uint32_t base = lane * 8u; base < in_dim; base += 256u) {
        float wf[WR][8];
        #pragma unroll
        for (uint32_t r = 0; r < WR; ++r) {
            const int4 wv = *reinterpret_cast<const int4*>(rows[r] + base);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&wv);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) wf[r][i] = __bfloat162float(wa[i]);
        }
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            if (b >= nb) continue;
            const float* xr = xt + (size_t)b * in_dim + base;
            const float4 x0 = *reinterpret_cast<const float4*>(xr);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
            #pragma unroll
            for (uint32_t r = 0; r < WR; ++r)
                v[r * BT + b] += wf[r][0] * x0.x + wf[r][1] * x0.y + wf[r][2] * x0.z + wf[r][3] * x0.w
                               + wf[r][4] * x1.x + wf[r][5] * x1.y + wf[r][6] * x1.z + wf[r][7] * x1.w;
        }
    }
    pd_nk_xpose_level<32u, 16u>(v, lane);
    pd_nk_xpose_level<16u, 8u>(v, lane);
    pd_nk_xpose_level<8u, 4u>(v, lane);
    pd_nk_xpose_level<4u, 2u>(v, lane);
    pd_nk_xpose_level<2u, 1u>(v, lane);
    const uint32_t r = lane / BT, b = lane % BT, o = o0 + r;
    if (b < nb && o < out_dim) {
        float val = v[0];
        if (bias) val += bias[o];
        y[(size_t)(t0 + b) * out_dim + o] = val;
    }
}

// The die's SM count, read once. (The older arms size their grids for 148
// SMs; their elections were measured that way.)
static inline uint32_t pd_bf16_nk_sms() {
    PD_DEV_STATIC(uint32_t, n, 0);
    if (n == 0) {
        int dev = 0, c = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev);
        n = c > 0 ? (uint32_t)c : 148u;
    }
    return n;
}

// One WR-arm launch over every BT-row group of the batch, one warp a block:
// over the plane this arm serves, Qwen4-35B-A3B's hyper-connection up, 1, 2
// and 4 are within 5 % of each other and 8 is behind (GB10, 24 rows: 37 us
// against 43).
template <uint32_t BT, uint32_t WR>
static void pd_bf16_gemv_nk_mrw_go(const void* w, const void* bias, const void* x, void* y,
                                   uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                                   cudaStream_t st) {
    pd_pdl_go(pd_bf16_gemv_nk_mrw_f32_kernel<1u, BT, WR>,
              dim3((out_dim + WR - 1u) / WR, (batch + BT - 1u) / BT), 32u, 0u, st,
              (const __nv_bfloat16*)w, (const float*)bias, (const float*)x, (float*)y, in_dim,
              out_dim, batch);
}

// One mrt launch, WPB warps a block: the most that still leave ~4 blocks an
// SM where the plane allows.
template <uint32_t WR, uint32_t BT>
static void pd_bf16_gemv_nk_mrt_go(const void* w, const void* bias, const void* x, void* y,
                                   uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                                   cudaStream_t st) {
    const uint32_t want = 4u * pd_bf16_nk_sms();
    const uint32_t rows = (out_dim + WR - 1u) / WR;
#define PD_NKMRT_GO(WPB)                                                                    \
    pd_pdl_go(pd_bf16_gemv_nk_mrt_f32_kernel<WPB, WR, BT>,                                  \
              dim3((rows + (WPB) - 1u) / (WPB), (batch + BT - 1u) / BT), (WPB) * 32u, 0u,   \
              st, (const __nv_bfloat16*)w, (const float*)bias, (const float*)x, (float*)y,  \
              in_dim, out_dim, batch)
    if (rows >= want * 8u) PD_NKMRT_GO(8u);
    else if (rows >= want * 4u) PD_NKMRT_GO(4u);
    else if (rows >= want * 2u) PD_NKMRT_GO(2u);
    else PD_NKMRT_GO(1u);
#undef PD_NKMRT_GO
}

// The WR twin with x through shared memory (the mrs arm), for deep planes.
// There each warp walks all of x for its WR rows: at 16 rows eight times its
// weights' bytes, at 32 rows (WR = 2) 32 times, and by then the weights' DRAM
// stream is no longer what the launch waits on (GB10, [2048 -> 8192], both
// with 8 warps a block: 163 us against 155 here at 16 rows, 357 against 224 at
// 32). Here a block stages each 256-wide step of x once, by cp.async into a
// double buffer of [BT][2][32] float4 (a lane's two halves of a step in
// separate runs of 32, so a warp's reads are conflict-free), and its warps
// read it there. The weights stream past L1 (ld.global.nc.L1::no_allocate,
// leaving L1 to the staging), issued before the step's barrier. Each row keeps
// the twin's lane walk, step expression and shuffle tree, so its value is
// still the one-row pd_bf16_gemv_nk_f32's, bit for bit
// (crates/paddock-engine/tests/gpu_bf16_rows_exact.rs).
//
// grid = (ceil(out_dim / (WPB*WR)), ceil(batch / BT)), dynamic shared memory
// 2 * BT KB; YF swaps the two, so a row block's token groups are neighbouring
// blocks (see pd_bf16_gemv_nk_mr_f32 past 24 rows).
__device__ __forceinline__ int4 pd_nkmrs_ldw(const __nv_bfloat16* p) {
    int4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
// 16 B of x into shared memory; ok == false zero-fills it without a read
__device__ __forceinline__ void pd_nkmrs_cpa16(void* smem, const void* gmem, bool ok) {
    const unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sm), "l"(gmem),
                 "r"(ok ? 16u : 0u));
}
template <uint32_t WPB, uint32_t BT, uint32_t WR, bool YF = false>
__global__ __launch_bounds__(WPB * 32u) void pd_bf16_gemv_nk_mrs_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    constexpr uint32_t NTH = WPB * 32u, BUF = BT * 64u;  // float4s a buffer
    extern __shared__ __align__(16) float4 pd_nkmrs_xs[];
    PD_PDL_ARM();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o0 = ((YF ? blockIdx.y : blockIdx.x) * WPB + warp) * WR;
    const uint32_t t0 = (YF ? blockIdx.x : blockIdx.y) * BT;
    const uint32_t nb = batch - t0 < BT ? batch - t0 : BT;
    const float* xt = pd_pdl_after(x) + (size_t)t0 * in_dim;
    // a warp past the plane's end walks its last row (in bounds, never
    // stored): every warp reaches every barrier
    const __nv_bfloat16* rows[WR];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        rows[r] = w + (size_t)(o0 + r < out_dim ? o0 + r : out_dim - 1u) * in_dim;
    float acc[WR][BT];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) acc[r][b] = 0.0f;
    // step c's x: float4 i of the buffer is row i / 64, half (i / 32) % 2,
    // lane i % 32 - x[b][256c + 8 lane + 4 half ..]
    auto stage = [&](uint32_t c, float4* buf) {
        for (uint32_t i = threadIdx.x; i < BUF; i += NTH) {
            const uint32_t b = i >> 6, k = c * 256u + (i & 31u) * 8u + ((i >> 5) & 1u) * 4u;
            const bool ok = b < nb && k < in_dim;
            pd_nkmrs_cpa16(buf + i, ok ? xt + (size_t)b * in_dim + k : xt, ok);
        }
        asm volatile("cp.async.commit_group;");
    };
    const uint32_t nstep = (in_dim + 255u) / 256u;
    stage(0u, pd_nkmrs_xs);
    for (uint32_t c = 0; c < nstep; ++c) {
        const uint32_t base = c * 256u + lane * 8u;
        const bool live = base < in_dim;
        int4 wv[WR];
        #pragma unroll
        for (uint32_t r = 0; r < WR; ++r)
            wv[r] = live ? pd_nkmrs_ldw(rows[r] + base) : make_int4(0, 0, 0, 0);
        if (c + 1u < nstep) {
            stage(c + 1u, pd_nkmrs_xs + ((c + 1u) & 1u) * BUF);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (live) {
            const float4* xs = pd_nkmrs_xs + (c & 1u) * BUF;
            float wf[WR][8];
            #pragma unroll
            for (uint32_t r = 0; r < WR; ++r) {
                const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&wv[r]);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) wf[r][i] = __bfloat162float(wa[i]);
            }
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b) {
                if (b >= nb) continue;
                const float4 x0 = xs[b * 64u + lane];
                const float4 x1 = xs[b * 64u + 32u + lane];
                #pragma unroll
                for (uint32_t r = 0; r < WR; ++r)
                    acc[r][b] += wf[r][0] * x0.x + wf[r][1] * x0.y + wf[r][2] * x0.z + wf[r][3] * x0.w
                               + wf[r][4] * x1.x + wf[r][5] * x1.y + wf[r][6] * x1.z + wf[r][7] * x1.w;
            }
        }
        // the next iteration restages this buffer
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r) {
        const uint32_t o = o0 + r;
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            float v = acc[r][b];
            for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
            if (lane == 0 && b < nb && o < out_dim) {
                if (bias) v += bias[o];
                y[(size_t)(t0 + b) * out_dim + o] = v;
            }
        }
    }
}

// The planes the staged launches take, here and in bf16_b12.cuh: at least
// eight steps deep, so that the first step's staging is a small share of the
// walk (two steps lose, eight win; nothing between was measured), and wide
// enough to give every SM a block of 8 warps (a block stages x for all its
// warps, so with fewer warps a block x is staged more often).
static inline bool pd_bf16_nk_staged(uint32_t in_dim, uint32_t out_dim) {
    return in_dim >= 2048u && (in_dim & 7u) == 0u && out_dim >= 32u * pd_bf16_nk_sms();
}

// One mrs launch over every BT-row group of the batch: 4 output rows a warp,
// 8 warps a block. YF lays a row block's groups side by side (grid.x = the
// groups) while grid.y can hold the row blocks.
template <uint32_t BT, bool YF = false>
static void pd_bf16_gemv_nk_mrs_go(const void* w, const void* bias, const void* x, void* y,
                                   uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                                   cudaStream_t st) {
    constexpr uint32_t WPB = 8u, WR = 4u, smem = 2u * BT * 64u * 16u;
    const uint32_t nr = (out_dim + WPB * WR - 1u) / (WPB * WR);
    const uint32_t groups = (batch + BT - 1u) / BT;
    if constexpr (YF) {
        if (nr <= 65535u) {
            PD_DEV_STATIC(bool, set, false);
            if (!set) {
                cudaFuncSetAttribute(pd_bf16_gemv_nk_mrs_f32_kernel<WPB, BT, WR, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                set = true;
            }
            pd_pdl_go(pd_bf16_gemv_nk_mrs_f32_kernel<WPB, BT, WR, true>, dim3(groups, nr),
                      WPB * 32u, smem, st, (const __nv_bfloat16*)w, (const float*)bias,
                      (const float*)x, (float*)y, in_dim, out_dim, batch);
            return;
        }
    }
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(pd_bf16_gemv_nk_mrs_f32_kernel<WPB, BT, WR>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    pd_pdl_go(pd_bf16_gemv_nk_mrs_f32_kernel<WPB, BT, WR>, dim3(nr, groups), WPB * 32u, smem, st,
              (const __nv_bfloat16*)w, (const float*)bias, (const float*)x, (float*)y, in_dim,
              out_dim, batch);
}

PD_EXPORT
int pd_bf16_gemv_nk_mr_f32(const void* w, const void* bias, const void* x,
                           void* y, uint32_t in_dim, uint32_t out_dim,
                           uint32_t batch, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    // 2 to 4 rows: the loads-first twin, as deep as the plane has steps
    if (batch >= 2u && batch <= 4u && pd_bf16_rows4()) {
        const cudaStream_t st = (cudaStream_t)stream;
        if ((in_dim & 2047u) == 0u)
            return pd_bf16_gemv_nk_mrp_go<2u, 8u, 4u>(w, bias, x, y, in_dim, out_dim, batch, st);
        if ((in_dim & 511u) == 0u)
            return pd_bf16_gemv_nk_mrp_go<4u, 2u, 2u>(w, bias, x, y, in_dim, out_dim, batch, st);
        if ((in_dim & 255u) == 0u)
            return pd_bf16_gemv_nk_mrp_go<4u, 1u, 1u>(w, bias, x, y, in_dim, out_dim, batch, st);
    }
    // Past 8 rows a deep, wide plane (pd_bf16_nk_staged) takes the mrs arm:
    // one group of up to 24 rows a launch (16 or 24 wide), from 25 to 32 rows
    // on GB10 two 16-row groups side by side, past that groups of 32; its x
    // staged in shared memory a step ahead of the step that reads it.
    // GB10, launches back to back on one stream, each on another plane so
    // that none of its weights is in L2, us a launch, the kernel below (a
    // group every 8 rows) -> this arm, the last row with one group of 32:
    //            [2048 -> 8192]  [2048 -> 4096]  [4096 -> 2048]  [2048 -> 248320]
    //   12 rows      301 -> 154    96.1 -> 80.4     100 -> 80.1      8699 -> 4544
    //   16 rows      324 -> 156     118 -> 82.3     126 -> 80.7      8959 -> 4567
    //   24 rows      479 -> 188     170 -> 94.6      184 -> 106     13075 -> 4773
    //   32 rows      627 -> 221      218 -> 117      227 -> 122     17686 -> 5682
    // To 8 rows the kernel below reads the plane once as well, and the two
    // are within 7 % of each other, now one ahead and now the other.
    // Over a plane two steps deep (the shared expert's down, [512 -> 2048])
    // the kernel below is the sooner at every width: 16.3 us at 16 rows
    // against 18.2.
    //
    // From 25 to 32 rows one group of 32 held each SM to one block (64 KB of
    // staged x, 128 sums a lane) and the launch ran well off the plane's
    // roof. There the rows go in two 16-row groups, and a row block's two are
    // neighbouring blocks (YF): they read the block's rows at about the same
    // time, so the plane leaves DRAM about once and the second read is L2's.
    // GB10, us a launch at 32 rows alone over cold planes, one group -> two
    // side by side: [2048 -> 8192] 217 -> 182, [4096 -> 2048] 127 -> 101, the
    // lm_head [2048 -> 248320] 5586 -> 4794; the walks of such planes in an
    // 8-stream rewrite (nsys) 25.1 -> 23.8 ms a round. In the old order (every
    // first group, then every second) a plane bigger than L2 is read twice. To
    // 24 rows one group stays: three 8-row groups side by side were the faster
    // alone and the slower in the round. Measured on GB10 only: other dies
    // keep one group of 32 until measured.
    // (Elected with the WR arm below: on GB10, pd_bf16_mr_twins.)
    if (pd_bf16_mr_twins() && batch > 8u && pd_bf16_nk_staged(in_dim, out_dim)) {
        const cudaStream_t st = (cudaStream_t)stream;
        if (batch <= 16u) pd_bf16_gemv_nk_mrs_go<16u>(w, bias, x, y, in_dim, out_dim, batch, st);
        else if (batch <= 24u) pd_bf16_gemv_nk_mrs_go<24u>(w, bias, x, y, in_dim, out_dim, batch, st);
        else if (batch <= 32u && pd_bf16_gb10())
            pd_bf16_gemv_nk_mrs_go<16u, true>(w, bias, x, y, in_dim, out_dim, batch, st);
        else pd_bf16_gemv_nk_mrs_go<32u>(w, bias, x, y, in_dim, out_dim, batch, st);
        return pd_launch_status();
    }
    // From 9 to 32 rows a plane one step deep (Qwen4-35B-A3B's
    // hyper-connection up) takes the transposed-tail twin, 32 outputs a warp:
    // 2 rows x 16 tokens, past 16 rows in two 16-row groups (the second
    // group's read of the 4 MB plane is mostly L2's). To 8 rows the plane's
    // one read sets the time, and the kernel below is as fast. GB10, us a
    // launch alone over cold planes at 17 / 24 / 32 rows: the arms below 31.4
    // / 37.8 / 53.4, this twin 24.5 / 29.5 / 33.8. Elected on GB10, where it
    // was measured: other boards keep the arms below until measured.
    // PADDOCK_NK_MRT=1 takes it on any device (to 16 rows off GB10), =0 on
    // none (the arms below: the same bits); set, it reads as pd_env_on does.
    static const bool mrt_on = [] {
        const char* e = pd_env("PADDOCK_NK_MRT");
        if (e != nullptr && e[0] != '\0') return !(e[0] == '0' && e[1] == '\0');
        return pd_bf16_mr_die();
    }();
    const uint32_t mrt_rows = pd_bf16_gb10() ? 32u : 16u;
    if (mrt_on && batch > 8u && batch <= mrt_rows && in_dim <= 256u && (in_dim & 7u) == 0u) {
        pd_bf16_gemv_nk_mrt_go<2u, 16u>(w, bias, x, y, in_dim, out_dim, batch,
                                        (cudaStream_t)stream);
        return pd_launch_status();
    }
    // What the twin above leaves of such a plane past 8 rows takes the WR arm:
    // 16-row groups at WR = 4, 24- or 32-row groups at WR = 2, so that it is
    // read once a group and not once every 8 rows. On GB10 that is from 33
    // rows on; PADDOCK_NK_MRT=0 leaves it the widths below as well. Every
    // other plane, and this one to 8 rows, keeps the kernel below. Elected on
    // GB10 (pd_bf16_mr_twins): another die keeps the kernel below at every
    // width.
    if (pd_bf16_mr_twins() && batch > 8u && in_dim <= 256u && (in_dim & 7u) == 0u) {
        const cudaStream_t st = (cudaStream_t)stream;
        if (batch <= 16u)
            pd_bf16_gemv_nk_mrw_go<16u, 4u>(w, bias, x, y, in_dim, out_dim, batch, st);
        else if (batch <= 24u)
            pd_bf16_gemv_nk_mrw_go<24u, 2u>(w, bias, x, y, in_dim, out_dim, batch, st);
        else
            pd_bf16_gemv_nk_mrw_go<32u, 2u>(w, bias, x, y, in_dim, out_dim, batch, st);
        return pd_launch_status();
    }
    constexpr uint32_t BT = 8u;
    const uint32_t want = 4u * 148u;
#define PD_NKMR_GO(WPB)                                                        \
    do {                                                                       \
        dim3 grid((out_dim + (WPB) - 1u) / (WPB), (batch + BT - 1u) / BT);     \
        pd_pdl_go(pd_bf16_gemv_nk_mr_f32_kernel<WPB, BT>, grid, (WPB) * 32u,   \
                  0u, (cudaStream_t)stream, (const __nv_bfloat16*)w,           \
                  (const float*)bias, (const float*)x, (float*)y, in_dim,      \
                  out_dim, batch);                                             \
        return pd_launch_status();                                             \
    } while (0)
    if (out_dim >= want * 8u) PD_NKMR_GO(8u);
    if (out_dim >= want * 4u) PD_NKMR_GO(4u);
    if (out_dim >= want * 2u) PD_NKMR_GO(2u);
    PD_NKMR_GO(1u);
#undef PD_NKMR_GO
}

// ---------------------------------------------------------------------------
// up + hyper-connection MIX, fused (slot 562). The qwen4_exp HC up plane
// [in=lr, out=hc*hidden] is always followed by q4x_hc_mix, which reads the
// whole gate plane back and collapses it:
//     out[d] = (1/hc) * sum_s sigmoid(gate[s*hidden+d]) * xn[s*hidden+d]
// The `hc` gate values a given d needs are rows {d, hidden+d, ...} of the up
// plane -- so if one warp owns those hc rows, the mix happens in-register and
// the gate plane never round-trips. The per-row lane walk and shuffle
// reduction are the narrow-K arm's verbatim, so every gate value is bit
// identical; the mix then runs the hc_mix kernel's own op order.
//
// Decode-graph accounting (2026-08-31): hc_mix is 4.2 us on the CRITICAL
// branch of every layer, 96 launches a tick.
template <uint32_t WPB, uint32_t HC>
__global__ __launch_bounds__(WPB * 32u) void pd_bf16_gemv_up_hcmix_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ xn, float* __restrict__ out,
    __nv_bfloat16* __restrict__ out16, uint32_t in_dim, uint32_t hidden) {
    PD_PDL_ARM();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * WPB + warp;
    if (d >= hidden) return;
    float acc[HC];
    #pragma unroll
    for (uint32_t s = 0; s < HC; ++s) acc[s] = 0.0f;
    if ((in_dim & 7u) == 0u) {
        for (uint32_t base = lane * 8u; base < in_dim; base += 256u) {
            float4 x0 = *reinterpret_cast<const float4*>(x + base);
            float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
            int4 wv[HC];
            #pragma unroll
            for (uint32_t s = 0; s < HC; ++s)
                wv[s] = *reinterpret_cast<const int4*>(
                    w + ((size_t)s * hidden + d) * in_dim + base);
            #pragma unroll
            for (uint32_t s = 0; s < HC; ++s) {
                const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&wv[s]);
                acc[s] += __bfloat162float(wa[0]) * x0.x + __bfloat162float(wa[1]) * x0.y
                        + __bfloat162float(wa[2]) * x0.z + __bfloat162float(wa[3]) * x0.w
                        + __bfloat162float(wa[4]) * x1.x + __bfloat162float(wa[5]) * x1.y
                        + __bfloat162float(wa[6]) * x1.z + __bfloat162float(wa[7]) * x1.w;
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            const float xv = x[i];
            #pragma unroll
            for (uint32_t s = 0; s < HC; ++s)
                acc[s] += __bfloat162float(w[((size_t)s * hidden + d) * in_dim + i]) * xv;
        }
    }
    #pragma unroll
    for (uint32_t s = 0; s < HC; ++s)
        for (uint32_t r = 16; r > 0; r >>= 1)
            acc[s] += __shfl_down_sync(0xffffffffu, acc[s], r);
    if (lane == 0) {
        // hc_mix's own order: ascending s, sigmoid(gate) * xn, then /hc
        float m = 0.0f;
        #pragma unroll
        for (uint32_t s = 0; s < HC; ++s)
            m += pd_q4x_sig(acc[s]) * xn[(size_t)s * hidden + d];
        const float v = m / (float)HC;
        out[d] = v;
        if (out16) out16[d] = __float2bfloat16(v);
    }
}

// ---------------------------------------------------------------------------
// MULTI-ROW block-per-row gemv (slot 565). The batched decode band routes
// narrow-output planes into the tiled MMA kernels, which tile the OUTPUT: the
// qwen4_exp hc down plane [in=10240, out=320] lands on a 32x32 tile = ELEVEN
// CTAs on a 148-SM die, measured 16.06 us a launch for 6.55 MB (0.41 TB/s,
// 1.56 ms of a c8 tick). Here every output row gets its own block, as in the
// batch-1 arm, and each thread carries BT accumulators so the weight row is
// read once for the whole batch - the shape the batch-1 kernel already wins
// with, extended along the token axis.
//
// Per (row, token) the dot order is the batch-1 kernel's verbatim (same
// tid*16 stride, same shfl tree, same serial cross-warp sum), so a token's
// logits do not move when the batch width changes.
template <uint32_t BT>
__global__ void pd_bf16_gemv_mrow_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    __nv_bfloat16* __restrict__ y16, uint32_t in_dim, uint32_t out_dim,
    uint32_t batch, uint32_t silu_rows, float inv,
    // optional SECOND segment: rows [split, out_dim) land in y2 as a
    // [batch, out_dim-split] plane (the hc down plane's inject tail).
    float* __restrict__ y2 = nullptr, uint32_t split = 0u) {
    PD_PDL_ARM();
    const uint32_t o = blockIdx.x;
    if (o >= out_dim) return;
    const uint32_t tid = threadIdx.x, nth = blockDim.x;
    __shared__ float wsum[32][BT];
    const __nv_bfloat16* row = w + (size_t)o * in_dim;
    float acc[BT];
    #pragma unroll
    for (uint32_t b = 0; b < BT; ++b) acc[b] = 0.0f;
    if ((in_dim & 15u) == 0u) {
        for (uint32_t base = tid * 16u; base < in_dim; base += nth * 16u) {
            int4 w0 = *reinterpret_cast<const int4*>(row + base);
            int4 w1 = *reinterpret_cast<const int4*>(row + base + 8);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&w0);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w1);
            float wf[16];
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                wf[i] = __bfloat162float(wa[i]);
                wf[i + 8] = __bfloat162float(wb[i]);
            }
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b) {
                if (b >= batch) break;
                const float* xr = x + (size_t)b * in_dim + base;
                float4 x0 = *reinterpret_cast<const float4*>(xr);
                float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
                float4 x2 = *reinterpret_cast<const float4*>(xr + 8);
                float4 x3 = *reinterpret_cast<const float4*>(xr + 12);
                acc[b] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w
                        + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w
                        + wf[8] * x2.x + wf[9] * x2.y + wf[10] * x2.z + wf[11] * x2.w
                        + wf[12] * x3.x + wf[13] * x3.y + wf[14] * x3.z + wf[15] * x3.w;
            }
        }
    } else {
        for (uint32_t i = tid; i < in_dim; i += nth) {
            const float wv = __bfloat162float(row[i]);
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b)
                if (b < batch) acc[b] += wv * x[(size_t)b * in_dim + i];
        }
    }
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    #pragma unroll
    for (uint32_t b = 0; b < BT; ++b) {
        float v = acc[b];
        for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
        if (lane == 0) wsum[warp][b] = v;
    }
    __syncthreads();
    if (tid < BT && tid < batch) {
        const uint32_t b = tid;
        float v = 0.0f;
        const uint32_t nwarps = (nth + 31u) >> 5;
        for (uint32_t i = 0; i < nwarps; ++i) v += wsum[i][b];
        if (bias) v += bias[o];
        if (o < silu_rows) {
            const float t = v * inv;
            v = t * (1.0f / (1.0f + __expf(-t)));
        }
        if (y2 != nullptr && o >= split) {
            y2[(size_t)b * (out_dim - split) + (o - split)] = v;
        } else {
            const uint32_t ow = (y2 != nullptr) ? split : out_dim;
            y[(size_t)b * ow + o] = v;
            if (y16) y16[(size_t)b * ow + o] = __float2bfloat16(v);
        }
    }
}

PD_EXPORT
int pd_bf16_gemv_mrow_f32(const void* w, const void* bias, const void* x,
                          void* y, void* y16, uint32_t in_dim, uint32_t out_dim,
                          uint32_t batch, uint32_t silu_rows, float inv,
                          void* y2, uint32_t split, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0 || batch > 8) return -1;
    PD_DEV_STATIC(int, nth_env, -2);
    if (nth_env == -2) {
        const char* e = getenv("PADDOCK_Q38FN_MROW_THREADS");
        nth_env = (e && *e) ? atoi(e) : 0;
    }
    uint32_t nth = 256u;
    if (nth_env >= 32 && nth_env <= 1024) nth = (uint32_t)nth_env;
#define PD_MROW_GO(BT)                                                         \
    pd_pdl_go(pd_bf16_gemv_mrow_f32_kernel<BT>, out_dim, nth, 0u,              \
              (cudaStream_t)stream, (const __nv_bfloat16*)w,                   \
              (const float*)bias, (const float*)x, (float*)y,                  \
              (__nv_bfloat16*)y16, in_dim, out_dim, batch, silu_rows, inv,      \
              (float*)y2, split)
    if (batch > 4) { PD_MROW_GO(8u); }
    else if (batch > 2) { PD_MROW_GO(4u); }
    else { PD_MROW_GO(2u); }
#undef PD_MROW_GO
    return pd_launch_status();
}

// The exact arm's kernel: pd_bf16_gemv_f32's walk at its 128 threads, with WR
// output rows a block and BT rows a launch group. The mrow kernel above gives
// each output row its own block, so a block reads all of x for one row, and
// takes 8 rows a launch: at a verify's 8 rows over a deep-K plane (the
// hyper-connection down, in = 8192) that activation traffic, not the weight
// read, holds the launch, and past 8 rows every weight is read again. Here a
// thread loads its x slice once a step for WR rows. Each row keeps the
// one-row kernel's tid*16 walk, 16-product step expression, shuffle tree and
// serial cross-warp sum (warps 0..3 in order), so its value depends on
// neither WR, BT nor the batch width: it is pd_bf16_gemv_f32's, bit for bit
// (crates/paddock-engine/tests/gpu_bf16_rows_exact.rs). PF to 4 rows as the
// one-row kernel elects it (pd_bf16_gemv_pf), past them on GB10 as the other
// multi-row arms do (pd_bf16_mr_pf, off unless PADDOCK_BF16_MR_PF=1; other
// dies keep the one-row kernel's election at every width until measured):
// thread 0 hands the block's rows to L2 ahead of the PDL wait, the weights
// being no predecessor's output; x is read only after the wait, through
// pd_pdl_after. On GB10 the prefetch moves a plane's read under the kernel
// before it - the hyper-connection down's 4.26 MB under the combine + norm.
// At 4 rows, a round of one slot, that shortens the pair; at 9 and more, a
// round of four or eight, it costs the norm more than it saves the down, and
// the launch's other planes take no longer without it. The election is the
// launch's, for every plane slots 1059 and 1175 serve on GB10. Rows from
// `split` on land in y2 ([batch, out_dim - split]) and the rows before it in y
// ([batch, split]), through pd_q4x_scale_silu's scale + silu where silu_inv
// != 0 (slot 1175); split = out_dim, silu_inv = 0 is the plain plane (slot
// 1059).
//
// grid = (ceil(out_dim / WR), ceil(batch / BT)).
// LF: a step asks for x of all BT rows before it multiplies any, where the
// plain walk asks for a row's x once the row before has been added up.
template <uint32_t BT, uint32_t WR, bool PF, bool LF>
__global__ __launch_bounds__(128) void pd_bf16_gemv_mrow_x_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, float* __restrict__ y2, uint32_t in_dim, uint32_t out_dim,
    uint32_t split, float silu_inv, uint32_t batch) {
    constexpr uint32_t NTH = 128u;
    const uint32_t o0 = blockIdx.x * WR;
    if (PF && threadIdx.x == 0 && o0 < out_dim) {
        const uint32_t nr = out_dim - o0 < WR ? out_dim - o0 : WR;
        pd_l2_prefetch_bulk(w + (size_t)o0 * in_dim, nr * in_dim * 2u);
    }
    PD_PDL_ARM();
    if (o0 >= out_dim) return;
    const uint32_t t0 = blockIdx.y * BT;
    const uint32_t nb = batch - t0 < BT ? batch - t0 : BT;
    const float* xt = pd_pdl_after(x) + (size_t)t0 * in_dim;
    const uint32_t tid = threadIdx.x;
    __shared__ float wsum[NTH / 32u][WR][BT];
    // a ragged last block re-reads the segment's last row (in bounds, never
    // stored), so the step body stays branch-free
    const __nv_bfloat16* rows[WR];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        rows[r] = w + (size_t)(o0 + r < out_dim ? o0 + r : out_dim - 1u) * in_dim;
    float acc[WR][BT];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) acc[r][b] = 0.0f;
    for (uint32_t base = tid * 16u; base < in_dim; base += NTH * 16u) {
        float wf[WR][16];
        #pragma unroll
        for (uint32_t r = 0; r < WR; ++r) {
            const int4 w0 = *reinterpret_cast<const int4*>(rows[r] + base);
            const int4 w1 = *reinterpret_cast<const int4*>(rows[r] + base + 8);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&w0);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w1);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                wf[r][i] = __bfloat162float(wa[i]);
                wf[r][i + 8] = __bfloat162float(wb[i]);
            }
        }
        float4 xv[LF ? BT : 1u][4];
        if constexpr (LF) {
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b)
                if (b < nb) {
                    const float4* xr = reinterpret_cast<const float4*>(xt + (size_t)b * in_dim + base);
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) xv[b][i] = xr[i];
                }
        }
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            if (b >= nb) break;
            const float4* xr = LF ? nullptr
                                  : reinterpret_cast<const float4*>(xt + (size_t)b * in_dim + base);
            const float4 x0 = LF ? xv[LF ? b : 0u][0] : xr[0];
            const float4 x1 = LF ? xv[LF ? b : 0u][1] : xr[1];
            const float4 x2 = LF ? xv[LF ? b : 0u][2] : xr[2];
            const float4 x3 = LF ? xv[LF ? b : 0u][3] : xr[3];
            #pragma unroll
            for (uint32_t r = 0; r < WR; ++r)
                acc[r][b] += wf[r][0] * x0.x + wf[r][1] * x0.y + wf[r][2] * x0.z + wf[r][3] * x0.w
                           + wf[r][4] * x1.x + wf[r][5] * x1.y + wf[r][6] * x1.z + wf[r][7] * x1.w
                           + wf[r][8] * x2.x + wf[r][9] * x2.y + wf[r][10] * x2.z + wf[r][11] * x2.w
                           + wf[r][12] * x3.x + wf[r][13] * x3.y + wf[r][14] * x3.z + wf[r][15] * x3.w;
        }
    }
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            float v = acc[r][b];
            for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
            if (lane == 0) wsum[warp][r][b] = v;
        }
    __syncthreads();
    for (uint32_t i = tid; i < WR * BT; i += NTH) {
        const uint32_t r = i / BT, b = i % BT, o = o0 + r;
        if (b >= nb || o >= out_dim) continue;
        float v = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < NTH / 32u; ++j) v += wsum[j][r][b];
        if (o >= split) {
            y2[(size_t)(t0 + b) * (out_dim - split) + (o - split)] = v;
            continue;
        }
        if (silu_inv != 0.0f) {
            // pd_q4x_scale_silu's expression, so the row is what it makes
            const float s = v * silu_inv;
            v = s * (1.0f / (1.0f + expf(-s)));
        }
        y[(size_t)(t0 + b) * split + o] = v;
    }
}

template <uint32_t BT, uint32_t WR, bool LF = false>
static void pd_bf16_gemv_mrow_x_go(const void* w, const void* x, void* y, void* y2,
                                   uint32_t in_dim, uint32_t out_dim, uint32_t split,
                                   float silu_inv, uint32_t batch, cudaStream_t st) {
    const dim3 grid((out_dim + WR - 1u) / WR, (batch + BT - 1u) / BT);
    if ((batch <= 4u || !pd_bf16_gb10()) ? pd_bf16_gemv_pf() : pd_bf16_mr_pf())
        pd_pdl_go(pd_bf16_gemv_mrow_x_kernel<BT, WR, true, LF>, grid, 128u, 0u, st,
                  (const __nv_bfloat16*)w, (const float*)x, (float*)y, (float*)y2, in_dim,
                  out_dim, split, silu_inv, batch);
    else
        pd_pdl_go(pd_bf16_gemv_mrow_x_kernel<BT, WR, false, LF>, grid, 128u, 0u, st,
                  (const __nv_bfloat16*)w, (const float*)x, (float*)y, (float*)y2, in_dim,
                  out_dim, split, silu_inv, batch);
}

// slot 1059's election over rows [0, out_dim), split between y and y2. Past 8
// rows a deep, narrow plane - the hyper-connection down, 8192 in, 260 out -
// takes four rows a block, not eight: at eight its 33 blocks a token group
// leave most of the die one block deep, the walk latency-bound at ~2 warps a
// scheduler (ncu, 12 rows: 255 registers a thread). In the round (GB10, nsys,
// us a down, eight rows a block -> four): 20.9 -> 19.2 in the decode of a
// recorded agent request at 4 streams, 49.4 -> 39.4 in a rewrite with copy
// drafts at as many. Alone over cold planes four is ahead at 32 rows as well
// (39.5 against 49.8 us a launch). Wider or shallower planes keep eight, and
// so does every die but GB10 until measured. Every shape the same bits.
static void pd_bf16_gemv_mrow_x_elect(const void* w, const void* x, void* y, void* y2,
                                      uint32_t in_dim, uint32_t out_dim, uint32_t split,
                                      float silu_inv, uint32_t batch, cudaStream_t st) {
    const bool deep_narrow = pd_bf16_gb10() && in_dim >= 8192u && out_dim <= 512u;
    // RTX PRO 6000 at 4 rows, us a launch, without LF -> with it: [2048 -> 512]
    // 5.3 -> 4.2, [4096 -> 512] 8.5 -> 6.3; 8192 deep (the hyper-connection
    // down) 7.7 -> 9.0, so a plane past two steps keeps the plain walk
    if (batch >= 2u && batch <= 4u && in_dim <= 4096u && out_dim >= 64u && pd_bf16_rows4())
        pd_bf16_gemv_mrow_x_go<4u, 2u, true>(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch, st);
    else if (out_dim < 64u || batch <= 2u)
        pd_bf16_gemv_mrow_x_go<2u, 1u>(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch, st);
    else if (batch <= 4u)
        pd_bf16_gemv_mrow_x_go<4u, 2u>(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch, st);
    else if (batch <= 8u)
        pd_bf16_gemv_mrow_x_go<8u, 2u>(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch, st);
    else if (batch <= 16u && deep_narrow)
        pd_bf16_gemv_mrow_x_go<8u, 4u>(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch, st);
    else if (batch <= 16u)
        pd_bf16_gemv_mrow_x_go<8u, 8u>(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch, st);
    else if (deep_narrow)
        pd_bf16_gemv_mrow_x_go<16u, 4u>(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch, st);
    else
        pd_bf16_gemv_mrow_x_go<16u, 8u>(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch, st);
}

// slot 1059: the multi-row twin of pd_bf16_gemv_f32, row for row (the
// speculative verify's exact arm). Any batch; y is [batch, out_dim]. `w` may
// point at a row segment of a plane. On GB10 (pd_bf16_mr_twins) one launch
// of the kernel above, where a segment too narrow to fill the die with row
// blocks (the hyper-connection down's 4 inject rows) spreads its batch over
// grid.y in pairs instead; on another die the mrow kernel's launches of <= 8
// rows, as before.
//
// GB10, launches back to back on one stream, each on another plane so that none
// of its weights is in L2, us a launch (the lower of two runs' medians), the
// mrow kernel (one block a row, <= 8 rows a launch) -> this arm:
//             [2048 -> 512]   [8192 -> 256]    [8192 -> 4]
//   2 rows     10.9 -> 10.2    19.7 -> 20.5     4.0 -> 3.5
//   8 rows     18.8 -> 13.4    38.8 -> 23.5    12.0 -> 4.0
//   16 rows    32.9 -> 15.4    75.3 -> 26.0    22.9 -> 4.3
//   32 rows    60.5 -> 30.4     149 -> 50.1   44.8 -> 10.1
// Past 8 rows a block takes 8 output rows (WR = 8), and four over a deep,
// narrow plane (`pd_bf16_gemv_mrow_x_elect` above; the table's 26.0 and 50.1 us
// are its WR = 8's): x is read once a block, and at WR = 2 a deep plane's
// blocks would move 16 bytes of x for each weight byte. Up to 16 rows that is
// two 8-row groups, which run side by side and share the plane (4 MB at most
// here) through L2; past 16 rows, 16-row groups.
PD_EXPORT
int pd_bf16_gemv_mrow_exact_f32(const void* w, const void* x, void* y, uint32_t in_dim,
                                uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    if ((in_dim & 15u) || !pd_bf16_mr_twins()) {
        // ragged K (no elected plane has one; the mrow kernel's scalar walk),
        // or a die the arm below was not measured on: the mrow kernel in
        // launches of <= 8 rows, as before
        for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
            const uint32_t nb = batch - b0 < 8u ? batch - b0 : 8u;
            const float* xb = (const float*)x + (size_t)b0 * in_dim;
            float* yb = (float*)y + (size_t)b0 * out_dim;
#define PD_MROWR_GO(BT)                                                                     \
    pd_pdl_go(pd_bf16_gemv_mrow_f32_kernel<BT>, out_dim, 128u, 0u, (cudaStream_t)stream,   \
              (const __nv_bfloat16*)w, (const float*)nullptr, xb, yb,                       \
              (__nv_bfloat16*)nullptr, in_dim, out_dim, nb, 0u, 1.0f, (float*)nullptr, 0u)
            if (nb > 4u) { PD_MROWR_GO(8u); }
            else if (nb > 2u) { PD_MROWR_GO(4u); }
            else { PD_MROWR_GO(2u); }
#undef PD_MROWR_GO
            const int rc = pd_launch_status();
            if (rc != 0) return rc;
        }
        return 0;
    }
    pd_bf16_gemv_mrow_x_elect(w, x, y, nullptr, in_dim, out_dim, out_dim, 0.0f, batch,
                              (cudaStream_t)stream);
    return pd_launch_status();
}

// slot 1175: slot 1059 over two row segments of one plane in one launch -
// rows [0, split) to y ([batch, split]; through pd_q4x_scale_silu's scale +
// silu when silu_inv != 0), rows [split, out_dim) to y2 ([batch, out_dim -
// split]). Every row is slot 1059's, so the one-row GEMV's, bit for bit, and
// a silu row is what pd_q4x_scale_silu makes of it. The hyper-connection down
// at an exact walk: its low-rank rows and its 4 inject rows were two launches
// and the silu a third, the inject one a 4-row segment of an 8192-deep
// plane: a whole launch's latency for 64 KB. The grid's one more column of 8
// rows rides the low-rank launch's wave. 801 on a ragged K (slot 1059's
// scalar walk has no segmented store).
PD_EXPORT
int pd_bf16_gemv_mrow_exact_2seg_f32(const void* w, const void* x, void* y, void* y2,
                                     uint32_t in_dim, uint32_t out_dim, uint32_t split,
                                     float silu_inv, uint32_t batch, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    if (split == 0u || split >= out_dim) return (int)cudaErrorInvalidValue;
    if (in_dim & 15u) return (int)cudaErrorNotSupported;
    pd_bf16_gemv_mrow_x_elect(w, x, y, y2, in_dim, out_dim, split, silu_inv, batch,
                              (cudaStream_t)stream);
    return pd_launch_status();
}

// slot 1172: the speculative draft's second vocabulary. A draft picks over a
// prefix of the lm_head's rows - the ids BPE merged first, the frequent ones in
// general text - and, here, over the ids each row's own sequence has already
// held past that prefix: the names, words and markup a conversation repeats,
// which merge order puts late. (On agentic transcripts, 7 to 8 % of the model's
// tokens lay past a 32768-id prefix, and four in five of those had appeared
// earlier in their sequence.)
//
// Row r drafts for slot row_slot[r], whose ids are ids[slot * cap ..
// + cnt[slot]], ascending. The logits pass (grid (ceil(n_max / 8), rows), 8
// warps): each warp takes one id and lands its logit against x row r in
// ext[r * cap + j]. The pick pass (a block a row): the best of the row's ext,
// the lowest j on ties; where it beats the prefix's pick strictly - every
// prefix id is lower, so a tie stays with the prefix, as a whole-vocabulary
// argmax would leave it - pick[r] becomes prefix + j, a packed position the
// host maps back through the slot's list. The draft only proposes (the
// verify decides every token), so these logits summing in another order than
// the prefix GEMV's can move a near-tie, never a token.
__global__ __launch_bounds__(256) void pd_bf16_draft_seen_logits_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
    const uint32_t* __restrict__ ids, const uint32_t* __restrict__ cnt, uint32_t cap,
    const uint32_t* __restrict__ row_slot, float* __restrict__ ext, uint32_t in_dim) {
    const uint32_t r = blockIdx.y, s = row_slot[r];
    const uint32_t n = cnt[s] < cap ? cnt[s] : cap;
    const uint32_t j = blockIdx.x * 8u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (j >= n) return;  // a warp's own exit: nothing below syncs the block
    const __nv_bfloat16* row = w + (size_t)ids[(size_t)s * cap + j] * in_dim;
    const float* xr = x + (size_t)r * in_dim;
    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < in_dim; k += 256u) {
        const int4 wv = *reinterpret_cast<const int4*>(row + k);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        const float4 x0 = *reinterpret_cast<const float4*>(xr + k);
        const float4 x1 = *reinterpret_cast<const float4*>(xr + k + 4);
        acc += __bfloat162float(wb[0]) * x0.x + __bfloat162float(wb[1]) * x0.y
             + __bfloat162float(wb[2]) * x0.z + __bfloat162float(wb[3]) * x0.w
             + __bfloat162float(wb[4]) * x1.x + __bfloat162float(wb[5]) * x1.y
             + __bfloat162float(wb[6]) * x1.z + __bfloat162float(wb[7]) * x1.w;
    }
    for (uint32_t o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) ext[(size_t)r * cap + j] = acc;
}

__global__ __launch_bounds__(256) void pd_bf16_draft_seen_pick_kernel(
    const float* __restrict__ logits, uint32_t prefix, const uint32_t* __restrict__ cnt,
    uint32_t cap, const uint32_t* __restrict__ row_slot, const float* __restrict__ ext,
    uint32_t* __restrict__ pick) {
    const uint32_t r = blockIdx.x, s = row_slot[r], tid = threadIdx.x;
    const uint32_t n = cnt[s] < cap ? cnt[s] : cap;
    const float* e = ext + (size_t)r * cap;
    // ascending j a thread and a strict compare, then the lower j on ties:
    // the lowest j among the best (NaN never wins)
    float bv = -INFINITY;
    uint32_t bj = 0xffffffffu;
    for (uint32_t j = tid; j < n; j += 256u) {
        const float v = e[j];
        if (v > bv) { bv = v; bj = j; }
    }
    #pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const uint32_t oj = __shfl_down_sync(0xffffffffu, bj, off);
        if (ov > bv || (ov == bv && oj < bj)) { bv = ov; bj = oj; }
    }
    __shared__ float sv[8];
    __shared__ uint32_t sj[8];
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    if (lane == 0) { sv[warp] = bv; sj[warp] = bj; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8u ? sv[lane] : -INFINITY;
        bj = lane < 8u ? sj[lane] : 0xffffffffu;
        #pragma unroll
        for (uint32_t off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const uint32_t oj = __shfl_down_sync(0xffffffffu, bj, off);
            if (ov > bv || (ov == bv && oj < bj)) { bv = ov; bj = oj; }
        }
        if (lane == 0 && bj != 0xffffffffu && bv > logits[(size_t)r * prefix + pick[r]])
            pick[r] = prefix + bj;
    }
}

PD_EXPORT
int pd_bf16_draft_seen(const void* w, const void* x, const void* logits, uint32_t prefix,
                       const void* ids, const void* cnt, uint32_t cap, const void* row_slot,
                       void* ext, void* pick, uint32_t rows, uint32_t n_max, uint32_t in_dim,
                       void* stream) {
    if (rows == 0 || n_max == 0 || cap == 0) return 0;
    // 16-byte rows for the vector loads (every Qwen hidden size is)
    if (in_dim == 0 || (in_dim & 7u) || prefix == 0) return -1;
    const cudaStream_t st = (cudaStream_t)stream;
    const uint32_t nm = n_max < cap ? n_max : cap;
    pd_bf16_draft_seen_logits_kernel<<<dim3((nm + 7u) / 8u, rows), 256u, 0, st>>>(
        (const __nv_bfloat16*)w, (const float*)x, (const uint32_t*)ids, (const uint32_t*)cnt,
        cap, (const uint32_t*)row_slot, (float*)ext, in_dim);
    pd_bf16_draft_seen_pick_kernel<<<rows, 256u, 0, st>>>(
        (const float*)logits, prefix, (const uint32_t*)cnt, cap, (const uint32_t*)row_slot,
        (const float*)ext, (uint32_t*)pick);
    return pd_launch_status();
}

PD_EXPORT
int pd_bf16_gemv_up_hcmix(const void* w, const void* x, const void* xn,
                          void* out, void* out16, uint32_t in_dim,
                          uint32_t hidden, uint32_t hc, void* stream) {
    if (in_dim == 0 || hidden == 0 || hc != 4u) return -1;
    constexpr uint32_t WPB = 8u;
    pd_pdl_go(pd_bf16_gemv_up_hcmix_kernel<WPB, 4u>,
              (hidden + WPB - 1u) / WPB, WPB * 32u, 0u, (cudaStream_t)stream,
              (const __nv_bfloat16*)w, (const float*)x, (const float*)xn,
              (float*)out, (__nv_bfloat16*)out16, in_dim, hidden);
    return pd_launch_status();
}

PD_EXPORT
int pd_bf16_gemv_nk_f32(const void* w, const void* bias, const void* x, void* y,
                        uint32_t in_dim, uint32_t out_dim, void* stream) {
    if (out_dim == 0 || in_dim == 0) return 0;
    // The grid is out_dim/WPB, so a fixed WPB starves narrow planes: at WPB=8
    // an out=2560 plane gets 320 blocks, ~2 per SM on this die, and cannot hide
    // memory latency. Pick WPB so the launch keeps roughly four blocks per SM
    // where the plane allows it, and fall back to one row per BLOCK for the
    // narrowest outputs.
    const uint32_t want = 4u * 148u;   // ~4 blocks/SM
#define PD_NK_GO(WPB)                                                              do {                                                                               uint32_t grid = (out_dim + (WPB) - 1u) / (WPB);                                pd_pdl_go(pd_bf16_gemv_nk_f32_kernel<WPB>, grid, (WPB) * 32u, 0u,                        (cudaStream_t)stream, (const __nv_bfloat16*)w,                                 (const float*)bias, (const float*)x, (float*)y, in_dim,                        out_dim);                                                            return pd_launch_status();                                                 } while (0)
    if (out_dim >= want * 8u) PD_NK_GO(8u);
    if (out_dim >= want * 4u) PD_NK_GO(4u);
    if (out_dim >= want * 2u) PD_NK_GO(2u);
    PD_NK_GO(1u);
#undef PD_NK_GO
}

// Decode-band multi-row twin (2 <= batch <= 8). The tile GEMM below collapses
// at decode widths: its grid is (out/64, batch/64), so batch<=8 leaves gridY=1
// and the whole launch is out_dim/64 blocks - 4 blocks for a 256-wide K/V
// plane, measured at 794us for a 0.5 MB weight read on paddleocr at c4
// (kernel-shape-not-weight-class). Same disease the f16 lane fixed
// with pd_f16_gemv_kernel; this is that shape for bf16 W x f32 X: one warp per
// output row, 8 rows per 256-thread block, the W row streamed once as 16B
// packs while the batch's activation rows ride L1 (all 8 warps of a block
// read the same X), f32 products into acc[NB], butterfly reduce, lane b
// stores output row b. No smem X stage: X here is f32 straight from the batch
// scratch, and at these in_dims (<= a few K) the block-shared L1 window
// carries it - the f16 kernel's swizzled stage exists because its X is f16
// activations it must also transpose.
// The row dot, shared by the plain and the fused q|k|v launches so the two
// are the same arithmetic: lane-strided 16-weight packs, f32 products into
// acc[NB], butterfly reduce (every lane ends holding all NB sums).
template <uint32_t NB>
__device__ __forceinline__ void pd_bf16_mr_dot(const __nv_bfloat16* __restrict__ row,
                                               const float* __restrict__ x,
                                               uint32_t in_dim, uint32_t batch,
                                               uint32_t lane, float (&acc)[NB]) {
#pragma unroll
    for (uint32_t b = 0; b < NB; ++b) acc[b] = 0.0f;
    // 16 weights (two int4) per lane per iter, the single-row kernel's pack
    // shape; the launcher gates in_dim % 16 == 0 (every elected plane is a
    // multiple of 128)
    for (uint32_t base = lane * 16u; base < in_dim; base += 32u * 16u) {
        int4 w0 = *reinterpret_cast<const int4*>(row + base);
        int4 w1 = *reinterpret_cast<const int4*>(row + base + 8);
        const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&w0);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w1);
        float wf[16];
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            wf[i] = __bfloat162float(wa[i]);
            wf[8u + i] = __bfloat162float(wb[i]);
        }
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) {
            if (b >= batch) break;  // NB is rounded up; row b>=batch is not ours to read
            const float* xr = x + (size_t)b * in_dim + base;
            float4 x0 = *reinterpret_cast<const float4*>(xr);
            float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
            float4 x2 = *reinterpret_cast<const float4*>(xr + 8);
            float4 x3 = *reinterpret_cast<const float4*>(xr + 12);
            acc[b] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w
                    + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w
                    + wf[8] * x2.x + wf[9] * x2.y + wf[10] * x2.z + wf[11] * x2.w
                    + wf[12] * x3.x + wf[13] * x3.y + wf[14] * x3.z + wf[15] * x3.w;
        }
    }
#pragma unroll
    for (uint32_t b = 0; b < NB; ++b)
        for (uint32_t s = 16; s; s >>= 1) acc[b] += __shfl_xor_sync(~0u, acc[b], s);
}

// The 8-row block's weight rows, one contiguous span, as one L2 bulk
// prefetch (the PF arm of the decode GEMVs - see pd_bf16_gemv_f32_kernel).
__device__ __forceinline__ void pd_bf16_mr_prefetch(const __nv_bfloat16* w, uint32_t in_dim,
                                                    uint32_t rows) {
    const uint32_t first = blockIdx.x * 8u;
    if (threadIdx.x == 0 && first < rows) {
        const uint32_t n = rows - first < 8u ? rows - first : 8u;
        pd_l2_prefetch_bulk(w + (size_t)first * in_dim, n * in_dim * 2u);
    }
}

template <uint32_t NB, bool PF = false>
__global__ void __launch_bounds__(256) pd_bf16_gemv_mr_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    if (PF) pd_bf16_mr_prefetch(w, in_dim, out_dim);
    const uint32_t o = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    // arm before the ragged-edge return: the grid over-covers out_dim, and
    // every thread must pass the griddepcontrol.wait
    PD_PDL_ARM();
    if (o >= out_dim) return;
    float acc[NB];
    pd_bf16_mr_dot<NB>(w + (size_t)o * in_dim, x, in_dim, batch, lane, acc);
    if (lane < batch) {
        float v = acc[lane];  // NB-bounded select, pd_f16_gemv_kernel's epilogue
        if (bias) v += bias[o];
        y[(size_t)lane * out_dim + o] = v;
    }
}

// Slot 773's kernel: the same row dot over the load-time-fused [q; k; v]
// plane, each output row routed to its segment plane (the tile QKV arm's
// contract) - one launch where the k/v segments' own 64-CTA grids would sit
// latency-bound. Per output row the plain kernel's arithmetic exactly.
template <uint32_t NB, bool PF = false>
__global__ void __launch_bounds__(256) pd_bf16_qkv_gemv_mr_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    uint32_t in_dim, uint32_t oq, uint32_t okv, uint32_t batch) {
    if (PF) pd_bf16_mr_prefetch(w, in_dim, oq + 2u * okv);
    const uint32_t o = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    PD_PDL_ARM();
    if (o >= oq + 2u * okv) return;
    float acc[NB];
    pd_bf16_mr_dot<NB>(w + (size_t)o * in_dim, x, in_dim, batch, lane, acc);
    if (lane < batch) {
        const float v = acc[lane];
        if (o < oq) yq[(size_t)lane * oq + o] = v;
        else if (o < oq + okv) yk[(size_t)lane * okv + (o - oq)] = v;
        else yv[(size_t)lane * okv + (o - oq - okv)] = v;
    }
}

// Slot 773: q|k|v in one decode-band launch (2 <= batch <= 8) over the fused
// plane. GB10, Kolibri's 2560 -> 6144 | 512 | 512 at 4 rows: the fused tile
// arm (pd_bf16_qkv_gemm_mma's b<=8 BN=32 tier) 196 us against the multi-row
// dot's 159 (bench/dense_ab.cu, plain mr over the same 7168 rows). Declines
// (-2) outside the band or on a ragged in_dim.
PD_EXPORT
int pd_bf16_qkv_gemv_mr(const void* w, const void* x, void* yq, void* yk, void* yv,
                        uint32_t in_dim, uint32_t oq, uint32_t okv, uint32_t batch,
                        void* stream) {
    if (in_dim == 0 || (oq == 0 && okv == 0) || batch == 0) return 0;
    if (batch < 2u || batch > 8u || (in_dim & 15u)) return -2;
    const uint32_t grid = (oq + 2u * okv + 7u) / 8u;
    cudaStream_t st = (cudaStream_t)stream;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)w;
    const float* xp = (const float*)x;
    float* qp = (float*)yq;
    float* kp = (float*)yk;
    float* vp = (float*)yv;
#define PD_QMR_GO(NB)                                                              \
    do {                                                                           \
        if (pd_bf16_mr_pf())                                                       \
            pd_pdl_go(pd_bf16_qkv_gemv_mr_kernel<NB, true>, grid, 256u, 0u, st, wp, \
                      xp, qp, kp, vp, in_dim, oq, okv, batch);                     \
        else                                                                       \
            pd_pdl_go(pd_bf16_qkv_gemv_mr_kernel<NB, false>, grid, 256u, 0u, st,   \
                      wp, xp, qp, kp, vp, in_dim, oq, okv, batch);                 \
    } while (0)
    if (batch <= 2u) PD_QMR_GO(2u);
    else if (batch <= 4u) PD_QMR_GO(4u);
    else PD_QMR_GO(8u);
#undef PD_QMR_GO
    return pd_launch_status();
}

PD_EXPORT
int pd_bf16_gemv_mr_f32(const void* w, const void* bias, const void* x, void* y,
                        uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                        void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    // outside the decode band or a ragged in_dim: not this kernel's shape -
    // the caller keeps the tile GEMM
    if (batch < 2u || batch > 8u || (in_dim & 15u)) return -2;
    uint32_t grid = (out_dim + 7u) / 8u;
    cudaStream_t st = (cudaStream_t)stream;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)w;
    const float* bp = (const float*)bias;
    const float* xp = (const float*)x;
    float* yp = (float*)y;
#define PD_MR_GO(NB)                                                               \
    do {                                                                           \
        if (pd_bf16_mr_pf())                                                       \
            pd_pdl_go(pd_bf16_gemv_mr_f32_kernel<NB, true>, grid, 256u, 0u, st, wp, \
                      bp, xp, yp, in_dim, out_dim, batch);                         \
        else                                                                       \
            pd_pdl_go(pd_bf16_gemv_mr_f32_kernel<NB, false>, grid, 256u, 0u, st,   \
                      wp, bp, xp, yp, in_dim, out_dim, batch);                     \
    } while (0)
    if (batch <= 2u) PD_MR_GO(2u);
    else if (batch <= 4u) PD_MR_GO(4u);
    else PD_MR_GO(8u);
#undef PD_MR_GO
    return pd_launch_status();
}

// Register-tiled f32 GEMM over a bf16 weight plane: y[r][o] = sum_k w[o][k] *
// x[r][k]. 64x64 output tile, 16-deep K chunk, 256 threads each holding a 4x4
// register tile. Both shared tiles are stored k-major so the inner product
// walks them without bank conflicts.
#define PD_BF16_BM 64u
#define PD_BF16_BN 64u
#define PD_BF16_BK 16u

__global__ void pd_bf16_gemm_f32_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    __shared__ float sw[PD_BF16_BK][PD_BF16_BM];
    __shared__ float sx[PD_BF16_BK][PD_BF16_BN];
    uint32_t o0 = blockIdx.x * PD_BF16_BM;
    uint32_t n0 = blockIdx.y * PD_BF16_BN;
    uint32_t tid = threadIdx.x;
    uint32_t ty = tid >> 4, tx = tid & 15u;   // 16x16 thread grid
    float acc[4][4] = {{0.f}};
    PD_PDL_ARM();
    for (uint32_t k0 = 0; k0 < in_dim; k0 += PD_BF16_BK) {
        // stage W[o0..o0+64)[k0..k0+16) transposed into sw[k][o]
        for (uint32_t idx = tid; idx < PD_BF16_BM * PD_BF16_BK; idx += blockDim.x) {
            uint32_t ol = idx >> 4, kk = idx & 15u;
            uint32_t o = o0 + ol, k = k0 + kk;
            sw[kk][ol] = (o < out_dim && k < in_dim)
                ? __bfloat162float(w[(size_t)o * in_dim + k]) : 0.0f;
        }
        // stage X[n0..n0+64)[k0..k0+16) transposed into sx[k][n]
        for (uint32_t idx = tid; idx < PD_BF16_BN * PD_BF16_BK; idx += blockDim.x) {
            uint32_t nl = idx >> 4, kk = idx & 15u;
            uint32_t n = n0 + nl, k = k0 + kk;
            sx[kk][nl] = (n < batch && k < in_dim)
                ? x[(size_t)n * in_dim + k] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t kk = 0; kk < PD_BF16_BK; ++kk) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sw[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sx[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t o = o0 + ty * 4 + i;
        if (o >= out_dim) continue;
        float bv = bias ? bias[o] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n = n0 + tx * 4 + j;
            if (n < batch) y[(size_t)n * out_dim + o] = acc[i][j] + bv;
        }
    }
}

PD_EXPORT
int pd_bf16_gemm_f32(const void* w, const void* bias, const void* x, void* y,
                     uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                     void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    dim3 grid((out_dim + PD_BF16_BM - 1) / PD_BF16_BM,
              (batch + PD_BF16_BN - 1) / PD_BF16_BN);
    pd_pdl_go(pd_bf16_gemm_f32_kernel, grid, dim3(256u), 0u, (cudaStream_t)stream,
              (const __nv_bfloat16*)w, (const float*)bias, (const float*)x,
              (float*)y, in_dim, out_dim, batch);
    return pd_launch_status();
}

// ------------------------------------------------------------- mma prefill arm
// Tensor-core GEMM for the prefill band (batch > 8). The f32-FMA
// tile above runs the paddleocr prefill chunk at ~18 TFLOP/s - several x under
// the f32 roof and ~10x under what a bf16 tensor-core GEMM reaches, and its
// (out/64, rows/64) grid drops to 68 blocks on the 256-wide K/V planes. This
// arm is the elected pd_f16_gemm_mma_kernel ring (same tile census) with two
// deltas: the A plane loads bf16 weights (16-bit lanes - the cp.async staging
// and ldmatrix moves are byte-identical), and the B plane stages f32
// activations through a __float2bfloat16 cast (see the file header for why
// that class is sanctioned). Helpers are self-named pd_bf16m_* because this
// header is included before int8_mma/f16_dense in the pack blob, so their
// equivalents don't exist yet at this point in the translation unit.
//
// Arch note: the guarded-out body (< sm_80) compiles to a silent no-op - the
// pf5 lesson. The validated-arch floor is sm_86 (allowlist), so every arch
// this pack actually serves has the real body; do not ship this slot to a
// pre-Ampere pack without a runtime arch check.
#if defined(__CUDA_ARCH__)
#define PD_BF16MMA_OK (__CUDA_ARCH__ >= 800)
#else
#define PD_BF16MMA_OK 0
#endif

#if PD_BF16MMA_OK
__device__ __forceinline__ void pd_bf16m_ldm_x4(const void* p, uint32_t& r0,
                                                uint32_t& r1, uint32_t& r2,
                                                uint32_t& r3) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void pd_bf16m_ldm_x2(const void* p, uint32_t& r0,
                                                uint32_t& r1) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(a));
}
// predicated 16B cp.async: ok==false issues a size-0 copy that zero-fills the
// shared destination without reading gmem (OOB source never dereferenced).
__device__ __forceinline__ void pd_bf16m_cpa16(void* smem, const void* gmem, bool ok) {
    const unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sm),
                 "l"(gmem), "r"(ok ? 16u : 0u));
}
__device__ __forceinline__ void pd_bf16m_cpa_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int N>
__device__ __forceinline__ void pd_bf16m_cpa_waitN() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}
// D = A*B + D, m16n8k16 bf16xbf16->f32 - same fragment maps as the f16 twin
// (A a0=(m=g,k=2t) a1=(m+8,2t) a2=(m,8+2t) a3=(m+8,8+2t); B b0=(n=g,k=2t)
// b1=(n,8+2t); D d0=(m=g,n=2t) d1=(m,2t+1) d2=(m+8,2t) d3=(m+8,2t+1)).
__device__ __forceinline__ void pd_bf16m_mma(float d[4], const uint32_t a[4],
                                             const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// Ring/compute/store structure is pd_f16_gemm_mma_kernel's, verbatim where the
// data allows: BM out-rows x BN batch-cols per CTA, K staged KT deep with ST
// cp.async buffers on the WEIGHT plane; the activation plane is staged with
// plain vector loads + cast (cp.async cannot convert), which the end-of-loop
// __syncthreads() orders exactly like the async stages. RG x CG register
// micro-tile per warp so each fragment feeds RG*CG mmas. Zero-padding past
// M/N/K keeps ragged tiles correct; the launcher gates K%16==0 so B's float4
// loads stay 16B-aligned (no ragged-K arm here - that class keeps the tile
// GEMM).
//
// QKV=true is the fused q|k|v decode arm (thin-k/v rung): W is the
// load-time-concatenated [q;k;v] plane (M = OQ + 2*OKV rows), and the store
// routes each out-row to its segment plane (Y=q, Yk, Yv - each [N, seg]
// row-major). Everything before the epilogue is untouched, so per out-row
// the result is BIT-identical to the plain arm on that segment. The point:
// a 256-row k/v plane on its own launch is latency-starved (~40 us floor at
// 1-3% of the DRAM roof, any kernel shape - bf16_thin_probe.cu); riding the
// fused grid streams it at the big plane's rate, and 3 launches become 1.
// KS=true is the decode-band K-split arm (bf16 K-split rung): the
// same tile with grid.z K-slabs, each block accumulating only its slab's
// KT-runs and writing an UNnormalized f32 partial plane into Y-as-partials
// ([z][col*M + row], flat over the fused M when QKV data is served - segment
// routing and bias move to the combine). Same numeric class as the f8row/
// int8 ks paths: f32 partial regroup only, per-slab sub-sums identical to
// the unsplit kernel's same k-range.
#define PD_BF16KS_ELEMS (8u * 8192u * 64u)
__device__ float pd_bf16ks_part[PD_BF16KS_ELEMS];

// Arrival counters for the FUSED K-split combine, one per (x, y) output tile.
// Zero-initialised by the loader, and the last arriving block resets its own
// slot to 0 before it leaves, so a captured decode graph replays with the plane
// back in its initial state (the same self-reset contract the grid-barrier
// kernels elsewhere in the pack use).
#define PD_BF16KS_TILES 65536u
__device__ unsigned int pd_bf16ks_ctr[PD_BF16KS_TILES];

// HCMIX: the hyper-connection MIX tail folded into the up-GEMM epilogue.
//
// Read out of the rival's own path (rival-src/hyperconnection.py +
// ops_hc_mix.py): at <=24 rows their whole mix is two kernels - silu folded
// into the down GEMM, and sigmoid * x * mean-over-hc folded into the up GEMM -
// enabled by a LOAD-TIME row permute (`permute_pad_up_weight`) that makes the
// hc mean contiguous. Ours was FIVE launches: down GEMM, ks_combine, scale_silu,
// up GEMM, hc_mix.
//
// We can do better than contiguous. At <64,32,8,ST,KT,RG=2,CG=1> the m16n8k16
// fragment already gives each thread rows {wr+g, wr+g+8, wr+g+16, wr+g+24} -
// stride 8 inside a 32-row group. So permuting the up plane as
//     permuted_row(d, s) = (d/8)*32 + s*8 + (d%8)     (verified bijective)
// puts all four hc branches of one output element in one THREAD'S REGISTERS.
// The mean is then free: no shared memory, no second kernel, no reduction to
// serialize - which is the distinction that killed the fused ks_combine
// (O(whole output), lost its parallelism) and that this one satisfies
// (O(tile), the data is already where it needs to be).
//
// Parameter overloading, because this arm needs two extra pointers and the
// plain arm's are dead here: Yk = the normed input `xn` [rows][hc*hidden],
// Yv = the mixed output [rows][hidden], OQ = hidden, OKV = hc. `Y` is unused -
// the gate plane never has to be materialised at all, which is the second
// saving after the launch.
//
// RAST + XB: the prefill pair (pd_bf16_gemm_pf / pd_bf16_qkv_gemm_pf).
// RAST walks a 1D grid in GROUPS of batch tiles - every batch tile of a group
// for one weight tile, then the next weight tile - so a plane past L2 is read
// from DRAM once a group instead of once a batch tile (the 2D grid's x-fastest
// walk re-read a 36.7 MB q|k|v plane 16 times at 2048 rows). The group holds
// ~8 MB of activation rows, inside the 24 MB L2 beside the weight tiles in
// flight. XB reads activations already narrowed to bf16 (convert_f32_bf16:
// the same round-to-nearest the in-loop cast does), so they ride the cp.async
// ring with the weights instead of a synchronous f32 load + cast every stage.
// Neither moves the k walk or a tile's mma sequence: outputs are bit-identical
// to the plain arm on the same tile.
//
// SQ: the sum of a K-split of PD_BF16_SQ_SLAB columns a slab, in one block: a
// slab's accumulators are added to the running sum where the slab ends and
// start over, the order pd_bf16_ks_combine_kernel adds the slabs' partials in.
// So a plane gives the same bits split over a die it would not fill and
// unsplit on one it does (pd_bf16_gemm_mma_inv).
#define PD_BF16_SQ_SLAB 512u
template <uint32_t BM, uint32_t BN, uint32_t NWARP, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG, bool QKV = false, bool KS = false,
          bool KSF = false, bool HCMIX = false, bool RAST = false, bool XB = false,
          bool SC = false, bool SQ = false>
__global__ void __launch_bounds__(NWARP * 32) pd_bf16_gemm_mma_kernel(
        const __nv_bfloat16* __restrict__ W, const float* __restrict__ X,
        const float* __restrict__ bias, float* __restrict__ Y,
        uint32_t K, uint32_t M, uint32_t N, float* __restrict__ Yk,
        float* __restrict__ Yv, uint32_t OQ, uint32_t OKV) {
#if PD_BF16MMA_OK
    // decode-graph PDL: joins the tick's launch cascade when launched with
    // the attribute (pd_pdl_go); a plain launch makes this a no-op
    PD_PDL_ARM();
    constexpr uint32_t NTH = NWARP * 32u;
    constexpr uint32_t WM = RG * 16u;      // warp tile rows
    constexpr uint32_t WN = CG * 8u;       // warp tile cols
    constexpr uint32_t WR = BM / WM;       // warp-rows in the CTA tile
    constexpr uint32_t WC = BN / WN;       // warp-cols in the CTA tile
    constexpr uint32_t NSUBK = KT / 16u;   // k16 sub-tiles per stage
    constexpr uint32_t KPAD = KT + 8u;     // padded shared K-stride (bf16s)
    constexpr uint32_t H8PR = KT / 8u;     // 8-element groups per staged row
    static_assert(WR * WC == NWARP, "warp grid");
    static_assert(WM * WR == BM && WN * WC == BN, "tile cover");
    static_assert(KT % 16u == 0u, "KT k16-multiple");
    static_assert(ST >= 2u && ST <= 4u, "stage count (ring only)");

    extern __shared__ __align__(16) __nv_bfloat16 pd_bf16m_dyn[];
    auto sh_a = reinterpret_cast<__nv_bfloat16(*)[BM * KPAD]>(pd_bf16m_dyn);
    auto sh_b = reinterpret_cast<__nv_bfloat16(*)[BN * KPAD]>(pd_bf16m_dyn + ST * BM * KPAD);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t wr = (warp % WR) * WM;   // warp row base within tile
    const uint32_t wc = (warp / WR) * WN;   // warp col base within tile
    static_assert(!(RAST && (KS || KSF || HCMIX)), "the grouped walk is the plain/qkv arm's");
    uint32_t tile_m = blockIdx.x, tile_n = blockIdx.y;
    if constexpr (RAST) {
        const uint32_t mt = (M + BM - 1u) / BM, nt = (N + BN - 1u) / BN;
        const uint32_t row_bytes = BN * K * (XB ? 2u : 4u);
        uint32_t grp = (8u << 20) / (row_bytes ? row_bytes : 1u);
        grp = grp < 1u ? 1u : (grp > nt ? nt : grp);
        const uint32_t per = grp * mt, gi = blockIdx.x / per, in = blockIdx.x % per;
        const uint32_t n0 = gi * grp, gsz = (nt - n0) < grp ? (nt - n0) : grp;
        tile_n = n0 + in % gsz;
        tile_m = in / gsz;
    }
    const uint32_t row_base = tile_m * BM;
    const uint32_t col_base = tile_n * BN;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);

    // KS slab bounds: gridDim.z slabs measured in 512-ELEMENT blocks, not
    // KT-runs - 512 is a multiple of every config's KT (32/64/128), so the
    // slab boundaries are a pure function of K and identical across
    // configs. That is what keeps the fused-qkv export's per-segment
    // bit-identity: the qkv tiers run KT=64 where the plain tiers run
    // KT=128, and a KT-derived slab regroups the two sides differently
    // (caught by gpu_nemotron_kernels' to_bits gate at bt=9, 1-ulp drift).
    // k_eff replaces K in every stage guard, so a slab's ragged tail
    // zero-fills exactly the way the plain kernel's K tail does. The
    // launcher guarantees every slab is non-empty.
    uint32_t k_begin = 0u, k_eff = K;
    if constexpr (KS || KSF) {
        const uint32_t nb = (K + 511u) / 512u;
        const uint32_t per = (nb + gridDim.z - 1u) / gridDim.z;
        k_begin = blockIdx.z * per * 512u;
        const uint32_t ke = k_begin + per * 512u;
        k_eff = ke < K ? ke : K;
    }

    // stage kt's A (weights, async) and B (acts, cast) planes into buffer `buf`
    auto stage = [&](uint32_t k0, uint32_t buf) {
        #pragma unroll
        for (uint32_t i = tid; i < BM * H8PR; i += NTH) {
            const uint32_t row = i / H8PR, h8 = (i % H8PR) * 8u, gk = k0 + h8;
            const bool ok = (row_base + row) < M && gk + 8u <= k_eff;
            __nv_bfloat16* dst = &sh_a[buf][row * KPAD + h8];
            const __nv_bfloat16* src = W + (size_t)(row_base + row) * K + gk;
            pd_bf16m_cpa16(dst, src, ok);   // K%16==0: no ragged 8-group exists
        }
        if constexpr (XB) {
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(X);
            #pragma unroll
            for (uint32_t i = tid; i < BN * H8PR; i += NTH) {
                const uint32_t col = i / H8PR, h8 = (i % H8PR) * 8u, gk = k0 + h8;
                const bool ok = (col_base + col) < N && gk + 8u <= k_eff;
                pd_bf16m_cpa16(&sh_b[buf][col * KPAD + h8],
                               xb + (size_t)(col_base + col) * K + gk, ok);
            }
            return;
        }
        #pragma unroll
        for (uint32_t i = tid; i < BN * H8PR; i += NTH) {
            const uint32_t col = i / H8PR, h8 = (i % H8PR) * 8u, gk = k0 + h8;
            const bool colok = (col_base + col) < N;
            __nv_bfloat16* dst = &sh_b[buf][col * KPAD + h8];
            if (colok && gk + 8u <= k_eff) {
                const float* src = X + (size_t)(col_base + col) * K + gk;
                const float4 v0 = *reinterpret_cast<const float4*>(src);
                const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                __nv_bfloat16 tmp[8] = {
                    __float2bfloat16(v0.x), __float2bfloat16(v0.y),
                    __float2bfloat16(v0.z), __float2bfloat16(v0.w),
                    __float2bfloat16(v1.x), __float2bfloat16(v1.y),
                    __float2bfloat16(v1.z), __float2bfloat16(v1.w)};
                *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(tmp);
            } else {
                #pragma unroll
                for (uint32_t e = 0; e < 8u; ++e)
                    dst[e] = (colok && gk + e < k_eff)
                        ? __float2bfloat16(X[(size_t)(col_base + col) * K + gk + e])
                        : zero;
            }
        }
    };

    const uint32_t l7 = lane & 7u;
    const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + l7;
    const uint32_t a_kof = (lane & 16u) ? 8u : 0u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u;

    float acc[RG][CG][4] = {};
    auto compute = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t sk = 0; sk < NSUBK; ++sk) {
            const uint32_t ko = sk * 16u;
            uint32_t a[RG][4];
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                pd_bf16m_ldm_x4(&sh_a[buf][(wr + rg * 16u + a_roff) * KPAD + ko + a_kof],
                                a[rg][0], a[rg][1], a[rg][2], a[rg][3]);
            uint32_t b[CG][2];
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg)
                pd_bf16m_ldm_x2(&sh_b[buf][(wc + cg * 8u + l7) * KPAD + ko + b_kof],
                                b[cg][0], b[cg][1]);
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                #pragma unroll
                for (uint32_t cg = 0; cg < CG; ++cg)
                    pd_bf16m_mma(acc[rg][cg], a[rg], b[cg]);
        }
    };

    // ST-deep ring: buffer p computes while up to ST-1 stages stream in. The
    // B-plane's plain smem stores ride the same barriers: they land in a
    // buffer no compute reads until after a later __syncthreads().
    #pragma unroll
    for (uint32_t s = 0; s < ST - 1u; ++s) {
        const uint32_t k0 = k_begin + s * KT;
        if (k0 < k_eff) stage(k0, s);
        pd_bf16m_cpa_commit();
    }
    uint32_t p = 0;
    static_assert(!SQ || (PD_BF16_SQ_SLAB % KT == 0u && !KS && !KSF), "a slab is whole stages");
    float slabs[SQ ? RG : 1u][SQ ? CG : 1u][4] = {};
    for (uint32_t k0 = k_begin; k0 < k_eff; k0 += KT) {
        const uint32_t pre = k0 + (ST - 1u) * KT;
        if (pre < k_eff) stage(pre, (p + ST - 1u) % ST);
        pd_bf16m_cpa_commit();
        pd_bf16m_cpa_waitN<(int)ST - 1>();
        __syncthreads();
        compute(p);
        __syncthreads();
        p = (p + 1u) % ST;
        if constexpr (SQ) {
            if (((k0 + KT) & (PD_BF16_SQ_SLAB - 1u)) == 0u || k0 + KT >= k_eff) {
                #pragma unroll
                for (uint32_t i = 0; i < RG * CG * 4u; ++i) {
                    float& a = acc[i / (CG * 4u)][i / 4u % CG][i & 3u];
                    slabs[i / (CG * 4u)][i / 4u % CG][i & 3u] += a;
                    a = 0.0f;
                }
            }
        }
    }
    if constexpr (SQ) {
        #pragma unroll
        for (uint32_t i = 0; i < RG * CG * 4u; ++i)
            acc[i / (CG * 4u)][i / 4u % CG][i & 3u] = slabs[i / (CG * 4u)][i / 4u % CG][i & 3u];
    }

    // store: element (m=out row, n=batch col) -> Y[n*M + m]; bias is per
    // out-row. Each element is written by exactly one thread. The QKV arm
    // routes rows to their segment plane instead (see the header comment).
    auto put = [&](uint32_t r, uint32_t c, float v) {
        if constexpr (KSF) {
            // partials to the global plane; Y is the FINAL output, written
            // below by whichever block arrives last for this tile
            pd_bf16ks_part[(size_t)blockIdx.z * M * N + (size_t)c * M + r] = v;
        } else if constexpr (KS) {
            // partial plane z, flat [c][r] over the (possibly fused) M -
            // bias and QKV segment routing happen once, in the combine
            Y[(size_t)blockIdx.z * M * N + (size_t)c * M + r] = v;
        } else if constexpr (!QKV) {
            Y[(size_t)c * M + r] = v;
        } else if (r < OQ) {
            Y[(size_t)c * OQ + r] = v;
        } else if (r < OQ + OKV) {
            Yk[(size_t)c * OKV + (r - OQ)] = v;
        } else {
            Yv[(size_t)c * OKV + (r - OQ - OKV)] = v;
        }
    };
    if constexpr (HCMIX) {
        // acc[rg][cg][{0,2}] are rows wr+g+{rg*16, rg*16+8} for column c0, and
        // [{1,3}] the same rows for c1. Under the load-time permute those four
        // rows are hc branches s = 0..3 of output element d.
        static_assert(RG == 2 && CG == 1, "hcmix epilogue assumes RG=2, CG=1");
        const float* xn = Yk;
        float* mixed = Yv;
        const uint32_t hidden = OQ, hcn = OKV;
        const uint32_t d = ((row_base + wr) >> 5) * 8u + g;
        if (d < hidden) {
            const uint32_t c0 = col_base + wc + 2u * t, c1 = c0 + 1u;
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {   // c0 then c1
                const uint32_t c = half ? c1 : c0;
                if (c >= N) continue;
                float a = 0.0f;
                #pragma unroll
                for (uint32_t s = 0; s < 4u; ++s) {
                    const float gv = acc[s >> 1][0][(s & 1u) * 2u + half];
                    const float xv =
                        xn[(size_t)c * hcn * hidden + (size_t)s * hidden + d];
                    // expf, not __expf: pd_q4x_hc_mix reaches the sigmoid
                    // through pd_q4x_sig, which uses expf. The fast-math twin
                    // costs a ULP (9048/81920 elements, worst 5.96e-08) and a
                    // greedy gate can see that.
                    a += (1.0f / (1.0f + expf(-gv))) * xv;
                }
                mixed[(size_t)c * hidden + d] = a / (float)hcn;
            }
        }
        return;
    } else {
        // SC (plain arm only): the sums times one per-plane scale carried in
        // OKV's bits - an NVFP4 plane's global scale, which factors out of
        // its exactly-decoded weights (slot 1101). One rounding, then bias.
        static_assert(!(SC && QKV), "the scaled landing is the plain arm's");
        if constexpr (SC) {
            const float s = __uint_as_float(OKV);
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                #pragma unroll
                for (uint32_t cg = 0; cg < CG; ++cg)
                    #pragma unroll
                    for (uint32_t e = 0; e < 4u; ++e)
                        acc[rg][cg][e] = __fmul_rn(acc[rg][cg][e], s);
        }
        #pragma unroll
        for (uint32_t rg = 0; rg < RG; ++rg) {
            const uint32_t r0 = row_base + wr + rg * 16u + g;
            const uint32_t r8 = r0 + 8u;
            const float b0 = (bias && r0 < M) ? bias[r0] : 0.0f;
            const float b8 = (bias && r8 < M) ? bias[r8] : 0.0f;
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg) {
                const uint32_t c0 = col_base + wc + cg * 8u + 2u * t;
                const uint32_t c1 = c0 + 1u;
                if (r0 < M) {
                    if (c0 < N) put(r0, c0, acc[rg][cg][0] + b0);
                    if (c1 < N) put(r0, c1, acc[rg][cg][1] + b0);
                }
                if (r8 < M) {
                    if (c0 < N) put(r8, c0, acc[rg][cg][2] + b8);
                    if (c1 < N) put(r8, c1, acc[rg][cg][3] + b8);
                }
            }
        }
    }

    // ---- fused K-split combine ------------------------------------------
    // The separate pd_bf16_ks_combine_kernel is 399 launches/step at c32 -
    // 8.31 per layer against the rival's 3.3 - and folding it here takes our
    // dense launch count from 18.64/layer to 10.33, below their 12.7. The
    // reduction work does not disappear; the launch does.
    //
    // Deterministic by construction: the last arriving block sums z ascending,
    // exactly the order the standalone combine used, so the result is bit-
    // identical rather than merely equivalent. Atomics order the ARRIVAL, never
    // the summation.
    if constexpr (KSF) {
        __threadfence();          // partials visible before we announce arrival
        __syncthreads();
        __shared__ unsigned int last;
        if (tid == 0) {
            const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
            last = atomicAdd(&pd_bf16ks_ctr[tile], 1u);
        }
        __syncthreads();
        if (last == gridDim.z - 1u) {
            if (tid == 0) {
                const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
                pd_bf16ks_ctr[tile] = 0u;   // self-reset: graph replay safe
            }
            __threadfence();      // acquire the other slabs' partials
            const uint32_t nz = gridDim.z;
            for (uint32_t e = tid; e < BM * BN; e += NTH) {
                const uint32_t lr = e % BM, lc = e / BM;
                const uint32_t r = row_base + lr, c = col_base + lc;
                if (r >= M || c >= N) continue;
                float a = 0.0f;
                for (uint32_t z = 0; z < nz; ++z)
                    a += pd_bf16ks_part[(size_t)z * M * N + (size_t)c * M + r];
                if (bias) a += bias[r];
                if constexpr (!QKV) {
                    Y[(size_t)c * M + r] = a;
                } else if (r < OQ) {
                    Y[(size_t)c * OQ + r] = a;
                } else if (r < OQ + OKV) {
                    Yk[(size_t)c * OKV + (r - OQ)] = a;
                } else {
                    Yv[(size_t)c * OKV + (r - OQ - OKV)] = a;
                }
            }
        }
    }
#else
    (void)W; (void)X; (void)bias; (void)Y; (void)K; (void)M; (void)N;
    (void)Yk; (void)Yv; (void)OQ; (void)OKV;
#endif
}

// ── TMA-staged weight arm (rung 5: the L1 ceiling) ────────────────────────
// ncu on the lm_head [248320 x 2560] at batch 32, grid 970, 256 thr:
//   DRAM 46.41%   L1/TEX 80.55% SATURATED   occupancy 23.60%   smem limit 2/SM
// The kernel above is not DRAM-bound. `cp.async` routes every weight byte
// through L1/TEX, L1 saturates, and DRAM idles at 46%. That is also why the
// BM sweep plateaued at 54% of roof: bigger tiles mean fewer CTAs mean fewer
// L1 requests, i.e. it was optimising inside an L1-bound regime.
//
// TMA (`cp.async.bulk.tensor`) bypasses L1 entirely. Measured on exactly this
// access pattern (bench/lmhead_mem.cu stream, 1.27 GB plane, 128x128B tiles):
//   plain LDG float4      343.4 us   3.70 TB/s   46% of roof
//   cp.async 16 B         276.9 us   4.59 TB/s   57%
//   TMA 2 stages          225.2 us   5.65 TB/s   71%   <-- 1.23x cp.async
//   TMA 3/4/6/8 stages    231/240/275/455 us     69/66/58/35%
// Depth is monotonically worse past 2, which names the currency: deeper rings
// eat shared memory, shared memory caps blocks/SM, and blocks/SM is what puts
// transactions in flight. So this arm goes the opposite way from the cp.async
// tile - SMALLER (BM=128, KT=64, ST=2 => 41 KB, ~5 blocks/SM) instead of
// bigger - and gets both L1 bypass AND occupancy. The rival's nvjet has the
// same two properties plus 2-CTA multicast, and reaches 82%.
//
// GEOMETRY is FIXED by the BOX. pd_tmap_2d encodes a 128-byte x 128-row box,
// so BM=128 and KT=64 bf16 are not tunable here; only BN/RG/CG/ST are.
//
// SWIZZLE. A TMA box cannot carry the KPAD padding the cp.async tile uses to
// keep ldmatrix conflict-free; it is 128B-swizzled instead. The permutation
// was DERIVED, not assumed (bench/lmhead_mem.cu swz stamps each 16-byte chunk
// with its own id, TMAs it in, and reads back where it landed):
//     chunk_smem = chunk_src XOR (row & 7)     on 16-byte chunks
// Every ldmatrix address here applies it. The B (activation) plane keeps its
// plain padded staging - it is 32 rows, not the traffic.
#if defined(PD_BS_HOST) || defined(PD_TC5_HOST)
template <uint32_t BN, uint32_t NWARP, uint32_t ST, uint32_t RG, uint32_t CG, bool CX = false>
__global__ void __launch_bounds__(NWARP * 32) pd_bf16_gemm_tma_kernel(
        const __grid_constant__ PdTmap wmap, const float* __restrict__ X,
        const float* __restrict__ bias, float* __restrict__ Y,
        uint32_t K, uint32_t M, uint32_t N) {
#if PD_BF16MMA_OK && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900)
    constexpr uint32_t BM = 128u, KT = 64u;      // the TMA box, not a knob
    constexpr uint32_t NTH = NWARP * 32u;
    constexpr uint32_t WM = RG * 16u, WN = CG * 8u;
    constexpr uint32_t WR = BM / WM, WC = BN / WN;
    constexpr uint32_t NSUBK = KT / 16u;
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t H8PR = KT / 8u;
    constexpr uint32_t ABOX = 128u * 128u;       // bytes per staged W tile
    static_assert(WR * WC == NWARP, "warp grid");
    static_assert(ST >= 2u && ST <= 4u, "stage ring");

    extern __shared__ __align__(128) unsigned char pd_bf16t_dyn[];
    unsigned char* sh_a = pd_bf16t_dyn;                       // ST x 16 KB, swizzled
    auto sh_b = reinterpret_cast<__nv_bfloat16(*)[BN * KPAD]>(
            pd_bf16t_dyn + ST * ABOX);
    __shared__ alignas(8) unsigned long long mbar[ST];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t wr = (warp % WR) * WM, wc = (warp / WR) * WN;
    // CX: the column (batch) tiles on x, so a row tile's CTAs launch side by
    // side and share its weight boxes through L2 - row tiles on x stream
    // the whole plane once per column tile. Ownership only, never the k walk.
    const uint32_t row_base = (CX ? blockIdx.y : blockIdx.x) * BM;
    const uint32_t col_base = (CX ? blockIdx.x : blockIdx.y) * BN;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);

    if (tid < ST) {
        const uint32_t m = (uint32_t)__cvta_generic_to_shared(&mbar[tid]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(m));
    }
    __syncthreads();

    // W: one thread issues the box. X: the plain padded stage, unchanged.
    auto stage_w = [&](uint32_t k0, uint32_t buf) {
        if (tid == 0u) {
            const uint32_t m = (uint32_t)__cvta_generic_to_shared(&mbar[buf]);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         ::"r"(m), "r"(ABOX));
            const uint32_t d = (uint32_t)__cvta_generic_to_shared(sh_a + buf * ABOX);
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                " [%0], [%1, {%2, %3}], [%4];" ::"r"(d), "l"(&wmap),
                "r"((int)(k0 * 2u)), "r"((int)row_base), "r"(m) : "memory");
        }
    };
    auto stage_x = [&](uint32_t k0, uint32_t buf) {
        for (uint32_t i = tid; i < BN * H8PR; i += NTH) {
            const uint32_t col = i / H8PR, h8 = (i % H8PR) * 8u, gk = k0 + h8;
            const bool colok = (col_base + col) < N;
            __nv_bfloat16* dst = &sh_b[buf][col * KPAD + h8];
            if (colok && gk + 8u <= K) {
                const float* src = X + (size_t)(col_base + col) * K + gk;
                const float4 v0 = *reinterpret_cast<const float4*>(src);
                const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                __nv_bfloat16 tmp[8] = {
                    __float2bfloat16(v0.x), __float2bfloat16(v0.y),
                    __float2bfloat16(v0.z), __float2bfloat16(v0.w),
                    __float2bfloat16(v1.x), __float2bfloat16(v1.y),
                    __float2bfloat16(v1.z), __float2bfloat16(v1.w)};
                *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(tmp);
            } else {
                for (uint32_t e = 0; e < 8u; ++e)
                    dst[e] = (colok && gk + e < K)
                        ? __float2bfloat16(X[(size_t)(col_base + col) * K + gk + e])
                        : zero;
            }
        }
    };

    const uint32_t l7 = lane & 7u;
    const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + l7;
    const uint32_t a_kof = (lane & 16u) ? 8u : 0u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u;

    float acc[RG][CG][4] = {};
    auto compute = [&](uint32_t buf) {
        unsigned char* base = sh_a + buf * ABOX;
        #pragma unroll
        for (uint32_t sk = 0; sk < NSUBK; ++sk) {
            const uint32_t ko = sk * 16u;
            uint32_t a[RG][4];
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg) {
                const uint32_t row = wr + rg * 16u + a_roff;
                const uint32_t kk = ko + a_kof;                 // multiple of 8
                // chunk_smem = chunk_src XOR (row & 7), 16-byte chunks
                const uint32_t off = row * 128u + (((kk >> 3) ^ (row & 7u)) << 4);
                pd_bf16m_ldm_x4(reinterpret_cast<const __nv_bfloat16*>(base + off),
                                a[rg][0], a[rg][1], a[rg][2], a[rg][3]);
            }
            uint32_t b[CG][2];
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg)
                pd_bf16m_ldm_x2(&sh_b[buf][(wc + cg * 8u + l7) * KPAD + ko + b_kof],
                                b[cg][0], b[cg][1]);
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                #pragma unroll
                for (uint32_t cg = 0; cg < CG; ++cg)
                    pd_bf16m_mma(acc[rg][cg], a[rg], b[cg]);
        }
    };

    #pragma unroll
    for (uint32_t s = 0; s < ST - 1u; ++s) {
        const uint32_t k0 = s * KT;
        if (k0 < K) { stage_w(k0, s); stage_x(k0, s); }
    }
    uint32_t p = 0, step = 0;
    for (uint32_t k0 = 0; k0 < K; k0 += KT, ++step) {
        const uint32_t pre = k0 + (ST - 1u) * KT;
        if (pre < K) { stage_w(pre, (p + ST - 1u) % ST); stage_x(pre, (p + ST - 1u) % ST); }
        const uint32_t m = (uint32_t)__cvta_generic_to_shared(&mbar[p]);
        const uint32_t ph = (step / ST) & 1u;
        asm volatile("{ .reg .pred P; W: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;"
                     " @P bra D; bra W; D: }" ::"r"(m), "r"(ph));
        __syncthreads();
        compute(p);
        __syncthreads();
        p = (p + 1u) % ST;
    }

    #pragma unroll
    for (uint32_t rg = 0; rg < RG; ++rg) {
        const uint32_t r0 = row_base + wr + rg * 16u + g, r8 = r0 + 8u;
        const float b0 = (bias && r0 < M) ? bias[r0] : 0.0f;
        const float b8 = (bias && r8 < M) ? bias[r8] : 0.0f;
        #pragma unroll
        for (uint32_t cg = 0; cg < CG; ++cg) {
            const uint32_t c0 = col_base + wc + cg * 8u + 2u * t, c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) Y[(size_t)c0 * M + r0] = acc[rg][cg][0] + b0;
                if (c1 < N) Y[(size_t)c1 * M + r0] = acc[rg][cg][1] + b0;
            }
            if (r8 < M) {
                if (c0 < N) Y[(size_t)c0 * M + r8] = acc[rg][cg][2] + b8;
                if (c1 < N) Y[(size_t)c1 * M + r8] = acc[rg][cg][3] + b8;
            }
        }
    }
#else
    (void)wmap; (void)X; (void)bias; (void)Y; (void)K; (void)M; (void)N;
#endif
}
#endif  // PD_BS_HOST || PD_TC5_HOST

// ── decode-band K-split (bf16 K-split rung) ──────────────────────
// At c32 the attn projections launch 42 (wo, BM=64) and 72 (fused qkv)
// blocks on a 188-SM die and run at 24-37% of the DRAM roof, while cuBLASLt
// split-K covers the same shapes at ~69%. Careful with the batch-scaling
// "grid-fill ladder" reading that argues K-split off: that ladder scales
// BATCH, and its GB/s-wt metric divides single-plane bytes by time, so a
// flat curve means time held constant while physical traffic doubled - CTA
// starvation, exactly what a K-split cures at constant bytes.
//
// Scratch: the mma path runs only inside captured decode ticks (nemotron
// step_replay captures the first tick per r), so f8row's lazy
// grow-outside-capture cudaMalloc can never allocate here. A fixed static
// __device__ plane (16 MB, pd_smp_scr precedent: single-engine-stream
// serving contract) is capture-safe by construction; the fit gate below is
// structural - K-split only matters when the 2D grid is small, and a small
// grid bounds nz*M*N.
// (the K-split partials plane and its arrival counters are declared above
// the mma kernel, which reads both directly in its fused-combine epilogue)

// fixed-order partial combine. Plain arm: y[c*M+r] = sum_z part + bias[r].
// QKV arm (yk != nullptr): the fused row is routed to its segment plane,
// exactly pd_bf16_gemm_mma_kernel's put() - bias is qkv-null upstream.
__global__ void pd_bf16_ks_combine_kernel(
        const float* __restrict__ part, const float* __restrict__ bias,
        float* __restrict__ y, float* __restrict__ yk, float* __restrict__ yv,
        uint32_t n, uint32_t nz, uint32_t m, uint32_t oq, uint32_t okv) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint32_t z = 0; z < nz; ++z) acc += part[(size_t)z * n + i];
    const uint32_t r = i % m, c = i / m;
    if (bias) acc += bias[r];
    if (!yk) {
        y[i] = acc;
    } else if (r < oq) {
        y[(size_t)c * oq + r] = acc;
    } else if (r < oq + okv) {
        yk[(size_t)c * okv + (r - oq)] = acc;
    } else {
        yv[(size_t)c * okv + (r - oq - okv)] = acc;
    }
}

// nz policy. The grid-fill test (blocks2d < 2 CTAs/SM) only decides whether
// to split; the split COUNT is a pure function of K: slabs of 512 elements
// (a multiple of every config's KT), capped at 8 (the scratch's plane
// budget). That purity is what keeps pd_bf16_qkv_gemm_mma's documented
// per-segment bit-identity intact - the fused plane and each segment see
// the same K, hence the same slab boundaries, hence identical regroup
// (gpu_nemotron_kernels.rs asserts to_bits equality; the qkv tiers run a
// different KT than the plain tiers, which is why the unit is elements,
// not KT-runs). The fit clamp can, in principle, diverge nz for M*batch
// beyond ~9k*64 - no shipped bit-compared pairing lives there; every
// nemotron shape fits. 0 = stay unsplit. Kill: PADDOCK_NO_BF16_KSPLIT.
// What the purity does not cover is the fill early-out just below: it is
// decided per LAUNCH from that launch's own grid, so the 4608-row fused
// q|k|v plane and its 256-row k/v segment can fall on opposite sides of it.
// On GB10 (48 SMs) they do - the fused plane's 144 CTAs (>= 2*48) stay
// unsplit while the k segment's 8 CTAs split into 6 slabs - so the fused
// launch is bit-identical to the plain GEMM over the same concatenated
// plane on every die, and to the per-segment GEMMs only where both sides
// elect the same nz (the gate compares the former, and the latter at the
// regroup class).
// Held by slot 1091 around its launch: no K-split, so a row's k walk is the
// unsplit tile's whatever the grid (see pd_bf16_gemm_mma_inv).
static thread_local bool pd_bf16ks_hold = false;
// ...or this many slabs whatever the grid, for the planes it splits by their
// shape alone (pd_bf16_inv_slabs); the launcher sees to it that they fit.
static thread_local uint32_t pd_bf16ks_fix = 0u;

static uint32_t pd_bf16ks_nz(uint32_t blocks2d, uint32_t in_dim,
                             uint32_t out_m, uint32_t batch) {
    static const bool off = pd_env("PADDOCK_NO_BF16_KSPLIT") != nullptr;
    if (pd_bf16ks_fix) return pd_bf16ks_fix;
    if (off || pd_bf16ks_hold) return 0u;
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 128;
    }
    // The "already fills the die" early-out. The multiplier is 2 by default
    // and A/B-able, because at the c8 decode width it is what keeps the two
    // biggest streaming planes on the UNSPLIT arm by a hair -- and the unsplit
    // arm is measurably the worse streamer at that width. From the c8 serve
    // nsys (median tick, same kernel, same in_dim=2560, same batch):
    //   GDN qkv [2560->10240] BM=32 -> blocks2d 320 >= 296, nz 0: 1.54 TB/s
    //   GDN z   [2560-> 6144] BM=32 -> blocks2d 192 <  296, nz 5: 2.87 TB/s
    // 320 CTAs on 148 SMs is 2.16 per SM, so the arm pays a half-empty tail
    // wave; nz multiplies the CTA count and smooths it. The c32 sweep in the
    // cap comment below already measured this plane with nz=5 (blocks2d 160 at
    // BM=64) at 2.13 TB/s, i.e. the split arm is not new to this shape -- only
    // the c8 tile makes blocks2d cross the threshold.
    static const uint32_t fill = [] {
        const char* v = pd_env("PADDOCK_BF16KS_FILL");
        const uint32_t n = v ? (uint32_t)atoi(v) : 2u;
        return n >= 1u ? n : 2u;
    }();
    if (blocks2d >= (uint32_t)nsm * fill) return 0u;
    // Slab granularity and the split cap. Both were fixed constants (512, 8),
    // and the cap is what starves the hc chain: at in_dim=10240 nb is 20, the
    // cap takes it to 8, and the non-empty-slab rounding lands on 7 - so the
    // hc INJECT (out_dim 4 -> gridX 1) runs SEVEN blocks on a 148-SM card.
    // Env-swept before any default moves; see bench/lmhead_mem.cu.
    static const uint32_t slab = [] {
        const char* v = pd_env("PADDOCK_BF16KS_SLAB");
        const uint32_t n = v ? (uint32_t)atoi(v) : 512u;
        return n >= 128u ? n : 512u;
    }();
    // The cap used to be a flat 8, and that is what starved the hc chain: at
    // in_dim=10240 nb is 20, the flat cap took it to 8, and the non-empty-slab
    // rounding landed on 7 -- so hc INJECT (gridX 1) ran SEVEN blocks on 148
    // SMs. Split only as far as FILLS the DIE, which is the same criterion the
    // early-out above already uses (blocks2d >= 2*nsm needs no split at all),
    // so the two ends of the rule now agree instead of one being a constant.
    //   hc down   [10240->320] blocks2d 5 -> want 60, nb 20 -> nz 20
    //   hc INJECT [10240->  4] blocks2d 1 -> want 296, nb 20 -> nz 20
    // Measured (bench/lmhead_mem.cu hc, batch 32, 200 iters):
    //   down   22.40 -> 12.31 us (1.82x)   INJECT 20.51 -> 12.30 us (1.67x)
    // 12.3 us is a floor: nz beyond nb cannot help, and a FINER slab (256 or
    // 128, nb 40/80) buys nothing and costs down 12.31 -> 14.37, so the slab
    // stays 512 and only the cap moves.
    // Not bit-neutral -- nz changes the f32 partial regroup grouping. Same
    // sanctioned reorder class the K-split arm already ships (per-slab sub-sums
    // are still exact over their own k-range), gated on the forward/greedy
    // batteries, not asserted bit-equal.
    static const uint32_t capenv = [] {
        const char* v = pd_env("PADDOCK_BF16KS_MAX");
        const uint32_t n = v ? (uint32_t)atoi(v) : 0u;
        return n >= 2u ? n : 0u;
    }();
    const uint32_t nb = (in_dim + slab - 1u) / slab;
    // Raise only. A pure fill rule (cap = want) also LOWERS nz on shapes that
    // are already well filled, and that regresses them -- measured, which is
    // why the sweep checks every decode cell and not just the two it targets:
    //   GDN qkv [2560->10240] blocks2d 160, nz 5 -> 2:  24.63 -> 28.82 us
    //   GDN z   [2560-> 6144] blocks2d  96, nz 5 -> 4:  18.46 -> 20.50 us
    // Keeping 8 as a floor preserves every shape the old constant served and
    // moves only the starved ones.
    const uint32_t want = ((uint32_t)nsm * 2u + blocks2d - 1u) / blocks2d;
    const uint32_t cap = capenv ? capenv : (want < 8u ? 8u : want);
    uint32_t nz = nb > cap ? cap : nb;
    while (nz >= 2u && (size_t)nz * out_m * batch > (size_t)PD_BF16KS_ELEMS)
        --nz;
    if (nz < 2u) return 0u;
    const uint32_t per = (nb + nz - 1u) / nz;
    return (nb + per - 1u) / per;   // every slab non-empty
}

// The partials plane of stream `st`. Each stream its own: a forked tick runs
// split planes on the side stream beside the main one's, and through one
// plane they added up each other's slabs - Qwen4's batched ticks gave other
// tokens every run on an RTX PRO 6000 (4 to 32 streams), and none did with
// either the fork or the split off.
static PdPlanePool pd_bf16ks_pool_dev[PD_MAX_DEV];
// The device's symbol plane, `pd_bf16ks_part` itself: the pool hands it to
// the first stream that splits.
static float* pd_bf16ks_static() {
    PD_DEV_ONCE(float*, p, [] {
        void* d = nullptr;
        if (cudaGetSymbolAddress(&d, pd_bf16ks_part) != cudaSuccess) d = nullptr;
        return (float*)d;
    }());
    return p;
}
// The same plane, by the name the lane code reads it by.
static float* pd_bf16ks_global() { return pd_bf16ks_static(); }

// Per-STREAM K-split planes taken ahead. `pd_bf16ks_part` was one plane for
// the process, which holds while one stream runs the dense planes. Where two
// streams run them side by side both reach this arm, a prompt walk on its
// narrow planes too (a 1024-row walk over a 4- to 320-row plane still
// underfills the die), and the two launches' partials interleave in one
// plane: wrong rows on both. The cure is the tc5 lanes' and
// part_scratch's: a stream owns its plane. A stream that runs beside another
// takes one with `pd_bf16ks_lane` before it captures anything - the plane is
// allocated there and nowhere else, so a capture never meets a missing plane
// and never falls to the unsplit arm's other bits - and every other stream
// draws one from the pool above (none to be had: it stays unsplit). Host
// bookkeeping on the launching thread, like the lane tables above it.
struct PdBf16KsLane { cudaStream_t st; float* p; };
#define PD_BF16KS_LANES 8
static PdBf16KsLane pd_bf16ks_lanes[PD_BF16KS_LANES] = {};

// A lane's own plane first, then the pool's.
static float* pd_bf16ks_scr(cudaStream_t st) {
    for (const PdBf16KsLane& l : pd_bf16ks_lanes)
        if (l.p && l.st == st) return l.p;
    return pd_bf16ks_pool_dev[pd_dev()].of(st, pd_bf16ks_static(), sizeof(float) * PD_BF16KS_ELEMS);
}

// Give `stream` a K-split plane of its own (on != 0) or let it go (on == 0).
// Taking one allocates, so the stream must not be capturing; taking it twice
// keeps the first. Letting go frees the plane, so the caller has drained the
// stream and dropped every graph captured on it - before the stream itself
// is destroyed, whose handle a later stream may reuse. -1: the table is full
// (PD_BF16KS_LANES streams have one), which is no allocation's failure.
PD_EXPORT int pd_bf16ks_lane(void* stream, int on) {
    cudaStream_t st = (cudaStream_t)stream;
    PdBf16KsLane* have = nullptr;
    PdBf16KsLane* free_entry = nullptr;
    for (PdBf16KsLane& l : pd_bf16ks_lanes) {
        if (l.p && l.st == st) have = &l;
        if (!l.p && !free_entry) free_entry = &l;
    }
    if (!on) {
        if (have) {
            const cudaError_t err = cudaFree(have->p);
            *have = PdBf16KsLane{};
            if (err != cudaSuccess) {
                cudaGetLastError();
                return (int)err;
            }
        }
        return 0;
    }
    if (have) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone)
        return (int)cudaErrorStreamCaptureUnsupported;
    if (!free_entry) return -1;
    float* p = nullptr;
    const cudaError_t err = cudaMalloc((void**)&p, (size_t)PD_BF16KS_ELEMS * sizeof(float));
    if (err != cudaSuccess) {
        cudaGetLastError();
        return (int)err;
    }
    *free_entry = PdBf16KsLane{st, p};
    return 0;
}

#if defined(PD_BS_HOST) || defined(PD_TC5_HOST)
// Tensormaps are encoded once per weight plane, not per call: cuTensorMapEncodeTiled
// is a driver round-trip and this runs inside captured decode ticks. Keyed by
// (base, inner, rows) like the f8 lane's caches, open-addressed on the base.
// Sized for a whole model's planes: the verify-band arm (slot 973) maps three
// segments a layer (Ripple: 240 + the head), and the old 64-entry table
// silently sent every plane past the 64th back to the cp.async tile. A full
// table still declines to that tile rather than evicting.
struct PdBf16Tmap { const void* base; uint64_t inner, rows; CUtensorMap m; };
static CUtensorMap* pd_bf16_tmap(const void* base, uint64_t inner, uint64_t rows) {
    constexpr uint32_t CAP = 1024u;
    PD_DEV_STATIC_ARR(PdBf16Tmap, tab, CAP);
    PD_DEV_STATIC(uint32_t, n, 0);
    const uint64_t key = (uint64_t)(uintptr_t)base;
    uint32_t i = (uint32_t)((key >> 8) * 0x9E3779B97F4A7C15ull >> 54) & (CAP - 1u);
    for (uint32_t probe = 0; probe < CAP; ++probe, i = (i + 1u) & (CAP - 1u)) {
        PdBf16Tmap& e = tab[i];
        if (e.base == nullptr) {
            if (n >= CAP * 3u / 4u) return nullptr;
            if (!pd_tmap_2d(&e.m, base, inner, rows)) return nullptr;
            e.base = base; e.inner = inner; e.rows = rows;
            ++n;
            return &e.m;
        }
        if (e.base == base && e.inner == inner && e.rows == rows) return &e.m;
    }
    return nullptr;
}

template <uint32_t BN, uint32_t NW, uint32_t ST, uint32_t RG, uint32_t CG, bool CX = false>
static int pd_bf16_tma_cfg(const __nv_bfloat16* w, const float* x,
                           const float* bias, float* y, uint32_t in_dim,
                           uint32_t out_dim, uint32_t batch, cudaStream_t st) {
    constexpr uint32_t BM = 128u, KT = 64u, KPAD = KT + 8u;
    constexpr uint32_t smem = ST * 128u * 128u + ST * BN * KPAD * 2u;
    // the box is 128 B wide, so K must cover it and stay 8-aligned
    if (in_dim < 64u || (in_dim & 7u)) return -1;
    CUtensorMap* map = pd_bf16_tmap(w, (uint64_t)in_dim * 2u, out_dim);
    if (!map) return -1;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        if (cudaFuncSetAttribute(pd_bf16_gemm_tma_kernel<BN, NW, ST, RG, CG, CX>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 smem) != cudaSuccess)
            return -1;
        set = true;
    }
    const uint32_t rt = (out_dim + BM - 1u) / BM, ct = (batch + BN - 1u) / BN;
    const dim3 grid = CX ? dim3(ct, rt) : dim3(rt, ct);
    pd_bf16_gemm_tma_kernel<BN, NW, ST, RG, CG, CX><<<grid, NW * 32u, smem, st>>>(
            *map, x, bias, y, in_dim, out_dim, batch);
    return (int)cudaGetLastError();
}
#endif

template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG>
static int pd_bf16_mma_cfg(const __nv_bfloat16* w, const float* x,
                           const float* bias, float* y, uint32_t in_dim,
                           uint32_t out_dim, uint32_t batch, cudaStream_t st) {
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t smem = ST * (BM * KPAD + BN * KPAD) * 2u;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        // the FUSED-combine instantiation is a different function: missing it
        // here made the launch fail with cudaErrorInvalidValue, and the
        // launcher's `return cudaGetLastError()` cleared the error, so the
        // bench timed a kernel that never ran (0.98 us and an all-zero output).
        cudaFuncSetAttribute(
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    dim3 grid((out_dim + BM - 1u) / BM, (batch + BN - 1u) / BN);
    // K-split arm first (see the block comment above pd_bf16ks_part): same
    // tile, grid.z K-slabs into the static partials plane, fixed-order
    // combine applies the bias. Self-gates on grid fill / slab depth / fit.
    const uint32_t nz = pd_bf16ks_nz(grid.x * grid.y, in_dim, out_dim, batch);
    float* part = nz >= 2u ? pd_bf16ks_scr(st) : nullptr;
    if (part) {
        dim3 gz(grid.x, grid.y, nz);
        // FUSED ARM - REFUTED, default off, kept only so the claim stays
        // A/B-able (PADDOCK_BF16_KSFUSE=1).
        //
        // The argument for it was launch count: the standalone combine is 399
        // launches/step at c32, 8.31 per layer against the rival's 3.3, and
        // folding it takes our dense launches from 18.64/layer to 10.33 -
        // below their 12.7. Bit-identical output, verified (sum|y| matches to
        // the digit on all eight decode shapes).
        //
        // It is slower on every shape that splits: weighted 6.35 -> 8.39
        // ms/step, worst hc down 12.31 -> 24.59 us. The reason retires the
        // premise: the standalone combine reduces across the whole device
        // (grid = n/256 blocks), while the fused epilogue has only
        // gridX*gridY blocks left alive to do it - SIX for hc down, 4% of the
        // GPU, with every other block already exited.
        //
        // LAW: a launch is not free, but the work inside it does not become
        // free by moving to fewer blocks. Fusing only pays when the folded
        // work is O(tile), not when it is O(whole output) like a reduction.
        static const bool fuse = pd_env("PADDOCK_BF16_KSFUSE") != nullptr;
        // (it addresses the symbol plane and its counters by symbol, so a
        // stream with a plane of its own keeps the standalone combine)
        if (fuse && part == pd_bf16ks_static() && (size_t)grid.x * grid.y <= PD_BF16KS_TILES) {
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, false, true>
                <<<gz, NW * 32u, smem, st>>>(w, x, bias, y, in_dim, out_dim,
                                             batch, nullptr, nullptr, 0u, 0u);
            return (int)cudaGetLastError();
        }
        pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, true>
            <<<gz, NW * 32u, smem, st>>>(w, x, nullptr, part, in_dim, out_dim,
                                         batch, nullptr, nullptr, 0u, 0u);
        const uint32_t n = out_dim * batch;
        pd_bf16_ks_combine_kernel<<<(n + 255u) / 256u, 256, 0, st>>>(
            part, bias, y, nullptr, nullptr, n, nz, out_dim, 0u, 0u);
        return (int)cudaGetLastError();
    }
    pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG><<<grid, NW * 32u, smem, st>>>(
            w, x, bias, y, in_dim, out_dim, batch, nullptr, nullptr, 0u, 0u);
    return (int)cudaGetLastError();
}

// The QKV=true twin: grid covers the fused row count, launch rides the PDL
// cascade (this arm only runs inside decode ticks, where the launch train
// is armed; pd_pdl_go degrades to a plain launch elsewhere).
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG>
static int pd_bf16_qkv_cfg(const __nv_bfloat16* w, const float* x, float* yq,
                           float* yk, float* yv, uint32_t in_dim, uint32_t oq,
                           uint32_t okv, uint32_t batch, cudaStream_t st) {
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t smem = ST * (BM * KPAD + BN * KPAD) * 2u;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    const uint32_t m = oq + 2u * okv;
    dim3 grid((m + BM - 1u) / BM, (batch + BN - 1u) / BN);
    // K-split arm first (same shape as the plain cfg): partials are flat
    // over the fused m; the combine does the q|k|v segment routing that
    // put() would have done. The partial kernel keeps the PDL arm - it is
    // the tick-cascade member; the combine is stream-ordered behind it.
    const uint32_t nz = pd_bf16ks_nz(grid.x * grid.y, in_dim, m, batch);
    float* part = nz >= 2u ? pd_bf16ks_scr(st) : nullptr;
    if (part) {
        dim3 gz(grid.x, grid.y, nz);
        pd_pdl_go(pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true, true>,
                  gz, dim3(NW * 32u), smem, st, w, x, (const float*)nullptr,
                  part, in_dim, m, batch, yk, yv, oq, okv);
        const uint32_t n = m * batch;
        pd_bf16_ks_combine_kernel<<<(n + 255u) / 256u, 256, 0, st>>>(
            part, nullptr, yq, yk, yv, n, nz, m, oq, okv);
        return (int)cudaGetLastError();
    }
    pd_pdl_go(pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true>, grid,
              dim3(NW * 32u), smem, st, w, x, (const float*)nullptr, yq,
              in_dim, m, batch, yk, yv, oq, okv);
    return (int)cudaGetLastError();
}

// The prefill pair's launcher: the grouped 1D walk (RAST), no K-split (a
// prefill grid fills the die many times over), the weights and - with XB -
// the bf16 activations on the cp.async ring. QKV routes rows to their segment
// planes exactly as the decode arm does; bias rides the plain arm only.
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG, bool QKV, bool XB, bool SC = false>
static int pd_bf16_pf_cfg(const __nv_bfloat16* w, const void* x, const float* bias,
                          float* y, float* yk, float* yv, uint32_t in_dim, uint32_t m,
                          uint32_t oq, uint32_t okv, uint32_t batch, cudaStream_t st) {
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t smem = ST * (BM * KPAD + BN * KPAD) * 2u;
    static_assert(smem <= 101376u, "past the per-block opt-in shared memory");
    auto kern = pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, QKV, false, false,
                                        false, true, XB, SC>;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    const uint32_t tiles = ((m + BM - 1u) / BM) * ((batch + BN - 1u) / BN);
    kern<<<tiles, NW * 32u, smem, st>>>(w, (const float*)x, bias, y, in_dim, m, batch,
                                        yk, yv, oq, okv);
    return (int)cudaGetLastError();
}

// Two-segment twin of pd_bf16_qkv_cfg. Identical kernel and identical row
// routing; the only difference is the fused row count.
//
// This exists because reusing the q|k|v launcher for a 2-segment plane is a
// silent out-of-bounds read, and it cost a gate failure to learn: that
// launcher computes `m = oq + 2*okv` because it always fuses q with two kv
// segments. Handed a plane of `oq + ob` rows it generates `ob` rows PAST the
// end, reads weights that are not there, and routes them to the third
// segment's pointer. The kernel's own `put()` is fine - it is the launcher's
// row count that is wrong - which is exactly the kind of thing that reads as
// correct until a greedy gate diverges.
//
// Here m = oq + ob, so the third branch of put() is genuinely unreachable and
// `yv` is passed as `yk` only to keep the pointer valid.
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG>
static int pd_bf16_seg2_cfg(const __nv_bfloat16* w, const float* x, float* ya,
                            float* yb, uint32_t in_dim, uint32_t oq,
                            uint32_t ob, uint32_t batch, cudaStream_t st) {
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t smem = ST * (BM * KPAD + BN * KPAD) * 2u;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(
            pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    const uint32_t m = oq + ob;
    dim3 grid((m + BM - 1u) / BM, (batch + BN - 1u) / BN);
    const uint32_t nz = pd_bf16ks_nz(grid.x * grid.y, in_dim, m, batch);
    float* part = nz >= 2u ? pd_bf16ks_scr(st) : nullptr;
    if (part) {
        dim3 gz(grid.x, grid.y, nz);
        // same refutation as the plain arm above; default off
        static const bool fuse2 = pd_env("PADDOCK_BF16_KSFUSE") != nullptr;
        if (fuse2 && part == pd_bf16ks_global() && (size_t)grid.x * grid.y <= PD_BF16KS_TILES) {
            pd_pdl_go(pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true, false, true>,
                      gz, dim3(NW * 32u), smem, st, w, x, (const float*)nullptr,
                      ya, in_dim, m, batch, yb, yb, oq, ob);
            return (int)cudaGetLastError();
        }
        pd_pdl_go(pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true, true>,
                  gz, dim3(NW * 32u), smem, st, w, x, (const float*)nullptr,
                  part, in_dim, m, batch, yb, yb, oq, ob);
        const uint32_t n = m * batch;
        pd_bf16_ks_combine_kernel<<<(n + 255u) / 256u, 256, 0, st>>>(
            part, nullptr, ya, yb, yb, n, nz, m, oq, ob);
        return (int)cudaGetLastError();
    }
    pd_pdl_go(pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true>, grid,
              dim3(NW * 32u), smem, st, w, x, (const float*)nullptr, ya,
              in_dim, m, batch, yb, yb, oq, ob);
    return (int)cudaGetLastError();
}

// slot: one launch over a plane folding exactly two projections.
PD_EXPORT
int pd_bf16_seg2_gemm_mma(const void* w, const void* x, void* ya, void* yb,
                          uint32_t in_dim, uint32_t oq, uint32_t ob,
                          uint32_t batch, void* stream) {
    if (in_dim == 0 || oq == 0 || ob == 0 || batch == 0) return 0;
    if (in_dim & 15u) return -2;
    cudaStream_t st = (cudaStream_t)stream;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)w;
    const float* xp = (const float*)x;
    float* ap = (float*)ya;
    float* bp = (float*)yb;
    if (batch <= 8u)
        return pd_bf16_seg2_cfg<32u, 32u, 4u, 2u, 128u, 1u, 2u>(
                wp, xp, ap, bp, in_dim, oq, ob, batch, st);
    if (batch <= 16u)
        return pd_bf16_seg2_cfg<32u, 32u, 4u, 3u, 64u, 1u, 2u>(
                wp, xp, ap, bp, in_dim, oq, ob, batch, st);
    if (batch <= 32u)
        return pd_bf16_seg2_cfg<64u, 32u, 8u, 4u, 64u, 2u, 1u>(
                wp, xp, ap, bp, in_dim, oq, ob, batch, st);
    return pd_bf16_seg2_cfg<64u, 64u, 8u, 3u, 32u, 2u, 2u>(
            wp, xp, ap, bp, in_dim, oq, ob, batch, st);
}

// Load-time row permute for the HCMIX up plane: original row (s*hidden + d)
// moves to (d/8)*32 + s*8 + (d%8). Bijective over hc*hidden rows. Run once per
// plane; the permuted plane is the only one the mix arm ever reads.
// ---------------------------------------------------------------------------
// Weight prep for the low-M HC island (slots 573/574).
//
// 573: pad a [rows_src, cols] bf16 plane up to rows_dst with zero rows. The
//      low-M GEMM carries the output width in its MMA-M tile, so the hc down
//      plane's 324 rows (320 low-rank + 4 inject) have to reach a multiple of
//      64 before the inject block can be read as its own gemm.
__global__ void pd_bf16_pad_rows_kernel(const __nv_bfloat16* __restrict__ src,
                                        __nv_bfloat16* __restrict__ dst,
                                        uint32_t rows_src, uint32_t rows_dst,
                                        uint32_t cols) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows_dst * cols) return;
    const uint32_t r = (uint32_t)(i / cols);
    dst[i] = (r < rows_src) ? src[i] : __float2bfloat16(0.0f);
}

PD_EXPORT
int pd_bf16_pad_rows(const void* src, void* dst, uint32_t rows_src,
                     uint32_t rows_dst, uint32_t cols, void* stream) {
    if (rows_dst == 0 || cols == 0) return 0;
    const size_t n = (size_t)rows_dst * cols;
    pd_bf16_pad_rows_kernel<<<(unsigned)((n + 255) / 256), 256, 0,
                              (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src, (__nv_bfloat16*)dst, rows_src, rows_dst, cols);
    return (int)cudaGetLastError();
}

// 574: the up plane in the GATE epilogue's row order. That epilogue reduces
// over the hc branches of one hidden index, so branch s of hidden d must sit
// at row d*hc + s; columns are padded to `kpad` (the gate gemm's K) with
// zeros. src is [hc*hidden, lowrank], dst is [hc*hidden, kpad].
__global__ void pd_bf16_hc_perm_pad_kernel(const __nv_bfloat16* __restrict__ src,
                                           __nv_bfloat16* __restrict__ dst,
                                           uint32_t hidden, uint32_t hc,
                                           uint32_t lr, uint32_t kpad) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t rows = (size_t)hidden * hc;
    if (i >= rows * kpad) return;
    const uint32_t r = (uint32_t)(i / kpad);
    const uint32_t j = (uint32_t)(i - (size_t)r * kpad);
    // r is the DESTINATION row: r = d*hc + s
    const uint32_t d = r / hc, s = r - d * hc;
    dst[i] = (j < lr) ? src[((size_t)s * hidden + d) * lr + j] : __float2bfloat16(0.0f);
}

PD_EXPORT
int pd_bf16_hc_perm_pad(const void* src, void* dst, uint32_t hidden, uint32_t hc,
                        uint32_t lr, uint32_t kpad, void* stream) {
    if (hidden == 0 || hc == 0 || kpad == 0) return 0;
    const size_t n = (size_t)hidden * hc * kpad;
    pd_bf16_hc_perm_pad_kernel<<<(unsigned)((n + 255) / 256), 256, 0,
                                 (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src, (__nv_bfloat16*)dst, hidden, hc, lr, kpad);
    return (int)cudaGetLastError();
}

__global__ void pd_bf16_hcmix_permute_kernel(const __nv_bfloat16* __restrict__ src,
                                             __nv_bfloat16* __restrict__ dst,
                                             uint32_t hidden, uint32_t hc,
                                             uint32_t in_dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t rows = (size_t)hidden * hc;
    if (i >= rows * in_dim) return;
    const uint32_t r = (uint32_t)(i / in_dim);
    const uint32_t k = (uint32_t)(i - (size_t)r * in_dim);
    const uint32_t s = r / hidden, d = r % hidden;
    const uint32_t pr = (d >> 3) * 32u + s * 8u + (d & 7u);
    dst[(size_t)pr * in_dim + k] = src[i];
}

PD_EXPORT
int pd_bf16_hcmix_permute(const void* src, void* dst, uint32_t hidden,
                          uint32_t hc, uint32_t in_dim, void* stream) {
    if (hidden == 0 || hc == 0 || in_dim == 0) return 0;
    if ((hidden & 7u) != 0u || hc != 4u) return cudaErrorInvalidValue;
    const size_t n = (size_t)hidden * hc * in_dim;
    pd_bf16_hcmix_permute_kernel<<<(unsigned)((n + 255) / 256), 256, 0,
                                   (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src, (__nv_bfloat16*)dst, hidden, hc, in_dim);
    return pd_launch_status();
}

// slot: up-GEMM with the hyper-connection mix tail in its epilogue. Consumes a
// plane permuted by pd_bf16_hcmix_permute; writes only the mixed output, so the
// [rows][hc*hidden] gate plane is never materialised.
PD_EXPORT
int pd_bf16_hcmix_gemm(const void* w, const void* x, const void* xn, void* out,
                       uint32_t in_dim, uint32_t hidden, uint32_t hc,
                       uint32_t batch, void* stream) {
    if (in_dim == 0 || hidden == 0 || batch == 0) return 0;
    if (batch < 2u || hc != 4u || (in_dim & 15u) || (hidden & 7u)) return -2;
    constexpr uint32_t BM = 64u, BN = 32u, NW = 8u, ST = 4u, KT = 64u, RG = 2u, CG = 1u;
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t smem = ST * (BM * KPAD + BN * KPAD) * 2u;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        if (cudaFuncSetAttribute(
                pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, false, false, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
            return -2;
        set = true;
    }
    const uint32_t m = hidden * hc;
    dim3 grid((m + BM - 1u) / BM, (batch + BN - 1u) / BN);
    pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, false, false, true>
        <<<grid, NW * 32u, smem, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)w, (const float*)x, nullptr, nullptr, in_dim,
            m, batch, (float*)xn, (float*)out, hidden, hc);
    return (int)cudaGetLastError();
}

// Batched entry. Declines (-2) below batch 2 (the serial row keeps its GEMV)
// and on ragged in_dim (the tile GEMM stays correct there) - the Rust route
// treats nonzero as "keep the fallback".
//
// It used to decline batch <= 8 as well, on the grounds that the multi-row
// GEMV owns that band. That made `PADDOCK_BF16_MR=0` - the knob whose whole
// purpose is to hand 2..=8 to the tile - fall through to the f32-FMA tile
// instead, and the qwen4_exp c4/c8 A/B it was written for measured 67-75
// ms/step and could never have answered its own question. The fused q|k|v
// twin below has always served batch <= 8 with <32,32,4,2,128,1,2>, which is
// the same config the `batch <= 16` tier here picks, so this band is not new
// ground for the kernel. The DEFAULT route is unchanged: the Rust dispatch
// still gives 2..=8 to the multi-row GEMV unless the knob says otherwise. No PDL arm: this band only runs in the eager
// chunked-prefill pass, never inside a captured decode graph. Configs are the
// f16 census picks (narrow tile below 64 cols, fat 128x128 above) - with a
// grid-fill gate on top: the fat tile's grid on the paddleocr-vl
// decoder's square 1024-wide planes is ceil(1024/128)^2 = 64 blocks, a third
// of the PRO 6000's SMs in a single wave, which held the tick's GEMM band at
// ~56 effective TFLOPS. When the fat grid
// cannot fill the device once, the narrow tile quadruples the block count at
// the same per-element K-walk (summation order is config-independent - RG/CG
// move warp tile ownership, not the k sequence), so it wins on occupancy.

static int pd_bf16_gemm_mma_go(const void* w, const void* bias, const void* x, void* y,
                               uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                               void* stream, bool any_rows) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    // batch 2..8 is admitted: on big-out planes (lm_head 4096x100352) the
    // b<=16 tier config holds the wall at b=8 (556.8 us cold vs the mr
    // GEMV's 1020.4 on a 4-plane rotation; NB=8 is the mr kernel's
    // issue-bound arm). The ENGINE elects
    // by out width - small-out planes keep the mr class this entry used to
    // refuse into.
    if (in_dim & 15u) return -2;
    cudaStream_t st = (cudaStream_t)stream;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)w;
    const float* xp = (const float*)x;
    const float* bp = (const float*)bias;
    float* yp = (float*)y;
    // a plane ready for the next stream that splits (see pd_bf16ks_scr)
    pd_bf16ks_pool_dev[pd_dev()].ready(st, sizeof(float) * PD_BF16KS_ELEMS);
    PD_DEV_STATIC(int, sms, -1);
    if (sms < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)
                != cudaSuccess || sms <= 0)
            sms = 1; // query failure: fall through to the batch-only rule
    }
    // one row only on the vocab-scale arm: a head whose decode rows run one
    // tile class at every row count (Transcribe's bf16 head - its one-row
    // ticks and prompt tails score like the rows of a wider tick); every
    // other one-row call is a GEMV's
    if (!any_rows && batch < 2u && out_dim < 256u * (uint32_t)sms) return -2;
    // HUGE-out_dim arm (rung 5: the lm_head memory path). Same-instrument nsys
    // at c32 put our lm_head at 439.9 us / 2.89 TB/s = 36% of the 8 TB/s roof
    // against the rival's nvjet at 194.2 us / 6.54 TB/s = 82%, on a 3880-block
    // grid (26 per SM) - so the gap there is not occupancy and not tile shape,
    // it is how the weight plane streams. Every element is read exactly once at
    // decode widths, so this is pure streaming.
    //
    // At vocab-scale out_dim the grid still fills with a 256-row tile, and
    // FEWER-BIGGER CTAs stream it far better than the decode-band tile.
    // Measured on the live lm_head [248320, 2560] bf16 (bench/lmhead_mem.cu,
    // 2-clone rotation, 1.27 GB per pass so it is DRAM-cold by construction):
    //   batch 16: 458.0 -> 279.4 us  (35% -> 57% of roof)
    //   batch 32: 441.4 -> 296.1 us  (36% -> 54%)
    //   batch 64: 900.5 -> 525.3 us  (18% -> 30%)
    // BIT-EXACT against the shipped tile over all 7.9M outputs - the "configs
    // move tile ownership, never the k sequence" claim below is what makes an
    // election change safe, so it is CHECKED in the bench, not quoted.
    //
    // What the sweep REFUTED, worth keeping: the obvious hypothesis was
    // contiguous-run length (the shipped tile asks DRAM for 128 B every 5120).
    // It is wrong - at BM=256, KT=64 (128 B/row/stage) BEATS KT=128 (256 B),
    // and KT=256 is worse than both. Rows per CTA is the axis; run length is
    // not. BM 384 and 512, and 16-warp CTAs, are all worse than 256, so this
    // is a peak and not a trend to extrapolate.
    //
    // Still 54% against their 82%: config sweeping cannot close the rest, which
    // needs the tcgen05 + TMA datapath their nvjet kernel uses. Bounded here.
    // Decode-band TMA widening (2026-08-29 probe, bench/dense_ab.cu, b8):
    // the TMA arm beats the cp.async tile on the two WIDE decode planes --
    // GDN qkv [2560->10240] 36.87 -> 30.98 us, attn q [2560->12288]
    // 36.87 -> 31.71 -- and loses below ~8k rows (out=6144: 30.75 vs 22.54;
    // out=2560 k=6144: 69.69 vs 24.59, the BM=128 tile starves). BIT-EXACT
    // vs the tile by the arm's own documented contract (same k-walk, same
    // per-warp mma order), so this is schedule-only. Opt-in floor in rows;
    // 0/unset = the huge-plane gate below is the only entry.
    static const uint32_t tma_out = [] {
        const char* v = pd_env("PADDOCK_BF16_TMA_OUT");
        return v ? (uint32_t)atoi(v) : 0u;
    }();
#if defined(PD_BS_HOST) || defined(PD_TC5_HOST)
    if (tma_out && !any_rows && out_dim >= tma_out && bp == nullptr) {
        const int r = pd_bf16_tma_cfg<32u, 8u, 2u, 1u, 4u>(
                wp, xp, bp, yp, in_dim, out_dim, batch, st);
        if (r >= 0) return r;
    }
#endif
    if (out_dim >= 256u * (uint32_t)sms) {
#if defined(PD_BS_HOST) || defined(PD_TC5_HOST)
        // TMA arm first where it applies. BIT-EXACT vs the cp.async tile over
        // all 7.9M lm_head outputs (same k-walk, same per-warp mma order), and
        // measured 296.1 -> 261.4 us (54% -> 61% of roof) on that shape.
        // It does not generalise: BM=128 is fixed by the 128x128B box and the
        // arm carries no K-split, so every narrower plane starves. Measured
        // against an unsplit reference at batch 32: GDN qkv 1.04x, attn qkv
        // 1.04x, hc up 0.99x, GDN z 0.86x, out-proj 0.82x, hc down 0.82x -
        // i.e. only the vocab-scale plane pays, which is exactly the gate it
        // sits behind. Declines (returns -1) on any shape it cannot serve.
        if (bp == nullptr) {
            // past one column tile (a verify round's rows: 128 on a
            // Transcribe round) the column tiles go on x - each row tile's
            // boxes stream from DRAM once, not once per 32 rows (GB10
            // 2026-11-14: a 128-row bf16 head over 131072 x 2688 ran 12.8 ms,
            // four streams of the plane). Bit-exact: same tiles, same walk.
            const int r = batch > 32u
                ? pd_bf16_tma_cfg<32u, 8u, 2u, 1u, 4u, true>(
                        wp, xp, bp, yp, in_dim, out_dim, batch, st)
                : pd_bf16_tma_cfg<32u, 8u, 2u, 1u, 4u>(
                        wp, xp, bp, yp, in_dim, out_dim, batch, st);
            if (r >= 0) return r;
        }
#endif
        return pd_bf16_mma_cfg<256u, 32u, 8u, 2u, 64u, 8u, 1u>(
                wp, xp, bp, yp, in_dim, out_dim, batch, st);
    }
    // Decode-band tier: at batch<=32
    // the BN=32/KT=128/ST=2 2-CTA config streams the probed shapes ~40%
    // faster than the 64x64 tile (q 4096x2688 b32: 33.2 vs 45.5 us; wo
    // 2688x4096: 46.8 vs 61.4) - BN=64 pads half the B tile away at these
    // widths, and the deeper KT holds more bytes in flight per CTA (the
    // latency lever). Same per-element k-walk as every other config
    // (configs move tile ownership, never the k sequence), so the pick is
    // bit-neutral.
    // A later DRAM-honest 12-clone sweep: <64,32,8,ST=4,KT=64,2,1> beats this
    // arm on both served shapes -- wo 2688x4096 b32 40.9 us vs 46.8 -- and it
    // is the same tile with a DEEPER pipeline and a SHALLOWER K tile, so the
    // earlier pick (which swept BM/BN but held ST/KT) could not see it.
    // Configs move tile ownership, never the k sequence, so the pick stays
    // bit-neutral.
    // CORRECTION to that reading: the grid-fill ladder's "538 GB/s flat
    // across b32..b256" looked like saturation, but a GB/s-wt metric divides
    // single-plane bytes by time while batch doubles the PHYSICAL weight
    // traffic - flat GB/s-wt means time held constant as bytes doubled, i.e.
    // aggregate bandwidth scaled with CTA count. That is starvation, and the
    // K-split it argued against is exactly what pays: wo b32 40.9 -> 22.2 us
    // (538 -> 990 GB/s), kv b16 26.6 -> 10.2, qkv32 28.7 -> 26.5 (already at
    // 55%). The KS arm below the tier ladder is the cure; the row-stride
    // observation stands only as the reason qkv (k=2688) streams faster per
    // CTA than wo (k=4096).
    // BN=32 pads three quarters of the B tile away below b16, which is why
    // the ST=4/KT=64 pick measured +0.46% at c32 and -0.77% at c8 when it
    // was applied to the whole batch<=32 band.
    // Band it at the same 16 boundary the qkv arm already uses: the narrow
    // tile keeps the small widths, the deep-pipeline tile takes 16<b<=32.
    // NARROW-N decode tile. ncu on gdn qkv b8 (bench/dense_ab.cu) found the
    // gap to the vendor kernel is neither bytes (52.5 MB both), nor occupancy
    // (ours 13.7% vs theirs 9.9%), nor staging depth (174 KB measured worse
    // than 55 KB), nor bulk-async issue (TMA: 1.19x here, negative on two
    // other planes). It is the ACTIVATION tile: BN=32 against a batch of 8
    // stages 32 f32 columns per CTA, ~102 MB of L2 traffic against 52 MB of
    // DRAM -- L2 sector hit 41% where the vendor kernel sits at 2%, and a
    // LOWER memory-stall ratio (3.19 vs 10.41) because we are L1/L2-issue
    // bound, not DRAM bound. Narrowing the B tile to the batch (bench, 200
    // iters, us):
    //   gdn qkv [2560->10240] b4 36.9->18.4  b8 36.9->19.0   (2.0x / 1.94x)
    //   attn q  [2560->12288] b8 36.9->19.0                  (1.94x)
    //   gdn z   [2560-> 6144] b8 22.5->12.3                  (1.83x)
    //   gdn out [6144-> 2560] b4 24.6->14.4  b8 24.6->14.4   (1.71x)
    // BIT-NEUTRAL by CONSTRUCTION, and the construction is the point: BM is
    // unchanged at 32 and `blocks2d` carries ceil(batch/BN), which at batch<=8
    // is 1 for BN=8 and for BN=32 alike -- so the K-split election sees the
    // same grid and picks the same nz, and the per-element k walk is
    // untouched. That coupling is not free above 8 (out=6144 b16 would move
    // nz 5 -> 0), which is why the band stops at 8 rather than 16.
    if (batch <= 8u)
        return pd_bf16_mma_cfg<32u, 8u, 2u, 2u, 128u, 1u, 1u>(
                wp, xp, bp, yp, in_dim, out_dim, batch, st);
    if (batch <= 16u)
        return pd_bf16_mma_cfg<32u, 32u, 4u, 2u, 128u, 1u, 2u>(
                wp, xp, bp, yp, in_dim, out_dim, batch, st);
    if (batch <= 32u)
        return pd_bf16_mma_cfg<64u, 32u, 8u, 4u, 64u, 2u, 1u>(
                wp, xp, bp, yp, in_dim, out_dim, batch, st);
    const uint32_t fat_blocks =
            ((out_dim + 127u) / 128u) * ((batch + 127u) / 128u);
    if (batch <= 64u || fat_blocks < (uint32_t)sms)
        return pd_bf16_mma_cfg<64u, 64u, 8u, 3u, 32u, 2u, 2u>(
                wp, xp, bp, yp, in_dim, out_dim, batch, st);
    return pd_bf16_mma_cfg<128u, 128u, 8u, 3u, 32u, 4u, 4u>(
            wp, xp, bp, yp, in_dim, out_dim, batch, st);
}

PD_EXPORT
int pd_bf16_gemm_mma(const void* w, const void* bias, const void* x, void* y,
                     uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                     void* stream) {
    return pd_bf16_gemm_mma_go(w, bias, x, y, in_dim, out_dim, batch, stream, false);
}

// Slot 1091: pd_bf16_gemm_mma in ONE association at every row count - the
// unsplit tiles (the row-elected K-split held, the TMA arms passed over), one
// row admitted to them too, where the plain entry declines it to the GEMV.
// Every unsplit tile walks k in ascending k16 chunks into the element's own
// fragment, so its config (chosen by batch, as the ladder does) moves only
// ownership: a row is the same bits alone or in a wide walk. -2 = declined.
//
// A plane of few output rows takes a K-split all the same: unsplit, Qwen4's
// hyper-connection down ([8192 -> 256] and its 4 inject rows) is one or two
// blocks walking 8192 columns one step after another, 0.38 ms a mix on an RTX
// PRO 6000 at 128 rows as at 1024, half of a short prompt's walk. What may
// not vary with the rows beside a row is the ASSOCIATION, and a split whose
// slabs follow from the plane's shape is one: a slab each 512 columns, added
// in ascending order, at every width.
static uint32_t pd_bf16_inv_slabs(uint32_t in_dim, uint32_t out_dim) {
    // PADDOCK_BF16_INV_SPLIT=1 splits on any die, =0 on none; elsewhere than
    // on the die it was measured on (cc 12.0) the planes stay unsplit
    PD_DEV_STATIC(int, on, -1);
    if (on < 0) {
        const char* e = pd_env("PADDOCK_BF16_INV_SPLIT");
        int dev = 0, cma = 0, cmi = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cma, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cmi, cudaDevAttrComputeCapabilityMinor, dev);
        on = e && e[0] ? e[0] != '0' : (cma == 12 && cmi == 0);
    }
    if (!on || out_dim > 512u || in_dim < 2048u || in_dim > 16384u || (in_dim & 511u)) return 0u;
    return in_dim / 512u;
}

PD_EXPORT
int pd_bf16_gemm_mma_inv(const void* w, const void* bias, const void* x, void* y,
                         uint32_t in_dim, uint32_t out_dim, uint32_t batch, void* stream) {
    const uint32_t nz = pd_bf16_inv_slabs(in_dim, out_dim);
    if (nz >= 2u && pd_bf16ks_scr((cudaStream_t)stream)) {
        // as many rows a launch as the partials plane holds
        const uint32_t fit = PD_BF16KS_ELEMS / (nz * out_dim);
        const uint32_t step = fit > 128u ? fit & ~127u : fit;
        int r = 0;
        pd_bf16ks_fix = nz;
        for (uint32_t at = 0; at < batch && r == 0; at += step) {
            const uint32_t n = batch - at < step ? batch - at : step;
            r = pd_bf16_gemm_mma_go(w, bias, (const float*)x + (size_t)at * in_dim,
                                    (float*)y + (size_t)at * out_dim, in_dim, out_dim, n, stream,
                                    true);
        }
        pd_bf16ks_fix = 0u;
        return r;
    }
    pd_bf16ks_hold = true;
    const int r = pd_bf16_gemm_mma_go(w, bias, x, y, in_dim, out_dim, batch, stream, true);
    pd_bf16ks_hold = false;
    return r;
}

// Slot 973: the TMA weight arm at VERIFY widths (a spec round's 16 rows a
// slot), for a caller that elects it per plane. The tile ladder above keeps
// these widths on the cp.async tiles, which on GB10 stream Ripple's 10240 x
// 5120 q / gate planes at 176 / 141 GB/s at 16 / 64 rows where this arm holds
// 213 / 194 - the TMA box bypasses L1, one CTA a 128-row tile
// (ripple_verify_gemm_gb10_bench.cu). No K-split: the unsplit tile's k walk
// and per-warp mma order, the class the ladder's unsplit tiles already have.
// Ownership: row tiles on x while every column tile of the grid can be
// resident at once (two CTAs an SM: a row tile's later column tiles then
// re-read its boxes from L2), column tiles on x past that (a row tile's
// columns launch side by side). Measured, us, 16 / 32 / 48 / 64 / 96 / 128
// rows: q 493 / 503 / 536cx / 541cx / 564cx / 612cx (row tiles on x at 48:
// 897); o (5120 x 10240) 511 / 524 / 545 / 553 / 680cx / 621cx (cx at 64:
// 575). -2 = declined (no TMA host, K under the box, the map table full) -
// the caller keeps its ladder.
PD_EXPORT
int pd_bf16_gemm_vb(const void* w, const void* x, void* y, uint32_t in_dim, uint32_t out_dim,
                    uint32_t batch, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
#if defined(PD_BS_HOST) || defined(PD_TC5_HOST)
    PD_DEV_STATIC(int, sms, -1);
    if (sms < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            sms <= 0)
            sms = 1;
    }
    const uint32_t tiles = ((out_dim + 127u) / 128u) * ((batch + 31u) / 32u);
    const auto wp = (const __nv_bfloat16*)w;
    const auto st = (cudaStream_t)stream;
    const int r = batch > 32u && tiles > 2u * (uint32_t)sms
        ? pd_bf16_tma_cfg<32u, 8u, 2u, 1u, 4u, true>(wp, (const float*)x, nullptr, (float*)y,
                                                     in_dim, out_dim, batch, st)
        : pd_bf16_tma_cfg<32u, 8u, 2u, 1u, 4u>(wp, (const float*)x, nullptr, (float*)y,
                                               in_dim, out_dim, batch, st);
    return r >= 0 ? r : -2;
#else
    (void)w; (void)x; (void)y; (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return -2;
#endif
}

// Fused q|k|v decode-band entry (thin-k/v rung): one launch over
// the load-time-concatenated [q;k;v] plane (in_dim x (oq + 2*okv)) against
// the shared x, segmented store into yq/yk/yv ([batch, seg] each). Per
// out-row bit-identical to pd_bf16_gemm_mma over the same concatenated
// plane (and to the matching segment's own launch wherever both elect the
// same K-split - see pd_bf16ks_nz). The
// probe's per-band picks: b8 20.8 us / b16 26.6 / b32 34.6 at the nemotron
// fused shape (4608x2688) vs 131 us for the three separate launches at b32
// - the thin k/v rows were latency-starved on their own grids. Declines
// (-2) batch<2 (the serial row keeps its per-segment GEMVs) and ragged
// in_dim.
PD_EXPORT
int pd_bf16_qkv_gemm_mma(const void* w, const void* x, void* yq, void* yk,
                         void* yv, uint32_t in_dim, uint32_t oq, uint32_t okv,
                         uint32_t batch, void* stream) {
    if (in_dim == 0 || (oq == 0 && okv == 0) || batch == 0) return 0;
    if (in_dim & 15u) return -2;
    cudaStream_t st = (cudaStream_t)stream;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)w;
    const float* xp = (const float*)x;
    float* qp = (float*)yq;
    float* kp = (float*)yk;
    float* vp = (float*)yv;
    if (batch <= 8u)
        return pd_bf16_qkv_cfg<32u, 32u, 4u, 2u, 128u, 1u, 2u>(
                wp, xp, qp, kp, vp, in_dim, oq, okv, batch, st);
    if (batch <= 16u)
        return pd_bf16_qkv_cfg<32u, 32u, 4u, 3u, 64u, 1u, 2u>(
                wp, xp, qp, kp, vp, in_dim, oq, okv, batch, st);
    // same sweep: ST=4/KT=64 over ST=2/KT=128 on the fused plane -
    // 4608x2688 b32 28.7 us vs 34.6, bit-neutral (config, not k order).
    if (batch <= 32u)
        return pd_bf16_qkv_cfg<64u, 32u, 8u, 4u, 64u, 2u, 1u>(
                wp, xp, qp, kp, vp, in_dim, oq, okv, batch, st);
    // Above the decode band: pd_bf16_gemm_mma's own grid-fill ladder over the
    // fused row count. The b32 tile above was the only arm here, so a
    // prefill chunk rode it - Kolibri's NVFP4 build (q|k|v 2560 -> 7168,
    // 2048 rows) spent 13.0 ms a launch there, ~6 TF/s, half its prefill.
    PD_DEV_STATIC(int, sms, -1);
    if (sms < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)
                != cudaSuccess || sms <= 0)
            sms = 1;
    }
    const uint32_t m = oq + 2u * okv;
    const uint32_t fat_blocks = ((m + 127u) / 128u) * ((batch + 127u) / 128u);
    if (batch <= 64u || fat_blocks < (uint32_t)sms)
        return pd_bf16_qkv_cfg<64u, 64u, 8u, 3u, 32u, 2u, 2u>(
                wp, xp, qp, kp, vp, in_dim, oq, okv, batch, st);
    return pd_bf16_qkv_cfg<128u, 128u, 8u, 3u, 32u, 4u, 4u>(
            wp, xp, qp, kp, vp, in_dim, oq, okv, batch, st);
}

// Slots 756 / 757: the bf16 GEMM at PREFILL widths, plain and fused q|k|v.
// x is the rows already narrowed to bf16 (convert_f32_bf16 - the in-loop cast's
// own round-to-nearest), so both operands ride the cp.async ring, and the grid
// walks batch tiles fastest inside ~8 MB groups so a plane past L2 streams once
// a group (pd_bf16_pf_cfg). bench/bf16_pf_tile_gb10_bench.cu, GB10, 2048 rows:
//   q|k|v 2560 -> 7168   5.52 ms (shipped 128x128) -> 1.18 ms, 64 TF/s
//   wo    6144 -> 2560   3.45 ms                   -> 1.17 ms, 55 TF/s
// against cuBLASLt bf16 x bf16 at 1.20 / 1.09. Every tile here is bit-identical
// to the unsplit plain tile (the bench checks each arm). The ENGINE elects
// these from ~128 rows on wide planes (narrow ones need ~16 tiles of grid);
// below that the decode ladder's K-split fills the die better. 128x256 takes
// long-K planes from 1024 rows (wo 1024 rows 674 -> 563 us); KT=64 elsewhere.
// Declines (-2) a ragged in_dim (16-byte cp.async rows).
PD_EXPORT
int pd_bf16_gemm_pf(const void* w, const void* bias, const void* x16, void* y,
                    uint32_t in_dim, uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    if (in_dim & 15u) return -2;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)w;
    const float* bp = (const float*)bias;
    float* yp = (float*)y;
    cudaStream_t st = (cudaStream_t)stream;
    if (in_dim >= 4096u && batch >= 1024u)
        return pd_bf16_pf_cfg<128u, 256u, 8u, 3u, 32u, 4u, 8u, false, true>(
                wp, x16, bp, yp, nullptr, nullptr, in_dim, out_dim, 0u, 0u, batch, st);
    return pd_bf16_pf_cfg<128u, 128u, 8u, 2u, 64u, 4u, 4u, false, true>(
            wp, x16, bp, yp, nullptr, nullptr, in_dim, out_dim, 0u, 0u, batch, st);
}

PD_EXPORT
int pd_bf16_qkv_gemm_pf(const void* w, const void* x16, void* yq, void* yk, void* yv,
                        uint32_t in_dim, uint32_t oq, uint32_t okv, uint32_t batch,
                        void* stream) {
    if (in_dim == 0 || (oq == 0 && okv == 0) || batch == 0) return 0;
    if (in_dim & 15u) return -2;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)w;
    float* qp = (float*)yq;
    float* kp = (float*)yk;
    float* vp = (float*)yv;
    cudaStream_t st = (cudaStream_t)stream;
    const uint32_t m = oq + 2u * okv;
    if (in_dim >= 4096u && batch >= 1024u)
        return pd_bf16_pf_cfg<128u, 256u, 8u, 3u, 32u, 4u, 8u, true, true>(
                wp, x16, nullptr, qp, kp, vp, in_dim, m, oq, okv, batch, st);
    return pd_bf16_pf_cfg<128u, 128u, 8u, 2u, 64u, 4u, 4u, true, true>(
            wp, x16, nullptr, qp, kp, vp, in_dim, m, oq, okv, batch, st);
}

// bf16 -> f32 widen with the DequantF32Fn shape (src, dst, n_blocks, stream),
// 32 elements per "block" so it slots into the engine's dequant_for table next
// to the real quant types. Feeds dequant_slice, i.e. the single-row embedding
// gather off a bf16 token_embd.
__global__ void pd_bf16_dequant_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                           float* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __bfloat162float(src[i]);
}

PD_EXPORT
int pd_bf16_dequant_f32(const void* src, void* dst, uint64_t n_blocks, void* stream) {
    if (n_blocks == 0) return 0;
    uint64_t n = n_blocks * 32ull;
    uint32_t threads = 256;
    uint64_t blocks = (n + threads - 1) / threads;
    pd_bf16_dequant_f32_kernel<<<(uint32_t)blocks, threads, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src, (float*)dst, n);
    return pd_launch_status();
}

// bf16 twin of pd_embed_gather_q8: gathers device-selected token rows straight
// out of a bf16 embedding table with the fused output scale. Graph-capturable
// (token ids read from device memory), same as the Q8_0 one.
__global__ void pd_embed_gather_bf16_kernel(const __nv_bfloat16* __restrict__ table,
                                            const uint32_t* __restrict__ tokens,
                                            float* __restrict__ out, uint32_t embd,
                                            float scale) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (i >= embd) return;
    out[(size_t)t * embd + i] =
        __bfloat162float(table[(size_t)tokens[t] * embd + i]) * scale;
}

PD_EXPORT
int pd_embed_gather_bf16(const void* table, const void* tokens, void* out,
                         uint32_t embd, uint32_t n_tokens, float scale, void* stream) {
    if (embd == 0 || n_tokens == 0) return 0;
    uint32_t threads = 256;
    dim3 grid((embd + threads - 1) / threads, n_tokens);
    pd_embed_gather_bf16_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)table, (const uint32_t*)tokens, (float*)out, embd, scale);
    return pd_launch_status();
}
