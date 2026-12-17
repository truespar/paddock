#include <cuda_bf16.h>
#include <type_traits>
// qwen4exp.cuh - Qwen3.8-Flash-Next (`qwen4_exp`) new-math kernels.
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// What is new in this family (nothing else in the pack computes it):
//   * grouped RMSNorm with the Gemma (1+w) FMA affine - the 4-stream
//     hyper-connection state normalizes each stream by its own rms while the
//     weight spans the full 4*hidden width, so no existing rmsnorm shape fits.
//   * the hyper-connection mix/combine pair (the model's residual replacement).
//   * the PLE n-gram per-stream gate (signed-sqrt scaled dot).
//   * causal depthwise conv1d+silu with a DILATION (PLE uses k=4 dilation 3;
//     every existing conv kernel here is dilation-1).
//
// Ground truth for every formula: paddock-kernels reference::qwen4exp
// (source-verified against HF transformers modular_qwen4_exp.py AND the vLLM
// PR#53899 nvidia package, which agree). Correctness-first shapes - shared
// tree reductions at a fixed 256 threads, exact expf/sqrtf, no fast-math
// intrinsics - because this family's whole job is to hold parity
// against that reference. The perf pass (vectorized loads, fusion of the
// mix/norm pair, one launch per layer instead of five) is a follow-up.

// sigmoid, the pack's usual exact form (not __expf - parity first).
__device__ __forceinline__ float pd_q4x_sig(float x) {
    return 1.0f / (1.0f + expf(-x));
}
// Within 3e-7 of it, by the instructions that approximate 2^x and 1 / x: for
// the passes of a prompt walk that round what they weigh to fewer bits.
__device__ __forceinline__ float pd_q4x_sig_approx(float x) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return r;
}

// The hyper-connection state's storage, HT: f32, or f16 on a prompt walk -
// the state's bytes are most of what the hc passes move (each sublayer reads
// it, writes it and reads it again). f16, not bf16: the state peaks at a few
// hundred on Qwen4-35B-A3B (p99.99 ~26) against f16's 65504, and the three
// extra mantissa bits are the difference that shows - a bf16 state moved the
// step-0 top-5 logprobs ~15% further from an f32 reference on the official
// weights. Math stays f32; a store rounds to nearest even and SATURATES at
// +-65504 (an outlier past the measured range clips instead of turning the
// walk into inf / NaN), and a pass that computes on what it stores takes the
// stored value (`round*`), so its statistics are of the state as stored. The f32 members are the plain
// loads and stores (identity rounding): an f32 kernel compiles as it did.
// Element indices; a 4-wide access starts at a multiple of 4.
template <typename HT>
struct PdH;
template <>
struct PdH<float> {
    static __device__ __forceinline__ float ld(const float* p, size_t i) { return p[i]; }
    static __device__ __forceinline__ void st(float* p, size_t i, float v) { p[i] = v; }
    static __device__ __forceinline__ float4 ld4(const float* p, size_t i) {
        return *reinterpret_cast<const float4*>(p + i);
    }
    static __device__ __forceinline__ void st4(float* p, size_t i, float4 v) {
        *reinterpret_cast<float4*>(p + i) = v;
    }
    static __device__ __forceinline__ float round(float v) { return v; }
    static __device__ __forceinline__ float4 round4(float4 v) { return v; }
};
__device__ __forceinline__ float pd_q4x_sat16(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}
template <>
struct PdH<__half> {
    static __device__ __forceinline__ float ld(const __half* p, size_t i) {
        return __half2float(p[i]);
    }
    static __device__ __forceinline__ void st(__half* p, size_t i, float v) {
        p[i] = __float2half_rn(pd_q4x_sat16(v));
    }
    static __device__ __forceinline__ float4 ld4(const __half* p, size_t i) {
        const uint2 u = *reinterpret_cast<const uint2*>(p + i);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    static __device__ __forceinline__ void st4(__half* p, size_t i, float4 v) {
        const __half2 a = __floats2half2_rn(pd_q4x_sat16(v.x), pd_q4x_sat16(v.y));
        const __half2 b = __floats2half2_rn(pd_q4x_sat16(v.z), pd_q4x_sat16(v.w));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&a);
        u.y = *reinterpret_cast<const uint32_t*>(&b);
        *reinterpret_cast<uint2*>(p + i) = u;
    }
    static __device__ __forceinline__ float round(float v) {
        return __half2float(__float2half_rn(pd_q4x_sat16(v)));
    }
    static __device__ __forceinline__ float4 round4(float4 v) {
        return make_float4(round(v.x), round(v.y), round(v.z), round(v.w));
    }
};

// ---------------------------------------------------------------- group norm

// Grouped Gemma RMSNorm, (1+w) affine in the FMA form vLLM's kernel uses:
// each of `groups` equal slices of a row is normalized by its own RMS, then
// `y = xn + xn*w` with w spanning the full row width.
// grid.x = groups, grid.y = rows; block must be 256 (power-of-2 tree).
// XT: the input's storage (the hc state's, see PdH).
template <typename XT = float>
__global__ void pd_q4x_group_norm_1p_kernel(const XT* __restrict__ x,
                                            const float* __restrict__ w,
                                            float* __restrict__ out,
                                            __nv_bfloat16* __restrict__ out16,
                                            uint32_t groups, uint32_t gd, float eps) {
    // Perf pass. The correctness-first shape this replaced used a
    // scalar walk and an 8-deep __syncthreads tree, and measured 9.32 us per
    // launch for 40 KB - three times what the neighbouring streaming kernels
    // cost. Same math, same (1+w) FMA epilogue; what changed is the reduction
    // (warp shuffle + one cross-warp combine) and the access width (float4
    // where the group is 4-aligned, which every shape in this family is).
    // The exact 1/sqrtf is kept, not rsqrtf: this norm feeds the router and
    // the gates, where a last-ulp change can flip a near-tie.
    // Deliberately not PDL-armed: arming pd_f8r_gemv earlier today measured a
    // wash (and the standing note says the same), so the cascade is a separate
    // question from this one and gets its own measurement if it is ever asked.
    __shared__ float wsum[32];   // up to 1024 threads = 32 warps
    __shared__ float s_inv;
    const uint32_t g = blockIdx.x, r = blockIdx.y;
    const size_t base = (size_t)r * groups * gd + (size_t)g * gd;
    const XT* xb = x + base;
    float* ob = out + base;
    __nv_bfloat16* ob16 = out16 ? out16 + base : nullptr;
    const float* wb = w + (size_t)g * gd;
    const uint32_t tid = threadIdx.x, nth = blockDim.x;
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    const bool vec = (gd & 3u) == 0;

    float acc = 0.0f;
    if (vec) {
        const uint32_t n4 = gd >> 2;
        for (uint32_t i = tid; i < n4; i += nth) {
            const float4 v = PdH<XT>::ld4(xb, (size_t)i * 4u);
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (uint32_t i = tid; i < gd; i += nth) {
            const float v = PdH<XT>::ld(xb, i);
            acc += v * v;
        }
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        const uint32_t nw = nth >> 5;
        for (uint32_t i = 0; i < nw; ++i) t += wsum[i];
        s_inv = 1.0f / sqrtf(t / (float)gd + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    if (vec) {
        const uint32_t n4 = gd >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wb);
        float4* o4 = reinterpret_cast<float4*>(ob);
        for (uint32_t i = tid; i < n4; i += nth) {
            const float4 v = PdH<XT>::ld4(xb, (size_t)i * 4u);
            const float4 wv = w4[i];
            float4 o;
            o.x = v.x * inv + (v.x * inv) * wv.x;
            o.y = v.y * inv + (v.y * inv) * wv.y;
            o.z = v.z * inv + (v.z * inv) * wv.z;
            o.w = v.w * inv + (v.w * inv) * wv.w;
            o4[i] = o;
            if (ob16) {
                // bf16 MIRROR of the same values (slot-547 TGV feed): the
                // per-plane f32->bf16 cast launches were eating half the
                // TGV win, so writers mirror at the store.
                const uint32_t j = i * 4u;
                ob16[j] = __float2bfloat16(o.x);
                ob16[j + 1u] = __float2bfloat16(o.y);
                ob16[j + 2u] = __float2bfloat16(o.z);
                ob16[j + 3u] = __float2bfloat16(o.w);
            }
        }
    } else {
        for (uint32_t i = tid; i < gd; i += nth) {
            const float xn = PdH<XT>::ld(xb, i) * inv;
            const float o = xn + xn * wb[i];
            ob[i] = o;
            if (ob16) ob16[i] = __float2bfloat16(o);
        }
    }
}

PD_EXPORT
int pd_q4x_group_norm_1p(const void* x, const void* w, void* out, void* out16,
                         uint32_t rows, uint32_t groups, uint32_t gd, float eps,
                         void* stream) {
    if (rows == 0 || groups == 0 || gd == 0) return 0;
    dim3 grid(groups, rows);
    // 256 threads = 8 warps, matching the wsum[8] cross-warp slab above
    pd_q4x_group_norm_1p_kernel<float><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const float*)w, (float*)out, (__nv_bfloat16*)out16,
        groups, gd, eps);
    return pd_launch_status();
}

// slot 1062: the same norm over an f16 hc state (PdH)
PD_EXPORT
int pd_q4x_group_norm_1p_h16(const void* x, const void* w, void* out, void* out16,
                             uint32_t rows, uint32_t groups, uint32_t gd, float eps,
                             void* stream) {
    if (rows == 0 || groups == 0 || gd == 0) return 0;
    if (gd & 3u) return -1;
    pd_q4x_group_norm_1p_kernel<__half><<<dim3(groups, rows), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)x, (const float*)w, (float*)out, (__nv_bfloat16*)out16, groups, gd,
        eps);
    return pd_launch_status();
}

// ------------------------------------------------------- hyper-connection mix

// block_input[d] = Σ_s sigmoid(gate[s,d]) * xn[s,d] / hc.
// grid.x = ceil(hidden/256), grid.y = rows.
__global__ void pd_q4x_hc_mix_kernel(const float* __restrict__ xn,
                                     const float* __restrict__ gate,
                                     float* __restrict__ out,
                                     __nv_bfloat16* __restrict__ out16,
                                     uint32_t hc, uint32_t hidden) {
    PD_PDL_ARM();
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const uint32_t r = blockIdx.y;
    const size_t base = (size_t)r * hc * hidden + d;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        const size_t i = base + (size_t)s * hidden;
        acc += pd_q4x_sig(gate[i]) * xn[i];
    }
    const float v = acc / (float)hc;
    out[(size_t)r * hidden + d] = v;
    // bf16 mirror for the slot-547 TGV feed (see group_norm_1p note)
    if (out16) out16[(size_t)r * hidden + d] = __float2bfloat16(v);
}

PD_EXPORT
int pd_q4x_hc_mix(const void* xn, const void* gate, void* out, void* out16,
                  uint32_t rows, uint32_t hc, uint32_t hidden, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    dim3 grid((hidden + 255) / 256, rows);
    pd_pdl_go(pd_q4x_hc_mix_kernel, grid, 256, 0, (cudaStream_t)stream, 
        (const float*)xn, (const float*)gate, (float*)out,
        (__nv_bfloat16*)out16, hc, hidden);
    return pd_launch_status();
}

// ---- the hc inject over a REBUILT normalized state (slot 607) --------------
// pd_matvec_f32_batch_kernel<BT>'s tile - same (output, BT-token) blocks, same
// per-thread stride-256 ascending partials, same shuffle tree and serial
// cross-warp sum - but each normalized value is rebuilt from the residual `h`
// with the combine's own expression, v * inv + (v * inv) * w, off
// `aux` = [norm_w (hc * hidden) | 1/rms (rows * hc)], which slot 606 publishes
// instead of storing the [rows][hc * hidden] state. Byte-identical to the
// matvec over the stored state at the same BT (the launcher mirrors that
// election). dims = hidden | hc << 16 | out_dim << 24.
template <uint32_t BT, typename HT = float>
__global__ void pd_q4x_hc_inject_rn_kernel(const float* __restrict__ w, const HT* __restrict__ h,
                                           const float* __restrict__ aux, float* __restrict__ out,
                                           uint32_t dims, uint32_t batch) {
    PD_PDL_ARM();
    const uint32_t hidden = dims & 0xFFFFu, hc = (dims >> 16) & 0xFFu, out_dim = dims >> 24;
    const uint32_t in_dim = hc * hidden;
    const float* norm_w = aux;
    const float* nscale = aux + in_dim;
    const uint32_t o = blockIdx.x, t0 = blockIdx.y * BT;
    const uint32_t tid = threadIdx.x, nth = blockDim.x;
    const float* wr = w + (size_t)o * in_dim;
    float acc[BT] = {};
    for (uint32_t i = tid; i < in_dim; i += nth) {
        const float wv = wr[i];
        const uint32_t s = i / hidden;
        const float nw = norm_w[i];
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            if (t0 + b < batch) {
                const float v = PdH<HT>::ld(h, (size_t)(t0 + b) * in_dim + i);
                const float inv = nscale[(size_t)(t0 + b) * hc + s];
                const float xv = v * inv + (v * inv) * nw;
                acc[b] += wv * xv;
            }
        }
    }
    __shared__ float wsum[8][BT];
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    #pragma unroll
    for (uint32_t b = 0; b < BT; ++b) {
        float v = acc[b];
        for (uint32_t k = 16; k > 0; k >>= 1) v += __shfl_down_sync(0xffffffffu, v, k);
        if (lane == 0) wsum[warp][b] = v;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t nwarps = (nth + 31u) >> 5;
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            if (t0 + b >= batch) break;
            float v = 0.0f;
            for (uint32_t i = 0; i < nwarps; ++i) v += wsum[i][b];
            out[(size_t)(t0 + b) * out_dim + o] = v;
        }
    }
}

template <typename HT>
static int pd_q4x_hc_inject_rn_go(const void* w, const void* h, const void* aux, void* out,
                                  uint32_t hidden, uint32_t hc, uint32_t out_dim, uint32_t batch,
                                  void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    if (hidden > 0xFFFFu || hc == 0 || hc > 0xFFu || out_dim > 0xFFu) return cudaErrorInvalidValue;
    // pd_matvec_f32_batch's own BT election (and its dev pin), so the rebuilt
    // inject folds exactly where the matvec over a stored state would
    static const char* bt_e = pd_env("PADDOCK_MATVEC_BT");
    static const int bt_pin = bt_e ? atoi(bt_e) : 0;
    const uint32_t bt = (bt_pin == 2 || bt_pin == 4 || bt_pin == 8 || bt_pin == 16)
                            ? (uint32_t)bt_pin
                            : (batch < 16u ? 2u : 4u);
    const uint32_t dims = hidden | (hc << 16) | (out_dim << 24);
    dim3 grid(out_dim, (batch + bt - 1u) / bt);
    cudaStream_t st = (cudaStream_t)stream;
    switch (bt) {
    case 16u:
        pd_pdl_go(pd_q4x_hc_inject_rn_kernel<16u, HT>, grid, 256, 0u, st, (const float*)w,
                  (const HT*)h, (const float*)aux, (float*)out, dims, batch);
        break;
    case 8u:
        pd_pdl_go(pd_q4x_hc_inject_rn_kernel<8u, HT>, grid, 256, 0u, st, (const float*)w,
                  (const HT*)h, (const float*)aux, (float*)out, dims, batch);
        break;
    case 4u:
        pd_pdl_go(pd_q4x_hc_inject_rn_kernel<4u, HT>, grid, 256, 0u, st, (const float*)w,
                  (const HT*)h, (const float*)aux, (float*)out, dims, batch);
        break;
    default:
        pd_pdl_go(pd_q4x_hc_inject_rn_kernel<2u, HT>, grid, 256, 0u, st, (const float*)w,
                  (const HT*)h, (const float*)aux, (float*)out, dims, batch);
        break;
    }
    return pd_launch_status();
}

PD_EXPORT
int pd_q4x_hc_inject_rn(const void* w, const void* h, const void* aux, void* out, uint32_t hidden,
                        uint32_t hc, uint32_t out_dim, uint32_t batch, void* stream) {
    return pd_q4x_hc_inject_rn_go<float>(w, h, aux, out, hidden, hc, out_dim, batch, stream);
}

// slot 1063: the same over an f16 hc state
PD_EXPORT
int pd_q4x_hc_inject_rn_h16(const void* w, const void* h, const void* aux, void* out,
                            uint32_t hidden, uint32_t hc, uint32_t out_dim, uint32_t batch,
                            void* stream) {
    return pd_q4x_hc_inject_rn_go<__half>(w, h, aux, out, hidden, hc, out_dim, batch,
                                                 stream);
}

// H[s,:] += block_out * 2*sigmoid(inj[s]/hc)  - the combine half of the
// hyper-connection residual. grid.x = ceil(hidden/256), grid.y = hc, grid.z = rows.
template <typename HT = float>
__global__ void pd_q4x_hc_combine_kernel(HT* __restrict__ h,
                                         const float* __restrict__ block_out,
                                         const float* __restrict__ inj,
                                         uint32_t hc, uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const uint32_t s = blockIdx.y, r = blockIdx.z;
    const float wgt = 2.0f * pd_q4x_sig(inj[(size_t)r * hc + s] / (float)hc);
    const size_t i = (size_t)r * hc * hidden + (size_t)s * hidden + d;
    if constexpr (std::is_same<HT, float>::value) {
        h[i] += block_out[(size_t)r * hidden + d] * wgt;
    } else {
        PdH<HT>::st(h, i, PdH<HT>::ld(h, i) + block_out[(size_t)r * hidden + d] * wgt);
    }
}

PD_EXPORT
int pd_q4x_hc_combine(void* h, const void* block_out, const void* inj,
                      uint32_t rows, uint32_t hc, uint32_t hidden, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    dim3 grid((hidden + 255) / 256, hc, rows);
    pd_q4x_hc_combine_kernel<float><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float*)h, (const float*)block_out, (const float*)inj, hc, hidden);
    return pd_launch_status();
}

// slot 1064: the same over an f16 hc state
PD_EXPORT
int pd_q4x_hc_combine_h16(void* h, const void* block_out, const void* inj,
                          uint32_t rows, uint32_t hc, uint32_t hidden, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    dim3 grid((hidden + 255) / 256, hc, rows);
    pd_q4x_hc_combine_kernel<__half><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (__half*)h, (const float*)block_out, (const float*)inj, hc, hidden);
    return pd_launch_status();
}

// slot 1065: x [rows][hidden] f32 into every stream of an f16 hc state
// [rows][hc][hidden] (the embedding's broadcast at a walk's start).
__global__ void pd_q4x_hc_bcast_h16_kernel(const float* __restrict__ x, __half* __restrict__ h,
                                           uint32_t hc, uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const uint32_t r = blockIdx.y;
    const float v = x[(size_t)r * hidden + d];
    for (uint32_t s = 0; s < hc; ++s) PdH<__half>::st(h, ((size_t)r * hc + s) * hidden + d, v);
}

PD_EXPORT
int pd_q4x_hc_bcast_h16(const void* x, void* h, uint32_t rows, uint32_t hc, uint32_t hidden,
                        void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    pd_q4x_hc_bcast_h16_kernel<<<dim3((hidden + 255) / 256, rows), 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (__half*)h, hc, hidden);
    return pd_launch_status();
}

// slot 1066: h[i] += x[i], f32 x into an f16 hc state (the PLE layer's adds)
__global__ void pd_q4x_hc_add_h16_kernel(__half* __restrict__ h, const float* __restrict__ x,
                                         size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    PdH<__half>::st(h, i, PdH<__half>::ld(h, i) + x[i]);
}

PD_EXPORT
int pd_q4x_hc_add_h16(void* h, const void* x, uint64_t n, void* stream) {
    if (n == 0) return 0;
    pd_q4x_hc_add_h16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (__half*)h, (const float*)x, (size_t)n);
    return pd_launch_status();
}

// slot 1072: n values of an f16 hc state widened into f32 (the MTP head's
// seed rows out of a prompt walk; exact)
__global__ void pd_q4x_hc_widen_h16_kernel(const __half* __restrict__ h, float* __restrict__ out,
                                           size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(h[i]);
}

PD_EXPORT
int pd_q4x_hc_widen_h16(const void* h, void* out, uint64_t n, void* stream) {
    if (n == 0) return 0;
    pd_q4x_hc_widen_h16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)h, (float*)out, (size_t)n);
    return pd_launch_status();
}

// m = silu(m * inv) in place - the low-rank mix's activation, where the
// hyper-connection divides by hc before the nonlinearity. On GB10 a
// programmatic dependent that waits for its producer and releases nothing
// early, like pd_mul_sigmoid: a decode chain kernel launched plainly paid
// ~2 us of idle die before it there (abi.cuh, the launches elected on GB10).
__global__ void pd_q4x_scale_silu_kernel(float* __restrict__ m, uint32_t n, float inv) {
    PD_PDL_WAIT_GB10();  // on GB10 a programmatic dependent: full predecessor completion
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = m[i] * inv;
    m[i] = s * pd_q4x_sig(s);
}

PD_EXPORT
int pd_q4x_scale_silu(void* m, uint32_t n, float inv, void* stream) {
    if (n == 0) return 0;
    pd_pdl_go_gb10(pd_q4x_scale_silu_kernel, dim3((n + 255) / 256), dim3(256), 0u,
                   (cudaStream_t)stream, (float*)m, n, inv);
    return pd_launch_status();
}

// ------------------------------------------------------------------ PLE gate

// gv[s,:] = sigmoid( signed_sqrt( (K_s·Q_s) / sqrt(hidden) ) ) * V
// with K/Q already group-normalized by the caller (pd_q4x_group_norm_1p).
// grid.x = hc, grid.y = rows; block must be 256.
__global__ void pd_q4x_ple_gate_kernel(const float* __restrict__ kn,
                                       const float* __restrict__ qn,
                                       const float* __restrict__ value,
                                       float* __restrict__ gv,
                                       uint32_t hc, uint32_t hidden) {
    __shared__ float sred[256];
    __shared__ float s_gate;
    const uint32_t s = blockIdx.x, r = blockIdx.y;
    const size_t base = (size_t)r * hc * hidden + (size_t)s * hidden;

    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        acc += kn[base + i] * qn[base + i];
    }
    sred[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) sred[threadIdx.x] += sred[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float raw = sred[0] / sqrtf((float)hidden);
        // signed_sqrt(x) = sign(x)*sqrt(max(|x|, 1e-6)) - copysignf matches the
        // reference's signum on -0.0 (both hand back the negative branch).
        s_gate = pd_q4x_sig(copysignf(sqrtf(fmaxf(fabsf(raw), 1e-6f)), raw));
    }
    __syncthreads();
    const float g = s_gate;
    const float* vb = value + (size_t)r * hidden;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        gv[base + i] = g * vb[i];
    }
}

PD_EXPORT
int pd_q4x_ple_gate(const void* kn, const void* qn, const void* value, void* gv,
                    uint32_t rows, uint32_t hc, uint32_t hidden, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    dim3 grid(hc, rows);
    pd_q4x_ple_gate_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const float*)kn, (const float*)qn, (const float*)value, (float*)gv, hc, hidden);
    return pd_launch_status();
}

// -------------------------------------------------------- dilated causal conv

// Depthwise causal conv1d + silu over a token sequence with DILATION, fresh
// state (positions before the start read zero): the PLE walk's k=4/dilation=3
// nine-token ring. `src` and `out` must be distinct (every output row reads
// earlier rows). w is [dim, k]. grid.x = ceil(dim/256), grid.y = n_tokens.
__global__ void pd_q4x_conv_dil_kernel(const float* __restrict__ src,
                                       const float* __restrict__ w,
                                       float* __restrict__ out,
                                       uint32_t dim, uint32_t k, uint32_t dil) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const uint32_t t = blockIdx.y;
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t back = (k - 1 - j) * dil;
        if (t >= back) acc += w[(size_t)d * k + j] * src[(size_t)(t - back) * dim + d];
    }
    out[(size_t)t * dim + d] = acc * pd_q4x_sig(acc);
}

PD_EXPORT
int pd_q4x_conv_dil(const void* src, const void* w, void* out,
                    uint32_t n_tokens, uint32_t dim, uint32_t k, uint32_t dil,
                    void* stream) {
    if (n_tokens == 0 || dim == 0 || k == 0) return 0;
    dim3 grid((dim + 255) / 256, n_tokens);
    pd_q4x_conv_dil_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const float*)src, (const float*)w, (float*)out, dim, k, dil);
    return pd_launch_status();
}

// One-token twin of the above off a carried window. `win` holds the last
// W = (k-1)*dil pre-conv rows OLDEST-FIRST ([W, dim]); back-offset b reads
// win[W-b] for b > 0 and `x` for b == 0. The window is advanced by the caller
// (a device-to-device row shift), so this kernel is graph-safe and stateless.
__global__ void pd_q4x_conv_dil_step_kernel(const float* __restrict__ x,
                                            const float* __restrict__ win,
                                            const float* __restrict__ w,
                                            float* __restrict__ out,
                                            uint32_t dim, uint32_t k, uint32_t dil,
                                            uint32_t wrows) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t back = (k - 1 - j) * dil;
        const float v = (back == 0) ? x[d] : win[(size_t)(wrows - back) * dim + d];
        acc += w[(size_t)d * k + j] * v;
    }
    out[d] = acc * pd_q4x_sig(acc);
}

// Per-SLOT twin: `rows` sequences, each against its own dilated window.
// Same expression and order as the single-row form.
__global__ void pd_q4x_conv_dil_step_slots_kernel(const float* __restrict__ x,
                                                  const float* __restrict__ win,
                                                  const float* __restrict__ w,
                                                  float* __restrict__ out,
                                                  const uint32_t* __restrict__ slots,
                                                  uint32_t dim, uint32_t k,
                                                  uint32_t dil, uint32_t wrows) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const uint32_t r = blockIdx.y;
    const uint32_t sl = slots ? slots[r] : r;
    const float* wrow = win + (size_t)sl * wrows * dim;
    const float* xrow = x + (size_t)r * dim;
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t back = (k - 1 - j) * dil;
        const float v = (back == 0) ? xrow[d] : wrow[(size_t)(wrows - back) * dim + d];
        acc += w[(size_t)d * k + j] * v;
    }
    out[(size_t)r * dim + d] = acc * pd_q4x_sig(acc);
}

PD_EXPORT
int pd_q4x_conv_dil_step_slots(const void* x, const void* win, const void* w,
                               void* out, const void* slots, uint32_t dim,
                               uint32_t k, uint32_t dil, uint32_t rows,
                               void* stream) {
    if (dim == 0 || k == 0 || rows == 0) return 0;
    const uint32_t wrows = (k - 1) * dil;
    dim3 grid((dim + 255) / 256, rows);
    pd_q4x_conv_dil_step_slots_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const float*)win, (const float*)w, (float*)out,
        (const uint32_t*)slots, dim, k, dil, wrows);
    return pd_launch_status();
}

// RING twin of the per-slot step (slot 533): the window is a ring indexed by
// the row's POSITION, and the append rides the same kernel.
//
// The shifted form costs 3 launches per ROW per tick - at c32 that is 96
// dependent copies moving 10.5 MB through one shared scratch row, and because
// the offsets are computed on the host from the slot set, the captured decode
// graph is only valid for the slot set it was taken against (any hole in the
// occupied prefix drops the tick to an eager walk).
//
// Ring invariant: the pre-conv row for token position q lives at physical row
// `q % wrows`, so logical row i (0 = oldest) of a request at position p is
// physical `(p + i) % wrows`. That holds for the prefill seed and every decode
// step with no per-slot head state - the position is already staged in d_pos,
// so nothing host-side enters the launch and one capture serves every slot set.
//
// The only window element a thread writes is logical 0 (the row being
// evicted), which is also the only one it could still need: it is read into a
// register before the store, and column `d` is private to this thread, so the
// fusion needs no barrier.
__global__ void pd_q4x_conv_dil_step_ring_kernel(const float* __restrict__ x,
                                                 float* __restrict__ win,
                                                 const float* __restrict__ w,
                                                 float* __restrict__ out,
                                                 const uint32_t* __restrict__ slots,
                                                 const uint32_t* __restrict__ pos,
                                                 uint32_t dim, uint32_t k,
                                                 uint32_t dil, uint32_t wrows) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const uint32_t r = blockIdx.y;
    const uint32_t sl = slots ? slots[r] : r;
    const uint32_t p = pos[r];
    float* wrow = win + (size_t)sl * wrows * dim;
    const float* xrow = x + (size_t)r * dim;
    const float xv = xrow[d];
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t back = (k - 1 - j) * dil;
        float v;
        if (back == 0) {
            v = xv;
        } else {
            const uint32_t phys = (p + (wrows - back)) % wrows;
            v = wrow[(size_t)phys * dim + d];
        }
        acc += w[(size_t)d * k + j] * v;
    }
    out[(size_t)r * dim + d] = acc * pd_q4x_sig(acc);
    // evict the oldest row and append this token's, in one store
    wrow[(size_t)(p % wrows) * dim + d] = xv;
}

PD_EXPORT
int pd_q4x_conv_dil_step_ring(const void* x, void* win, const void* w,
                              void* out, const void* slots, const void* pos,
                              uint32_t dim, uint32_t k, uint32_t dil,
                              uint32_t rows, void* stream) {
    if (dim == 0 || k == 0 || rows == 0) return 0;
    const uint32_t wrows = (k - 1) * dil;
    dim3 grid((dim + 255) / 256, rows);
    pd_q4x_conv_dil_step_ring_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (float*)win, (const float*)w, (float*)out,
        (const uint32_t*)slots, (const uint32_t*)pos, dim, k, dil, wrows);
    return pd_launch_status();
}

PD_EXPORT
int pd_q4x_conv_dil_step(const void* x, const void* win, const void* w, void* out,
                         uint32_t dim, uint32_t k, uint32_t dil, void* stream) {
    if (dim == 0 || k == 0) return 0;
    const uint32_t wrows = (k - 1) * dil;
    pd_q4x_conv_dil_step_kernel<<<(dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const float*)win, (const float*)w, (float*)out, dim, k, dil, wrows);
    return pd_launch_status();
}

// ------------------------------------------- the PLE layer of a prompt walk
//
// The layer over the f16 state in two passes (slots 1232 and 1233), and a third
// for the rows of the conv's source that a later walk reads (1234). What it
// adds is gv[r,s,:] = g * V[r,:] and the conv of gv over its own RMS: both are V
// times a number a (row, stream), so neither is a plane. The first pass leaves
// those numbers, g and c = g / rms(gv), off one read of the state and of the
// keys; the second adds gv and the conv in one read and one write of it, where
// three norms, the gate, the conv and two adds went through f32 planes of the
// state's shape.

// g[r,s] = sig(ssqrt(K^ . Q^ / sqrt(hidden))), K^ and Q^ the group-normalized
// keys and state, as pd_q4x_ple_gate_kernel's; c[r,s] = g / sqrt(g^2 mean(V^2)
// + eps). A warp a (row, stream), four channels a lane; hidden % 4 == 0.
__global__ void pd_q4x_ple_weigh_kernel(
    const __half* __restrict__ key, const __half* __restrict__ h, const __half* __restrict__ value,
    const float* __restrict__ norm_key, const float* __restrict__ norm_query, float* __restrict__ g,
    float* __restrict__ c, uint32_t rows, uint32_t hc, uint32_t hidden, float eps) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pair = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t r = pair / hc, s = pair % hc;
    if (r >= rows) return;
    const __half* const kp = key + (size_t)pair * hidden;
    const __half* const hp = h + (size_t)pair * hidden;
    const __half* const vp = value + (size_t)r * hidden;
    const float* const wk = norm_key + (size_t)s * hidden;
    const float* const wq = norm_query + (size_t)s * hidden;
    float kk = 0.0f, qq = 0.0f, kq = 0.0f, vv = 0.0f;
    for (uint32_t i = lane * 4u; i < hidden; i += 128u) {
        const float4 k = PdH<__half>::ld4(kp, i), q = PdH<__half>::ld4(hp, i);
        const float4 v = PdH<__half>::ld4(vp, i);
        const float4 a = PdH<float>::ld4(wk, i), b = PdH<float>::ld4(wq, i);
        kk += k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
        qq += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        vv += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        kq += (k.x + k.x * a.x) * (q.x + q.x * b.x) + (k.y + k.y * a.y) * (q.y + q.y * b.y) +
              (k.z + k.z * a.z) * (q.z + q.z * b.z) + (k.w + k.w * a.w) * (q.w + q.w * b.w);
    }
    for (uint32_t d = 16u; d > 0u; d >>= 1) {
        kk += __shfl_down_sync(0xffffffffu, kk, d);
        qq += __shfl_down_sync(0xffffffffu, qq, d);
        vv += __shfl_down_sync(0xffffffffu, vv, d);
        kq += __shfl_down_sync(0xffffffffu, kq, d);
    }
    if (lane != 0u) return;
    const float n = (float)hidden;
    const float raw = kq / (sqrtf(kk / n + eps) * sqrtf(qq / n + eps)) / sqrtf(n);
    const float gate = pd_q4x_sig(copysignf(sqrtf(fmaxf(fabsf(raw), 1e-6f)), raw));
    g[pair] = gate;
    c[pair] = gate / sqrtf(gate * gate * (vv / n) + eps);
}

// slot 1232
PD_EXPORT
int pd_q4x_ple_weigh(const void* key, const void* h, const void* value, const void* norm_key,
                     const void* norm_query, void* g, void* c, uint32_t rows, uint32_t hc,
                     uint32_t hidden, float eps, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    if (hidden & 3u) return -1;
    pd_q4x_ple_weigh_kernel<<<(rows * hc + 7u) / 8u, 256, 0, (cudaStream_t)stream>>>(
        (const __half*)key, (const __half*)h, (const __half*)value, (const float*)norm_key,
        (const float*)norm_query, (float*)g, (float*)c, rows, hc, hidden, eps);
    return pd_launch_status();
}

// One sequence's rows: h[t,s,:] += gv + silu(the dilated causal conv of P),
// P[t,s,d] = c[t,s] V[t,d] (1 + norm_conv[s,d]) its source, w [hc * hidden][4].
// `prev`: the 3 * dil rows of P before the first, in order, f32; null: zeros.
// The taps add up in their order, each over P's value as pd_q4x_ple_source
// spells it, so a row sums the same numbers whether the walk holds the rows
// behind it or the window does. A block is a stream's channels, eight a
// thread, by 16 rows: what the weights weigh stays in registers from row to
// row.
__global__ void pd_q4x_ple_add_kernel(__half* __restrict__ h, const __half* __restrict__ value,
                                      const float* __restrict__ g, const float* __restrict__ c,
                                      const float* __restrict__ w,
                                      const float* __restrict__ norm_conv,
                                      const float* __restrict__ prev, uint32_t rows, uint32_t hc,
                                      uint32_t hidden, uint32_t dil) {
    constexpr uint32_t K = 4u, T = 16u, C = 8u;
    const uint32_t across = (hidden + C * blockDim.x - 1u) / (C * blockDim.x);
    const uint32_t s = blockIdx.x / across;
    const uint32_t d = ((blockIdx.x % across) * blockDim.x + threadIdx.x) * C;
    if (d >= hidden) return;
    const size_t hw = (size_t)hc * hidden, at = (size_t)s * hidden + d;
    float4 tap[C];
    float nc[C];
    #pragma unroll
    for (uint32_t i = 0; i < C; ++i) {
        tap[i] = reinterpret_cast<const float4*>(w)[at + i];
        nc[i] = 1.0f + norm_conv[at + i];
    }
    const uint32_t t1 = min((blockIdx.y + 1u) * T, rows);
    for (uint32_t t = blockIdx.y * T; t < t1; ++t) {
        float v[C], y[C] = {};  // V at t; the conv's sum
        #pragma unroll
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t back = (K - 1u - j) * dil;
            if (t >= back) {
                const float cj = c[(size_t)(t - back) * hc + s];
                const uint4 u =
                    *reinterpret_cast<const uint4*>(value + (size_t)(t - back) * hidden + d);
                #pragma unroll
                for (uint32_t i = 0; i < C; ++i) {
                    v[i] = __half2float(reinterpret_cast<const __half*>(&u)[i]);
                    const float p = cj * v[i] * nc[i];
                    y[i] += (&tap[i].x)[j] * p;
                }
            } else if (prev != nullptr) {
                const float4* const p =
                    reinterpret_cast<const float4*>(prev + ((K - 1u) * dil + t - back) * hw + at);
                const float4 a = p[0], b = p[1];
                #pragma unroll
                for (uint32_t i = 0; i < C; ++i)
                    y[i] += (&tap[i].x)[j] * (i < 4u ? (&a.x)[i] : (&b.x)[i - 4u]);
            }
        }
        const float gt = g[(size_t)t * hc + s];
        __half* const hp = h + (size_t)t * hw + at;
        uint4 x = *reinterpret_cast<const uint4*>(hp);
        #pragma unroll
        for (uint32_t i = 0; i < C; ++i) {
            __half& xi = reinterpret_cast<__half*>(&x)[i];
            xi = __float2half_rn(
                pd_q4x_sat16(__half2float(xi) + gt * v[i] + y[i] * pd_q4x_sig_approx(y[i])));
        }
        *reinterpret_cast<uint4*>(hp) = x;
    }
}

// slot 1233: -1 for another kernel size than 4, or channels no eights
PD_EXPORT
int pd_q4x_ple_add(void* h, const void* value, const void* g, const void* c, const void* w,
                   const void* norm_conv, const void* prev, uint32_t rows, uint32_t hc,
                   uint32_t hidden, uint32_t k, uint32_t dil, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    if (k != 4u || (hidden & 7u) != 0u) return -1;
    pd_q4x_ple_add_kernel<<<dim3((hidden + 2047u) / 2048u * hc, (rows + 15u) / 16u), 256, 0,
                            (cudaStream_t)stream>>>(
        (__half*)h, (const __half*)value, (const float*)g, (const float*)c, (const float*)w,
        (const float*)norm_conv, (const float*)prev, rows, hc, hidden, dil);
    return pd_launch_status();
}

// slot 1234: rows of P in f32, as the window behind a walk and the checkpoints
// inside it keep them
__global__ void pd_q4x_ple_source_kernel(const __half* __restrict__ value,
                                         const float* __restrict__ c,
                                         const float* __restrict__ norm_conv,
                                         float* __restrict__ out, uint32_t hc, uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= hidden) return;
    const float v = __half2float(value[(size_t)r * hidden + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        const size_t at = (size_t)s * hidden + d;
        out[(size_t)r * hc * hidden + at] = c[(size_t)r * hc + s] * v * (1.0f + norm_conv[at]);
    }
}

PD_EXPORT
int pd_q4x_ple_source(const void* value, const void* c, const void* norm_conv, void* out,
                      uint32_t rows, uint32_t hc, uint32_t hidden, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    pd_q4x_ple_source_kernel<<<dim3((hidden + 255u) / 256u, rows), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)value, (const float*)c, (const float*)norm_conv, (float*)out, hc, hidden);
    return pd_launch_status();
}

// -------------------------------------------------------------- GDN mixer bits

// GDN output gated norm: per head_dim group, `y = w · rms_norm(x) · sigmoid(z)`
// - PLAIN w (not the 1+w form) and a SIGMOID gate. The pack's existing
// pd_gated_rmsnorm is the qwen3.5 shape (deltanet/core.cuh:883): same norm,
// but a SILU gate - feeding this family through it would multiply by
// z*sigmoid(z) and be silently wrong, so this is its own kernel.
// grid = rows (tokens * v_heads), block must be d (power of two).
__global__ void pd_q4x_gdn_gated_norm_kernel(const float* __restrict__ x,
                                             const float* __restrict__ z,
                                             const float* __restrict__ w,
                                             float* __restrict__ out,
                                             __nv_bfloat16* __restrict__ out16,
                                             uint32_t d, float eps) {
    extern __shared__ float pd_q4x_gn_sh[];
    const uint32_t r = blockIdx.x, j = threadIdx.x;
    const size_t off = (size_t)r * d;
    const float xj = x[off + j];
    pd_q4x_gn_sh[j] = xj * xj;
    __syncthreads();
    for (uint32_t s = d >> 1; s > 0; s >>= 1) {
        if (j < s) pd_q4x_gn_sh[j] += pd_q4x_gn_sh[j + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(pd_q4x_gn_sh[0] / (float)d + eps);
    const float o = w[j] * (xj * inv) * pd_q4x_sig(z[off + j]);
    out[off + j] = o;
    // bf16 mirror for the slot-547 TGV feed (see gemv_silu note)
    if (out16) out16[off + j] = __float2bfloat16(o);
}

PD_EXPORT
int pd_q4x_gdn_gated_norm(const void* x, const void* z, const void* w, void* out,
                          void* out16, uint32_t n_rows, uint32_t d, float eps,
                          void* stream) {
    if (n_rows == 0 || d == 0) return 0;
    if ((d & (d - 1)) != 0 || d > 1024) return cudaErrorInvalidValue;
    pd_q4x_gdn_gated_norm_kernel<<<n_rows, d, d * sizeof(float), (cudaStream_t)stream>>>(
        (const float*)x, (const float*)z, (const float*)w, (float*)out,
        (__nv_bfloat16*)out16, d, eps);
    return pd_launch_status();
}

// The per-32 int8 record pd_quantize_q8_mmq writes, for one thread's value
// inside a warp that holds one 32-value block: the same max (exact in any
// order), scale, reciprocal and rounding - so a pass that ends in this emits
// the bytes quantizing its f32 output afterwards would have. `blk` is the
// row's 144 B record of the 128-chunk, `j` the value's index in it.
__device__ __forceinline__ void pd_q4x_q8mmq_store1(uint8_t* __restrict__ blk, float v, uint32_t j) {
    float a = fabsf(v);
    #pragma unroll
    for (uint32_t m = 16; m > 0; m >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    const float scl = a * (1.0f / 127.0f);
    const float inv = scl > 0.0f ? 1.0f / scl : 0.0f;
    const int qi = __float2int_rn(v * inv);
    blk[16u + j] = (uint8_t)(char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    if ((j & 31u) == 0u) ((float*)blk)[j >> 5] = scl;
}

// slot 1075: pd_q4x_gdn_gated_norm straight into the out projection's mmq
// rows - each (token, value head) row of d = 128 IS one 128-chunk of the
// [tokens][hv * 128] activation, so the norm's block quantizes its own chunk
// and the f32 plane never lands (it was written, then read back by the
// quantize). The norm and the gate are pd_q4x_gdn_gated_norm's expressions;
// rows past n_tok zero-fill (the quantize's padded columns). grid = (hv,
// tokens padded to 128), block 128.
__global__ void pd_q4x_gdn_gated_norm_q8mmq_kernel(const float* __restrict__ x,
                                                   const float* __restrict__ z,
                                                   const float* __restrict__ w,
                                                   uint8_t* __restrict__ yq,
                                                   uint32_t n_tok, uint32_t hv, float eps) {
    constexpr uint32_t d = 128u;
    __shared__ float sh[d];
    const uint32_t hd = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    uint8_t* blk = yq + ((size_t)hd * gridDim.y + t) * 144u;
    if (t >= n_tok) {
        blk[16u + j] = 0u;
        if (j < 4u) ((float*)blk)[j] = 0.0f;
        return;
    }
    const size_t off = ((size_t)t * hv + hd) * d;
    const float xj = x[off + j];
    sh[j] = xj * xj;
    __syncthreads();
    for (uint32_t s = d >> 1; s > 0; s >>= 1) {
        if (j < s) sh[j] += sh[j + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sh[0] / (float)d + eps);
    const float o = w[j] * (xj * inv) * pd_q4x_sig(z[off + j]);
    pd_q4x_q8mmq_store1(blk, o, j);
}

PD_EXPORT
int pd_q4x_gdn_gated_norm_q8mmq(const void* x, const void* z, const void* w, void* yq,
                                uint32_t n_tok, uint32_t hv, uint32_t d, float eps, void* stream) {
    if (n_tok == 0 || hv == 0) return 0;
    if (d != 128u) return cudaErrorInvalidValue;
    const dim3 grid(hv, (n_tok + 127u) & ~127u);
    pd_q4x_gdn_gated_norm_q8mmq_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const float*)z, (const float*)w, (uint8_t*)yq, n_tok, hv, eps);
    return pd_launch_status();
}

// slot 1076: the attention output's sigmoid gate (pd_mul_sigmoid's
// expression) straight into the o projection's mmq rows - pd_quantize_q8_mmq
// over x * sigmoid(gate), without the gated plane's store and re-read. grid =
// (in_dim / 128, rows padded to 128), block 32 (4 values a lane).
__global__ void pd_q4x_mul_sigmoid_q8mmq_kernel(const float* __restrict__ x,
                                                const float* __restrict__ gate,
                                                uint8_t* __restrict__ yq,
                                                uint32_t in_dim, uint32_t batch) {
    const uint32_t chunk = blockIdx.x, col = blockIdx.y, lane = threadIdx.x;
    uint8_t* blk = yq + ((size_t)chunk * gridDim.y + col) * 144u;
    const uint32_t k0 = chunk * 128u + lane * 4u;
    float v[4] = {};
    if (col < batch) {
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j)
            if (k0 + j < in_dim) {
                const size_t i = (size_t)col * in_dim + k0 + j;
                v[j] = x[i] * (1.0f / (1.0f + expf(-gate[i])));
            }
    }
    float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (uint32_t s = 4; s > 0; s >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, s));
    const float scl = a * (1.0f / 127.0f);
    const float inv = scl > 0.0f ? 1.0f / scl : 0.0f;
    char4 q;
    int qi;
    qi = __float2int_rn(v[0] * inv); q.x = (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    qi = __float2int_rn(v[1] * inv); q.y = (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    qi = __float2int_rn(v[2] * inv); q.z = (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    qi = __float2int_rn(v[3] * inv); q.w = (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    ((char4*)(blk + 16u))[lane] = q;
    if ((lane & 7u) == 0u) ((float*)blk)[lane >> 3] = scl;
}

PD_EXPORT
int pd_q4x_mul_sigmoid_q8mmq(const void* x, const void* gate, void* yq, uint32_t in_dim,
                             uint32_t batch, void* stream) {
    if (in_dim == 0 || batch == 0) return 0;
    const dim3 grid((in_dim + 127u) / 128u, (batch + 127u) & ~127u);
    pd_q4x_mul_sigmoid_q8mmq_kernel<<<grid, 32, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const float*)gate, (uint8_t*)yq, in_dim, batch);
    return pd_launch_status();
}

// Split the GDN conv output [rows, 2*hk*kd + hv*vd] into q, k (widened from
// hk key heads to hv value heads) and v, RAW - pd_gated_delta_recurrent does
// the L2 norm and the 1/sqrt(D) scale itself (deltanet/core.cuh:217-230).
//
// The widening is REPEAT_INTERLEAVE - key head `vh / (hv/hk)` serves value
// head `vh` (modeling_qwen3_5.py:504). The pack's own split kernels use
// `hk = vh % n_k_heads` (deltanet/core.cuh:317), which is the GGUF lane's
// load-permuted head order; raw safetensors planes need this map instead, and
// no permutation of the key heads can convert one into the other.
// grid.x = v_heads, grid.y = rows. TILED = the GGUF lane's head order
// (llama.cpp's converter tiles the value heads: key head `vh % hk` serves
// value head `vh`), INTERLEAVE = raw safetensors planes.
template <bool TILED>
__global__ void pd_q4x_gdn_split_widen_kernel(const float* __restrict__ conv,
                                              float* __restrict__ q,
                                              float* __restrict__ k,
                                              float* __restrict__ v,
                                              uint32_t hk, uint32_t hv,
                                              uint32_t kd, uint32_t vd) {
    PD_PDL_WAIT_GB10();  // on GB10 a programmatic dependent: full predecessor completion
    const uint32_t vh = blockIdx.x, r = blockIdx.y;
    const uint32_t kdim = hk * kd;
    // the conv's output: where the kernel is a dependent, read only through
    // the laundered pointer (abi.cuh)
    const float* row = PD_PDL_AFTER_GB10(conv) + (size_t)r * (2u * kdim + hv * vd);
    const uint32_t kh = TILED ? (vh % hk) : (vh / (hv / hk));
    const size_t qo = ((size_t)r * hv + vh) * kd;
    for (uint32_t i = threadIdx.x; i < kd; i += blockDim.x) {
        q[qo + i] = row[(size_t)kh * kd + i];
        k[qo + i] = row[(size_t)kdim + (size_t)kh * kd + i];
    }
    const size_t vo = ((size_t)r * hv + vh) * vd;
    for (uint32_t i = threadIdx.x; i < vd; i += blockDim.x) {
        v[vo + i] = row[(size_t)2 * kdim + (size_t)vh * vd + i];
    }
}

PD_EXPORT
int pd_q4x_gdn_split_widen(const void* conv, void* q, void* k, void* v,
                           uint32_t rows, uint32_t k_heads, uint32_t v_heads,
                           uint32_t k_dim, uint32_t v_dim, void* stream) {
    if (rows == 0 || v_heads == 0 || k_heads == 0) return 0;
    if (v_heads % k_heads != 0) return cudaErrorInvalidValue;
    dim3 grid(v_heads, rows);
    // on GB10 a programmatic dependent of the conv (plainly launched, the
    // die idled ~2 us before it every GDN layer of a decode walk there);
    // other dies launch it plainly, as before
    pd_pdl_go_gb10(pd_q4x_gdn_split_widen_kernel<false>, grid, dim3(256), 0u,
                   (cudaStream_t)stream, (const float*)conv, (float*)q, (float*)k, (float*)v,
                   k_heads, v_heads, k_dim, v_dim);
    return pd_launch_status();
}

// slot 579: the same split with the TILED head map (GGUF lane).
PD_EXPORT
int pd_q4x_gdn_split_widen_tiled(const void* conv, void* q, void* k, void* v,
                           uint32_t rows, uint32_t k_heads, uint32_t v_heads,
                           uint32_t k_dim, uint32_t v_dim, void* stream) {
    if (rows == 0 || v_heads == 0 || k_heads == 0) return 0;
    if (v_heads % k_heads != 0) return cudaErrorInvalidValue;
    dim3 grid(v_heads, rows);
    pd_pdl_go_gb10(pd_q4x_gdn_split_widen_kernel<true>, grid, dim3(256), 0u,
                   (cudaStream_t)stream, (const float*)conv, (float*)q, (float*)k, (float*)v,
                   k_heads, v_heads, k_dim, v_dim);
    return pd_launch_status();
}

// slot 1060: the GDN prefill input pass in one - the causal conv1d + SiLU
// over the walk's qkv rows, the split into q / k widened to the value heads
// and v, and the segment walk's per-(token, value head) record
// {exp(g), beta, rn_q / sqrt(D), rn_k} (slot 1061 walks off it). Bit for bit
// the chain it replaces - pd_causal_conv1d_silu (and, for a span that
// continues a sequence, its recompute of the first k-1 rows over
// [window ; rows]), pd_q4x_gdn_split_widen and the segment walk's prep pass:
// the same taps ascending into one `acc += w * x`, the same SiLU, the same
// 128-wide tree for both norms. The chain moved the qkv plane through
// three passes (conv out, the widened split, the prep's re-read of q / k);
// this reads it once and writes the walk's operands.
// A block owns one key head's q and k channels and the v channels of the
// value heads it serves (TILED: vh % hk == kh, the GGUF order; else
// vh / (hv / hk) == kh) over `per` rows, one after another, 128 threads
// (k_dim = v_dim = 128): a channel's last taps stay in registers, so a row is
// read once and not once a tap (RTX PRO 6000 Max-Q, 2048 rows, us against a
// block a row: 8 key heads 50 -> 32, 16 77 -> 42). `win`: the k-1 pre-conv rows before
// the span, oldest first, or null for a fresh one (zero left padding).
// slot 1077: slot 1060 over a RUNS walk's rows (`n_runs` > 0) - each run its
// own sequence: a row's taps read its run's rows and, before them, the run's
// slot window (`win` [slots][k-1][qkv row]) where `run_cont[r]` says the run
// continues a sequence, else the zero left padding. Bit for bit slot 1060
// over each run alone. Runs are contiguous and ascending from row 0.
#define PD_GDN_IN_TAPS 4u

template <bool TILED, uint32_t G>
__global__ __launch_bounds__(128) void pd_q4x_gdn_inpass_kernel(
    const float* __restrict__ qkv, const float* __restrict__ w, const float* __restrict__ win,
    const uint32_t* __restrict__ run_off, const uint32_t* __restrict__ run_slot,
    const uint32_t* __restrict__ run_cont, uint32_t n_runs, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ q, float* __restrict__ k,
    float* __restrict__ v, float* __restrict__ gp, uint32_t rows, uint32_t per, uint32_t hk, uint32_t hv) {
    constexpr uint32_t D = 128u, T = PD_GDN_IN_TAPS, C = 2u + G;   // channels a thread: q, k, G of v
    const uint32_t kh = blockIdx.x, j = threadIdx.x;
    const uint32_t kdim = hk * D;
    const size_t R = 2u * kdim + hv * D;
    // two rows' squares: a row's are read while the next one's are written
    __shared__ float sq[2][2][D];
    uint32_t ch[C], vh[G];
    ch[0] = kh * D + j;
    ch[1] = kdim + ch[0];
    #pragma unroll
    for (uint32_t m = 0; m < G; ++m) {
        vh[m] = TILED ? kh + m * hk : kh * G + m;
        ch[2u + m] = 2u * kdim + vh[m] * D + j;
    }
    float tap[C][T], x[C][T];   // x[.][i]: the row i - (T - 1) from the one under way
    #pragma unroll
    for (uint32_t c = 0; c < C; ++c)
        #pragma unroll
        for (uint32_t i = 0; i < T; ++i) tap[c][i] = w[(size_t)ch[c] * T + i];
    const uint32_t first = blockIdx.y * per, end = min(rows, first + per);
    uint32_t r = 0;
    for (uint32_t t = first; t < end; ++t) {
        uint32_t next = r;
        while (next + 1u < n_runs && run_off[next + 1u] <= t) ++next;
        if (t == first || next != r) {   // the rows before this one, out of its own run
            r = next;
            const uint32_t base = n_runs ? run_off[r] : 0u;
            const float* before = win;
            if (n_runs) before = run_cont[r] != 0u ? win + (size_t)run_slot[r] * (T - 1u) * R : nullptr;
            #pragma unroll
            for (uint32_t i = 0; i < T - 1u; ++i) {
                const int64_t at = (int64_t)(t - base) - (int64_t)(T - 1u) + (int64_t)i;
                const float* src = at >= 0 ? qkv + (size_t)(base + (uint32_t)at) * R
                                   : before != nullptr ? before + (size_t)(at + (int64_t)(T - 1u)) * R
                                                       : nullptr;
                #pragma unroll
                for (uint32_t c = 0; c < C; ++c) x[c][i] = src != nullptr ? src[ch[c]] : 0.0f;
            }
        }
        float o[C];
        #pragma unroll
        for (uint32_t c = 0; c < C; ++c) {
            x[c][T - 1u] = qkv[(size_t)t * R + ch[c]];
            // causal_conv1d_silu's expression (a zero row adds nothing to it)
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < T; ++i) acc = __fmaf_rn(tap[c][i], x[c][i], acc);
            o[c] = acc / (1.0f + expf(-acc));
            #pragma unroll
            for (uint32_t i = 0; i + 1u < T; ++i) x[c][i] = x[c][i + 1u];
        }
        auto& s = sq[t & 1u];
        s[0][j] = o[0] * o[0];
        s[1][j] = o[1] * o[1];
        __syncthreads();
        if (j < 32u) {   // the prep pass's tree: halves onto halves, the last five in a warp
            float n[2];
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                float a = (s[i][j] + s[i][j + 64u]) + (s[i][j + 32u] + s[i][j + 96u]);
                #pragma unroll
                for (uint32_t d = 16u; d > 0u; d >>= 1) a += __shfl_down_sync(0xffffffffu, a, d);
                n[i] = a;
            }
            if (j == 0u) {
                const float rq = rsqrtf(n[0] + 1e-6f) * rsqrtf((float)D);
                const float rk = rsqrtf(n[1] + 1e-6f);
                #pragma unroll
                for (uint32_t m = 0; m < G; ++m) {
                    const size_t th = (size_t)t * hv + vh[m];
                    *reinterpret_cast<float4*>(gp + th * 4u) = make_float4(expf(g[th]), beta[th], rq, rk);
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0; m < G; ++m) {
            const size_t th = (size_t)t * hv + vh[m];
            q[th * D + j] = o[0];
            k[th * D + j] = o[1];
            v[th * D + j] = o[2u + m];
        }
    }
}

template <uint32_t G>
static void pd_q4x_gdn_inpass_go(bool tiled, const void* qkv, const void* w, const void* win, const void* run_off,
                                 const void* run_slot, const void* run_cont, uint32_t n_runs, const void* g,
                                 const void* beta, void* q, void* k, void* v, void* gp, uint32_t rows, uint32_t hk,
                                 uint32_t hv, cudaStream_t st) {
    // few blocks run side by side whatever they hold: a long one only waits
    const uint32_t n = hk * rows, per = n >= 4096u ? 4u : n >= 512u ? 2u : 1u;
    const dim3 grid(hk, (rows + per - 1u) / per);
    (tiled ? pd_q4x_gdn_inpass_kernel<true, G> : pd_q4x_gdn_inpass_kernel<false, G>)<<<grid, 128, 0, st>>>(
        (const float*)qkv, (const float*)w, (const float*)win, (const uint32_t*)run_off, (const uint32_t*)run_slot,
        (const uint32_t*)run_cont, n_runs, (const float*)g, (const float*)beta, (float*)q, (float*)k, (float*)v,
        (float*)gp, rows, per, hk, hv);
}
// (value heads a key head serves: the family has 1, 2 and 4)
static int pd_q4x_gdn_inpass_any(const void* qkv, const void* w, const void* win, const void* run_off,
                                 const void* run_slot, const void* run_cont, uint32_t n_runs, const void* g,
                                 const void* beta, void* q, void* k, void* v, void* gp, uint32_t rows, uint32_t taps,
                                 uint32_t hk, uint32_t hv, uint32_t k_dim, uint32_t v_dim, uint32_t tiled,
                                 void* stream) {
    if (k_dim != 128u || v_dim != 128u || taps != PD_GDN_IN_TAPS || hk == 0 || hv % hk != 0) return -1;
    auto go = hv == hk ? pd_q4x_gdn_inpass_go<1u> : hv == 2u * hk ? pd_q4x_gdn_inpass_go<2u> : pd_q4x_gdn_inpass_go<4u>;
    if (hv / hk != 1u && hv / hk != 2u && hv / hk != 4u) return -1;
    go(tiled != 0u, qkv, w, win, run_off, run_slot, run_cont, n_runs, g, beta, q, k, v, gp, rows, hk, hv,
       (cudaStream_t)stream);
    return pd_launch_status();
}

PD_EXPORT
int pd_q4x_gdn_inpass(const void* qkv, const void* w, const void* win, const void* g,
                      const void* beta, void* q, void* k, void* v, void* gp, uint32_t rows,
                      uint32_t taps, uint32_t k_heads, uint32_t v_heads, uint32_t k_dim,
                      uint32_t v_dim, uint32_t tiled, void* stream) {
    if (rows == 0) return 0;
    return pd_q4x_gdn_inpass_any(qkv, w, win, nullptr, nullptr, nullptr, 0u, g, beta, q, k, v, gp, rows, taps,
                                 k_heads, v_heads, k_dim, v_dim, tiled, stream);
}

// slot 1077: see the kernel - `rows` the runs' total, `win` the slots' conv
// windows (may be null when no run continues).
PD_EXPORT
int pd_q4x_gdn_inpass_runs(const void* qkv, const void* w, const void* win, const void* run_off,
                           const void* run_slot, const void* run_cont, uint32_t n_runs,
                           const void* g, const void* beta, void* q, void* k, void* v, void* gp,
                           uint32_t rows, uint32_t taps, uint32_t k_heads, uint32_t v_heads,
                           uint32_t k_dim, uint32_t v_dim, uint32_t tiled, void* stream) {
    if (rows == 0 || n_runs == 0) return 0;
    return pd_q4x_gdn_inpass_any(qkv, w, win, run_off, run_slot, run_cont, n_runs, g, beta, q, k, v, gp, rows, taps,
                                 k_heads, v_heads, k_dim, v_dim, tiled, stream);
}

// ------------------------------------------------------- shared-expert fold

// y[r,:] += x[r,:] * sigmoid(s[r]) - the MoE shared expert's per-token scalar
// gate. `mul_sigmoid` is elementwise against a same-length gate plane; this one
// broadcasts one gate value across the row, which is what a scalar gate is.
// grid.x = ceil(n/256), grid.y = rows.
__global__ void pd_q4x_add_gated_row_kernel(float* __restrict__ y,
                                            const float* __restrict__ x,
                                            const float* __restrict__ s,
                                            uint32_t n) {
    PD_PDL_ARM();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t r = blockIdx.y;
    const size_t o = (size_t)r * n + i;
    y[o] += x[o] * pd_q4x_sig(s[r]);
}

PD_EXPORT
int pd_q4x_add_gated_row(void* y, const void* x, const void* s,
                         uint32_t rows, uint32_t n, void* stream) {
    if (rows == 0 || n == 0) return 0;
    dim3 grid((n + 255) / 256, rows);
    pd_pdl_go(pd_q4x_add_gated_row_kernel, grid, 256, 0, (cudaStream_t)stream, 
        (float*)y, (const float*)x, (const float*)s, n);
    return pd_launch_status();
}

// strided twin: gate for row r at s[r*rs] - the folded router plane's own
// [n, ne+1] layout. Same sigmoid on the same value.
__global__ void pd_q4x_add_gated_row_s_kernel(float* __restrict__ y,
                                              const float* __restrict__ x,
                                              const float* __restrict__ s,
                                              uint32_t rs, uint32_t n) {
    PD_PDL_ARM();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t r = blockIdx.y;
    const size_t o = (size_t)r * n + i;
    y[o] += x[o] * pd_q4x_sig(s[(size_t)r * rs]);
}

PD_EXPORT
int pd_q4x_add_gated_row_s(void* y, const void* x, const void* s, uint32_t rs,
                           uint32_t rows, uint32_t n, void* stream) {
    if (rows == 0 || n == 0) return 0;
    dim3 grid((n + 255) / 256, rows);
    pd_pdl_go(pd_q4x_add_gated_row_s_kernel, grid, 256, 0, (cudaStream_t)stream, 
        (float*)y, (const float*)x, (const float*)s, rs, n);
    return pd_launch_status();
}

// ---------------------------------------------------- combine + norm, fused

// The hyper-connection combine and the grouped (1+w) norm that always follows
// it, in one launch: `h[s,:] += block_out * 2*sigmoid(inj[s]/hc)`, then the
// normalized `(1+w)` image of the UPDATED h into `xn`.
//
// Every combine in this model is immediately followed by a norm of its own
// output - the next sub-block's mix, or the final mixer's - so the pair was
// 2 launches and two passes over the 4-stream state (write it, read it back).
// Fused it is one launch and one pass: the sum of squares is accumulated on
// the values as they are written. The caller skips the fusion for the one
// combine whose output is modified before the norm (a PLE layer adds to the
// state in between), which is the only ordering this kernel cannot see.
//
// grid = (hc, rows), block 256 (8 warps, matching wsum[8]). `norm_w` is the
// FOLLOWING norm's full-width weight; `inj` is already offset by the caller
// when the inject rides the tail of a folded low-rank output.
// slot 561: combine_norm with the DSL-lane MoE gather FUSED - instead of
// reading block_out = d_mix (a separate dslfork_combine kernel's output),
// pass 1 gathers directly from the dn gemm's C slab: sum_j topw[j]*s2d[e_j]*
// C_dn[e_j][0][i] (expert-outer, chunk height 256 = the dslfork exports' m,
// k = 10 picks). One block per (stream,row) is pure latency (see the plain
// launcher's note), so the 10 extra bf16 loads per element hide; the win is
// the retired combine launch + the d_mix round-trip.
__global__ __launch_bounds__(1024) void pd_q4x_combine_norm_moe_kernel(
        float* __restrict__ h, const __nv_bfloat16* __restrict__ cdn,
        const unsigned int* __restrict__ ids, const float* __restrict__ topw,
        const float* __restrict__ s2d, const float* __restrict__ shd,
        const float* __restrict__ sgate, const float* __restrict__ inj,
        const float* __restrict__ norm_w, float* __restrict__ xn,
        uint32_t hc, uint32_t hidden, float eps) {
    PD_PDL_ARM();
    __shared__ float wsum[32];
    __shared__ float s_inv;
    __shared__ float sw[10];
    __shared__ const __nv_bfloat162* sc2[10];
    const uint32_t s = blockIdx.x, r = blockIdx.y;
    const size_t base = (size_t)r * hc * hidden + (size_t)s * hidden;
    float* hb = h + base;
    float* ob = xn + base;
    const float* wb = norm_w + (size_t)s * hidden;
    const float* sb = shd + (size_t)r * hidden;
    const uint32_t tid = threadIdx.x, nth = blockDim.x;
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    if (tid < 10u) {
        const unsigned int e = ids[tid];
        sw[tid] = topw[tid] * s2d[e];
        sc2[tid] = reinterpret_cast<const __nv_bfloat162*>(
            cdn + (size_t)e * (256u * (size_t)hidden));
    }
    __syncthreads();
    const float wgt = 2.0f * pd_q4x_sig(inj[(size_t)r * hc + s] / (float)hc);
    // the shared expert's scalar gate, folded in here too: the plain lane
    // wrote it into d_mix with its own add_gated_row launch. Same order
    // (routed sum first, then the gated shared row) => bit-parity.
    const float sg = pd_q4x_sig(sgate[r]);
    const bool vec = (hidden & 3u) == 0;
    float acc = 0.0f;
    if (vec) {
        const uint32_t n4 = hidden >> 2;
        float4* h4 = reinterpret_cast<float4*>(hb);
        const float4* s4 = reinterpret_cast<const float4*>(sb);
        for (uint32_t i = tid; i < n4; i += nth) {
            float4 m4 = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int j = 0; j < 10; ++j) {
                const __nv_bfloat162 a = sc2[j][2u * i];
                const __nv_bfloat162 b = sc2[j][2u * i + 1u];
                const float2 af = __bfloat1622float2(a);
                const float2 bf = __bfloat1622float2(b);
                m4.x += sw[j] * af.x; m4.y += sw[j] * af.y;
                m4.z += sw[j] * bf.x; m4.w += sw[j] * bf.y;
            }
            const float4 sv = s4[i];
            m4.x = fmaf(sv.x, sg, m4.x); m4.y = fmaf(sv.y, sg, m4.y);
            m4.z = fmaf(sv.z, sg, m4.z); m4.w = fmaf(sv.w, sg, m4.w);
            float4 v = h4[i];
            v.x += m4.x * wgt; v.y += m4.y * wgt;
            v.z += m4.z * wgt; v.w += m4.w * wgt;
            h4[i] = v;
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (uint32_t i = tid; i < hidden; i += nth) {
            const __nv_bfloat16* const* sc1 =
                reinterpret_cast<const __nv_bfloat16* const*>(sc2);
            float mix = 0.0f;
            #pragma unroll
            for (int j = 0; j < 10; ++j) mix += sw[j] * (float)sc1[j][i];
            mix = fmaf(sb[i], sg, mix);
            const float v = hb[i] + mix * wgt;
            hb[i] = v;
            acc += v * v;
        }
    }
    for (uint32_t k = 16; k > 0; k >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, k);
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        const uint32_t nw = nth >> 5;
        for (uint32_t i = 0; i < nw; ++i) t += wsum[i];
        s_inv = 1.0f / sqrtf(t / (float)hidden + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    if (vec) {
        const uint32_t n4 = hidden >> 2;
        const float4* h4 = reinterpret_cast<const float4*>(hb);
        const float4* w4 = reinterpret_cast<const float4*>(wb);
        float4* o4 = reinterpret_cast<float4*>(ob);
        for (uint32_t i = tid; i < n4; i += nth) {
            const float4 v = h4[i];
            const float4 wv = w4[i];
            float4 o;
            o.x = v.x * inv + (v.x * inv) * wv.x;
            o.y = v.y * inv + (v.y * inv) * wv.y;
            o.z = v.z * inv + (v.z * inv) * wv.z;
            o.w = v.w * inv + (v.w * inv) * wv.w;
            o4[i] = o;
        }
    } else {
        for (uint32_t i = tid; i < hidden; i += nth) {
            const float t = hb[i] * inv;
            ob[i] = t + t * wb[i];
        }
    }
}

extern "C" int pd_q4x_combine_norm_moe(void* h, const void* cdn, const void* ids,
                                       const void* topw, const void* s2d,
                                       const void* shd, const void* sgate,
                                       const void* inj, const void* norm_w,
                                       void* xn, uint32_t rows, uint32_t hc,
                                       uint32_t hidden, float eps, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    dim3 grid(hc, rows);
    // same sizing as the plain launcher: one float4 per thread, capped 1024
    uint32_t nth = 256u;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        nth = ((n4 + 31u) / 32u) * 32u;
        if (nth > 1024u) nth = 1024u;
        if (nth < 64u) nth = 64u;
    } else {
        nth = ((hidden + 31u) / 32u) * 32u;
        if (nth > 1024u) nth = 1024u;
    }
    PD_DEV_STATIC(int, nth_env2, -1);
    if (nth_env2 < 0) {
        const char* e = getenv("PADDOCK_Q4X_CNM_THREADS");
        nth_env2 = (e && *e) ? atoi(e) : 0;
    }
    if (nth_env2 >= 32 && nth_env2 <= 1024) nth = (uint32_t)nth_env2;
    pd_pdl_go(pd_q4x_combine_norm_moe_kernel, grid, nth, 0, (cudaStream_t)stream,
        (float*)h, (const __nv_bfloat16*)cdn, (const unsigned int*)ids,
        (const float*)topw, (const float*)s2d, (const float*)shd,
        (const float*)sgate, (const float*)inj,
        (const float*)norm_w, (float*)xn, hc, hidden, eps);
    return pd_launch_status();
}

// NS (slot 606, with Q): the normalized state is not stored - `xn` receives the
// per-(row, stream) 1/rms instead ([rows][hc]), which the rebuild consumers
// (slots 607 / 608) turn back into every normalized value with this pass-2
// expression. The mmq rows are emitted from the value in hand as before.
// I (slot 609, with Q and NS): also the next mix's inject, off the values in
// hand - each thread dots its float4 against the four rows of `w_inj`
// ([4][hc * hidden] f32), the four accumulators reduce like the sum of
// squares (a warp butterfly, then the warps in shared) and thread 0 writes
// the (row, stream) partial ip[r][s][k]; pd_q4x_hc_inj_fold_kernel sums them
// over s. A re-association of the matvec's dot (a class change); it retires
// the inject's own read of the residual.
template <bool Q, bool NS = false, bool I = false, typename HT = float>
__global__ __launch_bounds__(1024) void pd_q4x_combine_norm_kernel(HT* __restrict__ h,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ inj,
                                           const float* __restrict__ norm_w,
                                           float* __restrict__ xn,
                                           uint32_t hc, uint32_t hidden, float eps,
                                           // bf16 MIRROR of xn written at the store:
                                           // its consumers otherwise cast it per call
                                           // (96 casts of [8, 10240] a tick at c8).
                                           __nv_bfloat16* __restrict__ xn16,
                                           // Q (slot 602): the next hyper-connection
                                           // down's mmq activations, group_rows-row
                                           // groups of n_chunks_row 128-chunks
                                           uint8_t* __restrict__ yq,
                                           uint32_t n_chunks_row, uint32_t group_rows,
                                           // I (slot 609): the next mix's inject weight
                                           // and the (row, stream, output) partials
                                           const float* __restrict__ w_inj,
                                           float* __restrict__ ip) {
    PD_PDL_ARM();
    // one slot a warp: the launchers run up to 1024 threads (32 warps) - the
    // hidden-2560 shape is 640 threads, 20 warps, which an 8-slot array
    // overran into the neighbouring shared bytes (same values either way)
    __shared__ float wsum[32];
    __shared__ float isum[I ? 32u : 1u][4];
    __shared__ float s_inv;
    const uint32_t s = blockIdx.x, r = blockIdx.y;
    const size_t base = (size_t)r * hc * hidden + (size_t)s * hidden;
    HT* hb = h + base;
    float* ob = xn + base;
    const float* bo = block_out + (size_t)r * hidden;
    const float* wb = norm_w + (size_t)s * hidden;
    const uint32_t tid = threadIdx.x, nth = blockDim.x;
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    const float wgt = 2.0f * pd_q4x_sig(inj[(size_t)r * hc + s] / (float)hc);
    const bool vec = (hidden & 3u) == 0;

    // pass 1: combine into h AND accumulate the sum of squares of what lands
    float acc = 0.0f;
    if (vec) {
        const uint32_t n4 = hidden >> 2;
        const float4* b4 = reinterpret_cast<const float4*>(bo);
        for (uint32_t i = tid; i < n4; i += nth) {
            float4 v = PdH<HT>::ld4(hb, (size_t)i * 4u);
            const float4 bv = b4[i];
            v.x += bv.x * wgt; v.y += bv.y * wgt;
            v.z += bv.z * wgt; v.w += bv.w * wgt;
            // the stored value (f16: rounded) is what the norm sees
            v = PdH<HT>::round4(v);
            PdH<HT>::st4(hb, (size_t)i * 4u, v);
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (uint32_t i = tid; i < hidden; i += nth) {
            const float v = PdH<HT>::round(PdH<HT>::ld(hb, i) + bo[i] * wgt);
            PdH<HT>::st(hb, i, v);
            acc += v * v;
        }
    }
    for (uint32_t k = 16; k > 0; k >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, k);
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        const uint32_t nw = nth >> 5;
        for (uint32_t i = 0; i < nw; ++i) t += wsum[i];
        s_inv = 1.0f / sqrtf(t / (float)hidden + eps);
        if (NS) xn[(size_t)r * hc + s] = s_inv;
    }
    __syncthreads();
    const float inv = s_inv;

    // pass 2: the (1+w) FMA image of the updated state
    if (vec) {
        const uint32_t n4 = hidden >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wb);
        float4* o4 = reinterpret_cast<float4*>(ob);
        __nv_bfloat162* m2 = (xn16 && !NS) ? reinterpret_cast<__nv_bfloat162*>(xn16 + base) : nullptr;
        float ia[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = tid; i < n4; i += nth) {
            const float4 v = PdH<HT>::ld4(hb, (size_t)i * 4u);
            const float4 wv = w4[i];
            float4 o;
            o.x = v.x * inv + (v.x * inv) * wv.x;
            o.y = v.y * inv + (v.y * inv) * wv.y;
            o.z = v.z * inv + (v.z * inv) * wv.z;
            o.w = v.w * inv + (v.w * inv) * wv.w;
            if (!NS) o4[i] = o;
            if (I) {
                #pragma unroll
                for (uint32_t k = 0; k < 4u; ++k) {
                    const float4 wi = *reinterpret_cast<const float4*>(
                        w_inj + (size_t)k * hc * hidden + (size_t)s * hidden + (size_t)i * 4u);
                    ia[k] += (wi.x * o.x + wi.y * o.y) + (wi.z * o.z + wi.w * o.w);
                }
            }
            if (m2) {
                m2[2u * i] = __floats2bfloat162_rn(o.x, o.y);
                m2[2u * i + 1u] = __floats2bfloat162_rn(o.z, o.w);
            }
            if (Q) {
                // mmq epilogue: this thread's float4 is lane `lane` of 128-chunk
                // `warp` of stream s (the launcher pins one float4 a thread), so
                // pd_quantize_q8_mmq's exact math on the value just stored to xn
                // gives the down the bytes quantizing xn afterwards would have
                float a = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
                #pragma unroll
                for (uint32_t sh = 4; sh > 0; sh >>= 1)
                    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, sh));
                const float scl = a * (1.0f / 127.0f);
                const float qinv = scl > 0.0f ? 1.0f / scl : 0.0f;
                char4 q;
                int qi;
                qi = __float2int_rn(o.x * qinv); q.x = (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
                qi = __float2int_rn(o.y * qinv); q.y = (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
                qi = __float2int_rn(o.z * qinv); q.z = (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
                qi = __float2int_rn(o.w * qinv); q.w = (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
                const uint32_t grp = r / group_rows;
                const size_t chunk = (size_t)grp * n_chunks_row + (size_t)s * (hidden >> 7) + warp;
                uint8_t* blk = yq + (chunk * group_rows + (r - grp * group_rows)) * 144u;
                ((char4*)(blk + 16u))[lane] = q;
                if ((lane & 7u) == 0u) ((float*)blk)[lane >> 3] = scl;
            }
        }
        if (I) {
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                float v = ia[k];
                for (uint32_t m = 16; m > 0; m >>= 1) v += __shfl_down_sync(0xffffffffu, v, m);
                if (lane == 0) isum[warp][k] = v;
            }
            __syncthreads();
            if (tid == 0) {
                const uint32_t nw = nth >> 5;
                #pragma unroll
                for (uint32_t k = 0; k < 4u; ++k) {
                    float t = 0.0f;
                    for (uint32_t wi = 0; wi < nw; ++wi) t += isum[wi][k];
                    ip[((size_t)r * hc + s) * 4u + k] = t;
                }
            }
        }
    } else {
        for (uint32_t i = tid; i < hidden; i += nth) {
            const float t = PdH<HT>::ld(hb, i) * inv;
            ob[i] = t + t * wb[i];
            if (xn16) xn16[base + i] = __float2bfloat16(ob[i]);
        }
    }
}

template <typename HT>
static int pd_q4x_combine_norm_go(void* h, const void* block_out, const void* inj,
                        const void* norm_w, void* xn, uint32_t rows,
                        uint32_t hc, uint32_t hidden, float eps, void* xn16,
                        void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    dim3 grid(hc, rows);
    // One block per (stream, row) is all the parallelism this op has - hc is 4,
    // so the grid is 4 blocks on a 148-SM die and the kernel is pure latency.
    // The only knob left is threads: at 256 each thread walks 2.5 float4s of a
    // 2560-wide stream with dependent loads. Size the block to the vector work
    // (one float4 per thread) so the walk is a single load, capped at 1024.
    uint32_t nth = 256u;
    if ((hidden & 3u) == 0u) {
        const uint32_t n4 = hidden >> 2;
        nth = ((n4 + 31u) / 32u) * 32u;
        if (nth > 1024u) nth = 1024u;
        if (nth < 64u) nth = 64u;
    }
    PD_DEV_STATIC(int, nth_env, -1);
    if (nth_env < 0) {
        const char* e = getenv("PADDOCK_Q4X_CN_THREADS");
        nth_env = (e && *e) ? atoi(e) : 0;
    }
    if (nth_env >= 32 && nth_env <= 1024) nth = (uint32_t)nth_env;
    pd_pdl_go(pd_q4x_combine_norm_kernel<false, false, false, HT>, grid, nth, 0, (cudaStream_t)stream, 
        (HT*)h, (const float*)block_out, (const float*)inj,
        (const float*)norm_w, (float*)xn, hc, hidden, eps,
        (__nv_bfloat16*)xn16, (uint8_t*)nullptr, 0u, 0u, (const float*)nullptr, (float*)nullptr);
    return pd_launch_status();
}

PD_EXPORT
int pd_q4x_combine_norm(void* h, const void* block_out, const void* inj,
                        const void* norm_w, void* xn, uint32_t rows,
                        uint32_t hc, uint32_t hidden, float eps, void* xn16,
                        void* stream) {
    return pd_q4x_combine_norm_go<float>(h, block_out, inj, norm_w, xn, rows, hc, hidden, eps, xn16, stream);
}

// slot 1067: the same over an f16 hc state (PdH)
PD_EXPORT
int pd_q4x_combine_norm_h16(void* h, const void* block_out, const void* inj,
                        const void* norm_w, void* xn, uint32_t rows,
                        uint32_t hc, uint32_t hidden, float eps, void* xn16,
                        void* stream) {
    return pd_q4x_combine_norm_go<__half>(h, block_out, inj, norm_w, xn, rows, hc, hidden, eps, xn16, stream);
}

// slot 602: combine_norm that also emits the next hyper-connection down's mmq
// activations (pd_quantize_q8_mmq's layout and math) from its own norm pass,
// so the separate quantize launch and its read of the [rows][hc*hidden]
// normalized state go. `yq` holds group_rows-row groups, each
// ceil(hc*hidden/128) x group_rows x 144 B - the chunk-local layout one
// pd_q8_0_gemm_mmq_pipe launch reads. The epilogue needs one float4 a thread
// (the lane/chunk alignment), so any shape or thread override that would put
// the plain launcher on another thread count is declined.
template <typename HT>
static int pd_q4x_combine_norm_q8mmq_go(void* h, const void* block_out, const void* inj,
                              const void* norm_w, void* xn, void* xn16, void* yq,
                              uint32_t rows, uint32_t hc, uint32_t hidden, float eps,
                              uint32_t group_rows, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    const uint32_t n4 = hidden >> 2;
    if (yq == nullptr || (hidden & 127u) != 0 || n4 < 64u || n4 > 1024u ||
        group_rows == 0 || (group_rows & 127u) != 0)
        return cudaErrorInvalidValue;
    const char* env = getenv("PADDOCK_Q4X_CN_THREADS");
    if (env && *env && atoi(env) != (int)n4) return cudaErrorInvalidValue;
    dim3 grid(hc, rows);
    pd_pdl_go(pd_q4x_combine_norm_kernel<true, false, false, HT>, grid, n4, 0, (cudaStream_t)stream,
        (HT*)h, (const float*)block_out, (const float*)inj,
        (const float*)norm_w, (float*)xn, hc, hidden, eps,
        (__nv_bfloat16*)xn16, (uint8_t*)yq, (hc * hidden) >> 7, group_rows,
        (const float*)nullptr, (float*)nullptr);
    return pd_launch_status();
}

PD_EXPORT
int pd_q4x_combine_norm_q8mmq(void* h, const void* block_out, const void* inj,
                              const void* norm_w, void* xn, void* xn16, void* yq,
                              uint32_t rows, uint32_t hc, uint32_t hidden, float eps,
                              uint32_t group_rows, void* stream) {
    return pd_q4x_combine_norm_q8mmq_go<float>(h, block_out, inj, norm_w, xn, xn16, yq, rows, hc, hidden, eps, group_rows, stream);
}

// slot 1068: the same over an f16 hc state (PdH)
PD_EXPORT
int pd_q4x_combine_norm_q8mmq_h16(void* h, const void* block_out, const void* inj,
                              const void* norm_w, void* xn, void* xn16, void* yq,
                              uint32_t rows, uint32_t hc, uint32_t hidden, float eps,
                              uint32_t group_rows, void* stream) {
    return pd_q4x_combine_norm_q8mmq_go<__half>(h, block_out, inj, norm_w, xn, xn16, yq, rows, hc, hidden, eps, group_rows, stream);
}

// slot 606: slot 602 without the [rows][hc * hidden] normalized state - it
// writes h, the next hc down's mmq rows, and the per-(row, stream) 1/rms into
// `nscale` ([rows][hc]; the tail of an [norm_w | nscale] aux plane in the
// engine). The inject and the up + mix that read the state rebuild it from h
// (slots 607 / 608), byte for byte: at 1024 rows the combine drops from ~640 to
// ~450 us and the chain 1223 -> 1022 us (bench/combine_rn_gb10_bench.cu).
template <typename HT>
static int pd_q4x_combine_norm_q8mmq_ns_go(void* h, const void* block_out, const void* inj,
                                 const void* norm_w, void* nscale, void* yq, uint32_t rows,
                                 uint32_t hc, uint32_t hidden, float eps, uint32_t group_rows,
                                 void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    const uint32_t n4 = hidden >> 2;
    if (yq == nullptr || nscale == nullptr || (hidden & 127u) != 0 || n4 < 64u || n4 > 1024u ||
        group_rows == 0 || (group_rows & 127u) != 0)
        return cudaErrorInvalidValue;
    const char* env = getenv("PADDOCK_Q4X_CN_THREADS");
    if (env && *env && atoi(env) != (int)n4) return cudaErrorInvalidValue;
    dim3 grid(hc, rows);
    pd_pdl_go(pd_q4x_combine_norm_kernel<true, true, false, HT>, grid, n4, 0, (cudaStream_t)stream,
        (HT*)h, (const float*)block_out, (const float*)inj,
        (const float*)norm_w, (float*)nscale, hc, hidden, eps,
        (__nv_bfloat16*)nullptr, (uint8_t*)yq, (hc * hidden) >> 7, group_rows,
        (const float*)nullptr, (float*)nullptr);
    return pd_launch_status();
}

PD_EXPORT
int pd_q4x_combine_norm_q8mmq_ns(void* h, const void* block_out, const void* inj,
                                 const void* norm_w, void* nscale, void* yq, uint32_t rows,
                                 uint32_t hc, uint32_t hidden, float eps, uint32_t group_rows,
                                 void* stream) {
    return pd_q4x_combine_norm_q8mmq_ns_go<float>(h, block_out, inj, norm_w, nscale, yq, rows, hc, hidden, eps, group_rows, stream);
}

// slot 1069: the same over an f16 hc state (PdH)
PD_EXPORT
int pd_q4x_combine_norm_q8mmq_ns_h16(void* h, const void* block_out, const void* inj,
                                 const void* norm_w, void* nscale, void* yq, uint32_t rows,
                                 uint32_t hc, uint32_t hidden, float eps, uint32_t group_rows,
                                 void* stream) {
    return pd_q4x_combine_norm_q8mmq_ns_go<__half>(h, block_out, inj, norm_w, nscale, yq, rows, hc, hidden, eps, group_rows, stream);
}

// A row's inject logits from slot 609's (row, stream, output) partials: the
// streams summed ascending. One block per 256 rows.
__global__ void pd_q4x_hc_inj_fold_kernel(const float* __restrict__ ip, float* __restrict__ out,
                                          uint32_t hc, uint32_t rows) {
    PD_PDL_ARM();
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        float t = 0.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) t += ip[((size_t)r * hc + s) * 4u + k];
        out[(size_t)r * hc + k] = t;
    }
}

// slot 609: slot 606 that also produces the next mix's inject logits from its
// own norm pass - the combine holds every normalized value in registers, and
// the inject (a [4][hc * hidden] f32 matvec) was the one reader left walking
// the residual for them. `ip` is [rows][hc][hc] caller scratch, `inj_out`
// [rows][hc]; `inj` may be `inj_out` itself (the fold launches after the
// combine has read it). hc 4. The dot re-associates - a class change against
// the matvec (bench/combine_rn_gb10_bench.cu, 1024 rows: 606 + 607 702 -> 513
// us, logits max |d| 7e-7 on 4.6).
template <typename HT>
static int pd_q4x_combine_norm_q8mmq_nsi_go(void* h, const void* block_out, const void* inj,
                                  const void* norm_w, void* nscale, void* yq, const void* w_inj,
                                  void* ip, void* inj_out, uint32_t rows, uint32_t hc,
                                  uint32_t hidden, float eps, uint32_t group_rows, void* stream) {
    if (rows == 0 || hc == 0 || hidden == 0) return 0;
    const uint32_t n4 = hidden >> 2;
    if (yq == nullptr || nscale == nullptr || w_inj == nullptr || ip == nullptr ||
        inj_out == nullptr || hc != 4u || (hidden & 127u) != 0 || n4 < 64u || n4 > 1024u ||
        group_rows == 0 || (group_rows & 127u) != 0)
        return cudaErrorInvalidValue;
    const char* env = getenv("PADDOCK_Q4X_CN_THREADS");
    if (env && *env && atoi(env) != (int)n4) return cudaErrorInvalidValue;
    cudaStream_t st = (cudaStream_t)stream;
    pd_pdl_go(pd_q4x_combine_norm_kernel<true, true, true, HT>, dim3(hc, rows), n4, 0, st,
        (HT*)h, (const float*)block_out, (const float*)inj,
        (const float*)norm_w, (float*)nscale, hc, hidden, eps,
        (__nv_bfloat16*)nullptr, (uint8_t*)yq, (hc * hidden) >> 7, group_rows,
        (const float*)w_inj, (float*)ip);
    pd_pdl_go(pd_q4x_hc_inj_fold_kernel, dim3((rows + 255u) / 256u), 256u, 0, st,
        (const float*)ip, (float*)inj_out, hc, rows);
    return pd_launch_status();
}

PD_EXPORT
int pd_q4x_combine_norm_q8mmq_nsi(void* h, const void* block_out, const void* inj,
                                  const void* norm_w, void* nscale, void* yq, const void* w_inj,
                                  void* ip, void* inj_out, uint32_t rows, uint32_t hc,
                                  uint32_t hidden, float eps, uint32_t group_rows, void* stream) {
    return pd_q4x_combine_norm_q8mmq_nsi_go<float>(h, block_out, inj, norm_w, nscale, yq, w_inj, ip, inj_out, rows, hc, hidden, eps, group_rows, stream);
}

// slot 1070: the same over an f16 hc state (PdH)
PD_EXPORT
int pd_q4x_combine_norm_q8mmq_nsi_h16(void* h, const void* block_out, const void* inj,
                                  const void* norm_w, void* nscale, void* yq, const void* w_inj,
                                  void* ip, void* inj_out, uint32_t rows, uint32_t hc,
                                  uint32_t hidden, float eps, uint32_t group_rows, void* stream) {
    return pd_q4x_combine_norm_q8mmq_nsi_go<__half>(h, block_out, inj, norm_w, nscale, yq, w_inj, ip, inj_out, rows, hc, hidden, eps, group_rows, stream);
}

// ---------------------------------------------------------------------------
// 532: PLE n-gram row gather off the DEVICE-RESIDENT 51.2 GB fp8 table.
//
// The host twin of this (mmap + per-row `bytes()` lookup + a scalar
// e4m3->f32 loop) is a random-access read over a 51.2 GB file: 16 rows of
// 160 B per token, uniformly spread over 320M rows. Each 160 B row costs a
// 4 KB page fault, so the page cache can only help once the whole table is
// resident, and until then a 128-token prefill takes ~2000 faults. Measured
// on the serve ladder: prefill ticks of 891-48697 ms and a c8 TTFT p50 of
// 7858 ms. vLLM never had this problem - its `NgramEmbedding` holds the
// table in a `VocabParallelEmbedding`, i.e. device-resident, and gathers
// with an index_select (`longcat_flash_ngram.py`, `embed_batched`).
//
// On device the same access is 2560 B/token of coalesced HBM reads.
//
// `ids` is [rows, heads] GLOBAL row ids (the offsets are already folded in by
// the host hash, which is pure integer arithmetic on the token stream and
// touches no table memory). `out` is [rows, heads*width] f32, so a row's
// heads land contiguously exactly as the host gather laid them out.
__global__ void pd_q4x_ple_gather_kernel(const uint8_t* __restrict__ table,
                                         const uint32_t* __restrict__ ids,
                                         float* __restrict__ out,
                                         float scale, uint32_t heads,
                                         uint32_t width) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const size_t slot = (size_t)t * (size_t)heads + (size_t)h;
    // 320M rows x 160 B overruns 32 bits at 51.2e9 - the row id fits u32, the
    // BYTE offset does not.
    const uint8_t* src = table + (size_t)ids[slot] * (size_t)width;
    float* dst = out + slot * (size_t)width;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        dst[i] = (float)reinterpret_cast<const __nv_fp8_e4m3&>(src[i]) * scale;
    }
}

PD_EXPORT
int pd_q4x_ple_gather(const void* table, const void* ids, void* out,
                      float scale, uint32_t rows, uint32_t heads,
                      uint32_t width, void* stream) {
    if (rows == 0 || heads == 0 || width == 0) return 0;
    // one block per (token, head) row: 160 B is a single coalesced burst and
    // the grid is rows*heads, which is already 512 blocks at c32 decode
    uint32_t nth = ((width + 31u) / 32u) * 32u;
    if (nth > 256u) nth = 256u;
    pd_q4x_ple_gather_kernel<<<dim3(heads, rows), nth, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)table, (const uint32_t*)ids, (float*)out, scale, heads,
        width);
    return pd_launch_status();
}

// 697: decode n-gram rows the HOST gathered raw. On a unified-memory die the
// table stays a file mapping (a device copy would hold it twice), and only a
// part of it is page-cache resident beside a loaded model, so the host does
// what only the host can: hint every page the walk needs at once and copy
// each row's bytes as the table stores them into one compact plane. The
// decode - the arithmetic - is here. The host used to widen every row to f32
// itself (10.5M values and a 42 MB upload per 4096-row walk); the raw plane
// is 5.9 MB for the NVFP4 table.
//
// A GPU gather straight off the mapping (ATS) was probed on GB10 and kept
// off the lane: 11.6 ms for 65K warm rows, but a row whose page is not
// mapped faults per page from the device - 17-20 s for 65K cold rows even
// after the pages were hinted in, against 57 ms for the host's hint + copy
// on 8 threads (bench/ple_rows_gb10_bench.cu, 2026-09-30).
//
// `raw` is [rows, row_bytes], one row per (token, head) in the ids' order;
// `out` [rows, width] f32 - the layout the host gather produced. Every
// format decodes exactly as the host twin did, so the bits are unchanged:
// each value is an exact product (code x block scale) with at most one
// rounding by the tensor scale, in the same order.
//   fmt 0  e4m3 x scale                      (the FP8 table, row = width B)
//   fmt 1  NVFP4: (e2m1 x e4m3 group-16) x scale; row = width/2 packed
//          bytes (low nibble first) then width/16 group scales
//   fmt 2  Q8_0  (blocks of 32: f16 d, 32 x i8)
//   fmt 3  Q4_0  (f16 d, 16 bytes: low nibbles are elements 0..15)
//   fmt 4  IQ4_NL (Q4_0's layout through the IQ4_NL codebook)
//   fmt 5  f16   fmt 6  bf16   fmt 7  f32
// s|ee|m: mag = ee == 0 ? 0.5*m : (1 + m/2) * 2^(ee-1) - exact, no table
__device__ __forceinline__ float pd_q4x_ple_e2m1(uint32_t c) {
    const uint32_t m = c & 1u, ee = (c >> 1) & 3u;
    const float mag = 0.5f * (float)(ee == 0u ? m : ((2u + m) << (ee - 1u)));
    return (c & 8u) ? -mag : mag;
}

// the IQ4_NL codebook (the format's own table; ggml-common.h, MIT)
__device__ __constant__ int8_t PD_Q4X_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float pd_q4x_ple_f16(const uint8_t* p) {
    // bytewise: a row's f16 fields sit at any even offset of the staged plane
    return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}

__global__ void pd_q4x_ple_rows_kernel(const uint8_t* __restrict__ raw,
                                       float* __restrict__ out, uint32_t fmt,
                                       float scale, uint32_t rows,
                                       uint32_t width, uint32_t row_bytes) {
    // one warp per row: 160 values is five per lane
    const uint32_t r = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (r >= rows) return;
    const uint8_t* row = raw + (size_t)r * row_bytes;
    float* dst = out + (size_t)r * width;
    for (uint32_t e = threadIdx.x % 32u; e < width; e += 32u) {
        float v;
        const uint32_t blk = e / 32u, j = e % 32u;
        switch (fmt) {
        case 0u:
            v = __fmul_rn((float)reinterpret_cast<const __nv_fp8_e4m3&>(row[e]), scale);
            break;
        case 1u: {
            const uint32_t b = row[e >> 1];
            const uint32_t c = (e & 1u) ? (b >> 4) : (b & 15u);
            const float g = (float)reinterpret_cast<const __nv_fp8_e4m3&>(row[width / 2u + e / 16u]);
            v = __fmul_rn(__fmul_rn(pd_q4x_ple_e2m1(c), g), scale);
            break;
        }
        case 2u: {
            const uint8_t* b = row + blk * 34u;
            v = __fmul_rn((float)(int8_t)b[2u + j], pd_q4x_ple_f16(b));
            break;
        }
        case 3u:
        case 4u: {
            const uint8_t* b = row + blk * 18u;
            const uint32_t q = b[2u + (j & 15u)];
            const uint32_t c = j < 16u ? (q & 15u) : (q >> 4);
            const float x = fmt == 3u ? (float)((int)c - 8) : (float)PD_Q4X_IQ4NL[c];
            v = __fmul_rn(x, pd_q4x_ple_f16(b));
            break;
        }
        case 5u:
            v = pd_q4x_ple_f16(row + 2u * e);
            break;
        case 6u:
            v = __uint_as_float((uint32_t)(row[2u * e] | (row[2u * e + 1u] << 8)) << 16);
            break;
        default: {
            const uint8_t* p = row + 4u * e;
            v = __uint_as_float((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
            break;
        }
        }
        dst[e] = v;
    }
}

PD_EXPORT
int pd_q4x_ple_rows(const void* raw, void* out, uint32_t fmt, float scale,
                    uint32_t rows, uint32_t width, uint32_t row_bytes,
                    void* stream) {
    if (rows == 0 || width == 0) return 0;
    if (fmt > 7u || row_bytes == 0) return (int)cudaErrorInvalidValue;
    const uint32_t per = 8u;  // rows (warps) per block
    pd_q4x_ple_rows_kernel<<<(rows + per - 1u) / per, 32u * per, 0,
                             (cudaStream_t)stream>>>(
        (const uint8_t*)raw, (float*)out, fmt, scale, rows, width, row_bytes);
    return pd_launch_status();
}
