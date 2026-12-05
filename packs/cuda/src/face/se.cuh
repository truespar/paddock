// Squeeze-and-excitation's gate with the block's residual (MiniFASNet-V1SE's
// Depth_Wise_SE): out = x * sigmoid(g[img][c]) + res, NHWC planes of `c`
// channels, the gate one f32 per image and channel (the excitation's last
// 1 x 1 conv, BatchNorm folded, written f32). The squeeze (the global mean)
// is a depthwise conv whose kernel is the whole plane, the excitation two
// 1 x 1 convs over a 1 x 1 "image" - only this step is its own kernel.

// `sig`: the gate is sigmoid(g) (else g as the excitation's epilogue left
// it - MobileNetV3's hardsigmoid); `rv` may be null (no residual).
template <bool F32>
__global__ void __launch_bounds__(256) pd_face_se_gate_kernel(const void* __restrict__ xv,
                                                               const float* __restrict__ g,
                                                               const void* __restrict__ rv,
                                                               void* __restrict__ ov, uint32_t hw,
                                                               uint32_t c, uint64_t total, bool sig) {
    using T = typename std::conditional<F32, float, __half>::type;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t ch = (uint32_t)(i % c);
    const uint64_t img = i / ((uint64_t)hw * c);
    const float gv = g[img * c + ch];
    const float gate = sig ? 1.0f / (1.0f + expf(-gv)) : gv;
    const T* x = (const T*)xv;
    const T* r = (const T*)rv;
    T* o = (T*)ov;
    if constexpr (F32) {
        o[i] = r ? fmaf(x[i], gate, r[i]) : x[i] * gate;
    } else {
        const float xf = __half2float(x[i]);
        o[i] = __float2half_rn(r ? fmaf(xf, gate, __half2float(r[i])) : xf * gate);
    }
}

static int pd_face_gate_go(const void* x, const void* g, const void* res, void* out, uint32_t n,
                           uint32_t hw, uint32_t c, uint32_t f32io, bool sig, void* stream) {
    if (!x || !g || !out || c == 0u || hw == 0u) return (int)cudaErrorInvalidValue;
    const uint64_t total = (uint64_t)n * hw * c;
    if (total == 0u) return 0;
    const uint32_t grid = (uint32_t)((total + 255u) / 256u);
    if (f32io)
        pd_face_se_gate_kernel<true><<<grid, 256u, 0, (cudaStream_t)stream>>>(
            x, (const float*)g, res, out, hw, c, total, sig);
    else
        pd_face_se_gate_kernel<false><<<grid, 256u, 0, (cudaStream_t)stream>>>(
            x, (const float*)g, res, out, hw, c, total, sig);
    return pd_launch_status();
}

// Slot 1035: (x, g, res, out, n, hw, c, f32io, stream) - x / res / out
// [n][hw][c] (f16, or f32 with f32io), g f32 [n][c].
PD_EXPORT int pd_face_se_gate(const void* x, const void* g, const void* res, void* out, uint32_t n,
                              uint32_t hw, uint32_t c, uint32_t f32io, void* stream) {
    if (!res) return (int)cudaErrorInvalidValue;
    return pd_face_gate_go(x, g, res, out, n, hw, c, f32io, true, stream);
}

// Slot 1039: out = x * g, the gate g f32 [n][c] as given (MobileNetV3's
// squeeze-and-excitation: its hardsigmoid ran in the excitation conv's
// epilogue) - (x, g, out, n, hw, c, f32io, stream).
PD_EXPORT int pd_face_scale(const void* x, const void* g, void* out, uint32_t n, uint32_t hw,
                            uint32_t c, uint32_t f32io, void* stream) {
    return pd_face_gate_go(x, g, nullptr, out, n, hw, c, f32io, false, stream);
}
