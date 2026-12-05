// k x k max pooling over NHWC planes (torchvision ResNet's stem pool: 3 x 3,
// stride 2, padding 1, the padding never chosen - PyTorch pads with -inf).
// A thread an output pixel and 8 channels.

template <bool F32>
__global__ void __launch_bounds__(256) pd_face_maxpool_kernel(const void* __restrict__ inv,
                                                               void* __restrict__ outv, uint32_t n,
                                                               uint32_t ih, uint32_t iw, uint32_t c,
                                                               uint32_t oh, uint32_t ow, uint32_t k,
                                                               uint32_t stride, uint32_t pad) {
    using T = typename std::conditional<F32, float, __half>::type;
    const uint32_t c8 = c >> 3;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)n * oh * ow * c8;
    if (i >= total) return;
    const uint32_t cg = (uint32_t)(i % c8);
    const uint64_t row = i / c8;
    const uint32_t ox = (uint32_t)(row % ow), t = (uint32_t)(row / ow), oy = t % oh, img = t / oh;
    const T* in = (const T*)inv + (size_t)img * ih * iw * c + cg * 8u;
    float m[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) m[j] = -INFINITY;
    for (uint32_t ky = 0; ky < k; ++ky) {
        const int iy = (int)(oy * stride + ky) - (int)pad;
        if ((unsigned)iy >= ih) continue;
        for (uint32_t kx = 0; kx < k; ++kx) {
            const int ix = (int)(ox * stride + kx) - (int)pad;
            if ((unsigned)ix >= iw) continue;
            const T* p = in + ((size_t)iy * iw + ix) * c;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v;
                if constexpr (F32) v = p[j];
                else v = __half2float(p[j]);
                m[j] = fmaxf(m[j], v);
            }
        }
    }
    T* o = (T*)outv + row * c + cg * 8u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if constexpr (F32) o[j] = m[j];
        else o[j] = __float2half_rn(m[j]);
    }
}

// Slot 1036: (in, out, n, ih, iw, c, k, stride, pad, f32io, stream) - dense
// NHWC planes, c a multiple of 8; out is [n][oh][ow][c] with
// oh = (ih + 2 pad - k) / stride + 1 (and ow alike).
PD_EXPORT int pd_face_maxpool(const void* in, void* out, uint32_t n, uint32_t ih, uint32_t iw,
                              uint32_t c, uint32_t k, uint32_t stride, uint32_t pad, uint32_t f32io,
                              void* stream) {
    if (!in || !out || c == 0u || c % 8u || k == 0u || stride == 0u || ih + 2u * pad < k ||
        iw + 2u * pad < k)
        return (int)cudaErrorInvalidValue;
    const uint32_t oh = (ih + 2u * pad - k) / stride + 1u, ow = (iw + 2u * pad - k) / stride + 1u;
    const uint64_t total = (uint64_t)n * oh * ow * (c >> 3);
    if (total == 0u) return 0;
    const uint32_t grid = (uint32_t)((total + 255u) / 256u);
    if (f32io)
        pd_face_maxpool_kernel<true><<<grid, 256u, 0, (cudaStream_t)stream>>>(in, out, n, ih, iw, c, oh,
                                                                            ow, k, stride, pad);
    else
        pd_face_maxpool_kernel<false><<<grid, 256u, 0, (cudaStream_t)stream>>>(in, out, n, ih, iw, c, oh,
                                                                             ow, k, stride, pad);
    return pd_launch_status();
}
