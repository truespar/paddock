// quant/nvf4_gs.cuh - the static-scale twin of pd_quantize_nvf4 (slot 971): nvfp4 activations
// quantized against a checkpoint's per-tensor input scale. Textually-included segment of the single
// pack translation unit, after quant/nvf4.cuh (pd_nvf4_scale_gs and pd_e2m1_rn from
// quant/e2m1.cuh); split out of quant/nvf4.cuh to keep it under its ratchet.

// 971: pd_quantize_nvf4 against a static per-tensor scale (pd_nvf4_scale_gs):
// the activation side of a checkpoint calibrated with input scales (Ripple's
// MLP), whose GEMM then carries scale2 * input_scale. Same layout and walk.
__global__ void pd_quantize_nvf4_gs_kernel(const float* __restrict__ x,
                                           unsigned char* __restrict__ q,
                                           unsigned char* __restrict__ scale, uint32_t n,
                                           float gs) {
    PD_PDL_ARM_WAIT();
    const uint32_t i = (blockIdx.x * 256u + threadIdx.x) * 8u;
    if (i >= n) return;  // n % 32 == 0: pair groups exit whole
    const float4 v0 = *(const float4*)(x + i), v1 = *(const float4*)(x + i + 4u);
    float a = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    a = fmaxf(a, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gm = 0x3u << (lane & 30u);  // 2-lane group = one 16-block
    a = fmaxf(a, __shfl_xor_sync(gm, a, 1));
    float inv;
    const unsigned sb = pd_nvf4_scale_gs(a, gs, &inv);
    const uint32_t p = pd_e2m1_rn(v0.x * inv) | (pd_e2m1_rn(v0.y * inv) << 4)
                     | (pd_e2m1_rn(v0.z * inv) << 8) | (pd_e2m1_rn(v0.w * inv) << 12)
                     | (pd_e2m1_rn(v1.x * inv) << 16) | (pd_e2m1_rn(v1.y * inv) << 20)
                     | (pd_e2m1_rn(v1.z * inv) << 24) | (pd_e2m1_rn(v1.w * inv) << 28);
    *(uint32_t*)(q + (i >> 1)) = p;
    if ((lane & 1u) == 0) scale[i >> 4] = (unsigned char)sb;
}

PD_EXPORT
int pd_quantize_nvf4_gs(const void* x, void* q, void* scale, uint32_t n, float gs,
                        void* stream) {
    if (n == 0) return 0;
    if ((n & 31u) != 0u || !(gs > 0.0f)) return cudaErrorInvalidValue;
    pd_pdl_go(pd_quantize_nvf4_gs_kernel, (n / 8u + 255u) / 256u, 256u, 0, (cudaStream_t)stream,
        (const float*)x, (unsigned char*)q, (unsigned char*)scale, n, gs);
    return pd_launch_status();
}

// 1200: 971 over columns [off, off + width) of a wider plane; codes and scales
// land packed, row after row. The same values, codes and scales.
__global__ void pd_quantize_nvf4_gs_at_kernel(const float* __restrict__ x, uint32_t stride,
                                              uint32_t width, unsigned char* __restrict__ q,
                                              unsigned char* __restrict__ scale, uint32_t rows,
                                              float gs) {
    const uint32_t i = (blockIdx.x * 256u + threadIdx.x) * 8u;
    const uint32_t r = i / width, c = i - r * width;
    if (r >= rows) return;  // width % 16 == 0: pair groups exit whole
    const float4* s = reinterpret_cast<const float4*>(x + (size_t)r * stride + c);
    const float4 v0 = s[0], v1 = s[1];
    float a = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    a = fmaxf(a, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const uint32_t lane = threadIdx.x & 31u;
    a = fmaxf(a, __shfl_xor_sync(0x3u << (lane & 30u), a, 1));
    float inv;
    const unsigned sb = pd_nvf4_scale_gs(a, gs, &inv);
    *(uint32_t*)(q + (i >> 1)) =
        pd_e2m1_rn(v0.x * inv) | (pd_e2m1_rn(v0.y * inv) << 4) | (pd_e2m1_rn(v0.z * inv) << 8) |
        (pd_e2m1_rn(v0.w * inv) << 12) | (pd_e2m1_rn(v1.x * inv) << 16) |
        (pd_e2m1_rn(v1.y * inv) << 20) | (pd_e2m1_rn(v1.z * inv) << 24) | (pd_e2m1_rn(v1.w * inv) << 28);
    if ((lane & 1u) == 0) scale[i >> 4] = (unsigned char)sb;
}

PD_EXPORT
int pd_quantize_nvf4_gs_at(const void* x, uint32_t stride, uint32_t off, uint32_t width, void* q,
                           void* scale, uint32_t rows, float gs, void* stream) {
    if (rows == 0) return 0;
    if (width == 0 || (width & 15u) != 0u || ((stride | off) & 3u) != 0u || off + width > stride ||
        (uint64_t)rows * width > 0xffffff00ull || !(gs > 0.0f))
        return cudaErrorInvalidValue;
    pd_quantize_nvf4_gs_at_kernel<<<(rows * width / 8u + 255u) / 256u, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x + off, stride, width, (unsigned char*)q, (unsigned char*)scale, rows, gs);
    return pd_launch_status();
}

// 1102: pd_swiglu_kernel and 971 as one pass - the W4A4 down projection's
// activations straight from the gate and up planes: v = (g / (1 + expf(-g)))
// * u per element (pd_swiglu_kernel's expression), then the static-scale
// e2m1 codes of v (971's walk: 8 values a thread, the 16-block amax across a
// lane pair, pd_nvf4_scale_gs). The f32 v plane the two passes wrote and read
// back (8 of their ~16.5 bytes an element) never exists. Same values, same
// codes and scales: bit-identical by construction.
__global__ void pd_swiglu_quantize_nvf4_gs_kernel(const float* __restrict__ gate,
                                                  const float* __restrict__ up,
                                                  unsigned char* __restrict__ q,
                                                  unsigned char* __restrict__ scale, uint32_t n,
                                                  float gs) {
    PD_PDL_ARM_WAIT();
    const uint32_t i = (blockIdx.x * 256u + threadIdx.x) * 8u;
    if (i >= n) return;  // n % 32 == 0: pair groups exit whole
    const float4 g0 = *(const float4*)(gate + i), g1 = *(const float4*)(gate + i + 4u);
    const float4 u0 = *(const float4*)(up + i), u1 = *(const float4*)(up + i + 4u);
    const float v[8] = {(g0.x / (1.0f + expf(-g0.x))) * u0.x, (g0.y / (1.0f + expf(-g0.y))) * u0.y,
                        (g0.z / (1.0f + expf(-g0.z))) * u0.z, (g0.w / (1.0f + expf(-g0.w))) * u0.w,
                        (g1.x / (1.0f + expf(-g1.x))) * u1.x, (g1.y / (1.0f + expf(-g1.y))) * u1.y,
                        (g1.z / (1.0f + expf(-g1.z))) * u1.z, (g1.w / (1.0f + expf(-g1.w))) * u1.w};
    float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    a = fmaxf(a, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gm = 0x3u << (lane & 30u);  // 2-lane group = one 16-block
    a = fmaxf(a, __shfl_xor_sync(gm, a, 1));
    float inv;
    const unsigned sb = pd_nvf4_scale_gs(a, gs, &inv);
    const uint32_t p = pd_e2m1_rn(v[0] * inv) | (pd_e2m1_rn(v[1] * inv) << 4)
                     | (pd_e2m1_rn(v[2] * inv) << 8) | (pd_e2m1_rn(v[3] * inv) << 12)
                     | (pd_e2m1_rn(v[4] * inv) << 16) | (pd_e2m1_rn(v[5] * inv) << 20)
                     | (pd_e2m1_rn(v[6] * inv) << 24) | (pd_e2m1_rn(v[7] * inv) << 28);
    *(uint32_t*)(q + (i >> 1)) = p;
    if ((lane & 1u) == 0) scale[i >> 4] = (unsigned char)sb;
}

PD_EXPORT
int pd_swiglu_quantize_nvf4_gs(const void* gate, const void* up, void* q, void* scale, uint32_t n,
                               float gs, void* stream) {
    if (n == 0) return 0;
    if ((n & 31u) != 0u || !(gs > 0.0f)) return cudaErrorInvalidValue;
    pd_pdl_go(pd_swiglu_quantize_nvf4_gs_kernel, (n / 8u + 255u) / 256u, 256u, 0,
              (cudaStream_t)stream, (const float*)gate, (const float*)up, (unsigned char*)q,
              (unsigned char*)scale, n, gs);
    return pd_launch_status();
}

