// The W4A16 prefill route (slots 1100 / 1101): an NVFP4 checkpoint plane
// decoded exactly to bf16 once per call, then the bf16 prefill tile with the
// plane's global scale on its landing. Bit-identical to the fused W4A16 tile
// (pd_nvf4_gemm_tc / tcp: same exact weights, same bf16 rows, same k16 order,
// one scaling) and 1.2-1.9x faster a call from ~1024 rows on GB10 - it moves
// time, not numbers. Needs quant/nvf4.cuh's e2m1 decode and gemm/bf16_dense's
// prefill tile.

// Slot 1100: the plane decoded to bf16, bf16((e2m1 * e4m3) * scale2) rounded
// once. The route passes scale2 = 1: e2m1 (2 significant bits) times e4m3 (4)
// is exact in bf16, and the global scale rides slot 1101's landing. Once the
// GEMM is compute-bound, decoding once per call beats the fused tile's
// re-decode of every weight per 32-row activation tile. One thread per 8
// weights: one u32 of codes in, one 16 B row chunk out. in_dim % 16 == 0.
__global__ void pd_nvf4_dequant_bf16_kernel(const uint8_t* __restrict__ data,
                                            const uint8_t* __restrict__ scale, float scale2,
                                            __nv_bfloat16* __restrict__ y, uint32_t in_dim,
                                            uint32_t out_dim) {
#if PD_NV4_OK
    const uint32_t per_row = in_dim >> 3;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (uint64_t)out_dim * per_row) return;
    const uint32_t o = (uint32_t)(i / per_row), c = (uint32_t)(i % per_row);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(data + (size_t)o * (in_dim >> 1) + 4u * c);
    const float s = (float)reinterpret_cast<const __nv_fp8_e4m3&>(
        scale[(size_t)o * (in_dim >> 4) + (c >> 1)]);
    __align__(16) __nv_bfloat16 out[8];
    #pragma unroll
    for (uint32_t e = 0; e < 8u; ++e)
        out[e] = __float2bfloat16_rn((pd_e2m1_val((w >> (4u * e)) & 15u) * s) * scale2);
    *reinterpret_cast<uint4*>(y + (size_t)o * in_dim + 8u * c) = *reinterpret_cast<const uint4*>(out);
#else
    (void)data; (void)scale; (void)scale2; (void)y; (void)in_dim; (void)out_dim;
#endif
}

PD_EXPORT
int pd_nvf4_dequant_bf16(const void* data, const void* scale, float scale2, void* y,
                         uint32_t in_dim, uint32_t out_dim, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)y; (void)in_dim; (void)out_dim;
    (void)stream;
    return cudaErrorNotSupported;
#else
    if (in_dim == 0u || out_dim == 0u) return 0;
    if ((in_dim & 15u) != 0u) return cudaErrorInvalidValue;
    const uint64_t n = (uint64_t)out_dim * (in_dim >> 3);
    pd_nvf4_dequant_bf16_kernel<<<(unsigned)((n + 255u) / 256u), 256u, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)data, (const uint8_t*)scale, scale2, (__nv_bfloat16*)y, in_dim, out_dim);
    return pd_launch_status();
#endif
}

// Slot 1106: slot 1100 over a FRAGMENT-ordered plane (the tc_tf / gemv_tf
// layout: each 128-row tile x 128-weight stage is one 8 KB block in mma lane
// order, scales tile-major), landed row-major for the same prefill tile. One
// thread per (row, stage, 16-weight scale block): its 8 code bytes gathered
// from the block, the same decode and rounding as slot 1100 - the same bf16
// weights. Pad rows (out_dim % 128) are never written.
__global__ void pd_nvf4_dequant_bf16_tf_kernel(const uint8_t* __restrict__ data,
                                               const uint8_t* __restrict__ scale, float scale2,
                                               __nv_bfloat16* __restrict__ y, uint32_t in_dim,
                                               uint32_t out_dim) {
#if PD_NV4_OK
    const uint32_t nk = in_dim >> 7;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (uint64_t)out_dim * nk * 8u) return;
    const uint32_t o = (uint32_t)(i / (nk * 8u)), rem = (uint32_t)(i % (nk * 8u));
    const uint32_t ks = rem >> 3, sk = rem & 7u;
    const uint32_t rr = o & 127u, w = rr >> 4, g = rr & 7u, hr = (rr >> 3) & 1u;
    const size_t blk = (size_t)(o >> 7) * nk + ks;
    const uint8_t* b = data + blk * 8192u + ((w * 8u + sk) * 8u + g) * 16u + hr;
    const float s = (float)reinterpret_cast<const __nv_fp8_e4m3&>(
        scale[(blk * 128u + rr) * 8u + sk]);
    __align__(16) __nv_bfloat16 out[16];
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        // byte j of the scale block = row byte 8*sk + j: tt = j & 3, hb = j >> 2
        const uint32_t v = b[(j & 3u) * 4u + ((j >> 2) & 1u) * 2u];
        out[2u * j] = __float2bfloat16_rn((pd_e2m1_val(v & 15u) * s) * scale2);
        out[2u * j + 1u] = __float2bfloat16_rn((pd_e2m1_val(v >> 4) * s) * scale2);
    }
    uint4* dst = reinterpret_cast<uint4*>(y + (size_t)o * in_dim + (size_t)ks * 128u + 16u * sk);
    dst[0] = reinterpret_cast<const uint4*>(out)[0];
    dst[1] = reinterpret_cast<const uint4*>(out)[1];
#else
    (void)data; (void)scale; (void)scale2; (void)y; (void)in_dim; (void)out_dim;
#endif
}

PD_EXPORT
int pd_nvf4_dequant_bf16_tf(const void* data, const void* scale, float scale2, void* y,
                            uint32_t in_dim, uint32_t out_dim, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)y; (void)in_dim; (void)out_dim;
    (void)stream;
    return cudaErrorNotSupported;
#else
    if (in_dim == 0u || out_dim == 0u) return 0;
    if ((in_dim & 127u) != 0u) return cudaErrorInvalidValue;
    const uint64_t n = (uint64_t)out_dim * (in_dim >> 7) * 8u;
    pd_nvf4_dequant_bf16_tf_kernel<<<(unsigned)((n + 255u) / 256u), 256u, 0,
                                     (cudaStream_t)stream>>>(
        (const uint8_t*)data, (const uint8_t*)scale, scale2, (__nv_bfloat16*)y, in_dim, out_dim);
    return pd_launch_status();
#endif
}

// Slot 1101: slot 756 with the sums scaled once before landing - the route's
// tile, the plane's global scale applied to its exactly-decoded weights' sums
// (where the fused tile applies it too). Same tiles and k walk as 756, so
// `scale` = 1 is 756's bits.
//
// On GB10 the f16 ring's tiles take it on bf16 operands (pd_f16_mma<true>,
// EPI_SCALE): every ring walks an output's K unsplit in the same order, one
// mma chain, so the sums are 756's and the landing spells 756's - the same
// bits at the ring's rate (Muse's q 6656 -> 4096 at 2048 rows 2.07 -> 1.47
// ms; the raw bf16 and f16 mma rates are equal there, 123.6 TF/s).
PD_EXPORT
int pd_bf16_gemm_pf_sc(const void* w, const void* x16, void* y, float scale, uint32_t in_dim,
                       uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    if (in_dim & 15u) return -2;
    const __nv_bfloat16* wp = (const __nv_bfloat16*)w;
    float* yp = (float*)y;
    static const bool ring = pd_f16_blk_gb10() && pd_env("PADDOCK_NO_BF16_RING") == nullptr;
    if (ring) {
        PdF16Qkv qv = {nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u, scale,
                       nullptr, nullptr, 0u, 1.0f};
        return pd_f16_gemm_ring_route<PD_F16_EPI_SCALE, true>(
                (const __half*)w, (const __half*)x16, yp, nullptr, in_dim, out_dim, batch,
                (cudaStream_t)stream, qv);
    }
    uint32_t sb;
    memcpy(&sb, &scale, 4);   // the scale's bits ride OKV (host side: no intrinsic)
    cudaStream_t st = (cudaStream_t)stream;
    if (in_dim >= 4096u && batch >= 1024u)
        return pd_bf16_pf_cfg<128u, 256u, 8u, 3u, 32u, 4u, 8u, false, true, true>(
                wp, x16, nullptr, yp, nullptr, nullptr, in_dim, out_dim, 0u, sb, batch, st);
    return pd_bf16_pf_cfg<128u, 128u, 8u, 2u, 64u, 4u, 4u, false, true, true>(
            wp, x16, nullptr, yp, nullptr, nullptr, in_dim, out_dim, 0u, sb, batch, st);
}
