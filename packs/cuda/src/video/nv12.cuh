// Decoded video to pixels: NVDEC's NV12 surface (8-bit 4:2:0, luma rows
// then interleaved Cb/Cr rows) to interleaved RGB or BGR u8.
//
// Chroma is placed where H.264 / H.265 put it by default (chroma_sample_loc
// type 0: co-sited with the even luma columns, halfway between the luma
// rows) and interpolated bilinearly - the weights are 1/2 across and
// 3/4 : 1/4 down, so the interpolated sample is exact in f32. The matrix and
// range are the stream's own (BT.601 / BT.709 / BT.2020, limited or full),
// handed in as coefficients. Every step is an explicitly rounded f32 op (no
// contraction into fma), so an f32 emulation reproduces the output bit for
// bit. (FFmpeg's default swscale path, which OpenCV readers get, replicates
// chroma and assumes BT.601 whatever the stream says.)

struct PdVideoColor {
    float y_off;    // 16 limited, 0 full
    float y_scale;  // 255 / 219 limited, 1 full
    float c_scale;  // 255 / 224 limited, 1 full
    float r_cr;     // 2 (1 - Kr)
    float g_cb;     // 2 Kb (1 - Kb) / Kg
    float g_cr;     // 2 Kr (1 - Kr) / Kg
    float b_cb;     // 2 (1 - Kb)
    float pad;
};

__device__ __forceinline__ float pd_v_h(const unsigned char* row, int x, int cw, int c) {
    const int x0 = x >> 1;
    const float a = (float)row[2 * x0 + c];
    if ((x & 1) == 0) return a;
    const int x1 = min(x0 + 1, cw - 1);
    return __fmul_rn(__fadd_rn(a, (float)row[2 * x1 + c]), 0.5f);
}

__device__ __forceinline__ unsigned char pd_v_u8(float v) {
    return (unsigned char)min(max(__float2int_rn(v), 0), 255);
}

__global__ void pd_video_nv12_rgb_kernel(const unsigned char* __restrict__ luma,
                                         const unsigned char* __restrict__ chroma, uint32_t pitch,
                                         int w, int h, PdVideoColor k, unsigned char* __restrict__ dst,
                                         uint32_t dpitch, int bgr) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int cw = (w + 1) >> 1, ch = (h + 1) >> 1;
    // the near chroma row and the far one (a quarter weight)
    const int r0 = y >> 1;
    const int r1 = (y & 1) ? min(r0 + 1, ch - 1) : max(r0 - 1, 0);
    const unsigned char* c0 = chroma + (size_t)r0 * pitch;
    const unsigned char* c1 = chroma + (size_t)r1 * pitch;
    const float u = __fadd_rn(__fmul_rn(0.75f, pd_v_h(c0, x, cw, 0)), __fmul_rn(0.25f, pd_v_h(c1, x, cw, 0)));
    const float v = __fadd_rn(__fmul_rn(0.75f, pd_v_h(c0, x, cw, 1)), __fmul_rn(0.25f, pd_v_h(c1, x, cw, 1)));
    const float yl = __fmul_rn(__fadd_rn((float)luma[(size_t)y * pitch + x], -k.y_off), k.y_scale);
    const float cb = __fmul_rn(__fadd_rn(u, -128.0f), k.c_scale);
    const float cr = __fmul_rn(__fadd_rn(v, -128.0f), k.c_scale);
    const float r = __fadd_rn(yl, __fmul_rn(k.r_cr, cr));
    const float g = __fadd_rn(__fadd_rn(yl, -__fmul_rn(k.g_cb, cb)), -__fmul_rn(k.g_cr, cr));
    const float b = __fadd_rn(yl, __fmul_rn(k.b_cb, cb));
    unsigned char* o = dst + (size_t)y * dpitch + 3 * x;
    o[0] = pd_v_u8(bgr ? b : r);
    o[1] = pd_v_u8(g);
    o[2] = pd_v_u8(bgr ? r : b);
}

// Slot 1034: (luma, chroma, pitch, w, h, color, dst, dst_pitch, dst_bgr,
// stream). luma and chroma are the surface's planes (chroma = luma +
// pitch * the surface's aligned height); w x h is the picture.
PD_EXPORT int pd_video_nv12_rgb(const void* luma, const void* chroma, uint32_t pitch, uint32_t w,
                                uint32_t h, const PdVideoColor* color, void* dst, uint32_t dpitch,
                                uint32_t dst_bgr, void* stream) {
    if (!luma || !chroma || !color || !dst || w == 0 || h == 0 || pitch < w || dpitch < 3 * w)
        return (int)cudaErrorInvalidValue;
    const dim3 block(32, 8);
    const dim3 grid((w + 31) / 32, (h + 7) / 8);
    pd_video_nv12_rgb_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const unsigned char*)luma, (const unsigned char*)chroma, pitch, (int)w, (int)h, *color,
        (unsigned char*)dst, dpitch, (int)dst_bgr);
    return (int)cudaGetLastError();
}

// The reference conversion (slot 1098): what transformers' PyAV frames and
// FFmpeg's unscaled yuv420p -> rgb24 path compute - chroma REPLICATED over
// its 2 x 2 luma block (no siting, no interpolation), the same explicitly
// rounded f32 matrix as slot 1034. A video model trained on those frames
// sees them again; a camera picture keeps slot 1034's interpolation.
__global__ void pd_video_nv12_rgb_ref_kernel(const unsigned char* __restrict__ luma,
                                             const unsigned char* __restrict__ chroma,
                                             uint32_t pitch, int w, int h, PdVideoColor k,
                                             unsigned char* __restrict__ dst, uint32_t dpitch,
                                             int bgr) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const unsigned char* c = chroma + (size_t)(y >> 1) * pitch + 2 * (x >> 1);
    const float yl = __fmul_rn(__fadd_rn((float)luma[(size_t)y * pitch + x], -k.y_off), k.y_scale);
    const float cb = __fmul_rn(__fadd_rn((float)c[0], -128.0f), k.c_scale);
    const float cr = __fmul_rn(__fadd_rn((float)c[1], -128.0f), k.c_scale);
    const float r = __fadd_rn(yl, __fmul_rn(k.r_cr, cr));
    const float g = __fadd_rn(__fadd_rn(yl, -__fmul_rn(k.g_cb, cb)), -__fmul_rn(k.g_cr, cr));
    const float b = __fadd_rn(yl, __fmul_rn(k.b_cb, cb));
    unsigned char* o = dst + (size_t)y * dpitch + 3 * x;
    o[0] = pd_v_u8(bgr ? b : r);
    o[1] = pd_v_u8(g);
    o[2] = pd_v_u8(bgr ? r : b);
}

// Slot 1098: slot 1034's arguments, replicated chroma.
PD_EXPORT int pd_video_nv12_rgb_ref(const void* luma, const void* chroma, uint32_t pitch,
                                    uint32_t w, uint32_t h, const PdVideoColor* color, void* dst,
                                    uint32_t dpitch, uint32_t dst_bgr, void* stream) {
    if (!luma || !chroma || !color || !dst || w == 0 || h == 0 || pitch < w || dpitch < 3 * w)
        return (int)cudaErrorInvalidValue;
    const dim3 block(32, 8);
    const dim3 grid((w + 31) / 32, (h + 7) / 8);
    pd_video_nv12_rgb_ref_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const unsigned char*)luma, (const unsigned char*)chroma, pitch, (int)w, (int)h, *color,
        (unsigned char*)dst, dpitch, (int)dst_bgr);
    return (int)cudaGetLastError();
}
