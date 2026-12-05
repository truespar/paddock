// face/pixels.cuh - the faces lane's pixel geometry: the detector's letterbox
// resize, the similarity fit from five landmarks to the recognizer's
// template, and the warp that cuts the aligned face. Textually-included
// segment of the single pack translation unit; include order is pack.cu's.
//
// These pass the model the pixels its reference pipeline does, so each one
// is written to the OpenCV routine it replaces, operation for operation:
//
// - resize: OpenCV's own INTER_LINEAR for 8-bit (imgproc/resize.cpp): float
//   source coordinates from double scale factors, 11-bit fixed-point
//   horizontal weights, a vertical pass over the >> 4 row sums with the
//   16-bit multiply-high and the (v + 2) >> 2 round, the 2x INTER_AREA
//   shortcut, a straight copy at scale 1. (Hardware abstraction layers OpenCV
//   builds may swap in - KleidiCV on Arm - round differently by one level;
//   this is the algorithm OpenCV itself defines.)
// - warp: OpenCV 5's warpAffine INTER_LINEAR (imgproc/warp_kernels.simd.hpp):
//   the forward matrix inverted in double, cast to float, per-row offsets in
//   float, source coordinates by one fused multiply-add, floor + fraction,
//   the 2 x 2 taps zero outside the image (BORDER_CONSTANT 0), interpolated
//   by three fused multiply-adds and rounded half-to-even - bit-identical to
//   cv2.warpAffine given the same matrix.
// - similarity: Umeyama's least-squares similarity (scale, rotation,
//   translation) in closed form for 2-D, in double.
//
// Pixel planes are u8 HWC with 3 channels and a row pitch in bytes; `src_bgr`
// / `dst_bgr` name each plane's channel order and the kernels reorder on the
// way through (both resizers act per channel, so order and math commute).

// 1024: letterbox resize. src [sh][sw][3] (pitch spitch) -> the top-left
// dw x dh of a cw x ch canvas, zero elsewhere, `n` images of one size (dst
// planes back to back). 1037 places the picture at (ox, oy) instead (a
// centered letterbox).
__global__ void __launch_bounds__(256) pd_face_resize_kernel(
    const uint8_t* __restrict__ src, uint32_t sw, uint32_t sh, uint32_t spitch, uint32_t src_bgr,
    uint8_t* __restrict__ dst, uint32_t dw, uint32_t dh, uint32_t cw, uint32_t ch, uint32_t ox,
    uint32_t oy, uint32_t dst_bgr, uint32_t mode, double scale_x, double scale_y) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cw * ch) return;
    const uint32_t img = blockIdx.y;
    const uint32_t cx = i % cw, cy = i / cw;
    uint8_t* o = dst + ((size_t)img * ch * cw + i) * 3u;
    if (cx < ox || cy < oy || cx - ox >= dw || cy - oy >= dh) {
        o[0] = o[1] = o[2] = 0;
        return;
    }
    const uint32_t dx = cx - ox, dy = cy - oy;
    const uint8_t* s = src + (size_t)img * sh * spitch;
    const bool swap = src_bgr != dst_bgr;
    uint32_t v[3];
    if (mode == 0u) {  // same size: a copy
        const uint8_t* p = s + (size_t)dy * spitch + (size_t)dx * 3u;
        v[0] = p[0], v[1] = p[1], v[2] = p[2];
    } else if (mode == 1u) {  // exact 2x down: INTER_AREA's 2 x 2 mean
        const uint8_t* p0 = s + (size_t)(2u * dy) * spitch + (size_t)(2u * dx) * 3u;
        const uint8_t* p1 = p0 + spitch;
        for (int c = 0; c < 3; ++c) v[c] = (p0[c] + p0[c + 3] + p1[c] + p1[c + 3] + 2u) >> 2;
    } else {
        // horizontal taps (resize.cpp: fx = (float)((dx + 0.5) * scale - 0.5))
        const float fx0 = (float)__dsub_rn(__dmul_rn((double)dx + 0.5, scale_x), 0.5);
        int sx = (int)floorf(fx0);
        float fx = __fsub_rn(fx0, (float)sx);
        if (sx < 0) fx = 0.0f, sx = 0;
        if (sx >= (int)sw - 1) fx = 0.0f, sx = (int)sw - 1;
        const int a0 = __float2int_rn(__fmul_rn(__fsub_rn(1.0f, fx), 2048.0f));
        const int a1 = __float2int_rn(__fmul_rn(fx, 2048.0f));
        const int sx1 = sx + 1 < (int)sw ? sx + 1 : sx;
        const float fy0 = (float)__dsub_rn(__dmul_rn((double)dy + 0.5, scale_y), 0.5);
        const int sy = (int)floorf(fy0);
        const float fy = __fsub_rn(fy0, (float)sy);
        const int b0 = __float2int_rn(__fmul_rn(__fsub_rn(1.0f, fy), 2048.0f));
        const int b1 = __float2int_rn(__fmul_rn(fy, 2048.0f));
        const int r0 = min(max(sy, 0), (int)sh - 1), r1 = min(max(sy + 1, 0), (int)sh - 1);
        const uint8_t* q0 = s + (size_t)r0 * spitch;
        const uint8_t* q1 = s + (size_t)r1 * spitch;
        for (int c = 0; c < 3; ++c) {
            const int h0 = q0[sx * 3 + c] * a0 + (a1 ? q0[sx1 * 3 + c] * a1 : 0);
            const int h1 = q1[sx * 3 + c] * a0 + (a1 ? q1[sx1 * 3 + c] * a1 : 0);
            const int t = ((b0 * (h0 >> 4)) >> 16) + ((b1 * (h1 >> 4)) >> 16);
            v[c] = (uint32_t)min(max((t + 2) >> 2, 0), 255);
        }
    }
    o[0] = (uint8_t)v[swap ? 2 : 0];
    o[1] = (uint8_t)v[1];
    o[2] = (uint8_t)v[swap ? 0 : 2];
}

static int pd_face_resize_go(const void* src, uint32_t sw, uint32_t sh, uint32_t spitch,
                             uint32_t src_bgr, void* dst, uint32_t dw, uint32_t dh, uint32_t cw,
                             uint32_t ch, uint32_t ox, uint32_t oy, uint32_t dst_bgr, uint32_t n,
                             void* stream) {
    if (sw == 0u || sh == 0u || dw == 0u || dh == 0u || ox + dw > cw || oy + dh > ch || n == 0u ||
        spitch < sw * 3u)
        return (int)cudaErrorInvalidValue;
    // resize.cpp's election: copy at scale 1, the INTER_AREA 2 x 2 mean when
    // both factors are exactly 2, INTER_LINEAR otherwise
    const double inv_x = (double)dw / sw, inv_y = (double)dh / sh;
    const double scale_x = 1.0 / inv_x, scale_y = 1.0 / inv_y;
    const int ix = (int)lrint(scale_x), iy = (int)lrint(scale_y);
    const bool area_fast = fabs(scale_x - ix) < DBL_EPSILON && fabs(scale_y - iy) < DBL_EPSILON;
    uint32_t mode = 2u;
    if (dw == sw && dh == sh) mode = 0u;
    else if (area_fast && ix == 2 && iy == 2) mode = 1u;
    const dim3 grid((cw * ch + 255u) / 256u, n);
    pd_face_resize_kernel<<<grid, 256u, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)src, sw, sh, spitch, src_bgr, (uint8_t*)dst, dw, dh, cw, ch, ox, oy, dst_bgr,
        mode, scale_x, scale_y);
    return pd_launch_status();
}

PD_EXPORT int pd_face_resize(const void* src, uint32_t sw, uint32_t sh, uint32_t spitch,
                             uint32_t src_bgr, void* dst, uint32_t dw, uint32_t dh, uint32_t cw,
                             uint32_t ch, uint32_t dst_bgr, uint32_t n, void* stream) {
    return pd_face_resize_go(src, sw, sh, spitch, src_bgr, dst, dw, dh, cw, ch, 0u, 0u, dst_bgr, n,
                             stream);
}

// Slot 1037: slot 1024 with the picture at (ox, oy) of the canvas.
PD_EXPORT int pd_face_resize_at(const void* src, uint32_t sw, uint32_t sh, uint32_t spitch,
                                uint32_t src_bgr, void* dst, uint32_t dw, uint32_t dh, uint32_t cw,
                                uint32_t ch, uint32_t ox, uint32_t oy, uint32_t dst_bgr, uint32_t n,
                                void* stream) {
    return pd_face_resize_go(src, sw, sh, spitch, src_bgr, dst, dw, dh, cw, ch, ox, oy, dst_bgr, n,
                             stream);
}

// 1025: aligned crops. `m` f64 [n][6] forward matrices (source -> crop, as
// cv2.warpAffine takes them), each face from image img_of[n] of the
// [images][sh][sw][3] plane, into dst [n][oh][ow][3].
__global__ void __launch_bounds__(128) pd_face_warp_kernel(
    const uint8_t* __restrict__ src, uint32_t sw, uint32_t sh, uint32_t spitch, uint32_t src_bgr,
    const double* __restrict__ m, const uint32_t* __restrict__ img_of, uint8_t* __restrict__ dst,
    uint32_t ow, uint32_t oh, uint32_t dst_bgr) {
    const uint32_t f = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ow * oh) return;
    const uint32_t x = i % ow, y = i / ow;
    // cv::warpAffine's inversion (no WARP_INVERSE_MAP), in double
    double M[6];
    for (int k = 0; k < 6; ++k) M[k] = m[(size_t)f * 6 + k];
    {
        double D = __dsub_rn(__dmul_rn(M[0], M[4]), __dmul_rn(M[1], M[3]));
        D = D != 0.0 ? 1.0 / D : 0.0;
        const double A11 = __dmul_rn(M[4], D), A22 = __dmul_rn(M[0], D);
        M[0] = A11;
        M[1] = __dmul_rn(M[1], -D);
        M[3] = __dmul_rn(M[3], -D);
        M[4] = A22;
        const double b1 = __dsub_rn(__dmul_rn(-M[0], M[2]), __dmul_rn(M[1], M[5]));
        const double b2 = __dsub_rn(__dmul_rn(-M[3], M[2]), __dmul_rn(M[4], M[5]));
        M[2] = b1;
        M[5] = b2;
    }
    float Mf[6];
    for (int k = 0; k < 6; ++k) Mf[k] = (float)M[k];
    const float yf = (float)y;
    const float mx = __fadd_rn(__fmul_rn(yf, Mf[1]), Mf[2]);
    const float my = __fadd_rn(__fmul_rn(yf, Mf[4]), Mf[5]);
    const float sx = __fmaf_rn(Mf[0], (float)x, mx);
    const float sy = __fmaf_rn(Mf[3], (float)x, my);
    const int ix = (int)floorf(sx), iy = (int)floorf(sy);
    const float ax = __fsub_rn(sx, (float)ix), ay = __fsub_rn(sy, (float)iy);
    const uint8_t* s = src + (size_t)img_of[f] * sh * spitch;
    float p[4][3];
    for (int t = 0; t < 4; ++t) {
        const int yy = iy + (t >> 1), xx = ix + (t & 1);
        const bool ok = (unsigned)xx < sw && (unsigned)yy < sh;
        const uint8_t* q = s + (size_t)(ok ? yy : 0) * spitch + (size_t)(ok ? xx : 0) * 3u;
        for (int c = 0; c < 3; ++c) p[t][c] = ok ? (float)q[c] : 0.0f;
    }
    uint8_t* o = dst + ((size_t)f * oh * ow + i) * 3u;
    const bool swap = src_bgr != dst_bgr;
    for (int c = 0; c < 3; ++c) {
        const float f0 = __fmaf_rn(ax, __fsub_rn(p[1][c], p[0][c]), p[0][c]);
        const float f1 = __fmaf_rn(ax, __fsub_rn(p[3][c], p[2][c]), p[2][c]);
        const float v = __fmaf_rn(ay, __fsub_rn(f1, f0), f0);
        const int r = min(max(__float2int_rn(v), 0), 255);
        o[swap ? 2 - c : c] = (uint8_t)r;
    }
}

PD_EXPORT int pd_face_warp(const void* src, uint32_t sw, uint32_t sh, uint32_t spitch,
                           uint32_t src_bgr, const void* m, const void* img_of, uint32_t n,
                           void* dst, uint32_t ow, uint32_t oh, uint32_t dst_bgr, void* stream) {
    if (sw == 0u || sh == 0u || ow == 0u || oh == 0u || spitch < sw * 3u)
        return (int)cudaErrorInvalidValue;
    if (n == 0u) return 0;
    const dim3 grid((ow * oh + 127u) / 128u, n);
    pd_face_warp_kernel<<<grid, 128u, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)src, sw, sh, spitch, src_bgr, (const double*)m, (const uint32_t*)img_of,
        (uint8_t*)dst, ow, oh, dst_bgr);
    return pd_launch_status();
}

// 1026: the similarity from each face's five landmarks (f32 [n][5][2], the
// detector's) to the template (f32 [5][2], already at the crop's size), as
// f64 [n][6] forward matrices. Umeyama with scale, 2-D closed form: with
// A = dst_c^T src_c / 5 = [[a, b], [c, d]], the best PROPER rotation (det
// +1 - Umeyama's d = diag(1, -1) when det A < 0 keeps it one) maximizes
// tr(R^T A) = cos t (a + d) + sin t (c - b), so t = atan2(c - b, a + d) for
// either sign of det A, and that maximum, hypot(a + d, c - b), is the
// singular-value sum S . d (s1 + s2, or s1 - s2 when det A < 0) - the scale
// is it over the source variance. `lm_stride` floats between faces (the
// detector rows carry box and score before the landmarks).
__global__ void pd_face_similarity_kernel(const float* __restrict__ lm, uint32_t lm_stride,
                                          const float* __restrict__ tpl, double* __restrict__ m,
                                          uint32_t n) {
    const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= n) return;
    const float* s = lm + (size_t)f * lm_stride;
    double smx = 0, smy = 0, dmx = 0, dmy = 0;
    for (int k = 0; k < 5; ++k) {
        smx += s[2 * k], smy += s[2 * k + 1], dmx += tpl[2 * k], dmy += tpl[2 * k + 1];
    }
    smx /= 5, smy /= 5, dmx /= 5, dmy /= 5;
    double a = 0, b = 0, c = 0, d = 0, var = 0;
    for (int k = 0; k < 5; ++k) {
        const double sx = s[2 * k] - smx, sy = s[2 * k + 1] - smy;
        const double tx = tpl[2 * k] - dmx, ty = tpl[2 * k + 1] - dmy;
        a += tx * sx, b += tx * sy, c += ty * sx, d += ty * sy;
        var += sx * sx + sy * sy;
    }
    a /= 5, b /= 5, c /= 5, d /= 5, var /= 5;
    const double ssum = hypot(a + d, c - b);
    const double th = atan2(c - b, a + d);
    const double r00 = cos(th), r01 = -sin(th), r10 = sin(th), r11 = cos(th);
    const double scale = var > 0.0 ? ssum / var : 0.0;
    double* o = m + (size_t)f * 6;
    o[0] = scale * r00, o[1] = scale * r01;
    o[3] = scale * r10, o[4] = scale * r11;
    o[2] = dmx - scale * (r00 * smx + r01 * smy);
    o[5] = dmy - scale * (r10 * smx + r11 * smy);
}

PD_EXPORT int pd_face_similarity(const void* lm, uint32_t lm_stride, const void* tpl, void* m,
                                 uint32_t n, void* stream) {
    if (n == 0u) return 0;
    pd_face_similarity_kernel<<<(n + 63u) / 64u, 64u, 0, (cudaStream_t)stream>>>(
        (const float*)lm, lm_stride, (const float*)tpl, (double*)m, n);
    return pd_launch_status();
}
