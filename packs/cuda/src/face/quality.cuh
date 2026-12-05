// face/quality.cuh - the per-face statistics behind the documented quality
// signals (brightness = mean gray / 255, sharpness from the variance of the
// gray crop's Laplacian). Textually-included segment of the single pack
// translation unit; include order is pack.cu's.
//
// The crop is the box's pixels, [floor(x1), ceil(x2)) x [floor(y1), ceil(y2))
// clipped to the picture. Gray is OpenCV's BGR2GRAY for 8-bit ((1868 B +
// 9617 G + 4899 R + 8192) >> 14), the Laplacian its 3 x 3 aperture (ksize 1:
// [[0, 1, 0], [1, -4, 1], [0, 1, 0]]) with BORDER_REFLECT_101 at the crop's
// edges. Both are integers, so the sums are exact (int64) and the host's
// mean / variance carry no accumulation-order noise.

__device__ __forceinline__ int pd_fq_reflect101(int i, int n) {
    if (n == 1) return 0;
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}

__device__ __forceinline__ int pd_fq_gray(const uint8_t* p, uint32_t bgr) {
    const int b = bgr ? p[0] : p[2], g = p[1], r = bgr ? p[2] : p[0];
    return (b * 1868 + g * 9617 + r * 4899 + 8192) >> 14;
}

// 1033: per face f (box f32 [n][4] x1 y1 x2 y2, a box every `box_stride`
// floats) of the picture [sh][sw][3] (pitch spitch, channel order src_bgr):
// out i64 [n][4] = pixels, sum gray, sum laplacian, sum laplacian^2.
__global__ void __launch_bounds__(256) pd_face_quality_kernel(
    const uint8_t* __restrict__ src, uint32_t sw, uint32_t sh, uint32_t spitch, uint32_t src_bgr,
    const float* __restrict__ box, uint32_t box_stride, long long* __restrict__ out) {
    const uint32_t f = blockIdx.x;
    const float* b = box + (size_t)f * box_stride;
    const int x1 = max(0, (int)floorf(b[0])), y1 = max(0, (int)floorf(b[1]));
    const int x2 = min((int)sw, (int)ceilf(b[2])), y2 = min((int)sh, (int)ceilf(b[3]));
    const int w = x2 - x1, h = y2 - y1;
    long long sg = 0, sl = 0, sq = 0;
    if (w > 0 && h > 0) {
        for (int i = threadIdx.x; i < w * h; i += blockDim.x) {
            const int x = i % w, y = i / w;
            auto gray = [&](int yy, int xx) {
                const int cy = pd_fq_reflect101(yy, h) + y1, cx = pd_fq_reflect101(xx, w) + x1;
                return pd_fq_gray(src + (size_t)cy * spitch + (size_t)cx * 3u, src_bgr);
            };
            const int c = gray(y, x);
            const int lap = gray(y - 1, x) + gray(y + 1, x) + gray(y, x - 1) + gray(y, x + 1) - 4 * c;
            sg += c;
            sl += lap;
            sq += (long long)lap * lap;
        }
    }
    __shared__ long long red[3][256];
    red[0][threadIdx.x] = sg, red[1][threadIdx.x] = sl, red[2][threadIdx.x] = sq;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (threadIdx.x < s)
            for (int k = 0; k < 3; ++k) red[k][threadIdx.x] += red[k][threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        long long* o = out + (size_t)f * 4u;
        o[0] = (w > 0 && h > 0) ? (long long)w * h : 0;
        o[1] = red[0][0], o[2] = red[1][0], o[3] = red[2][0];
    }
}

PD_EXPORT int pd_face_quality(const void* src, uint32_t sw, uint32_t sh, uint32_t spitch,
                              uint32_t src_bgr, const void* box, uint32_t box_stride, void* out,
                              uint32_t n, void* stream) {
    if (sw == 0u || sh == 0u || spitch < sw * 3u) return (int)cudaErrorInvalidValue;
    if (n == 0u) return 0;
    pd_face_quality_kernel<<<n, 256u, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)src, sw, sh, spitch, src_bgr, (const float*)box, box_stride,
        (long long*)out);
    return pd_launch_status();
}
