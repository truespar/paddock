// face/heads.cuh - what turns the faces lane's network outputs into answers:
// RetinaFace's anchor decode, the score sort and greedy NMS, and the
// embedding's unit vector. Textually-included segment of the single pack
// translation unit; include order is pack.cu's.
//
// The arithmetic follows the reference pipeline's NumPy, dtype for dtype:
// the priors are float32 roundings of double expressions, the box / landmark
// decode is float32, the scale back to the source image is float64 (an int64
// scale array promotes it) cast to float32 at the end, the score is the
// two-way softmax, NMS uses the +1 pixel-area convention.

// 1030: decode one RetinaFace pass. `head` f32 holds the three levels' head
// convs level-major - [level][n][fh * fw][32], each pixel's 32 columns the
// class pairs of its two anchors, their 4 box deltas and 10 landmark deltas
// (the three heads' convs side by side). Priors are numbered as the
// reference's table (level, then y, x, anchor) and rebuilt here from the
// canvas size (steps 8 / 16 / 32, min sizes {16, 32} / {64, 128} /
// {256, 512}, variances 0.1 / 0.2). A prior scoring above `conf` lands in its
// image's candidate list cand[n][cap][16] (score, x1 y1 x2 y2, 10 landmark
// coordinates, the prior index's bits), counted in count[n]; boxes scale back
// by canvas size / factor[n].
struct PdFacePrior {
    float p[4];        // cx, cy, s_kx, s_ky (canvas-relative)
    uint32_t level, cell, anchor, fw, fh;
};

__device__ __forceinline__ PdFacePrior pd_face_prior(uint32_t idx, uint32_t cw, uint32_t ch) {
    const uint32_t steps[3] = {8u, 16u, 32u};
    const uint32_t mins[3][2] = {{16u, 32u}, {64u, 128u}, {256u, 512u}};
    PdFacePrior r{};
    uint32_t base = 0;
    for (uint32_t l = 0; l < 3u; ++l) {
        const uint32_t fh = (ch + steps[l] - 1) / steps[l], fw = (cw + steps[l] - 1) / steps[l];
        const uint32_t cnt = fh * fw * 2u;
        if (idx < base + cnt || l == 2u) {
            const uint32_t q = idx - base, a = q & 1u, cell = q >> 1, y = cell / fw, x = cell % fw;
            r.p[0] = (float)(((double)x + 0.5) * steps[l] / cw);
            r.p[1] = (float)(((double)y + 0.5) * steps[l] / ch);
            r.p[2] = (float)((double)mins[l][a] / cw);
            r.p[3] = (float)((double)mins[l][a] / ch);
            r.level = l, r.cell = cell, r.anchor = a, r.fw = fw, r.fh = fh;
            return r;
        }
        base += cnt;
    }
    return r;
}

__global__ void __launch_bounds__(256) pd_face_retina_decode_kernel(
    const float* __restrict__ head, uint32_t priors, uint32_t cw, uint32_t ch, uint32_t n,
    const double* __restrict__ factor, float conf, float* __restrict__ cand, uint32_t cap,
    uint32_t* __restrict__ count) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t img = blockIdx.y;
    if (p >= priors) return;
    const PdFacePrior pr = pd_face_prior(p, cw, ch);
    // the level's rows start past the earlier levels' n images
    size_t row = 0;
    for (uint32_t l = 0; l < pr.level; ++l) {
        const uint32_t st = 8u << l;
        row += (size_t)n * ((ch + st - 1) / st) * ((cw + st - 1) / st);
    }
    row += (size_t)img * pr.fh * pr.fw + pr.cell;
    const float* h = head + row * 32u;
    const uint32_t a = pr.anchor;
    // the anchor's class pair: softmax, the face column
    const float l0 = h[2u * a], l1 = h[2u * a + 1u];
    const float mx = fmaxf(l0, l1);
    const float e0 = expf(l0 - mx), e1 = expf(l1 - mx);
    const float score = e1 / (e0 + e1);
    if (!(score > conf)) return;
    const uint32_t slot = atomicAdd(&count[img], 1u);
    if (slot >= cap) return;
    const float* lc = h + 4u + 4u * a;
    const float* lm = h + 12u + 10u * a;
    const float v0 = 0.1f, v1 = 0.2f;
    const float cx = __fadd_rn(pr.p[0], __fmul_rn(__fmul_rn(lc[0], v0), pr.p[2]));
    const float cy = __fadd_rn(pr.p[1], __fmul_rn(__fmul_rn(lc[1], v0), pr.p[3]));
    const float w = __fmul_rn(pr.p[2], expf(__fmul_rn(lc[2], v1)));
    const float hh = __fmul_rn(pr.p[3], expf(__fmul_rn(lc[3], v1)));
    const float bx[4] = {__fsub_rn(cx, w / 2.0f), __fsub_rn(cy, hh / 2.0f), __fadd_rn(cx, w / 2.0f),
                         __fadd_rn(cy, hh / 2.0f)};
    const double f = factor[img];
    float* o = cand + ((size_t)img * cap + slot) * 16u;
    o[0] = score;
    for (int k = 0; k < 4; ++k) o[1 + k] = (float)((double)bx[k] * (double)(k & 1 ? ch : cw) / f);
    for (int k = 0; k < 5; ++k) {
        const float px = __fadd_rn(pr.p[0], __fmul_rn(__fmul_rn(lm[2 * k], v0), pr.p[2]));
        const float py = __fadd_rn(pr.p[1], __fmul_rn(__fmul_rn(lm[2 * k + 1], v0), pr.p[3]));
        o[5 + 2 * k] = (float)((double)px * cw / f);
        o[6 + 2 * k] = (float)((double)py * ch / f);
    }
    o[15] = __uint_as_float(p);
}

PD_EXPORT int pd_face_retina_decode(const void* head, uint32_t priors, uint32_t cw, uint32_t ch,
                                    const void* factor, float conf, void* cand, uint32_t cap,
                                    void* count, uint32_t n, void* stream) {
    if (n == 0u || priors == 0u) return 0;
    const cudaError_t e = cudaMemsetAsync(count, 0, (size_t)n * 4u, (cudaStream_t)stream);
    if (e != cudaSuccess) return (int)e;
    const dim3 grid((priors + 255u) / 256u, n);
    pd_face_retina_decode_kernel<<<grid, 256u, 0, (cudaStream_t)stream>>>(
        (const float*)head, priors, cw, ch, n, (const double*)factor, conf, (float*)cand, cap,
        (uint32_t*)count);
    return pd_launch_status();
}

// 1031: per image, the candidates sorted by score (ties by prior index - the
// atomic landing order is not deterministic, this is), the first `pre_k`
// greedily suppressed at IoU > `iou` (areas with the +1 convention), the
// first `post_k` survivors written to faces[n][post_k][15] (box, score,
// landmarks) with their number in nfaces[n]. One block an image; the sort is
// a bitonic network over `keys` (scratch u64 [n][kcap], kcap a power of two
// >= cap), the suppression a block-wide sweep a kept box.
__global__ void __launch_bounds__(1024) pd_face_nms_kernel(
    const float* __restrict__ cand, uint32_t cap, const uint32_t* __restrict__ count,
    unsigned long long* __restrict__ keys, uint32_t kcap, uint32_t pre_k, uint32_t post_k, float iou,
    float* __restrict__ faces, uint32_t* __restrict__ nfaces, unsigned char* __restrict__ dead) {
    const uint32_t img = blockIdx.x, tid = threadIdx.x;
    const uint32_t cnt = min(count[img], cap);
    uint32_t np2 = 1;
    while (np2 < cnt) np2 <<= 1;
    unsigned long long* k = keys + (size_t)img * kcap;
    const float* c = cand + (size_t)img * cap * 16u;
    for (uint32_t i = tid; i < np2; i += blockDim.x) {
        if (i < cnt) {
            // score descending, then prior index ascending, as one ascending key
            const uint32_t sb = __float_as_uint(c[(size_t)i * 16u]);
            const uint32_t pi = __float_as_uint(c[(size_t)i * 16u + 15u]);
            k[i] = ((unsigned long long)(0xFFFFFFFFu - sb) << 32) | ((unsigned long long)pi << 14) | i;
        } else {
            k[i] = ~0ull;
        }
    }
    __syncthreads();
    for (uint32_t size = 2; size <= np2; size <<= 1)
        for (uint32_t stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint32_t i = tid; i < np2; i += blockDim.x) {
                const uint32_t j = i ^ stride;
                if (j > i) {
                    const bool up = (i & size) == 0;
                    const unsigned long long a = k[i], b = k[j];
                    if ((a > b) == up) k[i] = b, k[j] = a;
                }
            }
            __syncthreads();
        }
    const uint32_t K = min(cnt, pre_k);
    unsigned char* dd = dead + (size_t)img * cap;
    for (uint32_t i = tid; i < K; i += blockDim.x) dd[i] = 0;
    __shared__ uint32_t kept;
    if (tid == 0) kept = 0;
    __syncthreads();
    float* fo = faces + (size_t)img * post_k * 15u;
    for (uint32_t i = 0; i < K; ++i) {
        if (dd[i]) continue;  // uniform: written before the barrier below
        const float* bi = c + (size_t)(k[i] & 0x3FFFu) * 16u;
        if (tid == 0) {
            if (kept < post_k) {
                float* f = fo + (size_t)kept * 15u;
                f[0] = bi[1], f[1] = bi[2], f[2] = bi[3], f[3] = bi[4], f[4] = bi[0];
                for (int q = 0; q < 10; ++q) f[5 + q] = bi[5 + q];
            }
            ++kept;
        }
        const float ai = (bi[3] - bi[1] + 1.0f) * (bi[4] - bi[2] + 1.0f);
        for (uint32_t j = i + 1 + tid; j < K; j += blockDim.x) {
            if (dd[j]) continue;
            const float* bj = c + (size_t)(k[j] & 0x3FFFu) * 16u;
            const float xx1 = fmaxf(bi[1], bj[1]), yy1 = fmaxf(bi[2], bj[2]);
            const float xx2 = fminf(bi[3], bj[3]), yy2 = fminf(bi[4], bj[4]);
            const float w = fmaxf(0.0f, xx2 - xx1 + 1.0f), h = fmaxf(0.0f, yy2 - yy1 + 1.0f);
            const float inter = w * h;
            const float aj = (bj[3] - bj[1] + 1.0f) * (bj[4] - bj[2] + 1.0f);
            const float ovr = inter / (ai + aj - inter);
            if (!(ovr <= iou)) dd[j] = 1;
        }
        __syncthreads();
    }
    if (tid == 0) nfaces[img] = min(kept, post_k);
}

PD_EXPORT int pd_face_nms(const void* cand, uint32_t cap, const void* count, void* keys,
                          uint32_t kcap, uint32_t pre_k, uint32_t post_k, float iou, void* faces,
                          void* nfaces, void* dead, uint32_t n, void* stream) {
    if (n == 0u) return 0;
    if (cap > kcap || cap > 0x4000u || (kcap & (kcap - 1u))) return (int)cudaErrorInvalidValue;
    pd_face_nms_kernel<<<n, 1024u, 0, (cudaStream_t)stream>>>(
        (const float*)cand, cap, (const uint32_t*)count, (unsigned long long*)keys, kcap, pre_k,
        post_k, iou, (float*)faces, (uint32_t*)nfaces, (unsigned char*)dead);
    return pd_launch_status();
}

// 1032: rows of f32 [rows][dim] to unit length in place (a zero row stays
// zero), the sum of squares in a fixed tree.
__global__ void __launch_bounds__(256) pd_face_l2norm_kernel(float* __restrict__ x, uint32_t dim) {
    __shared__ float red[256];
    float* r = x + (size_t)blockIdx.x * dim;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += 256u) ss = fmaf(r[i], r[i], ss);
    red[threadIdx.x] = ss;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float nrm = sqrtf(red[0]);
    if (nrm > 0.0f)
        for (uint32_t i = threadIdx.x; i < dim; i += 256u) r[i] = r[i] / nrm;
}

PD_EXPORT int pd_face_l2norm(void* x, uint32_t rows, uint32_t dim, void* stream) {
    if (rows == 0u || dim == 0u) return 0;
    pd_face_l2norm_kernel<<<rows, 256u, 0, (cudaStream_t)stream>>>((float*)x, dim);
    return pd_launch_status();
}
