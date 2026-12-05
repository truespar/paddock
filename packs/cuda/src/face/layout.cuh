// face/layout.cuh - moving NHWC planes about for PP-OCRv6 (the MRZ read):
// pooling (max or average, rectangular windows and strides, PyTorch's -inf
// padding or the zero padding F.pad puts in front of a pool), integer-factor
// nearest upsampling into a channel slice of a wider plane (the detector
// neck's concat of four upsampled maps), and the 2 x 2 depth-to-space that
// finishes a 2 x 2 / 2 transposed conv run as a 1 x 1 conv to 4 c channels.
// A thread an output (pixel, channel); memory-bound, f32 or f16 planes.
// The whole-plane channel mean (squeeze-and-excitation's pool, over planes of
// 100K+ pixels in the detector) is a block reduction of its own. Also the
// recognizer's CTC log-probabilities over a class subset.

struct PdFaceLayout {
    const void* in;
    void* out;
    uint32_t n, c;                       // images, channels moved
    uint32_t ih, iw, in_cstride, in_coff;
    uint32_t oh, ow, out_cstride, out_coff;
    // 0 max pool, 1 average pool, 2 nearest upsample (oh / ih and ow / iw
    // whole), 3 depth-to-space 2 x 2 (out channel c of pixel (2y + dy,
    // 2x + dx) is in channel (dy * 2 + dx) * c + c of pixel (y, x)), 4 the
    // mean over the whole plane (oh = ow = 1)
    uint32_t op;
    uint32_t kh, kw, sh, sw, pad_t, pad_l;  // the pools'
    uint32_t pad_zero;                   // pools: past the plane reads 0 (else it is skipped)
    uint32_t f32io;
};

template <bool F32>
__global__ void __launch_bounds__(256) pd_face_layout_kernel(const PdFaceLayout a) {
    using T = typename std::conditional<F32, float, __half>::type;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)a.n * a.oh * a.ow * a.c;
    if (i >= total) return;
    const uint32_t ch = (uint32_t)(i % a.c);
    const uint64_t row = i / a.c;
    const uint32_t ox = (uint32_t)(row % a.ow), t = (uint32_t)(row / a.ow), oy = t % a.oh, img = t / a.oh;
    const T* in = (const T*)a.in + (size_t)img * a.ih * a.iw * a.in_cstride + a.in_coff;
    auto at = [&](uint32_t y, uint32_t x, uint32_t c) -> float {
        const T v = in[((size_t)y * a.iw + x) * a.in_cstride + c];
        if constexpr (F32) return v;
        else return __half2float(v);
    };
    float v = 0.0f;
    if (a.op <= 1u) {
        const bool mx = a.op == 0u;
        float acc = mx ? -INFINITY : 0.0f;
        for (uint32_t ky = 0; ky < a.kh; ++ky) {
            const int iy = (int)(oy * a.sh + ky) - (int)a.pad_t;
            for (uint32_t kx = 0; kx < a.kw; ++kx) {
                const int ix = (int)(ox * a.sw + kx) - (int)a.pad_l;
                const bool ok = (unsigned)iy < a.ih && (unsigned)ix < a.iw;
                if (!ok && !a.pad_zero) continue;
                const float x = ok ? at((uint32_t)iy, (uint32_t)ix, ch) : 0.0f;
                acc = mx ? fmaxf(acc, x) : acc + x;
            }
        }
        // the average divides by the whole window (count_include_pad)
        v = mx ? acc : acc / (float)(a.kh * a.kw);
    } else if (a.op == 2u) {
        v = at(oy * a.ih / a.oh, ox * a.iw / a.ow, ch);
    } else {
        v = at(oy >> 1, ox >> 1, ((oy & 1u) * 2u + (ox & 1u)) * a.c + ch);
    }
    T* o = (T*)a.out + (((size_t)img * a.oh + oy) * a.ow + ox) * a.out_cstride + a.out_coff + ch;
    if constexpr (F32) *o = v;
    else *o = __float2half_rn(v);
}

// Op 4: a block per (image, 32 channels), 32 pixel lanes each summing every
// 32nd pixel, then a fixed tree over the lanes - deterministic, coalesced
// across the channels.
template <bool F32>
__global__ void __launch_bounds__(1024) pd_face_mean_kernel(const PdFaceLayout a) {
    using T = typename std::conditional<F32, float, __half>::type;
    __shared__ float red[32][33];
    const uint32_t img = blockIdx.x, ch = blockIdx.y * 32u + threadIdx.x;
    const uint32_t px = a.ih * a.iw;
    float acc = 0.0f;
    if (ch < a.c) {
        const T* in = (const T*)a.in + (size_t)img * px * a.in_cstride + a.in_coff + ch;
#pragma unroll 4
        for (uint32_t i = threadIdx.y; i < px; i += 32u) {
            const T v = in[(size_t)i * a.in_cstride];
            if constexpr (F32) acc += v;
            else acc += __half2float(v);
        }
    }
    red[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t s = 16u; s > 0u; s >>= 1) {
        if (threadIdx.y < s) red[threadIdx.y][threadIdx.x] += red[threadIdx.y + s][threadIdx.x];
        __syncthreads();
    }
    if (threadIdx.y == 0u && ch < a.c) {
        const float v = red[0][threadIdx.x] / (float)px;
        T* o = (T*)a.out + (size_t)img * a.out_cstride + a.out_coff + ch;
        if constexpr (F32) *o = v;
        else *o = __float2half_rn(v);
    }
}

// Slot 1045: the layout op `a.op` over NHWC planes (f32io: f32, else f16).
PD_EXPORT int pd_face_layout(const PdFaceLayout* p, void* stream) {
    const PdFaceLayout& a = *p;
    if (!a.in || !a.out || a.op > 4u || a.c == 0u || a.in_coff + (a.op == 3u ? 4u * a.c : a.c) > a.in_cstride ||
        a.out_coff + a.c > a.out_cstride)
        return (int)cudaErrorInvalidValue;
    if (a.op == 4u) {
        if (a.oh != 1u || a.ow != 1u || a.ih == 0u || a.iw == 0u) return (int)cudaErrorInvalidValue;
        if (a.n == 0u) return 0;
        const dim3 grid(a.n, (a.c + 31u) / 32u), block(32u, 32u);
        if (a.f32io) pd_face_mean_kernel<true><<<grid, block, 0, (cudaStream_t)stream>>>(a);
        else pd_face_mean_kernel<false><<<grid, block, 0, (cudaStream_t)stream>>>(a);
        return pd_launch_status();
    }
    if (a.op <= 1u && (a.kh == 0u || a.kw == 0u || a.sh == 0u || a.sw == 0u))
        return (int)cudaErrorInvalidValue;
    if (a.op == 2u && (a.ih == 0u || a.iw == 0u || a.oh % a.ih || a.ow % a.iw))
        return (int)cudaErrorInvalidValue;
    if (a.op == 3u && (a.oh != 2u * a.ih || a.ow != 2u * a.iw))
        return (int)cudaErrorInvalidValue;
    const uint64_t total = (uint64_t)a.n * a.oh * a.ow * a.c;
    if (total == 0u) return 0;
    const uint32_t grid = (uint32_t)((total + 255u) / 256u);
    if (a.f32io) pd_face_layout_kernel<true><<<grid, 256u, 0, (cudaStream_t)stream>>>(a);
    else pd_face_layout_kernel<false><<<grid, 256u, 0, (cudaStream_t)stream>>>(a);
    return pd_launch_status();
}

// One block a frame: the log-sum-exp over all `classes` logits (f32 [t][cstride]),
// then out[t][j] = logits[t][idx[j]] - lse for the k chosen classes - the CTC
// log-probabilities of the MRZ's 37 characters and blank in the full softmax,
// without writing the full softmax.
__global__ void __launch_bounds__(256) pd_ctc_subset_kernel(const float* __restrict__ logits, uint32_t cstride,
                                                            uint32_t classes, const uint32_t* __restrict__ idx,
                                                            uint32_t k, float* __restrict__ out) {
    __shared__ float red[256];
    const float* l = logits + (size_t)blockIdx.x * cstride;
    float m = -INFINITY;
    for (uint32_t c = threadIdx.x; c < classes; c += blockDim.x) m = fmaxf(m, l[c]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < classes; c += blockDim.x) sum += expf(l[c] - m);
    red[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float lse = m + logf(red[0]);
    for (uint32_t j = threadIdx.x; j < k; j += blockDim.x) out[(size_t)blockIdx.x * k + j] = l[idx[j]] - lse;
}

// Slot 1046: (logits, frames, cstride, classes, idx, k, out, stream) - see above.
PD_EXPORT int pd_ctc_subset(const float* logits, uint32_t frames, uint32_t cstride, uint32_t classes,
                            const uint32_t* idx, uint32_t k, float* out, void* stream) {
    if (!logits || !idx || !out || classes == 0u || classes > cstride || k == 0u) return (int)cudaErrorInvalidValue;
    if (frames == 0u) return 0;
    pd_ctc_subset_kernel<<<frames, 256u, 0, (cudaStream_t)stream>>>(logits, cstride, classes, idx, k, out);
    return pd_launch_status();
}
