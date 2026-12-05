// Segmentation heads' feature-map ops (BiSeNet face parsing and the
// mattes): resampling at torch's interpolate arithmetic, with an optional
// per-(image, channel) affine folded in (an attention gate and an added
// pooled context commute with resampling - the weights sum to one), and the
// class mask: logits resampled to the output and argmaxed in one pass.
//
// torch's interpolate, float: nearest src = min(floor(dst * (in / out)),
// in - 1); bilinear align_corners src = dst * ((in - 1) / (out - 1));
// bilinear half-pixel src = max((dst + 0.5) * (in / out) - 0.5, 0); i0 =
// floor(src), l1 = src - i0, l0 = 1 - l1, i1 = min(i0 + 1, in - 1); value =
// h0 * (w0 * v00 + w1 * v01) + h1 * (w0 * v10 + w1 * v11).

struct PdFaceInterp {
    uint32_t i0, i1;
    float l0, l1;
};

__device__ __forceinline__ PdFaceInterp pd_face_interp(uint32_t dst, uint32_t in, uint32_t out,
                                                       uint32_t mode) {
    PdFaceInterp r;
    if (mode == 0u) {
        const float s = (float)in / (float)out;
        r.i0 = min((uint32_t)floorf((float)dst * s), in - 1u);
        r.i1 = r.i0;
        r.l0 = 1.0f;
        r.l1 = 0.0f;
        return r;
    }
    float src;
    if (mode == 1u) {
        const float s = out > 1u ? (float)(in - 1u) / (float)(out - 1u) : 0.0f;
        src = s * (float)dst;
    } else {
        const float s = (float)in / (float)out;
        src = fmaxf(s * ((float)dst + 0.5f) - 0.5f, 0.0f);
    }
    r.i0 = min((uint32_t)src, in - 1u);
    r.i1 = min(r.i0 + 1u, in - 1u);
    r.l1 = src - (float)r.i0;
    r.l0 = 1.0f - r.l1;
    return r;
}

template <bool F32>
__global__ void __launch_bounds__(256) pd_face_upsample_kernel(const void* __restrict__ xv, void* __restrict__ ov,
                                                               uint32_t ih, uint32_t iw, uint32_t oh,
                                                               uint32_t ow, uint32_t c,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ add, uint32_t mode,
                                                               uint64_t total) {
    using T = typename std::conditional<F32, float, __half>::type;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t ch = (uint32_t)(i % c);
    const uint64_t pix = i / c;
    const uint32_t x = (uint32_t)(pix % ow), y = (uint32_t)((pix / ow) % oh);
    const uint64_t img = pix / ((uint64_t)ow * oh);
    const PdFaceInterp h = pd_face_interp(y, ih, oh, mode), w = pd_face_interp(x, iw, ow, mode);
    const T* in = (const T*)xv + (size_t)img * ih * iw * c + ch;
    auto at = [&](uint32_t yy, uint32_t xx) {
        const T v = in[((size_t)yy * iw + xx) * c];
        if constexpr (F32) return v;
        else return __half2float(v);
    };
    float v = h.l0 * (w.l0 * at(h.i0, w.i0) + w.l1 * at(h.i0, w.i1)) +
              h.l1 * (w.l0 * at(h.i1, w.i0) + w.l1 * at(h.i1, w.i1));
    if (gate) v *= 1.0f / (1.0f + expf(-gate[img * c + ch]));
    if (add) v += add[img * c + ch];
    T* o = (T*)ov;
    if constexpr (F32) o[i] = v;
    else o[i] = __float2half_rn(v);
}

// Slot 1041: (x, out, n, ih, iw, oh, ow, c, gate, add, mode, f32io, stream)
// - x [n][ih][iw][c] -> out [n][oh][ow][c] (f16, or f32 with f32io), mode 0
// nearest, 1 bilinear align_corners, 2 bilinear half-pixel; then x
// sigmoid(gate[n][c]) and + add[n][c] when given (f32, nullable).
PD_EXPORT int pd_face_upsample(const void* x, void* out, uint32_t n, uint32_t ih, uint32_t iw, uint32_t oh,
                               uint32_t ow, uint32_t c, const void* gate, const void* add, uint32_t mode,
                               uint32_t f32io, void* stream) {
    if (!x || !out || ih == 0u || iw == 0u || c == 0u || mode > 2u) return (int)cudaErrorInvalidValue;
    const uint64_t total = (uint64_t)n * oh * ow * c;
    if (total == 0u) return 0;
    const uint32_t grid = (uint32_t)((total + 255u) / 256u);
    if (f32io)
        pd_face_upsample_kernel<true><<<grid, 256u, 0, (cudaStream_t)stream>>>(
            x, out, ih, iw, oh, ow, c, (const float*)gate, (const float*)add, mode, total);
    else
        pd_face_upsample_kernel<false><<<grid, 256u, 0, (cudaStream_t)stream>>>(
            x, out, ih, iw, oh, ow, c, (const float*)gate, (const float*)add, mode, total);
    return pd_launch_status();
}

__global__ void __launch_bounds__(256) pd_face_seg_argmax_kernel(const float* __restrict__ logits, uint32_t ih,
                                                                 uint32_t iw, uint32_t cstride, uint32_t classes,
                                                                 uint32_t oh, uint32_t ow, uint32_t mode,
                                                                 uint8_t* __restrict__ out, uint64_t total) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t x = (uint32_t)(i % ow), y = (uint32_t)((i / ow) % oh);
    const uint64_t img = i / ((uint64_t)ow * oh);
    const PdFaceInterp h = pd_face_interp(y, ih, oh, mode), w = pd_face_interp(x, iw, ow, mode);
    const float* b = logits + (size_t)img * ih * iw * cstride;
    const float* p00 = b + ((size_t)h.i0 * iw + w.i0) * cstride;
    const float* p01 = b + ((size_t)h.i0 * iw + w.i1) * cstride;
    const float* p10 = b + ((size_t)h.i1 * iw + w.i0) * cstride;
    const float* p11 = b + ((size_t)h.i1 * iw + w.i1) * cstride;
    uint32_t best = 0;
    float bv = 0.0f;
    for (uint32_t k = 0; k < classes; ++k) {
        const float v = h.l0 * (w.l0 * p00[k] + w.l1 * p01[k]) + h.l1 * (w.l0 * p10[k] + w.l1 * p11[k]);
        if (k == 0u || v > bv) {
            bv = v;
            best = k;
        }
    }
    out[i] = (uint8_t)best;
}

// Slot 1042: (logits, n, ih, iw, cstride, classes, oh, ow, mode, out,
// stream) - logits f32 [n][ih][iw][cstride] resampled (mode as slot 1041)
// to oh x ow and argmaxed over the first `classes` channels (the first on a
// tie) into u8 [n][oh][ow].
PD_EXPORT int pd_face_seg_argmax(const void* logits, uint32_t n, uint32_t ih, uint32_t iw, uint32_t cstride,
                                 uint32_t classes, uint32_t oh, uint32_t ow, uint32_t mode, void* out,
                                 void* stream) {
    if (!logits || !out || ih == 0u || iw == 0u || classes == 0u || classes > 256u || cstride < classes ||
        mode > 2u)
        return (int)cudaErrorInvalidValue;
    const uint64_t total = (uint64_t)n * oh * ow;
    if (total == 0u) return 0;
    pd_face_seg_argmax_kernel<<<(uint32_t)((total + 255u) / 256u), 256u, 0, (cudaStream_t)stream>>>(
        (const float*)logits, ih, iw, cstride, classes, oh, ow, mode, (uint8_t*)out, total);
    return pd_launch_status();
}
