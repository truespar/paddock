// cohere_asr.cuh - Cohere Transcribe 2 (transformers `cohere_asr_v2`, the 2B
// and Nano), slots 1156-1171: what the house kernels do not already cover.
// The log-mel rides the diarization frontend (718) on the dithered samples,
// the encoder's linears the f16 ring (618 and its landings, 1162's two gated
// ones), its attention the packed varlen kernel (673, at hd 160 / 96), the
// alignment heads the stored-weight F32-class GEMM (722). Textually-included
// segment of the single pack translation unit; include order is pack.cu's.
//
// Every row-wise kernel here is a function of its own row (and, for 1156 /
// 1165, its own chunk's statistics), so a chunk's planes are the same bits
// whatever else shares the pass.
//
// 1156 pd_ca_mel_norm - the extractor's per-bin normalization over a chunk's
//      valid frames: mean, the UNBIASED variance (0 for one frame), 1e-5 on
//      the standard deviation; f64 sums, f32 out, zero past the valid frames.
// 1157 pd_ca_sub_stem - the subsampler's first conv (1 -> C, 3x3, stride 2,
//      pad 1) + bias + SiLU over a chunk's normalized mel, into f16 rows
//      [t][f][C]; f32 sums.
// 1158 pd_ca_sub_dw - a depthwise 3x3 / stride 2 / pad 1 conv + bias over
//      [t][f][C] f16 rows into [t'][f'][C]; f32 sums, one round.
// 1159 pd_ca_rms_h - RMSNorm of f32 rows into f16: w * (x * 1 / sqrt(mean(x^2)
//      + eps)), the mean in f32 over a fixed lane order.
// 1160 pd_ca_qk_rope - per head of a fused q | k | v f16 landing ([rows][hq +
//      2 hk][hd], in place): RMSNorm over the head with its own weight on q
//      and k, then the rotate-half rope at the row's position from the host
//      table (cos / sin [pos][hd / 2]); optionally the k and v heads into a
//      KV cache at (slot, pos) - the decoder's self-attention append.
// 1161 pd_ca_dwconv - the conformer conv module's depthwise conv (k odd,
//      'same' within each chunk) with its BatchNorm folded into the weights +
//      bias, then SiLU, f16 in / out, f32 sums.
// 1162 pd_ca_gemm_glu - the f16 ring with a gated landing: mode 0 SwiGLU with
//      both biases (EPI_SWIGLU_B), mode 1 torch's GLU over a biased projection
//      (EPI_GLU_B); the weight and bias re-laid in 16-row blocks at load.
// 1163 pd_ca_kv_norm - the cross-attention keys: RMSNorm over each head of
//      the K planes in a chunk's cross K/V rows ([t][L][2][d], in place).
// 1164 pd_ca_embed - token rows of the f16 table into the f32 residual.
// 1165 pd_ca_dec_attn - decode attention (head width 128): per (row, q head)
//      over the row's own slot - the self-attention cache up to its position
//      (GQA), or a chunk's cross K/V rows with the q head RMSNorm'd first;
//      f32 softmax, keys and values split over the block's warps.
// 1166 pd_ca_pick - greedy pick per row: argmax (first on a tie) and its
//      log-probability (log-softmax over the row, f64 sums).
// 1167 pd_ca_ctc_lp - the word timestamp head's log-softmax gathered at a
//      text's classes: [rows][n_cls] f32 out of [rows][stride] logits.
// 1168 pd_ca_bnd - the word boundary head's glue, by mode: 0 the projector
//      (encoder rows expanded to 10 ms + sub-frame embeddings + the k5 mel
//      conv), 1 the masked GroupNorm (one group, over a chunk's frames and
//      channels) + affine into the dilated conv's im2col rows, 2 the exact
//      (erf) GELU in place, 3 the (start, end) classifier.
// 1169 pd_ca_w8a8_gemm - the encoder's FP8 class (Cohere's fp8_scales recipe):
//      e4m3 x e4m3 into f32 with per-channel weight scales, four landings.
// 1170 pd_ca_rms_q - RMSNorm of f32 rows into e4m3 at a static scale.
// 1171 pd_ca_gemv - the decoder's linears at any step width, one arithmetic,
//      four landings.

#define PD_CA_MEL 128u

__device__ __forceinline__ float pd_ca_silu(float v) { return v / (1.0f + expf(-v)); }

// ------------------------------------------------------------------ 1156
// grid (4 column groups of 32 bins, n chunks), 32 x 32 threads: lane = bin,
// y = frame stride. seg = (row0, valid, frames).
__global__ void __launch_bounds__(1024) pd_ca_mel_norm_kernel(const float* __restrict__ mel,
                                                              float* __restrict__ out,
                                                              const uint32_t* __restrict__ segs) {
    const uint32_t c = blockIdx.x * 32u + threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t row0 = segs[3u * blockIdx.y], valid = segs[3u * blockIdx.y + 1u],
                   frames = segs[3u * blockIdx.y + 2u];
    const float* m = mel + (size_t)row0 * PD_CA_MEL;
    float* o = out + (size_t)row0 * PD_CA_MEL;
    __shared__ double red[32][33];
    __shared__ double s_mean[32], s_inv[32];
    double acc = 0.0;
    for (uint32_t f = ty; f < valid; f += 32u) acc += (double)m[(size_t)f * PD_CA_MEL + c];
    red[ty][threadIdx.x] = acc;
    __syncthreads();
    if (ty == 0) {
        double s = 0.0;
        for (uint32_t i = 0; i < 32u; ++i) s += red[i][threadIdx.x];
        s_mean[threadIdx.x] = valid > 0 ? s / (double)valid : 0.0;
    }
    __syncthreads();
    const double mean = s_mean[threadIdx.x];
    acc = 0.0;
    for (uint32_t f = ty; f < valid; f += 32u) {
        const double d = (double)m[(size_t)f * PD_CA_MEL + c] - mean;
        acc += d * d;
    }
    __syncthreads();
    red[ty][threadIdx.x] = acc;
    __syncthreads();
    if (ty == 0) {
        double s = 0.0;
        for (uint32_t i = 0; i < 32u; ++i) s += red[i][threadIdx.x];
        const double var = valid > 1 ? s / (double)(valid - 1u) : 0.0;
        s_inv[threadIdx.x] = 1.0 / (sqrt(var) + 1e-5);
    }
    __syncthreads();
    const double inv = s_inv[threadIdx.x];
    for (uint32_t f = ty; f < frames; f += 32u)
        o[(size_t)f * PD_CA_MEL + c] =
            f < valid ? (float)(((double)m[(size_t)f * PD_CA_MEL + c] - mean) * inv) : 0.0f;
}

PD_EXPORT
int pd_ca_mel_norm(const void* mel, void* out, const void* segs, uint32_t n, void* stream) {
    if (n == 0) return 0;
    pd_ca_mel_norm_kernel<<<dim3(4, n), dim3(32, 32), 0, (cudaStream_t)stream>>>(
        (const float*)mel, (float*)out, (const uint32_t*)segs);
    return pd_launch_status();
}

// the chunk owning output row `r` of a pass: segs [n][4] = (in_row0, in_len,
// out_row0, out_len), out_row0 ascending
__device__ __forceinline__ uint32_t pd_ca_seg_of(const uint32_t* __restrict__ segs, uint32_t n,
                                                 uint32_t r) {
    uint32_t lo = 0, hi = n;
    while (hi - lo > 1u) {
        const uint32_t mid = (lo + hi) >> 1;
        if (segs[4u * mid + 2u] <= r) lo = mid; else hi = mid;
    }
    return lo;
}

// ------------------------------------------------------------------ 1157
// one block per (output time row, output freq) of the pass, C threads (one a
// channel). in: the normalized mel [in_len][128] f32 of each chunk; out
// [rows][F1][C] f16, F1 = 64.
__global__ void pd_ca_sub_stem_kernel(const float* __restrict__ mel, const float* __restrict__ w,
                                      const float* __restrict__ b, __half* __restrict__ out,
                                      const uint32_t* __restrict__ segs, uint32_t n, uint32_t C) {
    const uint32_t r = blockIdx.x, f = blockIdx.y, c = threadIdx.x;
    const uint32_t s = pd_ca_seg_of(segs, n, r);
    const uint32_t in0 = segs[4u * s], in_len = segs[4u * s + 1u];
    const uint32_t t = r - segs[4u * s + 2u];
    __shared__ float x[9];
    if (c < 9u) {
        const int ti = (int)(2u * t) + (int)(c / 3u) - 1, fi = (int)(2u * f) + (int)(c % 3u) - 1;
        x[c] = (ti >= 0 && ti < (int)in_len && fi >= 0 && fi < (int)PD_CA_MEL)
                   ? mel[(size_t)(in0 + ti) * PD_CA_MEL + fi] : 0.0f;
    }
    __syncthreads();
    if (c >= C) return;
    const float* wc = w + (size_t)c * 9u;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 9u; ++k) acc = fmaf(wc[k], x[k], acc);
    out[((size_t)r * (PD_CA_MEL / 2u) + f) * C + c] = __float2half(pd_ca_silu(acc + b[c]));
}

PD_EXPORT
int pd_ca_sub_stem(const void* mel, const void* w, const void* b, void* out, const void* segs,
                   uint32_t n, uint32_t rows, uint32_t channels, void* stream) {
    if (rows == 0 || n == 0) return 0;
    if (channels == 0 || channels > 1024u) return cudaErrorInvalidValue;
    pd_ca_sub_stem_kernel<<<dim3(rows, PD_CA_MEL / 2u), channels, 0, (cudaStream_t)stream>>>(
        (const float*)mel, (const float*)w, (const float*)b, (__half*)out,
        (const uint32_t*)segs, n, channels);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1158
// one block per (output row, output freq), C threads. in [in rows][F_in][C],
// out [rows][F_in / 2][C], both f16.
__global__ void pd_ca_sub_dw_kernel(const __half* __restrict__ in, const float* __restrict__ w,
                                    const float* __restrict__ b, __half* __restrict__ out,
                                    const uint32_t* __restrict__ segs, uint32_t n, uint32_t C,
                                    uint32_t fin) {
    const uint32_t r = blockIdx.x, f = blockIdx.y, c = threadIdx.x;
    if (c >= C) return;
    const uint32_t s = pd_ca_seg_of(segs, n, r);
    const uint32_t in0 = segs[4u * s], in_len = segs[4u * s + 1u];
    const uint32_t t = r - segs[4u * s + 2u];
    const float* wc = w + (size_t)c * 9u;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const int ti = (int)(2u * t) + (int)i - 1;
        if (ti < 0 || ti >= (int)in_len) continue;
#pragma unroll
        for (uint32_t j = 0; j < 3u; ++j) {
            const int fi = (int)(2u * f) + (int)j - 1;
            if (fi < 0 || fi >= (int)fin) continue;
            acc = fmaf(wc[3u * i + j],
                       __half2float(in[((size_t)(in0 + ti) * fin + fi) * C + c]), acc);
        }
    }
    out[((size_t)r * (fin / 2u) + f) * C + c] = __float2half(acc + b[c]);
}

PD_EXPORT
int pd_ca_sub_dw(const void* in, const void* w, const void* b, void* out, const void* segs,
                 uint32_t n, uint32_t rows, uint32_t channels, uint32_t fin, void* stream) {
    if (rows == 0 || n == 0) return 0;
    if (channels == 0 || channels > 1024u || fin < 2u || (fin & 1u)) return cudaErrorInvalidValue;
    pd_ca_sub_dw_kernel<<<dim3(rows, fin / 2u), channels, 0, (cudaStream_t)stream>>>(
        (const __half*)in, (const float*)w, (const float*)b, (__half*)out,
        (const uint32_t*)segs, n, channels, fin);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1159
// one warp per row, eight rows a block; lane l sums its elements l, l + 32,
// ... in order, then the warp folds them by xor shuffle - a fixed order.
// A row lives in its warp's registers: lane l holds elements l + 32j (d <=
// 1280), all of them loaded before the first is used - the strided walk this
// replaced (the same elements, the same order) waited out a load latency per
// element on its second pass. Sum of squares: each lane's in j order, then
// the xor tree - bit for bit the walk's sums. Both landings launch as PDL
// dependents armed at the top (the predecessor's plane read after the
// wait), so the GEMV after them launches while they run.
#define PD_CA_RMS_NV 40u
__device__ __forceinline__ float pd_ca_rms_load(const float* __restrict__ xr, uint32_t d,
                                                uint32_t lane, float eps,
                                                float (&xv)[PD_CA_RMS_NV]) {
    float ss = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < PD_CA_RMS_NV; ++j)
        if (lane + 32u * j < d) xv[j] = xr[lane + 32u * j];
#pragma unroll
    for (uint32_t j = 0; j < PD_CA_RMS_NV; ++j)
        if (lane + 32u * j < d) ss = fmaf(xv[j], xv[j], ss);
#pragma unroll
    for (uint32_t o = 16u; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    return 1.0f / sqrtf(ss / (float)d + eps);
}

__global__ void __launch_bounds__(256) pd_ca_rms_h_kernel(const float* __restrict__ x,
                                                         const float* __restrict__ w,
                                                         __half* __restrict__ y, uint32_t rows,
                                                         uint32_t d, float eps) {
    PD_PDL_ARM();
    const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (row >= rows) return;
    float xv[PD_CA_RMS_NV];
    const float inv = pd_ca_rms_load(pd_pdl_after(x) + (size_t)row * d, d, lane, eps, xv);
    __half* yr = y + (size_t)row * d;
#pragma unroll
    for (uint32_t j = 0; j < PD_CA_RMS_NV; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < d) yr[i] = __float2half(w[i] * (xv[j] * inv));
    }
}

PD_EXPORT
int pd_ca_rms_h(const void* x, const void* w, void* y, uint32_t rows, uint32_t d, float eps,
                void* stream) {
    if (rows == 0) return 0;
    if (d > 32u * PD_CA_RMS_NV) return cudaErrorInvalidValue;
    pd_pdl_go(pd_ca_rms_h_kernel, dim3((rows + 7u) / 8u), dim3(256), 0, (cudaStream_t)stream,
              (const float*)x, (const float*)w, (__half*)y, rows, d, eps);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1160
// one warp per (row, head of q | k): the head through shared memory (hd <=
// 256), its RMSNorm, then each lane rotates its own dims against their
// partners hd / 2 away. v heads ride along only when a cache is given.
// kc / vc: [slots][max_pos][hk][hd] f16, slot / pos per row.
__global__ void __launch_bounds__(256) pd_ca_qk_rope_kernel(
    __half* __restrict__ qkv, const float* __restrict__ wq, const float* __restrict__ wk,
    const uint32_t* __restrict__ pos, const uint32_t* __restrict__ slot,
    const float* __restrict__ cs, const float* __restrict__ sn, __half* __restrict__ kc,
    __half* __restrict__ vc, uint32_t max_pos, uint32_t rows, uint32_t hq, uint32_t hk,
    uint32_t hd, float eps) {
    __shared__ float sh[8][256];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t heads = hq + hk + (kc != nullptr ? hk : 0u);
    const uint32_t id = blockIdx.x * 8u + warp;
    if (id >= rows * heads) return;
    const uint32_t row = id / heads, h = id % heads;
    const size_t rs = (size_t)(hq + 2u * hk) * hd;
    __half* head = qkv + (size_t)row * rs + (size_t)h * hd;
    const uint32_t p = pos[row];
    if (h >= hq + hk) {
        // a v head: straight into the cache
        const uint32_t kv = h - hq - hk;
        __half* dst = vc + (((size_t)slot[row] * max_pos + p) * hk + kv) * hd;
        for (uint32_t i = lane; i < hd; i += 32u) dst[i] = head[i];
        return;
    }
    const bool isq = h < hq;
    const float* wn = isq ? wq : wk;
    float* s = sh[warp];
    float ss = 0.0f;
    for (uint32_t i = lane; i < hd; i += 32u) {
        const float v = __half2float(head[i]);
        s[i] = v;
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (uint32_t o = 16u; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = 1.0f / sqrtf(ss / (float)hd + eps);
    __syncwarp();
    for (uint32_t i = lane; i < hd; i += 32u) s[i] = wn[i] * (s[i] * inv);
    __syncwarp();
    const uint32_t half = hd >> 1;
    const float* cr = cs + (size_t)p * half;
    const float* sr = sn + (size_t)p * half;
    __half* dst = (!isq && kc != nullptr)
                      ? kc + (((size_t)slot[row] * max_pos + p) * hk + (h - hq)) * hd
                      : nullptr;
    for (uint32_t i = lane; i < hd; i += 32u) {
        const uint32_t j = i < half ? i : i - half;
        const float c = cr[j], sv = sr[j];
        const float r = i < half ? __fsub_rn(__fmul_rn(s[i], c), __fmul_rn(s[i + half], sv))
                                 : __fadd_rn(__fmul_rn(s[i], c), __fmul_rn(s[i - half], sv));
        const __half o = __float2half(r);
        head[i] = o;
        if (dst != nullptr) dst[i] = o;
    }
}

PD_EXPORT
int pd_ca_qk_rope(void* qkv, const void* wq, const void* wk, const void* pos, const void* slot,
                  const void* cs, const void* sn, void* kc, void* vc, uint32_t max_pos,
                  uint32_t rows, uint32_t hq, uint32_t hk, uint32_t hd, float eps,
                  void* stream) {
    if (rows == 0) return 0;
    if (hd == 0 || hd > 256u || (hd & 1u) || (kc != nullptr) != (vc != nullptr) ||
        (kc != nullptr && slot == nullptr))
        return cudaErrorInvalidValue;
    const uint32_t heads = hq + hk + (kc != nullptr ? hk : 0u);
    const uint64_t warps = (uint64_t)rows * heads;
    pd_ca_qk_rope_kernel<<<(uint32_t)((warps + 7u) / 8u), 256, 0, (cudaStream_t)stream>>>(
        (__half*)qkv, (const float*)wq, (const float*)wk, (const uint32_t*)pos,
        (const uint32_t*)slot, (const float*)cs, (const float*)sn, (__half*)kc, (__half*)vc,
        max_pos, rows, hq, hk, hd, eps);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1161
// one block per row, d / 2 threads (two channels a thread). cu [n + 1]: the
// pass's chunk row offsets; a tap outside the row's chunk reads zero.
__global__ void pd_ca_dwconv_kernel(const __half* __restrict__ x, const float* __restrict__ w,
                                    const float* __restrict__ b, __half* __restrict__ y,
                                    const uint32_t* __restrict__ cu, uint32_t n, uint32_t d,
                                    uint32_t k) {
    const uint32_t r = blockIdx.x;
    uint32_t lo = 0, hi = n;
    while (hi - lo > 1u) {
        const uint32_t mid = (lo + hi) >> 1;
        if (cu[mid] <= r) lo = mid; else hi = mid;
    }
    const int r0 = (int)cu[lo], r1 = (int)cu[lo + 1u];
    const int half = (int)(k >> 1);
    for (uint32_t c = threadIdx.x; c < d; c += blockDim.x) {
        const float* wc = w + (size_t)c * k;
        float acc = 0.0f;
        for (uint32_t j = 0; j < k; ++j) {
            const int t = (int)r + (int)j - half;
            if (t < r0 || t >= r1) continue;
            acc = fmaf(wc[j], __half2float(x[(size_t)t * d + c]), acc);
        }
        y[(size_t)r * d + c] = __float2half(pd_ca_silu(acc + b[c]));
    }
}

PD_EXPORT
int pd_ca_dwconv(const void* x, const void* w, const void* b, void* y, const void* cu, uint32_t n,
                 uint32_t rows, uint32_t d, uint32_t k, void* stream) {
    if (rows == 0 || n == 0) return 0;
    if (k == 0 || (k & 1u) == 0) return cudaErrorInvalidValue;
    pd_ca_dwconv_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const __half*)x, (const float*)w, (const float*)b, (__half*)y, (const uint32_t*)cu, n,
        d, k);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1162
// y16 [batch][out_dim / 2] halves; the route is 618's (the mma rings, never the
// GEMV band or the K-split), so a row's bits do not move with the row count.
PD_EXPORT int pd_ca_gemm_glu(const void* w, const void* x, void* y, const void* bias,
                             unsigned int in_dim, unsigned int out_dim, unsigned int batch,
                             unsigned int mode, void* stream) {
    if ((out_dim & 15u) != 0u || bias == nullptr || mode > 1u) return (int)cudaErrorInvalidValue;
    return mode == 0u
               ? pd_f16_gemm_h_route<PD_F16_EPI_SWIGLU_B>(w, x, y, (const float*)bias, in_dim,
                                                          out_dim, batch, stream)
               : pd_f16_gemm_h_route<PD_F16_EPI_GLU_B>(w, x, y, (const float*)bias, in_dim,
                                                       out_dim, batch, stream);
}

// ------------------------------------------------------------------ 1163
// one warp per (row, layer, head) of the K planes: kv [rows][L][2][heads * hd]
// f16, wn [L][hd] f32 (each layer's k_norm weight).
__global__ void __launch_bounds__(256) pd_ca_kv_norm_kernel(__half* __restrict__ kv,
                                                           const float* __restrict__ wn,
                                                           uint32_t rows, uint32_t layers,
                                                           uint32_t heads, uint32_t hd,
                                                           float eps) {
    const uint32_t warp = blockIdx.x * 8u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (warp >= rows * layers * heads) return;
    const uint32_t h = warp % heads, l = (warp / heads) % layers, row = warp / (heads * layers);
    const size_t d = (size_t)heads * hd;
    __half* k = kv + ((size_t)row * layers + l) * 2u * d + (size_t)h * hd;
    const float* wl = wn + (size_t)l * hd;
    float ss = 0.0f;
    for (uint32_t i = lane; i < hd; i += 32u) {
        const float v = __half2float(k[i]);
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (uint32_t o = 16u; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = 1.0f / sqrtf(ss / (float)hd + eps);
    for (uint32_t i = lane; i < hd; i += 32u)
        k[i] = __float2half(wl[i] * (__half2float(k[i]) * inv));
}

PD_EXPORT
int pd_ca_kv_norm(void* kv, const void* wn, uint32_t rows, uint32_t layers, uint32_t heads,
                  uint32_t hd, float eps, void* stream) {
    if (rows == 0) return 0;
    const uint64_t warps = (uint64_t)rows * layers * heads;
    pd_ca_kv_norm_kernel<<<(uint32_t)((warps + 7u) / 8u), 256, 0, (cudaStream_t)stream>>>(
        (__half*)kv, (const float*)wn, rows, layers, heads, hd, eps);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1164
__global__ void pd_ca_embed_kernel(const uint32_t* __restrict__ ids,
                                   const __half* __restrict__ table, float* __restrict__ out,
                                   uint32_t d) {
    const uint32_t r = blockIdx.x;
    const __half* src = table + (size_t)ids[r] * d;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
        out[(size_t)r * d + i] = __half2float(src[i]);
}

PD_EXPORT
int pd_ca_embed(const void* ids, const void* table, void* out, uint32_t rows, uint32_t d,
                void* stream) {
    if (rows == 0) return 0;
    pd_ca_embed_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const uint32_t*)ids, (const __half*)table, (float*)out, d);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1165
// one block (sixteen warps) per (row, q head), head width 128: lane l owns
// dims 4l .. 4l + 3, so a key or value row is one 256-byte coalesced read per
// warp. Scores: the warps take the keys in stride, two keys in flight a warp,
// each a warp-wide dot; the softmax folds them in f32 (scores in shared
// memory, keys <= 512). Values: the warps take the keys in the same stride,
// each lane accumulating its four dims, and the sixteen partial rows are
// summed in warp order - a fixed order, so a row's output does not depend on
// what else rides the call. Sixteen warps because a single row (one request
// decoding) is only rows x 8 blocks: the key walk is what it waits on.
//
// self (kv_stride == 0): keys / values from kc / vc [slots][max_pos][hk][hd]
// at the row's slot, positions 0 ..= pos[row], kv head = q head / (hq / hk).
// cross (kv_stride != 0): kc points at the cross rows' layer l K plane of
// slot 0 ([t][L][2][d] rows, kv_stride halves apart per t), slot s at
// + s * slot_stride halves, V at + d; keys 0 .. len[row]; q RMSNorm'd with
// qn first (and rounded to f16, the class's input to the product). Both
// scale by 1 / sqrt(hd).
#define PD_CA_ATT_MAXK 512u
#define PD_CA_ATT_HD 128u
__device__ __forceinline__ void pd_ca_ld4(const __half* p, float (&o)[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
    o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}
#define PD_CA_ATT_W 16u
__global__ void __launch_bounds__(512) pd_ca_dec_attn_kernel(
    const __half* __restrict__ q, uint32_t q_stride, const __half* __restrict__ kc,
    const __half* __restrict__ vc, const uint32_t* __restrict__ slot,
    const uint32_t* __restrict__ len, const float* __restrict__ qn, __half* __restrict__ out,
    uint32_t hq, uint32_t hk, uint32_t max_pos, uint64_t kv_stride, uint64_t slot_stride,
    float eps) {
    __shared__ float sc[PD_CA_ATT_MAXK];
    __shared__ float part[PD_CA_ATT_W][PD_CA_ATT_HD];
    __shared__ float red[PD_CA_ATT_W];
    const uint32_t row = blockIdx.x / hq, h = blockIdx.x % hq;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool cross = kv_stride != 0;
    const uint32_t nk = cross ? len[row] : len[row] + 1u;
    const uint32_t d0 = 4u * lane;
    // q, this lane's four dims (every warp holds the whole head)
    float qv[4];
    pd_ca_ld4(q + (size_t)row * q_stride + (size_t)h * PD_CA_ATT_HD + d0, qv);
    const float scale = rsqrtf((float)PD_CA_ATT_HD);
    if (cross) {
        float ss = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
#pragma unroll
        for (uint32_t o = 16u; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = 1.0f / sqrtf(ss / (float)PD_CA_ATT_HD + eps);
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j)
            qv[j] = __half2float(__float2half_rn(qn[d0 + j] * (qv[j] * inv))) * scale;
    } else {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) qv[j] *= scale;
    }
    const uint32_t kvh = cross ? h : h / (hq / hk);
    const size_t d = (size_t)hq * PD_CA_ATT_HD;
    const __half* kb = cross ? kc + (size_t)slot[row] * slot_stride + (size_t)h * PD_CA_ATT_HD
                             : kc + ((size_t)slot[row] * max_pos * hk + kvh) * PD_CA_ATT_HD;
    const __half* vb = cross ? vc + (size_t)slot[row] * slot_stride + d + (size_t)h * PD_CA_ATT_HD
                             : vc + ((size_t)slot[row] * max_pos * hk + kvh) * PD_CA_ATT_HD;
    const size_t step = cross ? (size_t)kv_stride : (size_t)hk * PD_CA_ATT_HD;
    float mx = -INFINITY;
    // two keys in flight: warp w takes keys w, w + 16, ...; the pair (t, t + 16)
    for (uint32_t t = warp; t < nk; t += 2u * PD_CA_ATT_W) {
        const uint32_t t2 = t + PD_CA_ATT_W;
        float ka[4], kb2[4] = {0.f, 0.f, 0.f, 0.f};
        pd_ca_ld4(kb + (size_t)t * step + d0, ka);
        if (t2 < nk) pd_ca_ld4(kb + (size_t)t2 * step + d0, kb2);
        float da = qv[0] * ka[0] + qv[1] * ka[1] + qv[2] * ka[2] + qv[3] * ka[3];
        float db = qv[0] * kb2[0] + qv[1] * kb2[1] + qv[2] * kb2[2] + qv[3] * kb2[3];
#pragma unroll
        for (uint32_t o = 16u; o; o >>= 1) {
            da += __shfl_xor_sync(0xffffffffu, da, o);
            db += __shfl_xor_sync(0xffffffffu, db, o);
        }
        if (lane == 0) sc[t] = da;
        mx = fmaxf(mx, da);
        if (t2 < nk) {
            if (lane == 0) sc[t2] = db;
            mx = fmaxf(mx, db);
        }
    }
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
#pragma unroll
    for (uint32_t w = 1; w < PD_CA_ATT_W; ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float sum = 0.0f;
    for (uint32_t t = tid; t < nk; t += 32u * PD_CA_ATT_W) {
        const float e = expf(sc[t] - mx);
        sc[t] = e;
        sum += e;
    }
#pragma unroll
    for (uint32_t o = 16u; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < PD_CA_ATT_W; ++w) tot += red[w];
    const float inv = 1.0f / tot;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t t = warp; t < nk; t += 2u * PD_CA_ATT_W) {
        const uint32_t t2 = t + PD_CA_ATT_W;
        float va[4], vb2[4] = {0.f, 0.f, 0.f, 0.f};
        pd_ca_ld4(vb + (size_t)t * step + d0, va);
        const bool two = t2 < nk;
        if (two) pd_ca_ld4(vb + (size_t)t2 * step + d0, vb2);
        const float pa = sc[t];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) acc[j] = fmaf(pa, va[j], acc[j]);
        if (two) {
            const float pb = sc[t2];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) acc[j] = fmaf(pb, vb2[j], acc[j]);
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) part[warp][d0 + j] = acc[j];
    __syncthreads();
    if (tid < PD_CA_ATT_HD) {
        float o = part[0][tid];
#pragma unroll
        for (uint32_t w = 1; w < PD_CA_ATT_W; ++w) o += part[w][tid];
        out[(size_t)row * d + (size_t)h * PD_CA_ATT_HD + tid] = __float2half(o * inv);
    }
}

PD_EXPORT
int pd_ca_dec_attn(const void* q, uint32_t q_stride, const void* kc, const void* vc,
                   const void* slot, const void* len, const void* qn, void* out, uint32_t rows,
                   uint32_t hq, uint32_t hk, uint32_t hd, uint32_t max_pos, uint64_t kv_stride,
                   uint64_t slot_stride, float eps, void* stream) {
    if (rows == 0) return 0;
    if (hd != PD_CA_ATT_HD || hk == 0 || hq % hk != 0 || max_pos > PD_CA_ATT_MAXK ||
        (kv_stride != 0 && qn == nullptr))
        return cudaErrorInvalidValue;
    pd_ca_dec_attn_kernel<<<rows * hq, 32u * PD_CA_ATT_W, 0, (cudaStream_t)stream>>>(
        (const __half*)q, q_stride, (const __half*)kc, (const __half*)vc,
        (const uint32_t*)slot, (const uint32_t*)len, (const float*)qn, (__half*)out, hq, hk,
        max_pos, kv_stride, slot_stride, eps);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1166
// one block (1024 threads) per row: argmax (lowest index on a tie) and its
// log-probability. Each thread folds its strided logits in order, then a
// fixed tree over the block - the same bits whatever else rides the call.
// The log-sum-exp sums f32 exponentials (one row's 16K terms: a relative
// error near 1e-6, a millionth of a nat on the log-probability); f64
// exponentials ran one SM's FP64 units for ~70 us a step.
#define PD_CA_PICK_T 1024u
__global__ void __launch_bounds__(PD_CA_PICK_T) pd_ca_pick_kernel(const float* __restrict__ logits,
                                                                  uint32_t* __restrict__ ids,
                                                                  float* __restrict__ lp,
                                                                  uint32_t v) {
    const float* x = logits + (size_t)blockIdx.x * v;
    __shared__ float bv[PD_CA_PICK_T];
    __shared__ uint32_t bi[PD_CA_PICK_T];
    const uint32_t t = threadIdx.x;
    float best = -INFINITY;
    uint32_t arg = 0xffffffffu;
    for (uint32_t i = t; i < v; i += PD_CA_PICK_T) {
        const float a = x[i];
        if (a > best || (a == best && i < arg)) { best = a; arg = i; }
    }
    bv[t] = best;
    bi[t] = arg;
    __syncthreads();
    for (uint32_t s = PD_CA_PICK_T / 2u; s; s >>= 1) {
        if (t < s) {
            const float o = bv[t + s];
            const uint32_t oi = bi[t + s];
            if (o > bv[t] || (o == bv[t] && oi < bi[t])) {
                bv[t] = o;
                bi[t] = oi;
            }
        }
        __syncthreads();
    }
    const float mx = bv[0];
    const uint32_t id = bi[0];
    __syncthreads();
    float sum = 0.0f;
    for (uint32_t i = t; i < v; i += PD_CA_PICK_T) sum += expf(x[i] - mx);
    bv[t] = sum;
    __syncthreads();
    for (uint32_t s = PD_CA_PICK_T / 2u; s; s >>= 1) {
        if (t < s) bv[t] += bv[t + s];
        __syncthreads();
    }
    if (t == 0) {
        ids[blockIdx.x] = id;
        lp[blockIdx.x] = -logf(bv[0]);
    }
}

PD_EXPORT
int pd_ca_pick(const void* logits, void* ids, void* lp, uint32_t rows, uint32_t v, void* stream) {
    if (rows == 0) return 0;
    pd_ca_pick_kernel<<<rows, PD_CA_PICK_T, 0, (cudaStream_t)stream>>>(
        (const float*)logits, (uint32_t*)ids, (float*)lp, v);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1167
// one block per row: the row's log-sum-exp over its first v logits (f64
// sums), then out[row][j] = logits[row][cls[j]] - lse.
__global__ void __launch_bounds__(256) pd_ca_ctc_lp_kernel(const float* __restrict__ logits,
                                                          uint32_t stride, uint32_t v,
                                                          const uint32_t* __restrict__ cls,
                                                          uint32_t n_cls,
                                                          float* __restrict__ out) {
    const float* x = logits + (size_t)blockIdx.x * stride;
    __shared__ double red[256];
    __shared__ float mxs[256];
    float mx = -INFINITY;
    for (uint32_t i = threadIdx.x; i < v; i += 256u) mx = fmaxf(mx, x[i]);
    mxs[threadIdx.x] = mx;
    __syncthreads();
    for (uint32_t s = 128u; s; s >>= 1) {
        if (threadIdx.x < s) mxs[threadIdx.x] = fmaxf(mxs[threadIdx.x], mxs[threadIdx.x + s]);
        __syncthreads();
    }
    mx = mxs[0];
    double sum = 0.0;
    for (uint32_t i = threadIdx.x; i < v; i += 256u) sum += exp((double)x[i] - (double)mx);
    red[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t s = 128u; s; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const double lse = (double)mx + log(red[0]);
    for (uint32_t j = threadIdx.x; j < n_cls; j += 256u)
        out[(size_t)blockIdx.x * n_cls + j] = (float)((double)x[cls[j]] - lse);
}

PD_EXPORT
int pd_ca_ctc_lp(const void* logits, uint32_t stride, uint32_t v, const void* cls,
                 uint32_t n_cls, void* out, uint32_t rows, void* stream) {
    if (rows == 0 || n_cls == 0) return 0;
    if (v > stride) return cudaErrorInvalidValue;
    pd_ca_ctc_lp_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const float*)logits, stride, v, (const uint32_t*)cls, n_cls, (float*)out);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1168
// The word boundary head over ONE chunk (frames = its valid mel frames, H =
// the head width, 256):
//   mode 0  out[f][c] = enc[f / 8][c] + sub[f % 8][c] + mb[c]
//                       + sum_{k, j} mw[c][k][j] * mel[f + j - 2][k]
//           (enc [rows][H] the encoder projection with its bias, mel the
//           normalized [frames][128]; one block a frame, H threads)
//   mode 1  the masked GroupNorm(1) of x [frames][H] (mean and biased
//           variance over every frame and channel, f64; stats[0..2] = mean,
//           1 / sqrt(var + 1e-5), computed by the block of frame 0 first -
//           the entry runs this as two launches), affine (gw, gb), then the
//           im2col of the dilated conv: out[f][j * H + c] = n(x[f + (j - k/2)
//           * dil][c]), zero outside the chunk
//   mode 2  the exact GELU of out in place ([frames][H]) - the alignment
//           head config's `hidden_act` default, "gelu"
//   mode 3  out[f][0..2] = cls_w [2][H] . x[f] + cls_b
struct PdCaBnd {
    const float* x;
    const float* enc;
    const float* sub;
    const float* mel;
    const float* w;
    const float* b;
    float* out;
    double* stats;
    uint32_t frames, h, k, dil;
};

__global__ void pd_ca_bnd_in_kernel(PdCaBnd p) {
    const uint32_t f = blockIdx.x, c = threadIdx.x;
    __shared__ float m[5][PD_CA_MEL];
    for (uint32_t i = c; i < 5u * PD_CA_MEL; i += blockDim.x) {
        const int t = (int)f + (int)(i / PD_CA_MEL) - 2;
        m[i / PD_CA_MEL][i % PD_CA_MEL] =
            (t >= 0 && t < (int)p.frames) ? p.mel[(size_t)t * PD_CA_MEL + (i % PD_CA_MEL)] : 0.0f;
    }
    __syncthreads();
    if (c >= p.h) return;
    // mw [H][128][5]
    const float* wc = p.w + (size_t)c * PD_CA_MEL * 5u;
    float acc = 0.0f;
    for (uint32_t k = 0; k < PD_CA_MEL; ++k)
#pragma unroll
        for (uint32_t j = 0; j < 5u; ++j) acc = fmaf(wc[k * 5u + j], m[j][k], acc);
    p.out[(size_t)f * p.h + c] =
        p.enc[(size_t)(f / 8u) * p.h + c] + p.sub[(size_t)(f % 8u) * p.h + c] + (acc + p.b[c]);
}

__global__ void __launch_bounds__(1024) pd_ca_bnd_stats_kernel(PdCaBnd p) {
    __shared__ double red[1024];
    const size_t n = (size_t)p.frames * p.h;
    double s = 0.0;
    for (size_t i = threadIdx.x; i < n; i += 1024u) s += (double)p.x[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (uint32_t k = 512u; k; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    const double mean = red[0] / (double)n;
    __syncthreads();
    s = 0.0;
    for (size_t i = threadIdx.x; i < n; i += 1024u) {
        const double d = (double)p.x[i] - mean;
        s += d * d;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (uint32_t k = 512u; k; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        p.stats[0] = mean;
        p.stats[1] = 1.0 / sqrt(red[0] / (double)n + 1e-5);
    }
}

__global__ void pd_ca_bnd_col_kernel(PdCaBnd p) {
    const uint32_t f = blockIdx.x;
    const double mean = p.stats[0], inv = p.stats[1];
    const int half = (int)(p.k >> 1);
    for (uint32_t i = threadIdx.x; i < p.k * p.h; i += blockDim.x) {
        const uint32_t j = i / p.h, c = i % p.h;
        const int t = (int)f + ((int)j - half) * (int)p.dil;
        float v = 0.0f;
        if (t >= 0 && t < (int)p.frames)
            v = (float)(((double)p.x[(size_t)t * p.h + c] - mean) * inv) * p.w[c] + p.b[c];
        p.out[(size_t)f * p.k * p.h + i] = v;
    }
}

__global__ void pd_ca_bnd_gelu_kernel(PdCaBnd p) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)p.frames * p.h) {
        const float v = p.out[i];
        p.out[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
}

__global__ void pd_ca_bnd_cls_kernel(PdCaBnd p) {
    const uint32_t f = blockIdx.x * 8u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (f >= p.frames) return;
    const float* xr = p.x + (size_t)f * p.h;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t i = lane; i < p.h; i += 32u) {
        a0 = fmaf(p.w[i], xr[i], a0);
        a1 = fmaf(p.w[p.h + i], xr[i], a1);
    }
#pragma unroll
    for (uint32_t o = 16u; o; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
    }
    if (lane == 0) {
        p.out[2u * f] = a0 + p.b[0];
        p.out[2u * f + 1u] = a1 + p.b[1];
    }
}

PD_EXPORT
int pd_ca_bnd(uint32_t mode, const void* x, const void* enc, const void* sub, const void* mel,
              const void* w, const void* b, void* out, void* stats, uint32_t frames, uint32_t h,
              uint32_t k, uint32_t dil, void* stream) {
    if (frames == 0) return 0;
    if (h == 0 || h > 1024u || mode > 3u) return cudaErrorInvalidValue;
    PdCaBnd p{(const float*)x, (const float*)enc, (const float*)sub, (const float*)mel,
              (const float*)w, (const float*)b, (float*)out, (double*)stats, frames, h, k, dil};
    cudaStream_t st = (cudaStream_t)stream;
    switch (mode) {
        case 0:
            if (enc == nullptr || sub == nullptr || mel == nullptr) return cudaErrorInvalidValue;
            pd_ca_bnd_in_kernel<<<frames, h, 0, st>>>(p);
            break;
        case 1:
            if (stats == nullptr || k == 0 || (k & 1u) == 0) return cudaErrorInvalidValue;
            pd_ca_bnd_stats_kernel<<<1, 1024, 0, st>>>(p);
            pd_ca_bnd_col_kernel<<<frames, 256, 0, st>>>(p);
            break;
        case 2:
            pd_ca_bnd_gelu_kernel<<<(uint32_t)(((size_t)frames * h + 255u) / 256u), 256, 0, st>>>(p);
            break;
        default:
            pd_ca_bnd_cls_kernel<<<(frames + 7u) / 8u, 256, 0, st>>>(p);
            break;
    }
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1169
// The encoder's FP8 class - Cohere's recipe as fast-gpu-asr serves it from
// the checkpoint's fp8_scales.safetensors: e4m3 weights with one scale per
// output channel (amax / 448 of the row), each linear's input e4m3 at one
// static scale (the calibrated amax / 448), e4m3 x e4m3 into f32, then
// `sx * sw[m] * acc (+ bias)`. pointwise_conv2 stays in the 16-bit class (the
// recipe keeps it). The tile is slot 961's (the f16 blocked tile's twin:
// 128 x 128 a block, eight warps of 64 x 32, three swizzled cp.async stages
// of 64-byte K rows); the landings are this model's:
//   0  f16 `[N][M]`                                    (q|k|v)
//   1  Y += v + bias[m], f32 `[N][M]`                   (o / down onto the residual)
//   2  e4m3(silu(v_g + b_g) * (v_u + b_u) / s_next)     (gate|up, re-laid in
//      16-row blocks; `[N][M / 2]`, the down projection's input)
//   3  f16((v_a + b_a) * sigmoid(v_g + b_g))            (pointwise_conv1 -> GLU,
//      re-laid; `[N][M / 2]`, the depthwise conv's input)
// The quantizers divide by the scale, as the reference's `x / scale` does,
// clamp to +-448 and round to nearest (cvt.rn.satfinite).
#define PD_CAW8_H16 0u
#define PD_CAW8_BIAS_RES 1u
#define PD_CAW8_SWIGLU_Q 2u
#define PD_CAW8_GLU_H16 3u

__device__ __forceinline__ uint8_t pd_caw8_q(float v, float scale) {
    return __nv_fp8_e4m3(__fdiv_rn(v, scale)).__x;
}

template <uint32_t EPI>
__global__ void __launch_bounds__(256) pd_ca_w8a8_kernel(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, void* __restrict__ Y,
        const float* __restrict__ bias, const float* __restrict__ sw, float sx, float s_next,
        uint32_t K, uint32_t M, uint32_t N, uint32_t gw, uint32_t gx, uint32_t nwg) {
#if PD_TRW8_OK
    constexpr uint32_t BM = 128u, BN = 128u, NTH = 256u, ST = 3u, RG = 4u, CG = 4u;
    constexpr uint32_t KT = 32u, KB = 2u * KT, NSUBK = KT / 16u, H8PR = KT / 8u;
    constexpr uint32_t WM = RG * 16u, WN = CG * 8u, WR = BM / WM;
    extern __shared__ __align__(16) __half pd_caw8_dyn[];
    auto sh_a = reinterpret_cast<__half(*)[BM * KT]>(pd_caw8_dyn);
    auto sh_b = reinterpret_cast<__half(*)[BN * KT]>(pd_caw8_dyn + ST * BM * KT);

    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t wr = (warp % WR) * WM, wc = (warp / WR) * WN;
    const uint32_t zx = blockIdx.z / nwg, zw = blockIdx.z - zx * nwg;
    const uint32_t row_base = (blockIdx.x + zw * gw) * BM;
    const uint32_t col_base = (blockIdx.y + zx * gx) * BN;
    if (row_base >= M || col_base >= N) return;

    auto stage = [&](uint32_t k0, uint32_t buf) {
        #pragma unroll
        for (uint32_t i = tid; i < BM * H8PR; i += NTH) {
            const uint32_t row = i / H8PR, h8 = (i % H8PR) * 8u, gk = k0 + 2u * h8;
            const bool ok = row_base + row < M && gk < K;
            pd_f16_cpa16(&sh_a[buf][pd_f16_sidx<KT, true>(row, h8)],
                         W + (size_t)(ok ? row_base + row : 0u) * K + (ok ? gk : 0u), ok);
        }
        #pragma unroll
        for (uint32_t i = tid; i < BN * H8PR; i += NTH) {
            const uint32_t col = i / H8PR, h8 = (i % H8PR) * 8u, gk = k0 + 2u * h8;
            const bool ok = col_base + col < N && gk < K;
            pd_f16_cpa16(&sh_b[buf][pd_f16_sidx<KT, true>(col, h8)],
                         X + (size_t)(ok ? col_base + col : 0u) * K + (ok ? gk : 0u), ok);
        }
    };

    const uint32_t l7 = lane & 7u;
    const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + l7;
    const uint32_t a_kof = (lane & 16u) ? 8u : 0u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u;
    float acc[RG][CG][4] = {};
    auto compute = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t sk = 0; sk < NSUBK; ++sk) {
            const uint32_t ko = sk * 16u;
            uint32_t a[RG][4], b[CG][2];
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                pd_f16_ldm_x4(&sh_a[buf][pd_f16_sidx<KT, true>(wr + rg * 16u + a_roff, ko + a_kof)],
                              a[rg][0], a[rg][1], a[rg][2], a[rg][3]);
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg)
                pd_f16_ldm_x2(&sh_b[buf][pd_f16_sidx<KT, true>(wc + cg * 8u + l7, ko + b_kof)],
                              b[cg][0], b[cg][1]);
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                #pragma unroll
                for (uint32_t cg = 0; cg < CG; ++cg) pd_trw8_mma(acc[rg][cg], a[rg], b[cg]);
        }
    };

    #pragma unroll
    for (uint32_t s = 0; s < ST - 1u; ++s) {
        if (s * KB < K) stage(s * KB, s);
        pd_f16_cpa_commit();
    }
    uint32_t p = 0;
    for (uint32_t k0 = 0; k0 < K; k0 += KB) {
        pd_f16_cpa_waitN<(int)ST - 2>();
        __syncthreads();
        const uint32_t pre = k0 + (ST - 1u) * KB;
        if (pre < K) stage(pre, (p + ST - 1u) % ST);
        pd_f16_cpa_commit();
        compute(p);
        p = (p + 1u) % ST;
    }

    // land element (m = out row, n = activation row): d0 = (g, 2t), d1 =
    // (g, 2t+1), d2 = (g+8, 2t), d3 = (g+8, 2t+1); the gated landings pair
    // rows g and g + 8 of each 16-row group (the re-lay) in this thread
    #pragma unroll
    for (uint32_t rg = 0; rg < RG; ++rg) {
        if (EPI == PD_CAW8_SWIGLU_Q || EPI == PD_CAW8_GLU_H16) {
            const uint32_t r0 = row_base + wr + rg * 16u + g, r8 = r0 + 8u;
            if (r0 >= M) continue;
            const uint32_t F = M >> 1, f = ((r0 >> 4) << 3) + (r0 & 7u);
            const float s0 = sx * sw[r0], s8 = sx * sw[r8];
            const float b0 = bias[r0], b8 = bias[r8];
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg) {
                #pragma unroll
                for (uint32_t e = 0; e < 2u; ++e) {
                    const uint32_t c = col_base + wc + cg * 8u + 2u * t + e;
                    if (c >= N) continue;
                    const float a = fmaf(s0, acc[rg][cg][e], b0);
                    const float u = fmaf(s8, acc[rg][cg][2u + e], b8);
                    const size_t o = (size_t)c * F + f;
                    if (EPI == PD_CAW8_SWIGLU_Q)
                        reinterpret_cast<uint8_t*>(Y)[o] = pd_caw8_q(pd_f16_swiglu(a, u), s_next);
                    else
                        reinterpret_cast<__half*>(Y)[o] =
                                __float2half(a * (1.0f / (1.0f + expf(-u))));
                }
            }
            continue;
        }
        #pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t r = row_base + wr + rg * 16u + g + 8u * h;
            if (r >= M) continue;
            const float s = sx * sw[r];
            const float bm = EPI == PD_CAW8_H16 ? 0.0f : bias[r];
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg) {
                #pragma unroll
                for (uint32_t e = 0; e < 2u; ++e) {
                    const uint32_t c = col_base + wc + cg * 8u + 2u * t + e;
                    if (c >= N) continue;
                    const size_t o = (size_t)c * M + r;
                    if (EPI == PD_CAW8_H16)
                        reinterpret_cast<__half*>(Y)[o] = __float2half(s * acc[rg][cg][2u * h + e]);
                    else
                        reinterpret_cast<float*>(Y)[o] += fmaf(s, acc[rg][cg][2u * h + e], bm);
                }
            }
        }
    }
#else
    (void)W; (void)X; (void)Y; (void)bias; (void)sw; (void)sx; (void)s_next;
    (void)K; (void)M; (void)N; (void)gw; (void)gx; (void)nwg;
#endif
}

PD_EXPORT
int pd_ca_w8a8_gemm(const void* w, const void* x, void* y, const void* bias, const void* sw,
                    float sx, float s_next, uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                    uint32_t epi, void* stream) {
    if (batch == 0 || out_dim == 0) return 0;
    if (in_dim == 0 || in_dim % 16u != 0 || epi > PD_CAW8_GLU_H16 || sw == nullptr ||
        (epi != PD_CAW8_H16 && bias == nullptr) ||
        ((epi == PD_CAW8_SWIGLU_Q || epi == PD_CAW8_GLU_H16) && out_dim % 16u != 0))
        return cudaErrorInvalidValue;
    if (!pd_trw8_die_ok()) return cudaErrorNotSupported;
    constexpr uint32_t BM = 128u, BN = 128u, ST = 3u, KB = 64u;
    constexpr unsigned smem = ST * (BM + BN) * KB;
    const uint32_t nwt = (out_dim + BM - 1u) / BM, nxt = (batch + BN - 1u) / BN;
    const uint32_t gw = out_dim <= batch ? nwt : (nwt < 4u ? nwt : 4u);
    const uint32_t nwg = (nwt + gw - 1u) / gw;
    const dim3 grid(gw, nxt, nwg);
    cudaStream_t st = (cudaStream_t)stream;
    const uint8_t* wp = (const uint8_t*)w;
    const uint8_t* xp = (const uint8_t*)x;
    const float* bp = (const float*)bias;
    const float* sp = (const float*)sw;
#define PD_CAW8_GO(E)                                                                   \
    pd_ca_w8a8_kernel<E><<<grid, 256u, smem, st>>>(wp, xp, y, bp, sp, sx, s_next, in_dim, \
                                                   out_dim, batch, gw, nxt, nwg)
    switch (epi) {
        case PD_CAW8_H16: PD_CAW8_GO(PD_CAW8_H16); break;
        case PD_CAW8_BIAS_RES: PD_CAW8_GO(PD_CAW8_BIAS_RES); break;
        case PD_CAW8_SWIGLU_Q: PD_CAW8_GO(PD_CAW8_SWIGLU_Q); break;
        default: PD_CAW8_GO(PD_CAW8_GLU_H16); break;
    }
#undef PD_CAW8_GO
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1170
// RMSNorm of f32 rows straight into e4m3 at a static scale: slot 1159's
// arithmetic (pd_ca_rms_load: the same sums in the same order), the value
// divided by the scale and rounded to e4m3 instead of to f16 - the FP8
// class's linear input.
__global__ void __launch_bounds__(256) pd_ca_rms_q_kernel(const float* __restrict__ x,
                                                         const float* __restrict__ w,
                                                         uint8_t* __restrict__ y, uint32_t rows,
                                                         uint32_t d, float eps, float scale) {
    PD_PDL_ARM();
    const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (row >= rows) return;
    float xv[PD_CA_RMS_NV];
    const float inv = pd_ca_rms_load(pd_pdl_after(x) + (size_t)row * d, d, lane, eps, xv);
    uint8_t* yr = y + (size_t)row * d;
#pragma unroll
    for (uint32_t j = 0; j < PD_CA_RMS_NV; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < d) yr[i] = pd_caw8_q(w[i] * (xv[j] * inv), scale);
    }
}

PD_EXPORT
int pd_ca_rms_q(const void* x, const void* w, void* y, uint32_t rows, uint32_t d, float eps,
                float scale, void* stream) {
    if (rows == 0) return 0;
    if (!(scale > 0.0f) || d > 32u * PD_CA_RMS_NV) return cudaErrorInvalidValue;
    pd_pdl_go(pd_ca_rms_q_kernel, dim3((rows + 7u) / 8u), dim3(256), 0, (cudaStream_t)stream,
              (const float*)x, (const float*)w, (uint8_t*)y, rows, d, eps, scale);
    return pd_launch_status();
}

// ------------------------------------------------------------------ 1171
// The decoder's linears at every step width - one row in steady decode, up
// to a burst of admitted prompts - on the tensor cores in one arithmetic, so
// an output is the same bits whatever else rides the step. A CTA owns 16
// output rows (the gate and up rows of the 16-row SwiGLU re-lay land in the
// two row halves of its mma tiles) and up to 64 columns (8 n8 groups; a
// wider step takes more CTAs along x, adjacent so they share the row block
// in L2). Its 8 warps split K into 32-wide chunks, warp w taking chunks w,
// w + 8, ...: per chunk a lane loads 16 contiguous bytes of each of its two W
// rows and of its column's X - k permuted identically on both operands into
// two m16n8k16 - and each warp's f32 chain runs its chunks in order. The 8
// partial tiles are summed in warp order through shared memory. Nothing in
// that order depends on the column count. PDL: the CTA's row block goes to L2
// before the wait (weights never depend on a predecessor), X is read only
// after it.
//   0  f16 `[N][M]`               (q|k|v, cross q)
//   1  Y += v + bias[m], f32      (o, cross o, down onto the residual)
//   2  f16 silu(g + b_g) * (u + b_u) `[N][M / 2]` (gate|up re-laid; bias may be null)
//   3  f32 `[N][M]`               (the vocabulary head)
#define PD_CA_GV_H16 0u
#define PD_CA_GV_BIAS_RES 1u
#define PD_CA_GV_SWIGLU 2u
#define PD_CA_GV_F32 3u
#define PD_CA_GV_COLS 64u

__device__ __forceinline__ void pd_ca_mma16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                            uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// NG n8 column groups a CTA carries, U chunks a warp has in flight (neither
// changes the order an output is summed in)
template <uint32_t NG, uint32_t U, uint32_t EPI>
__global__ void __launch_bounds__(256) pd_ca_gemv_kernel(const __half* __restrict__ w,
                                                        const __half* x, void* __restrict__ y,
                                                        const float* __restrict__ bias,
                                                        uint32_t K, uint32_t M, uint32_t batch) {
    __shared__ float4 part[8][NG][32];  // the warps' partial tiles
    const uint32_t r_base = blockIdx.y * 16u;
    if (threadIdx.x == 0) pd_l2_prefetch_bulk(w + (size_t)r_base * K, 16u * K * 2u);
    PD_PDL_ARM();
    const __half* xs = pd_pdl_after(x);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_base = blockIdx.x * PD_CA_GV_COLS;
    const uint4* w0 = reinterpret_cast<const uint4*>(w + (size_t)(r_base + g) * K) + t;
    const uint4* w1 = reinterpret_cast<const uint4*>(w + (size_t)(r_base + g + 8u) * K) + t;
    // this lane's X column in each group (null past the step's rows: zeros)
    const uint4* xc[NG];
#pragma unroll
    for (uint32_t q = 0; q < NG; ++q) {
        const uint32_t col = c_base + q * 8u + g;
        xc[q] = col < batch ? reinterpret_cast<const uint4*>(xs + (size_t)col * K) + t : nullptr;
    }
    float acc[NG][4];
#pragma unroll
    for (uint32_t q = 0; q < NG; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
    const uint32_t chunks = K / 32u;
    for (uint32_t c = warp; c < chunks; c += 8u * U) {
        uint4 a0[U], a1[U], b[U][NG];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t cc = c + u * 8u;
            if (cc < chunks) {
                a0[u] = __ldg(w0 + cc * 4u);
                a1[u] = __ldg(w1 + cc * 4u);
#pragma unroll
                for (uint32_t q = 0; q < NG; ++q)
                    b[u][q] = xc[q] != nullptr ? xc[q][cc * 4u] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            if (c + u * 8u >= chunks) break;
#pragma unroll
            for (uint32_t q = 0; q < NG; ++q) {
                pd_ca_mma16(acc[q], a0[u].x, a1[u].x, a0[u].y, a1[u].y, b[u][q].x, b[u][q].y);
                pd_ca_mma16(acc[q], a0[u].z, a1[u].z, a0[u].w, a1[u].w, b[u][q].z, b[u][q].w);
            }
        }
    }
#pragma unroll
    for (uint32_t q = 0; q < NG; ++q)
        part[warp][q][lane] = make_float4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
    __syncthreads();
    // thread (group, lane) sums the warps in order and lands its tile's two
    // columns: c0 / c1 row g, c2 / c3 row g + 8
    for (uint32_t e = threadIdx.x; e < NG * 32u; e += 256u) {
        const uint32_t q = e >> 5, l = e & 31u;
        float4 v = part[0][q][l];
#pragma unroll
        for (uint32_t k = 1; k < 8; ++k) {
            const float4 p = part[k][q][l];
            v.x += p.x;
            v.y += p.y;
            v.z += p.z;
            v.w += p.w;
        }
        const uint32_t r0 = r_base + (l >> 2), r1 = r0 + 8u;
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t col = c_base + q * 8u + (l & 3u) * 2u + h;
            if (col >= batch) continue;
            const float lo = h ? v.y : v.x, hi = h ? v.w : v.z;
            if (EPI == PD_CA_GV_H16) {
                __half* o = reinterpret_cast<__half*>(y) + (size_t)col * M;
                o[r0] = __float2half(lo);
                o[r1] = __float2half(hi);
            } else if (EPI == PD_CA_GV_BIAS_RES) {
                float* o = reinterpret_cast<float*>(y) + (size_t)col * M;
                o[r0] += lo + bias[r0];
                o[r1] += hi + bias[r1];
            } else if (EPI == PD_CA_GV_SWIGLU) {
                const float gv = bias != nullptr ? lo + bias[r0] : lo;
                const float uv = bias != nullptr ? hi + bias[r1] : hi;
                reinterpret_cast<__half*>(y)[(size_t)col * (M / 2u) + blockIdx.y * 8u + (l >> 2)] =
                    __float2half(pd_f16_swiglu(gv, uv));
            } else {
                float* o = reinterpret_cast<float*>(y) + (size_t)col * M;
                o[r0] = lo;
                o[r1] = hi;
            }
        }
    }
}

template <uint32_t NG, uint32_t U>
static int pd_ca_gemv_ng(const __half* w, const __half* x, void* y, const float* bias, uint32_t K,
                         uint32_t M, uint32_t batch, uint32_t epi, cudaStream_t st) {
    const dim3 grid((batch + PD_CA_GV_COLS - 1u) / PD_CA_GV_COLS, M / 16u), block(256u);
    switch (epi) {
        case PD_CA_GV_H16: pd_pdl_go(pd_ca_gemv_kernel<NG, U, 0>, grid, block, 0, st, w, x, y, bias, K, M, batch); break;
        case PD_CA_GV_BIAS_RES: pd_pdl_go(pd_ca_gemv_kernel<NG, U, 1>, grid, block, 0, st, w, x, y, bias, K, M, batch); break;
        case PD_CA_GV_SWIGLU: pd_pdl_go(pd_ca_gemv_kernel<NG, U, 2>, grid, block, 0, st, w, x, y, bias, K, M, batch); break;
        default: pd_pdl_go(pd_ca_gemv_kernel<NG, U, 3>, grid, block, 0, st, w, x, y, bias, K, M, batch); break;
    }
    return pd_launch_status();
}

PD_EXPORT
int pd_ca_gemv(const void* w, const void* x, void* y, const void* bias, uint32_t in_dim,
               uint32_t out_dim, uint32_t batch, uint32_t epi, void* stream) {
    if (batch == 0 || out_dim == 0) return 0;
    if (in_dim == 0 || in_dim % 32u != 0 || out_dim % 16u != 0 || out_dim / 16u > 65535u ||
        epi > PD_CA_GV_F32 || (epi == PD_CA_GV_BIAS_RES && bias == nullptr) || ((uintptr_t)w & 15u) ||
        ((uintptr_t)x & 15u))
        return cudaErrorInvalidValue;
    const __half* W = (const __half*)w;
    const __half* X = (const __half*)x;
    const float* B = (const float*)bias;
    cudaStream_t st = (cudaStream_t)stream;
    if (batch <= 8u) return pd_ca_gemv_ng<1, 4>(W, X, y, B, in_dim, out_dim, batch, epi, st);
    if (batch <= 16u) return pd_ca_gemv_ng<2, 4>(W, X, y, B, in_dim, out_dim, batch, epi, st);
    if (batch <= 32u) return pd_ca_gemv_ng<4, 2>(W, X, y, B, in_dim, out_dim, batch, epi, st);
    return pd_ca_gemv_ng<8, 1>(W, X, y, B, in_dim, out_dim, batch, epi, st);
}
