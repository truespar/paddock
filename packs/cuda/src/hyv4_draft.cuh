// hyv4_draft.cuh - Hy4.1-flash's block drafter (DFly 2.1): what its five layers
// need beyond the target's own latent attention - a block's first state, the
// plain residual between sublayers, the rows of the target it starts from, and
// the chain that picks its tokens (slots 1203-1208).
// Textually-included segment of the single pack translation unit (needs
// hyv4's pd_hy4_sum, attn/mla's pd_mla_bf2).
//
// A block is Q rows at the positions after a slot's last token: the token the
// slot decodes next, then Q - 1 masks. Each layer keeps its rows' keys in the
// pages of the target layer it is tied to, behind the target's own - the
// verify pass writes over them - and sees what the slot's last row saw there.
// The state is h [rows][W] f32, W = 3072.

#define PD_HY4D_KEEP_NEAR 0x80000000u  // a kept row that picked no groups

// w * rms(x) of a row of W bf16, for a block of 256 threads
__device__ __forceinline__ float pd_hy4d_rms(const __nv_bfloat16* __restrict__ x, float eps, float* ws) {
    float s[1] = {0.0f};
    for (uint32_t i = threadIdx.x; i < PD_HY4_W; i += 256u) {
        const float v = __bfloat162float(x[i]);
        s[0] += v * v;
    }
    pd_hy4_sum<256>(s, ws);
    return rsqrtf(s[0] * (1.0f / PD_HY4_W) + eps);
}

// ---- slot 1203: a block's fusion input ------------------------------------------------
// out [b][2 W] = [enorm * rms(embed[ids[b]]) | hnorm * rms(kept[seat[b]])], f32
// and / or bf16: the next token and the target's last hidden.
__global__ void __launch_bounds__(256) pd_hy4d_seed_kernel(
    const __nv_bfloat16* __restrict__ embed, const uint32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ kept, const uint32_t* __restrict__ seat,
    const __nv_bfloat16* __restrict__ enorm, const __nv_bfloat16* __restrict__ hnorm, float eps,
    float* __restrict__ x, __nv_bfloat16* __restrict__ x16) {
    __shared__ float ws[8];
    const uint32_t b = blockIdx.x / 2u, half = blockIdx.x & 1u;
    const __nv_bfloat16* src = half ? kept + (size_t)seat[b] * PD_HY4_W : embed + (size_t)ids[b] * PD_HY4_W;
    const __nv_bfloat16* w = half ? hnorm : enorm;
    const float s = pd_hy4d_rms(src, eps, ws);
    const size_t at = ((size_t)b * 2u + half) * PD_HY4_W;
    for (uint32_t i = threadIdx.x; i < PD_HY4_W; i += 256u) {
        const float v = __bfloat162float(src[i]) * s * __bfloat162float(w[i]);
        if (x) x[at + i] = v;
        if (x16) x16[at + i] = __float2bfloat16(v);
    }
}

PD_EXPORT
int pd_hy4d_seed(const void* embed, const void* ids, const void* kept, const void* seat, const void* enorm,
                 const void* hnorm, float eps, void* x, void* x16, uint32_t blocks, void* stream) {
    if (blocks == 0) return 0;
    pd_hy4d_seed_kernel<<<blocks * 2u, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)embed, (const uint32_t*)ids, (const __nv_bfloat16*)kept, (const uint32_t*)seat,
        (const __nv_bfloat16*)enorm, (const __nv_bfloat16*)hnorm, eps, (float*)x, (__nv_bfloat16*)x16);
    return pd_launch_status();
}

// ---- slot 1204: a block's first state --------------------------------------------------
// h [b q + i] = embed[i ? mask : ids[b]] + (i < 3 ? gates[i] * fused[b] : 0)
__global__ void __launch_bounds__(256) pd_hy4d_open_kernel(
    const __nv_bfloat16* __restrict__ embed, const uint32_t* __restrict__ ids, uint32_t mask,
    const float* __restrict__ fused, const __nv_bfloat16* __restrict__ gates, uint32_t q, float* __restrict__ h) {
    const uint32_t r = blockIdx.x, b = r / q, i = r % q;
    const __nv_bfloat16* e = embed + (size_t)(i ? mask : ids[b]) * PD_HY4_W;
    for (uint32_t c = threadIdx.x; c < PD_HY4_W; c += 256u) {
        float v = __bfloat162float(e[c]);
        if (i < 3u) v += __bfloat162float(gates[i * PD_HY4_W + c]) * fused[(size_t)b * PD_HY4_W + c];
        h[(size_t)r * PD_HY4_W + c] = v;
    }
}

PD_EXPORT
int pd_hy4d_open(const void* embed, const void* ids, uint32_t mask, const void* fused, const void* gates,
                 uint32_t q, void* h, uint32_t blocks, void* stream) {
    if (blocks == 0 || q == 0) return 0;
    pd_hy4d_open_kernel<<<blocks * q, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)embed, (const uint32_t*)ids, mask, (const float*)fused,
        (const __nv_bfloat16*)gates, q, (float*)h);
    return pd_launch_status();
}

// ---- slot 1205: the residual between two sublayers --------------------------------------
// h += y, or post * rms(y) with `post`, unless y is null; then x = w * rms(h),
// f32 and / or bf16. A block a row.
__global__ void __launch_bounds__(256) pd_hy4d_turn_kernel(
    float* __restrict__ h, const float* __restrict__ y, const __nv_bfloat16* __restrict__ post,
    const __nv_bfloat16* __restrict__ w, float eps, float* __restrict__ x, __nv_bfloat16* __restrict__ x16) {
    constexpr uint32_t C = PD_HY4_W / 256u;
    __shared__ float wy[8], wh[8];
    const uint32_t tid = threadIdx.x;
    const size_t row = (size_t)blockIdx.x * PD_HY4_W + tid;
    float v[C], s[1] = {0.0f};
#pragma unroll
    for (uint32_t j = 0; j < C; ++j) v[j] = h[row + j * 256u];
    if (y) {
        float a[C], k = 1.0f;
#pragma unroll
        for (uint32_t j = 0; j < C; ++j) {
            a[j] = y[row + j * 256u];
            s[0] += a[j] * a[j];
        }
        if (post) {
            pd_hy4_sum<256>(s, wy);
            k = rsqrtf(s[0] * (1.0f / PD_HY4_W) + eps);
        }
#pragma unroll
        for (uint32_t j = 0; j < C; ++j) {
            v[j] += post ? a[j] * k * __bfloat162float(post[j * 256u + tid]) : a[j];
            h[row + j * 256u] = v[j];
        }
        s[0] = 0.0f;
    }
#pragma unroll
    for (uint32_t j = 0; j < C; ++j) s[0] += v[j] * v[j];
    pd_hy4_sum<256>(s, wh);
    const float k = rsqrtf(s[0] * (1.0f / PD_HY4_W) + eps);
#pragma unroll
    for (uint32_t j = 0; j < C; ++j) {
        const float o = v[j] * k * __bfloat162float(w[j * 256u + tid]);
        if (x) x[row + j * 256u] = o;
        if (x16) x16[row + j * 256u] = __float2bfloat16(o);
    }
}

PD_EXPORT
int pd_hy4d_turn(void* h, const void* y, const void* post, const void* w, float eps, void* x, void* x16,
                 uint32_t rows, void* stream) {
    if (rows == 0) return 0;
    pd_hy4d_turn_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (float*)h, (const float*)y, (const __nv_bfloat16*)post, (const __nv_bfloat16*)w, eps, (float*)x,
        (__nv_bfloat16*)x16);
    return pd_launch_status();
}

// ---- slot 1206: what a block starts from, kept per slot -----------------------------------
// Row src[i] of a target pass goes to seat[i]: its final hidden (x f32 or x16)
// into kept [seats][W] bf16 and, unless src has PD_HY4D_KEEP_NEAR, the k groups
// it picked in each of `layers` layers, sel [layers][sel_rows][k], into
// kept_sel [layers][seats][k].
__global__ void __launch_bounds__(256) pd_hy4d_keep_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ x16, const int32_t* __restrict__ sel,
    uint32_t sel_rows, uint32_t k, const uint32_t* __restrict__ src, const uint32_t* __restrict__ seat,
    __nv_bfloat16* __restrict__ kept, int32_t* __restrict__ kept_sel, uint32_t seats) {
    const uint32_t i = blockIdx.x, l = blockIdx.y, r = src[i] & ~PD_HY4D_KEEP_NEAR, to = seat[i];
    if (l == 0u) {
        for (uint32_t c = threadIdx.x; c < PD_HY4_W; c += 256u) {
            const size_t at = (size_t)r * PD_HY4_W + c;
            kept[(size_t)to * PD_HY4_W + c] = x16 ? x16[at] : __float2bfloat16(x[at]);
        }
    } else if (!(src[i] & PD_HY4D_KEEP_NEAR)) {
        const int32_t* s = sel + ((size_t)(l - 1u) * sel_rows + r) * k;
        int32_t* d = kept_sel + ((size_t)(l - 1u) * seats + to) * k;
        for (uint32_t c = threadIdx.x; c < k; c += 256u) d[c] = s[c];
    }
}

PD_EXPORT
int pd_hy4d_keep(const void* x, const void* x16, const void* sel, uint32_t sel_rows, uint32_t layers, uint32_t k,
                 const void* src, const void* seat, void* kept, void* kept_sel, uint32_t seats, uint32_t n,
                 void* stream) {
    if (n == 0) return 0;
    pd_hy4d_keep_kernel<<<dim3(n, layers + 1u), 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const __nv_bfloat16*)x16, (const int32_t*)sel, sel_rows, k, (const uint32_t*)src,
        (const uint32_t*)seat, (__nv_bfloat16*)kept, (int32_t*)kept_sel, seats);
    return pd_launch_status();
}

// ---- slot 1207: the groups a block's rows attend --------------------------------------------
// out [layers][blocks q][k + more]: the k groups block b's seat picked, then the
// ones complete since, from[b] on - a row's own count says how many of them it
// sees (slot 1192 takes ascending picks and adds the row's open group itself).
__global__ void __launch_bounds__(256) pd_hy4d_sel_kernel(
    const int32_t* __restrict__ kept_sel, uint32_t seats, uint32_t k, uint32_t more, uint32_t q,
    const uint32_t* __restrict__ seat, const uint32_t* __restrict__ from, uint32_t rows, int32_t* __restrict__ out) {
    const uint32_t r = blockIdx.x, l = blockIdx.y, b = r / q;
    const int32_t* s = kept_sel + ((size_t)l * seats + seat[b]) * k;
    int32_t* d = out + ((size_t)l * rows + r) * (k + more);
    for (uint32_t c = threadIdx.x; c < k + more; c += 256u) d[c] = c < k ? s[c] : (int32_t)(from[b] + (c - k));
}

PD_EXPORT
int pd_hy4d_sel(const void* kept_sel, uint32_t seats, uint32_t layers, uint32_t k, uint32_t more, uint32_t q,
                const void* seat, const void* from, void* out, uint32_t blocks, void* stream) {
    if (blocks == 0 || q == 0 || layers == 0) return 0;
    pd_hy4d_sel_kernel<<<dim3(blocks * q, layers), 256, 0, (cudaStream_t)stream>>>(
        (const int32_t*)kept_sel, seats, k, more, q, (const uint32_t*)seat, (const uint32_t*)from, blocks * q,
        (int32_t*)out);
    return pd_launch_status();
}

// ---- slot 1208: one token of every block ------------------------------------------------------
// The rows' logits are corrected one after the other, each by the token picked
// for the row before it, t:
//   a    = silu(g) * u,  [g | u] = pre[row] + gu (norm * rms(embed[t]))
//   low  = scale[step] * (down a)                          [rank]
//   pick = argmax(base[row] + up low),                     lowest id of a tie
//   conf = sigmoid(ch . [x[row] | low] + cb)
// row = b q + step. gu [2 F][W], down [rank][F], up [vocab][rank], ch [W + rank],
// all bf16, F = 3072. Nothing here is big: 38, 1 and 31 MB read a step, and the
// point of the shape is to read them once for every block and to wait for
// nothing else - each launch ends in what the next one reads.
//
// A rank has the vocabulary's rows [v0, v0 + vocab) alone. Its best of them for
// block b is top[b], a u64 that orders as (value, then the lower id); t is the
// best of `ranks` such at prev[b], or ids[b] where prev is null.
#define PD_HY4D_F 3072u
#define PD_HY4D_NB 8u     // blocks a launch serves together
#define PD_HY4D_GP 8u     // gate and up row pairs a block
#define PD_HY4D_VR 256u   // vocabulary rows a block
#define PD_HY4D_RANK 128u

__device__ __forceinline__ unsigned long long pd_hy4d_key(float v, uint32_t id) {
    const uint32_t b = __float_as_uint(v);
    return ((unsigned long long)(b & 0x80000000u ? ~b : b | 0x80000000u) << 32) | (uint32_t)~id;
}

// eight neighbouring bf16 against eight floats
__device__ __forceinline__ float pd_hy4d_dot8(const uint4 w, const float (&e)[8]) {
    const uint32_t v[4] = {w.x, w.y, w.z, w.w};
    float s = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        s = fmaf(__uint_as_float(v[i] << 16), e[2u * i], s);
        s = fmaf(__uint_as_float(v[i] & 0xffff0000u), e[2u * i + 1u], s);
    }
    return s;
}

__global__ void __launch_bounds__(256) pd_hy4d_gu_kernel(
    const __nv_bfloat16* __restrict__ embed, const uint32_t* __restrict__ ids,
    const unsigned long long* __restrict__ prev, uint32_t ranks, const __nv_bfloat16* __restrict__ norm, float eps,
    const __nv_bfloat16* __restrict__ gu, const float* __restrict__ pre, uint32_t q, uint32_t step, uint32_t blocks,
    float* __restrict__ a) {
    extern __shared__ __align__(16) __nv_bfloat16 s_e[];  // [NB][W]
    __shared__ float ws[PD_HY4D_NB * 8u];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t b0 = blockIdx.y * PD_HY4D_NB, nb = min(PD_HY4D_NB, blocks - b0);
    const __nv_bfloat16* er[PD_HY4D_NB];
    float s[PD_HY4D_NB];
#pragma unroll
    for (uint32_t b = 0; b < PD_HY4D_NB; ++b) {
        s[b] = 0.0f;
        if (b >= nb) continue;
        uint32_t t;
        if (prev) {
            unsigned long long m = 0ull;
            for (uint32_t r = 0; r < ranks; ++r) m = max(m, prev[(size_t)(b0 + b) * ranks + r]);
            t = ~(uint32_t)m;
        } else {
            t = ids[b0 + b];
        }
        er[b] = embed + (size_t)t * PD_HY4_W;
        for (uint32_t i = tid; i < PD_HY4_W; i += 256u) {
            const float v = __bfloat162float(er[b][i]);
            s[b] += v * v;
        }
    }
    pd_hy4_sum<256>(s, ws);
    for (uint32_t b = 0; b < nb; ++b) {
        const float k = rsqrtf(s[b] * (1.0f / PD_HY4_W) + eps);
        for (uint32_t i = tid; i < PD_HY4_W; i += 256u)
            s_e[b * PD_HY4_W + i] = __float2bfloat16(__bfloat162float(er[b][i]) * k * __bfloat162float(norm[i]));
    }
    __syncthreads();
    const uint32_t f = blockIdx.x * PD_HY4D_GP + wid;  // this warp's pair
    const uint4* gr = reinterpret_cast<const uint4*>(gu + (size_t)f * PD_HY4_W) + lane;
    const uint4* ur = reinterpret_cast<const uint4*>(gu + (size_t)(f + PD_HY4D_F) * PD_HY4_W) + lane;
    float ag[PD_HY4D_NB] = {}, au[PD_HY4D_NB] = {};
#pragma unroll 4
    for (uint32_t j = 0; j < PD_HY4_W / 256u; ++j) {
        const uint4 g = gr[j * 32u], u = ur[j * 32u];
#pragma unroll
        for (uint32_t b = 0; b < PD_HY4D_NB; ++b) {
            if (b >= nb) continue;
            const uint4 ev = *reinterpret_cast<const uint4*>(s_e + b * PD_HY4_W + j * 256u + lane * 8u);
            const float e[8] = {__uint_as_float(ev.x << 16), __uint_as_float(ev.x & 0xffff0000u),
                                __uint_as_float(ev.y << 16), __uint_as_float(ev.y & 0xffff0000u),
                                __uint_as_float(ev.z << 16), __uint_as_float(ev.z & 0xffff0000u),
                                __uint_as_float(ev.w << 16), __uint_as_float(ev.w & 0xffff0000u)};
            ag[b] += pd_hy4d_dot8(g, e);
            au[b] += pd_hy4d_dot8(u, e);
        }
    }
#pragma unroll
    for (uint32_t b = 0; b < PD_HY4D_NB; ++b) {
        if (b >= nb) continue;
#pragma unroll
        for (uint32_t o = 16u; o > 0u; o >>= 1) {
            ag[b] += __shfl_xor_sync(0xffffffffu, ag[b], o);
            au[b] += __shfl_xor_sync(0xffffffffu, au[b], o);
        }
        if (lane == b) {
            const float* p = pre + ((size_t)(b0 + b) * q + step) * 2u * PD_HY4D_F + f;
            const float g = ag[b] + p[0], u = au[b] + p[PD_HY4D_F];
            a[(size_t)(b0 + b) * PD_HY4D_F + f] = g / (1.0f + expf(-g)) * u;
        }
    }
}

// low, a warp a row of down; and top emptied for the last launch
__global__ void __launch_bounds__(256) pd_hy4d_low_kernel(
    const float* __restrict__ a, const __nv_bfloat16* __restrict__ down, float scale, uint32_t blocks,
    float* __restrict__ low, unsigned long long* __restrict__ top) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, k = blockIdx.x * 8u + (tid >> 5), b = blockIdx.y;
    const uint4* dr = reinterpret_cast<const uint4*>(down + (size_t)k * PD_HY4D_F) + lane;
    const float4* ar = reinterpret_cast<const float4*>(a + (size_t)b * PD_HY4D_F) + lane * 2u;
    float s = 0.0f;
#pragma unroll 4
    for (uint32_t j = 0; j < PD_HY4D_F / 256u; ++j) {
        const float4 p = ar[j * 64u], r = ar[j * 64u + 1u];
        const float e[8] = {p.x, p.y, p.z, p.w, r.x, r.y, r.z, r.w};
        s += pd_hy4d_dot8(dr[j * 32u], e);
    }
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0u) low[(size_t)b * PD_HY4D_RANK + k] = s * scale;
    if (blockIdx.x == 0u && tid == 0u) top[b] = 0ull;
}

// the pick over a rank's rows, and from one more block the confidence
__global__ void __launch_bounds__(256) pd_hy4d_pick_kernel(
    const float* __restrict__ base, const __nv_bfloat16* __restrict__ up, uint32_t vocab, uint32_t v0,
    const float* __restrict__ low, uint32_t q, uint32_t step, const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ ch, float cb, float* __restrict__ conf, unsigned long long* __restrict__ top) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5, b = blockIdx.y;
    const size_t row = (size_t)b * q + step;
    const float* lr = low + (size_t)b * PD_HY4D_RANK;
    if (blockIdx.x == gridDim.x - 1u) {
        __shared__ float ws[8];
        float s[1] = {0.0f};
        for (uint32_t i = tid; i < PD_HY4_W + PD_HY4D_RANK; i += 256u)
            s[0] += __bfloat162float(ch[i]) * (i < PD_HY4_W ? x[row * PD_HY4_W + i] : lr[i - PD_HY4_W]);
        pd_hy4_sum<256>(s, ws);
        if (tid == 0u) conf[row] = 1.0f / (1.0f + expf(-(s[0] + cb)));
        return;
    }
    // a vocabulary row is 256 bytes: eight lanes', two reads each
    float e[2][8];
#pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
        const float4* p = reinterpret_cast<const float4*>(lr + h * 64u + (lane & 7u) * 8u);
        const float4 c = p[0], d = p[1];
        e[h][0] = c.x, e[h][1] = c.y, e[h][2] = c.z, e[h][3] = c.w;
        e[h][4] = d.x, e[h][5] = d.y, e[h][6] = d.z, e[h][7] = d.w;
    }
    const float* br = base + row * vocab;
    unsigned long long best = 0ull;
#pragma unroll 2
    for (uint32_t j = 0; j < PD_HY4D_VR / 32u; ++j) {
        const uint32_t v = blockIdx.x * PD_HY4D_VR + (j * 8u + wid) * 4u + (lane >> 3);
        if (v >= vocab) continue;
        const uint4* ur = reinterpret_cast<const uint4*>(up + (size_t)v * PD_HY4D_RANK) + (lane & 7u);
        float s = pd_hy4d_dot8(ur[0], e[0]) + pd_hy4d_dot8(ur[8], e[1]);
        // its eight lanes sum in a fixed order; the others of the warp may have
        // left the loop at the vocabulary's end
        const uint32_t m = 0xffu << (lane & 24u);
        s += __shfl_xor_sync(m, s, 4u);
        s += __shfl_xor_sync(m, s, 2u);
        s += __shfl_xor_sync(m, s, 1u);
        if ((lane & 7u) == 0u) best = max(best, pd_hy4d_key(br[v] + s, v0 + v));
    }
    __shared__ unsigned long long sb[32];
    if ((lane & 7u) == 0u) sb[wid * 4u + (lane >> 3)] = best;
    __syncthreads();
    if (tid < 32u) {
        best = sb[tid];
#pragma unroll
        for (uint32_t o = 16u; o > 0u; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, o));
        if (tid == 0u) atomicMax(top + b, best);
    }
}

// `work`: blocks * (F + RANK) floats.
PD_EXPORT
int pd_hy4d_step(const void* embed, const void* ids, const void* prev, uint32_t ranks, const void* norm, float eps,
                 const void* gu, const void* pre, const void* down, float scale, const void* base, const void* up,
                 uint32_t vocab, uint32_t v0, const void* x, const void* ch, float cb, uint32_t q, uint32_t step,
                 uint32_t blocks, void* work, void* conf, void* top, void* stream) {
    if (blocks == 0) return 0;
    if (step >= q || vocab == 0 || ranks == 0) return -2;
    PD_DEV_ONCE(bool, attr,
                cudaFuncSetAttribute(pd_hy4d_gu_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)(PD_HY4D_NB * PD_HY4_W * 2u)) == cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    const cudaStream_t st = (cudaStream_t)stream;
    float *a = (float*)work, *low = a + (size_t)blocks * PD_HY4D_F;
    pd_hy4d_gu_kernel<<<dim3(PD_HY4D_F / PD_HY4D_GP, (blocks + PD_HY4D_NB - 1u) / PD_HY4D_NB), 256,
                       min(blocks, PD_HY4D_NB) * PD_HY4_W * 2u, st>>>(
        (const __nv_bfloat16*)embed, (const uint32_t*)ids, (const unsigned long long*)prev, ranks,
        (const __nv_bfloat16*)norm, eps, (const __nv_bfloat16*)gu, (const float*)pre, q, step, blocks, a);
    pd_hy4d_low_kernel<<<dim3(PD_HY4D_RANK / 8u, blocks), 256, 0, st>>>(
        a, (const __nv_bfloat16*)down, scale, blocks, low, (unsigned long long*)top);
    pd_hy4d_pick_kernel<<<dim3((vocab + PD_HY4D_VR - 1u) / PD_HY4D_VR + 1u, blocks), 256, 0, st>>>(
        (const float*)base, (const __nv_bfloat16*)up, vocab, v0, low, q, step, (const float*)x,
        (const __nv_bfloat16*)ch, cb, (float*)conf, (unsigned long long*)top);
    return pd_launch_status();
}
