// moe/m5_experts.cuh - Mistral 5's routed experts: MXFP4 weights (OCP e2m1
// nibbles, low nibble = even element, one E8M0 scale per 32) against MXFP8
// activations, over a 768-wide latent: w1 768 -> 4096, the clamped squared
// ReLU, w2 4096 -> 768 (slots 1141-1145). Textually-included segment of the
// single pack translation unit (needs f32_qkv's pd_launch_status, mistral5.cuh's
// pd_m5_bf).
//
// Layout per layer: w1 codes [512][4096][384] u8 + scales [512][4096][24];
// w2 codes [512][768][2048] + scales [512][768][128]. The routed (row, k)
// pairs are grouped by expert (slot 1141) so each active expert's weight rows
// are read once for every row that chose it. This is the CUDA-core form
// (exact e2m1 x e4m3 products, f32 accumulation in a fixed order per pair);
// the block-scale tensor-core grouped tile is the prefill-speed follow-up.

// e2m1 nibble -> f32, branch-free and table-free (a runtime-indexed local
// table would live in local memory): e >= 1 is 2^(e-1) (1 + m/2), e = 0 m/2
__device__ __forceinline__ float pd_m5_e2m1(uint32_t nib) {
    const uint32_t e = (nib >> 1) & 3u, m = nib & 1u;
    const float v = e ? __uint_as_float(((e + 126u) << 23) | (m << 22)) : 0.5f * (float)m;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float pd_m5_e8m0(uint8_t b) { return __uint_as_float((uint32_t)b << 23); }

// ---- slot 1141: group the routed pairs by expert ---------------------------------
// ids [pairs] (pair p = row * k + slot) -> off [n_exp + 1], list [pairs] (pair
// indices grouped by expert; order within an expert unspecified - every pair
// computes alone), active [<= n_exp] (experts with pairs, ascending) and
// n_active. One block.
__global__ void __launch_bounds__(1024) pd_m5_moe_sort_kernel(const uint32_t* __restrict__ ids,
                                                              uint32_t pairs, uint32_t n_exp,
                                                              uint32_t* __restrict__ off,
                                                              uint32_t* __restrict__ list,
                                                              uint32_t* __restrict__ active,
                                                              uint32_t* __restrict__ n_active) {
    __shared__ uint32_t hist[1024];
    __shared__ uint32_t cur[1024];

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < n_exp; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (uint32_t p = tid; p < pairs; p += blockDim.x) atomicAdd(&hist[ids[p]], 1u);
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0, na = 0;
        for (uint32_t e = 0; e < n_exp; ++e) {
            off[e] = acc;
            cur[e] = acc;
            if (hist[e]) active[na++] = e;
            acc += hist[e];
        }
        off[n_exp] = acc;
        *n_active = na;

    }
    __syncthreads();
    for (uint32_t p = tid; p < pairs; p += blockDim.x) {
        const uint32_t at = atomicAdd(&cur[ids[p]], 1u);
        list[at] = p;
    }
}

PD_EXPORT int pd_m5_moe_sort(const void* ids, uint32_t pairs, uint32_t n_exp, void* off,
                             void* list, void* active, void* n_active, void* stream) {
    if (n_exp > 1024u) return -2;
    pd_m5_moe_sort_kernel<<<1, 1024, 0, (cudaStream_t)stream>>>(
        (const uint32_t*)ids, pairs, n_exp, (uint32_t*)off, (uint32_t*)list, (uint32_t*)active,
        (uint32_t*)n_active);
    return pd_launch_status();
}

// ---- slot 1142: dynamic MXFP8 over f32 rows, in place --------------------------
// Per 32 values of bf16(x): E8M0 = amax / 448's exponent rounded up (the
// reference's rule), q = e4m3(x / 2^e) RN-even, x <- q * 2^e. One warp a block.
__global__ void pd_m5_mxf8_rows_kernel(float* __restrict__ x, uint64_t n_blocks) {
    const uint64_t blk = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (blk >= n_blocks) return;
    const float v = pd_m5_bf(x[blk * 32u + lane]);
    float a = fabsf(v);
    for (uint32_t o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint32_t bits = __float_as_uint(a * (1.0f / 448.0f));
    const uint32_t ex = (bits >> 23) & 0xffu, man = bits & 0x7fffffu;
    const uint32_t up = (man != 0u) && (ex != 0u || man > 0x400000u);
    const uint32_t e = min(ex + up, 254u);
    const float inv = e == 0u ? 0.0f : __uint_as_float((254u - e) << 23);
    const float q = (float)__nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f));
    x[blk * 32u + lane] = q * __uint_as_float(e << 23);
}

PD_EXPORT int pd_m5_mxf8_rows(void* x, uint64_t n_blocks, void* stream) {
    if (n_blocks == 0) return 0;
    pd_m5_mxf8_rows_kernel<<<(uint32_t)((n_blocks * 32u + 255u) / 256u), 256, 0,
                             (cudaStream_t)stream>>>((float*)x, n_blocks);
    return pd_launch_status();
}

// ---- slot 1143: grouped w1 + activation -------------------------------------------
// h[pair][row] = act(bf16(w1_e[row] . x8[pair_row])) for row in the block's
// 64-row tile of 4096, every pair of expert e = active[blockIdx.x]. x8: the
// latent rows after slot 1142 [rows][768] (exact in bf16). act: the clamped
// squared ReLU with the clamp rounded to bf16 (the routed rounding point).
#define PD_M5_UP_PAIRS 16u
__global__ void __launch_bounds__(256) pd_m5_moe_up_kernel(
    const float* __restrict__ x8, const uint32_t* __restrict__ list,
    const uint32_t* __restrict__ off, const uint32_t* __restrict__ active,
    const uint32_t* __restrict__ n_active, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ s1, float* __restrict__ h, uint32_t topk, float clamp) {
    if (blockIdx.x >= *n_active) return;
    __shared__ __nv_bfloat16 xs[PD_M5_UP_PAIRS][768];
    __shared__ uint32_t pp[PD_M5_UP_PAIRS];
    const uint32_t e = active[blockIdx.x];
    const uint32_t row0 = blockIdx.y * 64u;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t p0 = off[e], p1 = off[e + 1];
    const uint8_t* wc = w1 + (size_t)e * 4096u * 384u;
    const uint8_t* ws = s1 + (size_t)e * 4096u * 24u;
    for (uint32_t c0 = p0; c0 < p1; c0 += PD_M5_UP_PAIRS) {
        const uint32_t n = min(PD_M5_UP_PAIRS, p1 - c0);
        __syncthreads();
        if (threadIdx.x < n) pp[threadIdx.x] = list[c0 + threadIdx.x];
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < n * 768u; i += blockDim.x) {
            const uint32_t pi = i / 768u, c = i % 768u;
            xs[pi][c] = __float2bfloat16(x8[(size_t)(pp[pi] / topk) * 768u + c]);
        }
        __syncthreads();
        for (uint32_t rr = 0; rr < 8; ++rr) {
            const uint32_t row = row0 + warp * 8u + rr;
            // lanes 0..23 take one 32-block each (16 code bytes, split order)
            float wv[32];
            const bool on = lane < 24u;
            if (on) {
                const uint4 u = *reinterpret_cast<const uint4*>(wc + (size_t)row * 384u + lane * 16u);
                const uint8_t* b = reinterpret_cast<const uint8_t*>(&u);
                const float sc = pd_m5_e8m0(ws[(size_t)row * 24u + lane]);
#pragma unroll
                for (uint32_t j = 0; j < 16; ++j) {
                    wv[j] = pd_m5_e2m1(b[j] & 15u) * sc;
                    wv[j + 16] = pd_m5_e2m1(b[j] >> 4) * sc;
                }
            }
            for (uint32_t pi = 0; pi < n; ++pi) {
                float d = 0.0f;
                if (on) {
#pragma unroll
                    for (uint32_t j = 0; j < 32; ++j) d = fmaf(wv[j], __bfloat162float(xs[pi][lane * 32u + j]), d);
                }
                for (uint32_t o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                if (lane == 0) {
                    float c = pd_m5_bf(clamp * tanhf(pd_m5_bf(d) * (1.0f / clamp)));
                    c = fmaxf(c, 0.0f);
                    h[(size_t)pp[pi] * 4096u + row] = pd_m5_bf(c * c);
                }
            }
        }
    }
}

PD_EXPORT int pd_m5_moe_up(const void* x8, const void* list, const void* off, const void* active,
                           const void* n_active, uint32_t max_active, const void* w1,
                           const void* s1, void* h, uint32_t topk, float clamp, void* stream) {
    if (max_active == 0) return 0;
    const dim3 g(max_active, 4096u / 64u);
    pd_m5_moe_up_kernel<<<g, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x8, (const uint32_t*)list, (const uint32_t*)off, (const uint32_t*)active,
        (const uint32_t*)n_active, (const uint8_t*)w1, (const uint8_t*)s1, (float*)h, topk, clamp);
    return pd_launch_status();
}

// ---- slot 1144: grouped w2 ------------------------------------------------------------
// y[pair][row] = bf16(w2_e[row] . h8[pair]) for the block's 64-row tile of 768;
// h8: slot 1143's rows after slot 1142 (exact in bf16), [pairs][4096].
#define PD_M5_DN_PAIRS 4u
__global__ void __launch_bounds__(256) pd_m5_moe_down_kernel(
    const float* __restrict__ h8, const uint32_t* __restrict__ list,
    const uint32_t* __restrict__ off, const uint32_t* __restrict__ active,
    const uint32_t* __restrict__ n_active, const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2, float* __restrict__ y) {
    if (blockIdx.x >= *n_active) return;
    __shared__ __nv_bfloat16 xs[PD_M5_DN_PAIRS][4096];
    __shared__ uint32_t pp[PD_M5_DN_PAIRS];
    const uint32_t e = active[blockIdx.x];
    const uint32_t row0 = blockIdx.y * 64u;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t p0 = off[e], p1 = off[e + 1];
    const uint8_t* wc = w2 + (size_t)e * 768u * 2048u;
    const uint8_t* ws = s2 + (size_t)e * 768u * 128u;
    for (uint32_t c0 = p0; c0 < p1; c0 += PD_M5_DN_PAIRS) {
        const uint32_t n = min(PD_M5_DN_PAIRS, p1 - c0);
        __syncthreads();
        if (threadIdx.x < n) pp[threadIdx.x] = list[c0 + threadIdx.x];
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < n * 4096u; i += blockDim.x) {
            const uint32_t pi = i / 4096u, c = i % 4096u;
            xs[pi][c] = __float2bfloat16(h8[(size_t)pp[pi] * 4096u + c]);
        }
        __syncthreads();
        for (uint32_t rr = 0; rr < 8; ++rr) {
            const uint32_t row = row0 + warp * 8u + rr;
            float acc[PD_M5_DN_PAIRS] = {0, 0, 0, 0};
            // the lane's 64 code bytes = 4 scale blocks: block b = lane*4 + q
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q) {
                const uint32_t blk = lane * 4u + q;
                const uint4 u = *reinterpret_cast<const uint4*>(wc + (size_t)row * 2048u + blk * 16u);
                const float sc = pd_m5_e8m0(ws[(size_t)row * 128u + blk]);
                const uint8_t* b = reinterpret_cast<const uint8_t*>(&u);
                float wv[32];
#pragma unroll
                for (uint32_t j = 0; j < 16; ++j) {
                    wv[j] = pd_m5_e2m1(b[j] & 15u) * sc;
                    wv[j + 16] = pd_m5_e2m1(b[j] >> 4) * sc;
                }
                for (uint32_t pi = 0; pi < n; ++pi) {
                    float d = acc[pi];
#pragma unroll
                    for (uint32_t j = 0; j < 32; ++j) d = fmaf(wv[j], __bfloat162float(xs[pi][blk * 32u + j]), d);
                    acc[pi] = d;
                }
            }
            for (uint32_t pi = 0; pi < n; ++pi) {
                float d = acc[pi];
                for (uint32_t o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                if (lane == 0) y[(size_t)pp[pi] * 768u + row] = pd_m5_bf(d);
            }
        }
    }
}

PD_EXPORT int pd_m5_moe_down(const void* h8, const void* list, const void* off, const void* active,
                             const void* n_active, uint32_t max_active, const void* w2,
                             const void* s2, void* y, void* stream) {
    if (max_active == 0) return 0;
    const dim3 g(max_active, 768u / 64u);
    pd_m5_moe_down_kernel<<<g, 256, 0, (cudaStream_t)stream>>>(
        (const float*)h8, (const uint32_t*)list, (const uint32_t*)off, (const uint32_t*)active,
        (const uint32_t*)n_active, (const uint8_t*)w2, (const uint8_t*)s2, (float*)y);
    return pd_launch_status();
}

// ---- slot 1145: the routed sum ---------------------------------------------------------
// out[r] = bf16(sum_k w[r][k] * y[r * topk + k]), k ascending, f32.
__global__ void pd_m5_moe_combine_kernel(const float* __restrict__ y, const float* __restrict__ w,
                                         float* __restrict__ out, uint32_t topk, uint32_t width) {
    const uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        float a = 0.0f;
        for (uint32_t k = 0; k < topk; ++k) a = fmaf(w[(size_t)r * topk + k], y[((size_t)r * topk + k) * width + c], a);
        out[(size_t)r * width + c] = pd_m5_bf(a);
    }
}

PD_EXPORT int pd_m5_moe_combine(const void* y, const void* w, void* out, uint32_t rows,
                                uint32_t topk, uint32_t width, void* stream) {
    if (rows == 0) return 0;
    pd_m5_moe_combine_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const float*)y, (const float*)w, (float*)out, topk, width);
    return pd_launch_status();
}
