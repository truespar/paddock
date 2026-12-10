// The int8 decode class's wide GEMM on tensor cores: pd_q8_0_gemm_mt_dp4a_wide's
// per-row reduction, bit for bit, at 33+ rows (its launcher elects this; same
// export, same bits, no slot of its own).
//
// The dp4a kernel's row (t, o) is 32 lane sums folded by a shuffle-down tree:
//   lane l: acc_l = 0; for chunk c ascending: acc_l += ws * xs * (float)s(c, l)
//   s(c, l) = the int dot of the 16 bytes [512c + 16l, +16), ws / xs their
//   Q8_0 block's weight / activation scales;
//   out = tree(acc_0..31) with offsets 16, 8, 4, 2, 1 (lane 0's value).
// It reads the weights once per 32 rows and re-reads every activation from
// shared memory once per output row, so past 32 rows it is bound by its own
// issue rate, not the plane's bytes: [2048 -> 8192] at 64 rows ~250 us
// against a ~75 us byte floor on GB10.
//
// Here one m16n8k16 s8 MMA per (c, l) slice gives s(c, l) for 16 rows x 8
// outputs - an exact int32, the same integer the dp4a chain forms - and each
// slice's scale step is the dp4a kernel's expression (the weight-scale x
// activation-scale product, then the fma into the lane sum), so every one of
// the 32 "virtual lane" sums of every (row, output) is the dp4a kernel's
// value. The tree then runs over the 32 sums in the shuffle's own order. All
// 32 sums stay live (128 accumulator registers a thread): a stage holds whole
// 512-byte chunks because GB10 serves DRAM in 64-byte bursts - a split into
// subtree-complete passes reads alternate 32-byte sectors and fetches every
// burst twice (139 GB/s against ~195 for whole chunks).
//
// CTA: 8 warps as 4 row tiles x 2 output tiles = 64 rows x 16 outputs, a
// 2-stage cp.async ring of [64 rows][512 B] activations and [16 outputs][512
// B] weights with their scales (~94 KB shared). grid.y walks 64-row tiles.
// Elected on cc >= 12 only (where it was measured), in_dim % 512 == 0.
// GB10, 64 rows, us: [2048 -> 8192] 256 -> 148, [2048 -> 4096] 160 -> 104,
// [4096 -> 2048] 166 -> 89, [512 -> 2048] 39 -> 25, [2048 -> 248320] 6460 ->
// 3140. At 32 rows it is level with the dp4a kernel, so it takes 33+ only.
// The split-K form's twin (SK) runs each span the same way and folds as that
// kernel folds: [8192 -> 260] split 6 at 64 rows 111 -> 47 us, [2048 -> 512]
// split 2 63 -> 29; it wins from 9 rows.
// Kill: PADDOCK_NO_Q8_WIDE_MMA.
#pragma once

#define PD_QWM_MT 4u            // 16-row tiles a CTA
#define PD_QWM_NT 2u            // 8-output tiles a CTA
#define PD_QWM_ROWS (PD_QWM_MT * 16u)
#define PD_QWM_OUTS (PD_QWM_NT * 8u)
#define PD_QWM_RW 132u          // words a staged row: 512 B + 16 B pad (ldmatrix rows on distinct banks)
#define PD_QWM_ST 2u

struct PdQwmSmem {
    uint32_t x[PD_QWM_ST][PD_QWM_ROWS][PD_QWM_RW];
    uint32_t w[PD_QWM_ST][PD_QWM_OUTS][PD_QWM_RW];
    float2 xs[PD_QWM_ST][8][PD_QWM_ROWS + 2];   // [k][row]: blocks 2k, 2k + 1 of the chunk
    uint32_t ws[PD_QWM_ST][8][PD_QWM_OUTS + 2]; // [k][output]: f16 pair, blocks 2k, 2k + 1
};

__device__ __forceinline__ void pd_qwm_cp(void* smem, const void* gmem, uint32_t bytes,
                                          uint32_t size) {
#if PD_MMA_OK
    const unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    if (size == 16u)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sm), "l"(gmem),
                     "r"(bytes));
    else if (size == 8u)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(sm), "l"(gmem),
                     "r"(bytes));
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sm), "l"(gmem),
                     "r"(bytes));
#endif
}

__device__ __forceinline__ void pd_qwm_ldsm4(uint32_t (&r)[4], const void* p) {
#if PD_MMA_OK
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#endif
}

__device__ __forceinline__ void pd_qwm_mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if PD_MMA_OK
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
                 "{%7,%8,%9,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
#endif
}

// SK: the split-K form's twin (pd_q8_0_gemv_dp4a_sk): blockIdx.z is the span
// of whole chunks, each span reduced as above into partials [row][out][split],
// a second plane of the same K (`data_b`, `out_b` rows) riding the launch, and
// the tile's last span folding the partials ascending from 0.0f - that
// kernel's fold. The span comes from the split alone, never the batch.
template <bool SK>
__global__ void __launch_bounds__(256) pd_q8_0_wide_mma_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const int8_t* __restrict__ data_b, const __half* __restrict__ scale_b,
    const int8_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y,
    float* __restrict__ y_b, float* __restrict__ part, unsigned int* __restrict__ cnt,
    uint32_t in_dim, uint32_t out_a, uint32_t out_b, uint32_t batch, uint32_t split) {
#if PD_MMA_OK
    extern __shared__ __align__(16) unsigned char pd_qwm_raw[];
    PdQwmSmem& sm = *reinterpret_cast<PdQwmSmem*>(pd_qwm_raw);
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t gid = lane >> 2, tig = lane & 3u;
    const uint32_t mt = warp / PD_QWM_NT, nt = warp % PD_QWM_NT;
    const uint32_t o0 = blockIdx.x * PD_QWM_OUTS;
    const uint32_t out_dim = out_a + out_b;
    const uint32_t nb = in_dim >> 5, nch = in_dim >> 9;
    const uint32_t r0 = blockIdx.y * PD_QWM_ROWS;
    const uint32_t per = SK ? (nch + split - 1u) / split : nch;
    const uint32_t c_lo = SK ? blockIdx.z * per : 0u;
    const uint32_t c_hi = SK ? min(c_lo + per, nch) : nch;
    const uint32_t rows = batch - r0 < PD_QWM_ROWS ? batch - r0 : PD_QWM_ROWS;
    xq += (size_t)r0 * in_dim;
    xs += (size_t)r0 * nb;
    // output row o's plane row: the primary's, or the rider's past out_a
    auto wrow = [&](uint32_t o) {
        return o < out_a ? data + (size_t)o * in_dim : data_b + (size_t)(o - out_a) * in_dim;
    };
    auto srow = [&](uint32_t o) {
        return o < out_a ? scale + (size_t)o * nb : scale_b + (size_t)(o - out_a) * nb;
    };
    // chunk c into ring slot `buf`: rows past the batch / outputs past the
    // plane zero-fill (src-size 0)
    auto stage = [&](uint32_t c, uint32_t buf) {
        for (uint32_t i = tid; i < PD_QWM_ROWS * 32u; i += 256u) {
            const uint32_t r = i >> 5, q = i & 31u;
            const bool live = r < rows;
            pd_qwm_cp(&sm.x[buf][r][q * 4u],
                      xq + (size_t)(live ? r : 0u) * in_dim + c * 512u + q * 16u,
                      live ? 16u : 0u, 16u);
        }
        for (uint32_t i = tid; i < PD_QWM_OUTS * 32u; i += 256u) {
            const uint32_t r = i >> 5, q = i & 31u;
            const bool live = o0 + r < out_dim;
            pd_qwm_cp(&sm.w[buf][r][q * 4u], wrow(live ? o0 + r : 0u) + c * 512u + q * 16u,
                      live ? 16u : 0u, 16u);
        }
        for (uint32_t i = tid; i < PD_QWM_ROWS * 8u; i += 256u) {
            const uint32_t r = i >> 3, k = i & 7u;
            const bool live = r < rows;
            pd_qwm_cp(&sm.xs[buf][k][r], xs + (size_t)(live ? r : 0u) * nb + c * 16u + 2u * k,
                      live ? 8u : 0u, 8u);
        }
        for (uint32_t i = tid; i < PD_QWM_OUTS * 8u; i += 256u) {
            const uint32_t r = i >> 3, k = i & 7u;
            const bool live = o0 + r < out_dim;
            pd_qwm_cp(&sm.ws[buf][k][r], srow(live ? o0 + r : 0u) + c * 16u + 2u * k,
                      live ? 4u : 0u, 4u);
        }
        asm volatile("cp.async.commit_group;");
    };
    // acc[l] = virtual lane l's sum over the chunks so far, this thread's four
    // (row, output) cells of the warp's 16 x 8 tile
    float acc[32][4];
#pragma unroll
    for (uint32_t l = 0; l < 32u; ++l)
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) acc[l][i] = 0.0f;
    if (c_lo < c_hi) stage(c_lo, 0);
    const uint32_t xr = mt * 16u, wr = nt * 8u;
    const uint32_t lr = lane & 7u, lm = lane >> 3;
    for (uint32_t c = c_lo; c < c_hi; ++c) {
        const uint32_t buf = (c - c_lo) & 1u;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (c + 1u < c_hi) stage(c + 1u, buf ^ 1u);
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) {
            // 64-byte segment k = lanes 4k .. 4k + 3 = Q8_0 blocks 2k (lanes 4k,
            // 4k + 1) and 2k + 1 (lanes 4k + 2, 4k + 3)
            uint32_t a01[4], a23[4], b[4];
            // A: (rows 0-7 | rows 8-15) x (lane 4k + h | 4k + h + 1), x4 = two lanes
            pd_qwm_ldsm4(a01, &sm.x[buf][xr + lr + (lm & 1u) * 8u][16u * k + (lm >> 1) * 4u]);
            pd_qwm_ldsm4(a23, &sm.x[buf][xr + lr + (lm & 1u) * 8u][16u * k + 8u + (lm >> 1) * 4u]);
            // B: matrix j = the 8 outputs at lane 4k + j
            pd_qwm_ldsm4(b, &sm.w[buf][wr + lr][16u * k + lm * 4u]);
            const uint2 wq = *reinterpret_cast<const uint2*>(&sm.ws[buf][k][wr + tig * 2u]);
            const __half2 wa = *reinterpret_cast<const __half2*>(&wq.x);
            const __half2 wb = *reinterpret_cast<const __half2*>(&wq.y);
            const float2 xa = sm.xs[buf][k][xr + gid], xb = sm.xs[buf][k][xr + gid + 8u];
#pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                const float w0 = h ? __high2float(wa) : __low2float(wa);
                const float w1 = h ? __high2float(wb) : __low2float(wb);
                const float x0 = h ? xa.y : xa.x, x1 = h ? xb.y : xb.x;
                // the dp4a kernel's `ws * xs * (float)s`: the scale product
                // rounds first, then fuses into the lane sum
                const float p00 = w0 * x0, p01 = w1 * x0, p10 = w0 * x1, p11 = w1 * x1;
#pragma unroll
                for (uint32_t e = 0; e < 2u; ++e) {
                    const uint32_t j = 2u * h + e, l = 4u * k + j;
                    const uint32_t* A = h ? a23 : a01;
                    int d[4];
                    pd_qwm_mma(d, A[e * 2u], A[e * 2u + 1u], b[j]);
                    acc[l][0] += p00 * (float)d[0];
                    acc[l][1] += p01 * (float)d[1];
                    acc[l][2] += p10 * (float)d[2];
                    acc[l][3] += p11 * (float)d[3];
                }
            }
        }
    }
    // the shuffle-down tree, 16 / 8 / 4 / 2 / 1, in its own order
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        float v[16];
#pragma unroll
        for (uint32_t l = 0; l < 16u; ++l) v[l] = acc[l][i] + acc[l + 16u][i];
#pragma unroll
        for (uint32_t l = 0; l < 8u; ++l) v[l] = v[l] + v[l + 8u];
#pragma unroll
        for (uint32_t l = 0; l < 4u; ++l) v[l] = v[l] + v[l + 4u];
#pragma unroll
        for (uint32_t l = 0; l < 2u; ++l) v[l] = v[l] + v[l + 2u];
        const uint32_t t = xr + gid + ((i & 2u) ? 8u : 0u);
        const uint32_t o = o0 + wr + tig * 2u + (i & 1u);
        if (t >= rows || o >= out_dim) continue;
        if (SK)
            part[((size_t)(r0 + t) * out_dim + o) * split + blockIdx.z] = v[0] + v[1];
        else
            y[(size_t)(r0 + t) * out_a + o] = v[0] + v[1];
    }
    if (!SK) return;
    // the tile's last span folds every span's partial, ascending from 0.0f
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    const size_t ci = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
    if (tid == 0) last = atomicAdd(&cnt[ci], 1u) == split - 1u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (uint32_t i = tid; i < PD_QWM_ROWS * PD_QWM_OUTS; i += 256u) {
        const uint32_t t = i / PD_QWM_OUTS, o = o0 + i % PD_QWM_OUTS;
        if (t >= rows || o >= out_dim) continue;
        const size_t pi = ((size_t)(r0 + t) * out_dim + o) * split;
        float f = 0.0f;
        for (uint32_t q = 0; q < split; ++q) f += __ldcg(&part[pi + q]);
        if (o < out_a) y[(size_t)(r0 + t) * out_a + o] = f;
        else y_b[(size_t)(r0 + t) * out_b + (o - out_a)] = f;
    }
    if (tid == 0) cnt[ci] = 0u;
#endif
}

// Whether a launcher takes the tensor-core twin at this shape: past
// `min_rows` (the wide GEMM 32 - level with its dp4a body at 32; the split-K
// form 8 - its dp4a body reads the plane once per 16 tokens, GB10 [8192 ->
// 260] split 6: 16 rows 49 -> 35 us, 32 rows 77 -> 39; at 1..4 rows the dp4a
// body's 29 us beats the twin's 34).
static inline bool pd_q8_wide_mma_ok(uint32_t in_dim, uint32_t batch, uint32_t min_rows) {
    static const bool arch = [] {
        int dev = 0, major = 0, optin = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (major < 12 || optin < (int)sizeof(PdQwmSmem) ||
            pd_env("PADDOCK_NO_Q8_WIDE_MMA") != nullptr)
            return false;
        return cudaFuncSetAttribute(pd_q8_0_wide_mma_kernel<false>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)sizeof(PdQwmSmem)) == cudaSuccess &&
               cudaFuncSetAttribute(pd_q8_0_wide_mma_kernel<true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)sizeof(PdQwmSmem)) == cudaSuccess;
    }();
    return arch && batch > min_rows && in_dim >= 512u && (in_dim & 511u) == 0;
}

static inline int pd_q8_0_wide_mma(const void* data, const void* scale, const void* xq,
                                   const void* xs, void* y, uint32_t in_dim, uint32_t out_dim,
                                   uint32_t batch, void* stream) {
    const dim3 grid((out_dim + PD_QWM_OUTS - 1u) / PD_QWM_OUTS,
                    (batch + PD_QWM_ROWS - 1u) / PD_QWM_ROWS);
    pd_q8_0_wide_mma_kernel<false><<<grid, 256, sizeof(PdQwmSmem), (cudaStream_t)stream>>>(
        (const int8_t*)data, (const __half*)scale, nullptr, nullptr, (const int8_t*)xq,
        (const float*)xs, (float*)y, nullptr, nullptr, nullptr, in_dim, out_dim, 0u, batch, 1u);
    return pd_launch_status();
}

// pd_q8_0_gemv_dp4a_sk's twin: same partials, same fold, same counters (one a
// tile, fewer than the dp4a form's), so its launcher elects it at 9+ rows.
static inline int pd_q8_0_sk_mma(const void* data, const void* scale, const void* data_b,
                                 const void* scale_b, const void* xq, const void* xs, void* y,
                                 void* y_b, void* part, void* cnt, uint32_t in_dim,
                                 uint32_t out_a, uint32_t out_b, uint32_t batch, uint32_t split,
                                 void* stream) {
    const dim3 grid((out_a + out_b + PD_QWM_OUTS - 1u) / PD_QWM_OUTS,
                    (batch + PD_QWM_ROWS - 1u) / PD_QWM_ROWS, split);
    pd_q8_0_wide_mma_kernel<true><<<grid, 256, sizeof(PdQwmSmem), (cudaStream_t)stream>>>(
        (const int8_t*)data, (const __half*)scale, (const int8_t*)data_b,
        (const __half*)scale_b, (const int8_t*)xq, (const float*)xs, (float*)y, (float*)y_b,
        (float*)part, (unsigned int*)cnt, in_dim, out_a, out_b, batch, split);
    return pd_launch_status();
}
