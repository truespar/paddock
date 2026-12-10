// The int8 dp4a decode class: the wide dp4a GEMM (9+ rows a weight pass),
// its 1..8-row twin (slot 1079), the half-warp form for planes of at most 256
// columns, and the split-K form for planes too narrow to fill the die (slot
// 1081). One per-row reduction across all of them - a row lands the same bits
// at any batch - which is what lets a decode tick and a speculative verify of
// any width share these kernels. Split out of int8_mma.cuh; included right
// after it (PD_MT_CHUNK and the PD_MT_* tile helpers above stay there). Past
// 32 rows the wide GEMM's launcher hands GB10-class dies to its tensor-core
// twin (int8_decode_mma.cuh), which lands the same per-row bits.

// Planes of at most 256 columns (Qwen4's hyper-connection up [256 -> 8192]):
// the wide dp4a GEMM's one warp a row leaves lanes 16..31 idle (one 512-column
// chunk, half of it past the row) and launches a block per 8 rows of 2 KB.
// Here a half-warp takes a row. Its arithmetic is the warp's: lanes 16..31
// held 0.0f (a sum from 0.0f is never -0), so the 32-lane tree's first level
// adds +0 to each low lane and the rest is this 16-lane tree - bit for bit.
// GB10, [256 -> 8192]: 16 rows 30.4 -> 18.6 us, 32 rows 53.2 -> 26.7, 8 rows
// 16.4 -> 12.5. `NR` 8: the rows twin's 1..8 rows from global; `NR` 32: the
// wide kernel's 9..32 a block, staged once (one chunk).
template <uint32_t NR>
__global__ void __launch_bounds__(256) pd_q8_0_dp4a_k256_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const int8_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, hl = lane & 15u;
    const uint32_t nb = in_dim >> 5;
    {
        const uint32_t b0 = blockIdx.z * NR;
        xq += (size_t)b0 * in_dim;
        xs += (size_t)b0 * nb;
        y += (size_t)b0 * out_dim;
        batch = batch - b0 < NR ? batch - b0 : NR;
    }
    __shared__ int4 xqs[NR * 16];
    __shared__ float xss[NR * 8];
    for (uint32_t i = tid; i < batch * 16u; i += blockDim.x) {
        const uint32_t t = i >> 4, kk = i & 15u;
        xqs[i] = kk * 16u < in_dim
            ? *reinterpret_cast<const int4*>(xq + (size_t)t * in_dim + kk * 16u)
            : make_int4(0, 0, 0, 0);
    }
    for (uint32_t i = tid; i < batch * 8u; i += blockDim.x) {
        const uint32_t t = i >> 3, bb = i & 7u;
        xss[i] = bb < nb ? xs[(size_t)t * nb + bb] : 0.0f;
    }
    const uint32_t base = hl * 16u;
    const uint32_t o = blockIdx.x * 16u + warp * 2u + (lane >> 4);
    const bool live = o < out_dim && base < in_dim;
    const int4 wv = live ? __ldcs(reinterpret_cast<const int4*>(data + (size_t)o * in_dim + base))
                         : make_int4(0, 0, 0, 0);
    const float ws = live ? __half2float(__ldcs(scale + (size_t)o * nb + (base >> 5))) : 0.0f;
    __syncthreads();
    for (uint32_t t = 0; t < batch; ++t) {
        float a = 0.0f;
        if (base < in_dim) {
            const int4 xv = xqs[t * 16u + hl];
            int s = __dp4a(wv.x, xv.x, 0);
            s = __dp4a(wv.y, xv.y, s);
            s = __dp4a(wv.z, xv.z, s);
            s = __dp4a(wv.w, xv.w, s);
            a += ws * xss[t * 8u + (base >> 5)] * (float)s;
        }
        for (uint32_t s2 = 8; s2 > 0; s2 >>= 1) a += __shfl_down_sync(0xffffffffu, a, s2, 16);
        if (hl == 0 && o < out_dim) y[(size_t)t * out_dim + o] = a;
    }
}

// Wide-batch dp4a GEMM: 32 batch rows per weight pass (vs 16 in the MT kernel),
// for B >= 17 where z-tile weight re-reads start to dominate. One output row per
// warp keeps the accumulator file at 32 registers (compile-time indexed - no
// spill); 8 warps/block, shared int8 x staging is 16 KB.
#define PD_MTW_ROWS 32
#define PD_MTW_BM 8
__global__ void __launch_bounds__(256) pd_q8_0_gemm_mt_dp4a_wide_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    float* __restrict__ y, uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    uint32_t o = blockIdx.x * PD_MTW_BM + warp;   // one output row per warp
    uint32_t n_blocks = in_dim >> 5;
    {
        uint32_t b0 = blockIdx.z * PD_MTW_ROWS;
        xq += (size_t)b0 * in_dim;
        xs += (size_t)b0 * n_blocks;
        y += (size_t)b0 * out_dim;
        batch = (batch - b0 < PD_MTW_ROWS) ? (batch - b0) : PD_MTW_ROWS;
    }
    __shared__ int4 xqs[PD_MTW_ROWS * (PD_MT_CHUNK / 16)];
    __shared__ float xss[PD_MTW_ROWS * (PD_MT_CHUNK / 32)];

    float acc[PD_MTW_ROWS];
#pragma unroll
    for (uint32_t t = 0; t < PD_MTW_ROWS; ++t) acc[t] = 0.0f;

    const int8_t* row = data + (size_t)o * in_dim;
    const __half* srow = scale + (size_t)o * n_blocks;

    for (uint32_t c0 = 0; c0 < in_dim; c0 += PD_MT_CHUNK) {
        for (uint32_t i = tid; i < batch * (PD_MT_CHUNK / 16); i += blockDim.x) {
            uint32_t t = i / (PD_MT_CHUNK / 16), kk = i % (PD_MT_CHUNK / 16);
            uint32_t sc0 = c0 + kk * 16u;
            xqs[i] = (sc0 < in_dim)
                ? *reinterpret_cast<const int4*>(xq + (size_t)t * in_dim + sc0)
                : make_int4(0, 0, 0, 0);
        }
        for (uint32_t i = tid; i < batch * (PD_MT_CHUNK / 32); i += blockDim.x) {
            uint32_t t = i / (PD_MT_CHUNK / 32), bb = i % (PD_MT_CHUNK / 32);
            uint32_t blk = (c0 >> 5) + bb;
            xss[i] = (blk < n_blocks) ? xs[(size_t)t * n_blocks + blk] : 0.0f;
        }
        __syncthreads();
        uint32_t base = c0 + lane * 16u;
        if (o < out_dim && base < in_dim) {
            int4 wv = __ldcs(reinterpret_cast<const int4*>(row + base));
            float ws = __half2float(__ldcs(srow + (base >> 5)));
#pragma unroll
            for (uint32_t t = 0; t < PD_MTW_ROWS; ++t) {
                if (t >= batch) break;
                int4 xv = xqs[t * (PD_MT_CHUNK / 16) + lane];
                int s = __dp4a(wv.x, xv.x, 0);
                s = __dp4a(wv.y, xv.y, s);
                s = __dp4a(wv.z, xv.z, s);
                s = __dp4a(wv.w, xv.w, s);
                acc[t] += ws * xss[t * (PD_MT_CHUNK / 32) + ((lane * 16u) >> 5)] * (float)s;
            }
        }
        __syncthreads();
    }
    if (o >= out_dim) return;
#pragma unroll
    for (uint32_t t = 0; t < PD_MTW_ROWS; ++t) {
        if (t >= batch) break;
        float a = acc[t];
        for (uint32_t s2 = 16; s2 > 0; s2 >>= 1) a += __shfl_down_sync(0xffffffffu, a, s2);
        if (lane == 0) y[(size_t)t * out_dim + o] = a;
    }
}

PD_EXPORT
int pd_q8_0_gemm_mt_dp4a_wide(const void* data, const void* scale, const void* xq,
                              const void* xs, void* y, uint32_t in_dim, uint32_t out_dim,
                              uint32_t batch, void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    if (in_dim <= 256u) {
        const dim3 g16((out_dim + 15u) / 16u, 1, (batch + PD_MTW_ROWS - 1) / PD_MTW_ROWS);
        pd_q8_0_dp4a_k256_kernel<PD_MTW_ROWS><<<g16, 256, 0, (cudaStream_t)stream>>>(
            (const int8_t*)data, (const __half*)scale, (const int8_t*)xq, (const float*)xs,
            (float*)y, in_dim, out_dim, batch);
        return pd_launch_status();
    }
    // 33+ rows: the tensor-core twin (gemm/int8_decode_mma.cuh), same bits,
    // the plane read once per 64 rows instead of once per 32
    if (pd_q8_wide_mma_ok(in_dim, batch, 32u))
        return pd_q8_0_wide_mma(data, scale, xq, xs, y, in_dim, out_dim, batch, stream);
    dim3 grid((out_dim + PD_MTW_BM - 1) / PD_MTW_BM, 1,
              (batch + PD_MTW_ROWS - 1) / PD_MTW_ROWS);
    pd_q8_0_gemm_mt_dp4a_wide_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const int8_t*)data, (const __half*)scale, (const int8_t*)xq, (const float*)xs,
        (float*)y, in_dim, out_dim, batch);
    return pd_launch_status();
}

// slot 1079: pd_q8_0_gemm_mt_dp4a_wide's per-row arithmetic for 1..8 rows,
// the activations read straight from global (they stay in L1 across the
// block's warps) instead of staged per 512-column chunk in shared memory - no
// barrier a chunk, so a decode tick's row streams its planes at the GEMV's
// rate. A row's sum is the wide kernel's bit for bit: the same lane ->
// 16-byte map per chunk, the same dp4a chain, the same `acc += ws * xs * s`
// in chunk order and the same 5-level shuffle tree - so a decode row and a
// speculative verify row land identically at any width (the wide kernel takes
// the batches past 8).
#define PD_DP4A_NARROW_ROWS 8
__global__ void __launch_bounds__(256) pd_q8_0_gemv_dp4a_rows_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    float* __restrict__ y, uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    uint32_t o = blockIdx.x * PD_MTW_BM + warp;   // one output row per warp
    if (o >= out_dim) return;
    uint32_t n_blocks = in_dim >> 5;
    float acc[PD_DP4A_NARROW_ROWS];
#pragma unroll
    for (uint32_t t = 0; t < PD_DP4A_NARROW_ROWS; ++t) acc[t] = 0.0f;
    const int8_t* row = data + (size_t)o * in_dim;
    const __half* srow = scale + (size_t)o * n_blocks;
    for (uint32_t c0 = 0; c0 < in_dim; c0 += PD_MT_CHUNK) {
        uint32_t base = c0 + lane * 16u;
        if (base < in_dim) {
            int4 wv = __ldcs(reinterpret_cast<const int4*>(row + base));
            float ws = __half2float(__ldcs(srow + (base >> 5)));
#pragma unroll
            for (uint32_t t = 0; t < PD_DP4A_NARROW_ROWS; ++t) {
                if (t >= batch) break;
                int4 xv = *reinterpret_cast<const int4*>(xq + (size_t)t * in_dim + base);
                int s = __dp4a(wv.x, xv.x, 0);
                s = __dp4a(wv.y, xv.y, s);
                s = __dp4a(wv.z, xv.z, s);
                s = __dp4a(wv.w, xv.w, s);
                acc[t] += ws * xs[(size_t)t * n_blocks + (base >> 5)] * (float)s;
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < PD_DP4A_NARROW_ROWS; ++t) {
        if (t >= batch) break;
        float a = acc[t];
        for (uint32_t s2 = 16; s2 > 0; s2 >>= 1) a += __shfl_down_sync(0xffffffffu, a, s2);
        if (lane == 0) y[(size_t)t * out_dim + o] = a;
    }
}

PD_EXPORT
int pd_q8_0_gemv_dp4a_rows(const void* data, const void* scale, const void* xq, const void* xs,
                           void* y, uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                           void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    if (batch > PD_DP4A_NARROW_ROWS || (in_dim & 31u) != 0) return cudaErrorInvalidValue;
    if (in_dim <= 256u) {
        pd_q8_0_dp4a_k256_kernel<PD_DP4A_NARROW_ROWS>
            <<<(out_dim + 15u) / 16u, 256, 0, (cudaStream_t)stream>>>(
                (const int8_t*)data, (const __half*)scale, (const int8_t*)xq, (const float*)xs,
                (float*)y, in_dim, out_dim, batch);
        return pd_launch_status();
    }
    pd_q8_0_gemv_dp4a_rows_kernel<<<(out_dim + PD_MTW_BM - 1) / PD_MTW_BM, 256, 0,
                                    (cudaStream_t)stream>>>(
        (const int8_t*)data, (const __half*)scale, (const int8_t*)xq, (const float*)xs,
        (float*)y, in_dim, out_dim, batch);
    return pd_launch_status();
}

// slot 1081: the int8 decode class for planes too narrow to fill the die -
// Qwen4's hyper-connection down [8192 -> 256] with its 4 inject rows, the
// shared-expert gate / up [2048 -> 512]. One warp an output row could only
// put ~33 blocks on the down plane; here each row's K is cut into `split`
// spans of whole 512-column chunks, a span reduced as the wide dp4a GEMM
// reduces a row (lane -> 16 bytes a chunk, the dp4a chain, acc += ws * xs * s
// in chunk order, the 5-level shuffle tree), and the row's last block folds
// the spans ascending from 0.0f. Nothing there depends on the batch: the
// split comes from the plane's shape alone and every token runs the same
// per-token code, 1..16 tokens a block - so a decode row lands alike at any
// width (a decode tick of 1, the verify's 16) bit for bit.
// An optional second plane (`data_b`, `out_b` rows, the same K) rides the
// same launch into its own output `y_b`: the inject rows, which read the down
// plane's input. Partials `[batch][out_a + out_b][split]`; one counter per
// (row group, token block), reset by the folding block (graph-replay safe).
#define PD_DP4A_SK_TOK 16u
__global__ void __launch_bounds__(256) pd_q8_0_gemv_dp4a_sk_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const int8_t* __restrict__ data_b, const __half* __restrict__ scale_b,
    const int8_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y,
    float* __restrict__ y_b, float* __restrict__ part, unsigned int* __restrict__ cnt,
    uint32_t in_dim, uint32_t out_a, uint32_t out_b, uint32_t batch, uint32_t split) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t out = out_a + out_b;
    const uint32_t o = blockIdx.x * 8u + warp, s = blockIdx.y, t0 = blockIdx.z * PD_DP4A_SK_TOK;
    const uint32_t nt = batch - t0 < PD_DP4A_SK_TOK ? batch - t0 : PD_DP4A_SK_TOK;
    const uint32_t nb = in_dim >> 5;
    const uint32_t nch = (in_dim + PD_MT_CHUNK - 1u) / PD_MT_CHUNK;
    const uint32_t per = (nch + split - 1u) / split;
    const uint32_t c_lo = s * per, c_hi = min(c_lo + per, nch);
    float acc[PD_DP4A_SK_TOK];
#pragma unroll
    for (uint32_t t = 0; t < PD_DP4A_SK_TOK; ++t) acc[t] = 0.0f;
    if (o < out) {
        const int8_t* row =
            o < out_a ? data + (size_t)o * in_dim : data_b + (size_t)(o - out_a) * in_dim;
        const __half* srow =
            o < out_a ? scale + (size_t)o * nb : scale_b + (size_t)(o - out_a) * nb;
        for (uint32_t c = c_lo; c < c_hi; ++c) {
            const uint32_t base = c * PD_MT_CHUNK + lane * 16u;
            if (base < in_dim) {
                const int4 wv = __ldcs(reinterpret_cast<const int4*>(row + base));
                const float ws = __half2float(__ldcs(srow + (base >> 5)));
#pragma unroll
                for (uint32_t t = 0; t < PD_DP4A_SK_TOK; ++t) {
                    if (t >= nt) break;
                    const int4 xv =
                        *reinterpret_cast<const int4*>(xq + (size_t)(t0 + t) * in_dim + base);
                    int sm = __dp4a(wv.x, xv.x, 0);
                    sm = __dp4a(wv.y, xv.y, sm);
                    sm = __dp4a(wv.z, xv.z, sm);
                    sm = __dp4a(wv.w, xv.w, sm);
                    acc[t] += ws * xs[(size_t)(t0 + t) * nb + (base >> 5)] * (float)sm;
                }
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < PD_DP4A_SK_TOK; ++t) {
        if (t >= nt) break;
        float a = acc[t];
        for (uint32_t s2 = 16; s2 > 0; s2 >>= 1) a += __shfl_down_sync(0xffffffffu, a, s2);
        if (lane == 0 && o < out) part[((size_t)(t0 + t) * out + o) * split + s] = a;
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    const size_t ci = (size_t)blockIdx.z * gridDim.x + blockIdx.x;
    if (tid == 0) last = atomicAdd(&cnt[ci], 1u) == split - 1u;
    __syncthreads();
    if (!last) return;
    __threadfence();   // acquire (PD_LAST_BLOCK_FOLD)
    if (tid < 8u * PD_DP4A_SK_TOK) {
        const uint32_t r = tid / PD_DP4A_SK_TOK, t = tid % PD_DP4A_SK_TOK;
        const uint32_t oo = blockIdx.x * 8u + r;
        if (t < nt && oo < out) {
            const size_t pi = ((size_t)(t0 + t) * out + oo) * split;
            float v = 0.0f;
            for (uint32_t q = 0; q < split; ++q) v += __ldcg(&part[pi + q]);
            if (oo < out_a) y[(size_t)(t0 + t) * out_a + oo] = v;
            else y_b[(size_t)(t0 + t) * out_b + (oo - out_a)] = v;
        }
    }
    if (tid == 0) cnt[ci] = 0u;
}

PD_EXPORT
int pd_q8_0_gemv_dp4a_sk(const void* data, const void* scale, const void* data_b,
                         const void* scale_b, const void* xq, const void* xs, void* y, void* y_b,
                         void* part, void* cnt, uint32_t in_dim, uint32_t out_a, uint32_t out_b,
                         uint32_t batch, uint32_t split, void* stream) {
    if (out_a == 0 || batch == 0) return 0;
    const uint32_t nch = (in_dim + PD_MT_CHUNK - 1u) / PD_MT_CHUNK;
    if ((in_dim & 31u) != 0 || split == 0 || split > nch ||
        (out_b != 0 && (data_b == nullptr || scale_b == nullptr || y_b == nullptr))) {
        return cudaErrorInvalidValue;
    }
    // 9+ rows: the tensor-core twin (int8_decode_mma.cuh), same partials and fold
    if (pd_q8_wide_mma_ok(in_dim, batch, 8u))
        return pd_q8_0_sk_mma(data, scale, data_b, scale_b, xq, xs, y, y_b, part, cnt, in_dim,
                              out_a, out_b, batch, split, stream);
    const dim3 grid((out_a + out_b + 7u) / 8u, split,
                    (batch + PD_DP4A_SK_TOK - 1u) / PD_DP4A_SK_TOK);
    pd_q8_0_gemv_dp4a_sk_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const int8_t*)data, (const __half*)scale, (const int8_t*)data_b, (const __half*)scale_b,
        (const int8_t*)xq, (const float*)xs, (float*)y, (float*)y_b, (float*)part,
        (unsigned int*)cnt, in_dim, out_a, out_b, batch, split);
    return pd_launch_status();
}
