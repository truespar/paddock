// attn/m5_dsa.cuh - Mistral 5's DSA: the fp8 sparse-MQA KV rows, the lightning
// indexer (keys, queries, scores, top-k) and the sparse MQA attention over 16
// query heads sharing ONE key / value head of 256 (slots 1135-1140).
// Textually-included segment of the single pack translation unit (needs
// f32_qkv's pd_launch_status, mistral5.cuh's pd_m5_bf).
//
// Paging: 64-token blocks; a slot's block table row maps position p to block
// bt[p / 64], row p % 64. Per layer:
//   KV rows   [block][64][528 B] = K e4m3 [256] | V e4m3 [256] | f32 scales
//             (K lo, K hi, V lo, V hi) - one power-of-two scale per 128 values
//             (amax / 448 rounded up), the checkpoint's trained cache class.
//   idx keys  codes [block][64][128 B] e4m3 + scales [block][64] f32 (one
//             power-of-two scale per key).
// Rows of a pass carry (slot, pos) in `row_sp[r] = slot << 24 | pos` (pos <
// 2^24, slots < 256).

#define PD_M5_BLK 16u   // the engine's KvPool block (BLOCK_TOKENS): radix-shareable pages
#define PD_M5_KVROW 528u

__device__ __forceinline__ float pd_m5_pow2_scale(float amax) {
    // amax / 448 rounded UP to a power of two (0 stays 0)
    const float s = amax / 448.0f;
    return __uint_as_float((__float_as_uint(s) + 0x007fffffu) & 0x7f800000u);
}

// ---- slot 1135: K / V rows into the paged fp8 store ----------------------------
// k, v: the q|k|v projection's f32 landing (stride x_stride; k at koff, v at
// voff), read as bf16. One block (64 threads) a row; each thread 8 values.
__global__ void pd_m5_kv_store_kernel(const float* __restrict__ x, uint32_t x_stride,
                                      uint32_t koff, uint32_t voff,
                                      const uint32_t* __restrict__ row_sp,
                                      const uint32_t* __restrict__ bt, uint32_t bt_stride,
                                      uint8_t* __restrict__ pool) {
    const uint32_t r = blockIdx.x, t = threadIdx.x;  // t: 0..63, part = t / 16 (K lo/hi, V lo/hi)
    const uint32_t sp = row_sp[r];
    const uint32_t slot = sp >> 24, pos = sp & 0xffffffu;
    const uint32_t blk = bt[(size_t)slot * bt_stride + pos / PD_M5_BLK];
    uint8_t* row = pool + ((size_t)blk * PD_M5_BLK + pos % PD_M5_BLK) * PD_M5_KVROW;
    const uint32_t part = t >> 4, sub = t & 15u;  // 16 threads x 8 = 128 values a part
    const float* src = x + (size_t)r * x_stride + (part < 2 ? koff : voff) + (part & 1u) * 128u + sub * 8u;
    float v[8];
    float a = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        v[i] = pd_m5_bf(src[i]);
        a = fmaxf(a, fabsf(v[i]));
    }
#pragma unroll
    for (uint32_t o = 8; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float s = pd_m5_pow2_scale(a);
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    uint8_t q[8];
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) q[i] = __nv_fp8_e4m3(fminf(fmaxf(v[i] * inv, -448.0f), 448.0f)).__x;
    *reinterpret_cast<uint2*>(row + part * 128u + sub * 8u) = *reinterpret_cast<const uint2*>(q);
    if (sub == 0) reinterpret_cast<float*>(row + 512u)[part] = s;
}

PD_EXPORT int pd_m5_kv_store(const void* x, uint32_t x_stride, uint32_t koff, uint32_t voff,
                             const void* row_sp, const void* bt, uint32_t bt_stride, void* pool,
                             uint32_t rows, void* stream) {
    if (rows == 0) return 0;
    pd_m5_kv_store_kernel<<<rows, 64, 0, (cudaStream_t)stream>>>(
        (const float*)x, x_stride, koff, voff, (const uint32_t*)row_sp, (const uint32_t*)bt,
        bt_stride, (uint8_t*)pool);
    return pd_launch_status();
}

// ---- slot 1136: indexer keys into the paged fp8 store -----------------------------
// k: the LayerNorm'd key rows [rows][128] f32 (bf16 values); one warp a row.
__global__ void pd_m5_idx_store_kernel(const float* __restrict__ k,
                                       const uint32_t* __restrict__ row_sp,
                                       const uint32_t* __restrict__ bt, uint32_t bt_stride,
                                       uint8_t* __restrict__ codes, float* __restrict__ scales,
                                       uint32_t rows) {
    const uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31u;
    if (r >= rows) return;
    const uint32_t sp = row_sp[r];
    const uint32_t slot = sp >> 24, pos = sp & 0xffffffu;
    const uint32_t blk = bt[(size_t)slot * bt_stride + pos / PD_M5_BLK];
    const size_t at = (size_t)blk * PD_M5_BLK + pos % PD_M5_BLK;
    float v[4];
    float a = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        v[i] = pd_m5_bf(k[(size_t)r * 128u + lane * 4u + i]);
        a = fmaxf(a, fabsf(v[i]));
    }
    for (uint32_t o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float s = pd_m5_pow2_scale(a);
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    uint8_t q[4];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) q[i] = __nv_fp8_e4m3(fminf(fmaxf(v[i] * inv, -448.0f), 448.0f)).__x;
    *reinterpret_cast<uint32_t*>(codes + at * 128u + lane * 4u) = *reinterpret_cast<const uint32_t*>(q);
    if (lane == 0) scales[at] = s;
}

PD_EXPORT int pd_m5_idx_store(const void* k, const void* row_sp, const void* bt,
                              uint32_t bt_stride, void* codes, void* scales, uint32_t rows,
                              void* stream) {
    if (rows == 0) return 0;
    pd_m5_idx_store_kernel<<<(rows + 3u) / 4u, 128, 0, (cudaStream_t)stream>>>(
        (const float*)k, (const uint32_t*)row_sp, (const uint32_t*)bt, bt_stride,
        (uint8_t*)codes, (float*)scales, rows);
    return pd_launch_status();
}

// ---- slot 1137: indexer queries -> fp8 per head + folded head weights -----------
// q: [rows][4 x 128] f32 (the wq_b landing, read as bf16); w: [rows][4] f32
// (weights_proj's landing, read as bf16). Out: q8 e4m3 [rows][4][128] and wq
// [rows][4] = bf16(w) * q_scale * wscale (wscale = 1 / sqrt(4 * 128)).
__global__ void pd_m5_idx_query_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                       uint32_t w_stride, uint8_t* __restrict__ q8,
                                       float* __restrict__ wq, float wscale) {
    const uint32_t r = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31u;  // 4 warps
    float v[4];
    float a = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        v[i] = pd_m5_bf(q[(size_t)r * 512u + h * 128u + lane * 4u + i]);
        a = fmaxf(a, fabsf(v[i]));
    }
    for (uint32_t o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float s = pd_m5_pow2_scale(a);
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    uint8_t c[4];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) c[i] = __nv_fp8_e4m3(fminf(fmaxf(v[i] * inv, -448.0f), 448.0f)).__x;
    *reinterpret_cast<uint32_t*>(q8 + (size_t)r * 512u + h * 128u + lane * 4u) = *reinterpret_cast<const uint32_t*>(c);
    if (lane == 0) wq[(size_t)r * 4u + h] = pd_m5_bf(w[(size_t)r * w_stride + h]) * s * wscale;
}

PD_EXPORT int pd_m5_idx_query(const void* q, const void* w, uint32_t w_stride, void* q8, void* wq,
                              uint32_t rows, float wscale, void* stream) {
    if (rows == 0) return 0;
    pd_m5_idx_query_kernel<<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const float*)q, (const float*)w, w_stride, (uint8_t*)q8, (float*)wq, wscale);
    return pd_launch_status();
}

// ---- slot 1138: indexer scores ---------------------------------------------------
// score[r][s] = sum_h wq[r][h] relu(q8[r][h] . k8[s]) * ks[s] for s <= pos_r,
// -inf past it (s < lmax). A block: 128 keys x one row group (up to 8 rows of
// ONE slot: groups[g] = first row << 8 | n rows; its scores land at rows
// gout[g] .. of `out`, so a compacted score plane serves any row subset),
// the group's queries staged once in shared. e4m3 products are exact in f32.
#define PD_M5_SC_KEYS 128u
#define PD_M5_SC_ROWS 8u
__global__ void __launch_bounds__(128) pd_m5_idx_scores_kernel(
    const uint8_t* __restrict__ q8, const float* __restrict__ wq,
    const uint32_t* __restrict__ row_sp, const uint32_t* __restrict__ bt, uint32_t bt_stride,
    const uint8_t* __restrict__ codes, const float* __restrict__ scales,
    float* __restrict__ out, uint32_t lmax, const uint32_t* __restrict__ groups,
    const uint32_t* __restrict__ gout) {
    __shared__ float sq[PD_M5_SC_ROWS][512];
    __shared__ float sw[PD_M5_SC_ROWS][4];
    __shared__ uint32_t spos[PD_M5_SC_ROWS];
    const uint32_t gi = groups[blockIdx.y];
    const uint32_t r0 = gi >> 8;
    const uint32_t nr = min(PD_M5_SC_ROWS, gi & 255u);
    const uint32_t slot = row_sp[r0] >> 24;
    for (uint32_t i = threadIdx.x; i < nr * 512u; i += blockDim.x) {
        const uint32_t rr = i / 512u, c = i % 512u;
        __nv_fp8_e4m3 e;
        e.__x = q8[(size_t)(r0 + rr) * 512u + c];
        sq[rr][c] = (float)e;
    }
    if (threadIdx.x < nr * 4u) sw[threadIdx.x / 4u][threadIdx.x % 4u] = wq[(size_t)(r0 + threadIdx.x / 4u) * 4u + threadIdx.x % 4u];
    if (threadIdx.x < nr) spos[threadIdx.x] = row_sp[r0 + threadIdx.x] & 0xffffffu;
    __syncthreads();
    const uint32_t s = blockIdx.x * PD_M5_SC_KEYS + threadIdx.x;
    if (s >= lmax) return;
    float acc[PD_M5_SC_ROWS];
#pragma unroll
    for (uint32_t rr = 0; rr < PD_M5_SC_ROWS; ++rr) acc[rr] = 0.0f;
    // the key (any row's last position bounds which keys exist for this slot)
    uint32_t maxpos = 0;
    for (uint32_t rr = 0; rr < nr; ++rr) maxpos = max(maxpos, spos[rr]);
    if (s <= maxpos) {
        const uint32_t blk = bt[(size_t)slot * bt_stride + s / PD_M5_BLK];
        const size_t at = (size_t)blk * PD_M5_BLK + s % PD_M5_BLK;
        const uint4* kp = reinterpret_cast<const uint4*>(codes + at * 128u);
        const float ks = scales[at];
        float dot[PD_M5_SC_ROWS][4];
#pragma unroll
        for (uint32_t rr = 0; rr < PD_M5_SC_ROWS; ++rr)
#pragma unroll
            for (uint32_t h = 0; h < 4; ++h) dot[rr][h] = 0.0f;
#pragma unroll
        for (uint32_t c16 = 0; c16 < 8; ++c16) {
            const uint4 u = kp[c16];
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&u);
            float kv[16];
#pragma unroll
            for (uint32_t i = 0; i < 16; ++i) {
                __nv_fp8_e4m3 e;
                e.__x = b[i];
                kv[i] = (float)e;
            }
#pragma unroll
            for (uint32_t rr = 0; rr < PD_M5_SC_ROWS; ++rr) {
                if (rr >= nr) break;
#pragma unroll
                for (uint32_t h = 0; h < 4; ++h) {
                    const float* qq = &sq[rr][h * 128u + c16 * 16u];
                    float d = dot[rr][h];
#pragma unroll
                    for (uint32_t i = 0; i < 16; ++i) d = fmaf(qq[i], kv[i], d);
                    dot[rr][h] = d;
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0; rr < PD_M5_SC_ROWS; ++rr) {
            float a = 0.0f;
#pragma unroll
            for (uint32_t h = 0; h < 4; ++h) a = fmaf(sw[rr][h], fmaxf(dot[rr][h], 0.0f), a);
            acc[rr] = a * ks;
        }
    }
    const uint32_t ob = gout[blockIdx.y];
    for (uint32_t rr = 0; rr < nr; ++rr)
        out[(size_t)(ob + rr) * lmax + s] = s <= spos[rr] ? acc[rr] : -INFINITY;
}

PD_EXPORT int pd_m5_idx_scores(const void* q8, const void* wq, const void* row_sp, const void* bt,
                               uint32_t bt_stride, const void* codes, const void* scales,
                               void* out, uint32_t lmax, const void* groups, const void* gout,
                               uint32_t n_groups, void* stream) {
    if (n_groups == 0 || lmax == 0) return 0;
    const dim3 g((lmax + PD_M5_SC_KEYS - 1) / PD_M5_SC_KEYS, n_groups);
    pd_m5_idx_scores_kernel<<<g, PD_M5_SC_KEYS, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)q8, (const float*)wq, (const uint32_t*)row_sp, (const uint32_t*)bt,
        bt_stride, (const uint8_t*)codes, (const float*)scales, (float*)out, lmax,
        (const uint32_t*)groups, (const uint32_t*)gout);
    return pd_launch_status();
}

// ---- slot 1139: top-k positions per row ---------------------------------------
// The k largest scores among s <= pos (all of them when pos + 1 <= k), their
// positions written ascending (-1 padded) with the count. Block c reads score
// row c and serves pass row rows_list[c] (its pos, idx and count rows). Exact radix select
// over the order-preserving u32 image of the f32 scores (4 x 8-bit passes),
// then an ordered compaction: > threshold all, == threshold the lowest
// positions first. One block a row.
__device__ __forceinline__ uint32_t pd_m5_fkey(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(1024) pd_m5_topk_kernel(const float* __restrict__ scores,
                                                          uint32_t lmax,
                                                          const uint32_t* __restrict__ row_sp,
                                                          const uint32_t* __restrict__ rows_list,
                                                          int32_t* __restrict__ idx,
                                                          uint32_t* __restrict__ count,
                                                          uint32_t k) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask, s_need, s_gt;
    __shared__ uint32_t warp_cnt[32];
    __shared__ uint32_t s_base_gt, s_base_eq;
    const uint32_t c = blockIdx.x, tid = threadIdx.x, nth = blockDim.x;
    const uint32_t r = rows_list[c];
    const uint32_t L = (row_sp[r] & 0xffffffu) + 1u;
    const float* sc = scores + (size_t)c * lmax;
    int32_t* out = idx + (size_t)r * k;
    if (L <= k) {
        for (uint32_t i = tid; i < k; i += nth) out[i] = i < L ? (int32_t)i : -1;
        if (tid == 0) count[r] = L;
        return;
    }
    if (tid == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_need = k;
        s_gt = 0;
    }
    __syncthreads();
    for (int pass = 3; pass >= 0; --pass) {
        for (uint32_t i = tid; i < 256u; i += nth) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask, sh = (uint32_t)pass * 8u;
        for (uint32_t i = tid; i < L; i += nth) {
            const uint32_t key = pd_m5_fkey(sc[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> sh) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t need = s_need, cum = 0, d = 255;
            for (;; --d) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
                if (d == 0) break;
            }
            s_gt += cum;           // strictly above the chosen digit
            s_need = need - cum;   // still to take at or below it
            s_prefix = prefix | (d << sh);
            s_mask = mask | (255u << sh);
        }
        __syncthreads();
    }
    const uint32_t thr = s_prefix;  // the k-th largest key
    const uint32_t need_eq = s_need;
    if (tid == 0) {
        s_base_gt = 0;
        s_base_eq = 0;
    }
    __syncthreads();
    // ordered compaction in tiles of nth positions: > thr goes first in
    // position order, then == thr while the budget lasts; the two lists are
    // merged ascending at the end (stable within each)
    const uint32_t warp = tid >> 5, lane = tid & 31u, nw = nth >> 5;
    const uint32_t n_gt = s_gt;
    for (uint32_t t0 = 0; t0 < L; t0 += nth) {
        const uint32_t i = t0 + tid;
        const uint32_t key = i < L ? pd_m5_fkey(sc[i]) : 0u;
        const bool gt = i < L && key > thr;
        const bool eq = i < L && key == thr;
        // gt ranks
        uint32_t bal = __ballot_sync(0xffffffffu, gt);
        if (lane == 0) warp_cnt[warp] = __popc(bal);
        __syncthreads();
        uint32_t before = 0;
        for (uint32_t w = 0; w < warp; ++w) before += warp_cnt[w];
        uint32_t tile_gt = 0;
        for (uint32_t w = 0; w < nw; ++w) tile_gt += warp_cnt[w];
        const uint32_t rank_gt = s_base_gt + before + __popc(bal & ((1u << lane) - 1u));
        __syncthreads();
        bal = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) warp_cnt[warp] = __popc(bal);
        __syncthreads();
        uint32_t before_eq = 0;
        for (uint32_t w = 0; w < warp; ++w) before_eq += warp_cnt[w];
        uint32_t tile_eq = 0;
        for (uint32_t w = 0; w < nw; ++w) tile_eq += warp_cnt[w];
        const uint32_t rank_eq = s_base_eq + before_eq + __popc(bal & ((1u << lane) - 1u));
        // scratch: gt positions at [0, n_gt), eq positions after them
        if (gt) out[rank_gt] = (int32_t)i;
        if (eq && rank_eq < need_eq) out[n_gt + rank_eq] = (int32_t)i;
        __syncthreads();
        if (tid == 0) {
            s_base_gt += tile_gt;
            s_base_eq += tile_eq;
        }
        __syncthreads();
    }
    // merge the two ascending runs [0, n_gt) and [n_gt, k) into ascending
    // order: rank of each element in the other run by binary search
    __syncthreads();
    // copy to registers in chunks to merge in place: k <= 2048 -> 2 per thread
    int32_t mine[2];
    uint32_t dst[2];
    for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t e = tid + j * nth;
        mine[j] = -1;
        dst[j] = 0xffffffffu;
        if (e < k) {
            const int32_t v = out[e];
            mine[j] = v;
            uint32_t lo, hi;
            if (e < n_gt) {  // count of eq-run elements < v
                lo = n_gt; hi = k;
                while (lo < hi) { const uint32_t m = (lo + hi) / 2; if (out[m] < v) lo = m + 1; else hi = m; }
                dst[j] = e + (lo - n_gt);
            } else {         // count of gt-run elements < v
                lo = 0; hi = n_gt;
                while (lo < hi) { const uint32_t m = (lo + hi) / 2; if (out[m] < v) lo = m + 1; else hi = m; }
                dst[j] = (e - n_gt) + lo;
            }
        }
    }
    __syncthreads();
    for (uint32_t j = 0; j < 2; ++j)
        if (dst[j] != 0xffffffffu) out[dst[j]] = mine[j];
    if (tid == 0) count[r] = k;
}

PD_EXPORT int pd_m5_topk(const void* scores, uint32_t lmax, const void* row_sp,
                         const void* rows_list, void* idx, void* count, uint32_t rows, uint32_t k,
                         void* stream) {
    if (rows == 0) return 0;
    if (k > 2048u) return -2;
    pd_m5_topk_kernel<<<rows, 1024, 0, (cudaStream_t)stream>>>(
        (const float*)scores, lmax, (const uint32_t*)row_sp, (const uint32_t*)rows_list,
        (int32_t*)idx, (uint32_t*)count, k);
    return pd_launch_status();
}

// ---- slot 1140: sparse MQA attention ------------------------------------------------
// out[r][h][:] = softmax_s(q_h . K_s * scale) V_s over the row's keys: mode A
// (`dense_rows` > 0) - groups of up to 4 consecutive rows of one slot sharing
// keys [0, pos_last] with each row masked at its own pos, one row a warp; mode
// B - one row a block, its key list (idx/count, or 0..pos when idx is null)
// split over the 4 warps and merged in warp order. bf16 tensor cores
// (m16n8k16): M = the 16 heads, keys in 16-key tiles dequantized from the fp8
// rows into bf16 (exact: e4m3 x a power of two). q: [rows][16 x 256] f32 at
// stride q_stride, read as bf16; out [rows][4096] f32 (bf16 values).
#define PD_M5_HD 256u
#define PD_M5_KT 16u

__device__ __forceinline__ void pd_m5_mma16816(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pd_m5_pack_bf2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// stage one key's row (K and V, 256 each) into bf16 shared rows
__device__ __forceinline__ void pd_m5_stage_key(const uint8_t* __restrict__ kvrow,
                                                __nv_bfloat16* sk, __nv_bfloat16* sv,
                                                uint32_t lane) {
    // 32 lanes x 16 bytes = 512 bytes (K then V)
    const uint4 u = reinterpret_cast<const uint4*>(kvrow)[lane];
    const float* sc = reinterpret_cast<const float*>(kvrow + 512u);
    const uint32_t part = lane >> 3;  // 0 K lo, 1 K hi, 2 V lo, 3 V hi
    const float s = sc[part];
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&u);
    __nv_bfloat16* dst = (part < 2 ? sk : sv) + ((part & 1u) * 128u + (lane & 7u) * 16u);
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
        __nv_fp8_e4m3 e;
        e.__x = b[i];
        dst[i] = __float2bfloat16((float)e * s);
    }
}

// one warp's online-softmax attention of its 16 heads over a key tile in
// shared (sk/sv [KT][256] bf16), masking keys with pos > maxpos (key positions
// kpos[KT]); qa: the warp's Q fragments ([16 k16 chunks][4] regs).
struct PdM5Acc {
    float o[32][4];  // 16 x 256 accumulators: 32 n8 tiles
    float m[2], l[2];  // rows g and g + 8
};

__device__ __forceinline__ void pd_m5_tile(PdM5Acc& acc, const uint32_t (*qa)[4],
                                           const __nv_bfloat16* sk, const __nv_bfloat16* sv,
                                           const int32_t* kpos, int32_t maxpos, float scale,
                                           uint32_t lane) {
    const uint32_t g = lane >> 2, tq = lane & 3u;
    float s[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
    for (uint32_t kc = 0; kc < PD_M5_HD / 16u; ++kc) {
#pragma unroll
        for (uint32_t n = 0; n < 2; ++n) {
            const __nv_bfloat16* kr = sk + (n * 8u + g) * PD_M5_HD + kc * 16u + 2u * tq;
            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(kr);
            b[1] = *reinterpret_cast<const uint32_t*>(kr + 8);
            pd_m5_mma16816(s[n], qa[kc], b);
        }
    }
    // mask + scale; columns of this lane: n*8 + 2tq + {0,1}
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (uint32_t n = 0; n < 2; ++n)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t col = n * 8u + 2u * tq + (j & 1u);
            const bool ok = kpos[col] >= 0 && kpos[col] <= maxpos;
            s[n][j] = ok ? s[n][j] * scale : -INFINITY;
            mx[j >> 1] = fmaxf(mx[j >> 1], s[n][j]);
        }
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
        mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
    }
    float corr[2], mnew[2], ls[2] = {0, 0};
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        mnew[h] = fmaxf(acc.m[h], mx[h]);
        corr[h] = mnew[h] == -INFINITY ? 1.0f : expf(acc.m[h] - mnew[h]);
        acc.m[h] = mnew[h];
    }
    uint32_t pa[4];
    float p[2][4];
#pragma unroll
    for (uint32_t n = 0; n < 2; ++n)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const float mm = mnew[j >> 1];
            p[n][j] = (s[n][j] == -INFINITY) ? 0.0f : expf(s[n][j] - mm);
            ls[j >> 1] += p[n][j];
        }
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        ls[h] += __shfl_xor_sync(0xffffffffu, ls[h], 1);
        ls[h] += __shfl_xor_sync(0xffffffffu, ls[h], 2);
        acc.l[h] = acc.l[h] * corr[h] + ls[h];
    }
    // P as the A operand of a k16 step: tiles n0 | n1 side by side
    pa[0] = pd_m5_pack_bf2(p[0][0], p[0][1]);
    pa[1] = pd_m5_pack_bf2(p[0][2], p[0][3]);
    pa[2] = pd_m5_pack_bf2(p[1][0], p[1][1]);
    pa[3] = pd_m5_pack_bf2(p[1][2], p[1][3]);
#pragma unroll
    for (uint32_t nt = 0; nt < 32; ++nt) {
        acc.o[nt][0] *= corr[0];
        acc.o[nt][1] *= corr[0];
        acc.o[nt][2] *= corr[1];
        acc.o[nt][3] *= corr[1];
        // B[k = key][n = dim]: keys 2tq, 2tq+1 (and +8) of dim nt*8 + g
        const uint32_t d = nt * 8u + g;
        uint32_t b[2];
        const __nv_bfloat16 v0 = sv[(2u * tq) * PD_M5_HD + d], v1 = sv[(2u * tq + 1u) * PD_M5_HD + d];
        const __nv_bfloat16 v8 = sv[(2u * tq + 8u) * PD_M5_HD + d], v9 = sv[(2u * tq + 9u) * PD_M5_HD + d];
        __nv_bfloat162 x0, x1;
        x0.x = v0; x0.y = v1;
        x1.x = v8; x1.y = v9;
        b[0] = *reinterpret_cast<const uint32_t*>(&x0);
        b[1] = *reinterpret_cast<const uint32_t*>(&x1);
        pd_m5_mma16816(acc.o[nt], pa, b);
    }
}

__device__ __forceinline__ void pd_m5_load_q(uint32_t (*qa)[4], const float* __restrict__ q,
                                             uint32_t lane) {
    // A[16 heads][256]: a0 = (g, 2tq..), a1 = (g+8, ..), a2 = (g, 2tq+8..), a3 = (g+8, 2tq+8..)
    const uint32_t g = lane >> 2, tq = lane & 3u;
#pragma unroll
    for (uint32_t kc = 0; kc < 16; ++kc) {
        const uint32_t c = kc * 16u + 2u * tq;
        qa[kc][0] = pd_m5_pack_bf2(q[g * PD_M5_HD + c], q[g * PD_M5_HD + c + 1]);
        qa[kc][1] = pd_m5_pack_bf2(q[(g + 8u) * PD_M5_HD + c], q[(g + 8u) * PD_M5_HD + c + 1]);
        qa[kc][2] = pd_m5_pack_bf2(q[g * PD_M5_HD + c + 8], q[g * PD_M5_HD + c + 9]);
        qa[kc][3] = pd_m5_pack_bf2(q[(g + 8u) * PD_M5_HD + c + 8], q[(g + 8u) * PD_M5_HD + c + 9]);
    }
}

__device__ __forceinline__ void pd_m5_acc_init(PdM5Acc& a) {
#pragma unroll
    for (uint32_t nt = 0; nt < 32; ++nt)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) a.o[nt][j] = 0.0f;
    a.m[0] = a.m[1] = -INFINITY;
    a.l[0] = a.l[1] = 0.0f;
}

// mode A: dense causal over a group of rows (one warp each)
__global__ void __launch_bounds__(128) pd_m5_mqa_dense_kernel(
    const float* __restrict__ q, uint32_t q_stride, const uint32_t* __restrict__ groups,
    const uint32_t* __restrict__ row_sp, const uint32_t* __restrict__ bt, uint32_t bt_stride,
    const uint8_t* __restrict__ pool, float* __restrict__ out, float scale) {
    __shared__ __nv_bfloat16 sk[PD_M5_KT * PD_M5_HD];
    __shared__ __nv_bfloat16 sv[PD_M5_KT * PD_M5_HD];
    __shared__ int32_t kpos[PD_M5_KT];
    const uint32_t gi = groups[blockIdx.x];  // first row << 8 | n rows
    const uint32_t r0 = gi >> 8, nr = gi & 255u;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t slot = row_sp[r0] >> 24;
    const uint32_t last = row_sp[r0 + nr - 1u] & 0xffffffu;
    const bool live = warp < nr;
    const uint32_t r = r0 + (live ? warp : 0u);
    const int32_t mypos = (int32_t)(row_sp[r] & 0xffffffu);
    uint32_t qa[16][4];
    pd_m5_load_q(qa, q + (size_t)r * q_stride, lane);
    PdM5Acc acc;
    pd_m5_acc_init(acc);
    for (uint32_t k0 = 0; k0 <= last; k0 += PD_M5_KT) {
        __syncthreads();
        // 4 warps stage 16 keys: 4 a warp
        for (uint32_t kk = warp; kk < PD_M5_KT; kk += 4u) {
            const uint32_t p = k0 + kk;
            if (p <= last) {
                const uint32_t blk = bt[(size_t)slot * bt_stride + p / PD_M5_BLK];
                pd_m5_stage_key(pool + ((size_t)blk * PD_M5_BLK + p % PD_M5_BLK) * PD_M5_KVROW,
                                sk + kk * PD_M5_HD, sv + kk * PD_M5_HD, lane);
            } else {
                for (uint32_t i = lane; i < PD_M5_HD; i += 32u) {
                    sk[kk * PD_M5_HD + i] = __float2bfloat16(0.0f);
                    sv[kk * PD_M5_HD + i] = __float2bfloat16(0.0f);
                }
            }
            if (lane == 0) kpos[kk] = p <= last ? (int32_t)p : -1;
        }
        __syncthreads();
        if (live && (int32_t)k0 <= mypos) pd_m5_tile(acc, qa, sk, sv, kpos, mypos, scale, lane);
    }
    if (!live) return;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const float i0 = acc.l[0] > 0.0f ? 1.0f / acc.l[0] : 0.0f;
    const float i1 = acc.l[1] > 0.0f ? 1.0f / acc.l[1] : 0.0f;
    float* o = out + (size_t)r * (16u * PD_M5_HD);
#pragma unroll
    for (uint32_t nt = 0; nt < 32; ++nt) {
        const uint32_t d = nt * 8u + 2u * tq;
        o[g * PD_M5_HD + d] = pd_m5_bf(acc.o[nt][0] * i0);
        o[g * PD_M5_HD + d + 1] = pd_m5_bf(acc.o[nt][1] * i0);
        o[(g + 8u) * PD_M5_HD + d] = pd_m5_bf(acc.o[nt][2] * i1);
        o[(g + 8u) * PD_M5_HD + d + 1] = pd_m5_bf(acc.o[nt][3] * i1);
    }
}

// mode B: one row a block, its keys split over 4 warps, merged in order.
// Split form (`part` set; small passes - a decode tick, a verify, a draft):
// blockIdx.y is a span of PD_M5_SPAN keys (the last span runs to the row's
// end), and the block lands its warp-merged partial - o unnormalized against
// its own per-head max, then the 16 maxima and 16 sums - in `part`
// ([row][PD_M5_SPANS][PD_M5_PART]) for pd_m5_mqa_merge_kernel. A row's spans
// come from its key count alone, so its result never depends on what else
// shares the pass. One block per row walked 2048 keys on one SM: 0.38 ms a
// layer at a decode tick.
#define PD_M5_SPAN 128u
#define PD_M5_SPANS 16u
#define PD_M5_PART (16u * PD_M5_HD + 32u)
__global__ void __launch_bounds__(128) pd_m5_mqa_sparse_kernel(
    const float* __restrict__ q, uint32_t q_stride, const uint32_t* __restrict__ rows_list,
    const uint32_t* __restrict__ row_sp, const int32_t* __restrict__ idx, uint32_t idx_stride,
    const uint32_t* __restrict__ count, const uint32_t* __restrict__ bt, uint32_t bt_stride,
    const uint8_t* __restrict__ pool, float* __restrict__ out, float scale,
    float* __restrict__ part) {
    extern __shared__ __align__(16) unsigned char pd_m5_sh[];
    __nv_bfloat16* skall = reinterpret_cast<__nv_bfloat16*>(pd_m5_sh);         // 4 x KT x 256
    __nv_bfloat16* svall = skall + 4u * PD_M5_KT * PD_M5_HD;                    // 4 x KT x 256
    float* merge = reinterpret_cast<float*>(svall + 4u * PD_M5_KT * PD_M5_HD);  // 16 x 256 + stats
    __shared__ int32_t kposall[4][PD_M5_KT];
    __shared__ float sm[4][16], sl[4][16];
    const uint32_t r = rows_list[blockIdx.x];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t sp = row_sp[r];
    const uint32_t slot = sp >> 24;
    const int32_t mypos = (int32_t)(sp & 0xffffffu);
    const int32_t* ids = idx ? idx + (size_t)r * idx_stride : nullptr;
    const uint32_t n_all = ids ? count[r] : (uint32_t)mypos + 1u;
    // the block's keys [k0, n): the whole row, or one span of it
    uint32_t k0 = 0, n = n_all;
    if (part) {
        k0 = blockIdx.y * PD_M5_SPAN;
        n = blockIdx.y + 1u == PD_M5_SPANS ? n_all : min(n_all, k0 + PD_M5_SPAN);
    }
    __nv_bfloat16* sk = skall + warp * PD_M5_KT * PD_M5_HD;
    __nv_bfloat16* sv = svall + warp * PD_M5_KT * PD_M5_HD;
    int32_t* kpos = kposall[warp];
    uint32_t qa[16][4];
    pd_m5_load_q(qa, q + (size_t)r * q_stride, lane);
    PdM5Acc acc;
    pd_m5_acc_init(acc);
    // warp w takes key tiles w, w + 4, ...
    for (uint32_t t0 = k0 + warp * PD_M5_KT; t0 < n; t0 += 4u * PD_M5_KT) {
        for (uint32_t kk = 0; kk < PD_M5_KT; ++kk) {
            const uint32_t e = t0 + kk;
            const int32_t p = e < n ? (ids ? ids[e] : (int32_t)e) : -1;
            if (p >= 0) {
                const uint32_t blk = bt[(size_t)slot * bt_stride + (uint32_t)p / PD_M5_BLK];
                pd_m5_stage_key(pool + ((size_t)blk * PD_M5_BLK + (uint32_t)p % PD_M5_BLK) * PD_M5_KVROW,
                                sk + kk * PD_M5_HD, sv + kk * PD_M5_HD, lane);
            } else {
                for (uint32_t i = lane; i < PD_M5_HD; i += 32u) {
                    sk[kk * PD_M5_HD + i] = __float2bfloat16(0.0f);
                    sv[kk * PD_M5_HD + i] = __float2bfloat16(0.0f);
                }
            }
            if (lane == 0) kpos[kk] = p;
        }
        __syncwarp();
        pd_m5_tile(acc, qa, sk, sv, kpos, mypos, scale, lane);
        __syncwarp();
    }
    const uint32_t g = lane >> 2, tq = lane & 3u;
    if (tq == 0) {
        sm[warp][g] = acc.m[0];
        sm[warp][g + 8u] = acc.m[1];
        sl[warp][g] = acc.l[0];
        sl[warp][g + 8u] = acc.l[1];
    }
    __syncthreads();
    float mg[2], lg[2] = {0, 0};
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t row = g + 8u * h;
        float m = -INFINITY;
        for (uint32_t w = 0; w < 4; ++w) m = fmaxf(m, sm[w][row]);
        mg[h] = m;
        for (uint32_t w = 0; w < 4; ++w)
            lg[h] += (sm[w][row] == -INFINITY) ? 0.0f : sl[w][row] * expf(sm[w][row] - m);
    }
    const float c0 = acc.m[0] == -INFINITY ? 0.0f : expf(acc.m[0] - mg[0]);
    const float c1 = acc.m[1] == -INFINITY ? 0.0f : expf(acc.m[1] - mg[1]);
    // merge in warp order into the f32 plane (deterministic)
    for (uint32_t w = 0; w < 4; ++w) {
        if (warp == w) {
#pragma unroll
            for (uint32_t nt = 0; nt < 32; ++nt) {
                const uint32_t d = nt * 8u + 2u * tq;
                float* m0 = merge + g * PD_M5_HD + d;
                float* m8 = merge + (g + 8u) * PD_M5_HD + d;
                const float a0 = acc.o[nt][0] * c0, a1 = acc.o[nt][1] * c0;
                const float a2 = acc.o[nt][2] * c1, a3 = acc.o[nt][3] * c1;
                if (w == 0) { m0[0] = a0; m0[1] = a1; m8[0] = a2; m8[1] = a3; }
                else { m0[0] += a0; m0[1] += a1; m8[0] += a2; m8[1] += a3; }
            }
        }
        __syncthreads();
    }
    if (part) {
        // the span's partial: o as merged, then the per-head max and sum
        float* pp = part + ((size_t)blockIdx.x * PD_M5_SPANS + blockIdx.y) * PD_M5_PART;
        for (uint32_t i = threadIdx.x; i < 16u * PD_M5_HD; i += blockDim.x) pp[i] = merge[i];
        if (threadIdx.x < 16u) {
            const uint32_t row = threadIdx.x;
            float lsum = 0.0f, m = -INFINITY;
            for (uint32_t w = 0; w < 4; ++w) m = fmaxf(m, sm[w][row]);
            for (uint32_t w = 0; w < 4; ++w)
                lsum += (sm[w][row] == -INFINITY) ? 0.0f : sl[w][row] * expf(sm[w][row] - m);
            pp[16u * PD_M5_HD + row] = m;
            pp[16u * PD_M5_HD + 16u + row] = lsum;
        }
        return;
    }
    // normalize + store: 128 threads x 32 values
    float* o = out + (size_t)r * (16u * PD_M5_HD);
    for (uint32_t i = threadIdx.x; i < 16u * PD_M5_HD; i += blockDim.x) {
        const uint32_t row = i / PD_M5_HD;
        float lsum = 0.0f, m = -INFINITY;
        for (uint32_t w = 0; w < 4; ++w) m = fmaxf(m, sm[w][row]);
        for (uint32_t w = 0; w < 4; ++w)
            lsum += (sm[w][row] == -INFINITY) ? 0.0f : sl[w][row] * expf(sm[w][row] - m);
        o[i] = pd_m5_bf(lsum > 0.0f ? merge[i] / lsum : 0.0f);
    }
    (void)lg;
}

#define PD_M5_SPARSE_SMEM (2u * 4u * PD_M5_KT * PD_M5_HD * 2u + 16u * PD_M5_HD * 4u)

// The split form's merge: a row's span partials folded ascending (the max
// over the spans that saw a key, each span's sum and o rescaled to it), then
// normalized and rounded as the one-block form stores.
__global__ void __launch_bounds__(256) pd_m5_mqa_merge_kernel(
    const uint32_t* __restrict__ rows_list, const float* __restrict__ part,
    float* __restrict__ out) {
    const uint32_t r = rows_list[blockIdx.x];
    const float* pp = part + (size_t)blockIdx.x * PD_M5_SPANS * PD_M5_PART;
    float* o = out + (size_t)r * (16u * PD_M5_HD);
    for (uint32_t i = threadIdx.x; i < 16u * PD_M5_HD; i += blockDim.x) {
        const uint32_t row = i / PD_M5_HD;
        float m = -INFINITY;
        for (uint32_t c = 0; c < PD_M5_SPANS; ++c)
            m = fmaxf(m, pp[c * PD_M5_PART + 16u * PD_M5_HD + row]);
        float l = 0.0f, acc = 0.0f;
        for (uint32_t c = 0; c < PD_M5_SPANS; ++c) {
            const float mc = pp[c * PD_M5_PART + 16u * PD_M5_HD + row];
            if (mc == -INFINITY) continue;
            const float f = expf(mc - m);
            l += pp[c * PD_M5_PART + 16u * PD_M5_HD + 16u + row] * f;
            acc += pp[c * PD_M5_PART + i] * f;
        }
        o[i] = pd_m5_bf(l > 0.0f ? acc / l : 0.0f);
    }
}

PD_EXPORT int pd_m5_mqa(const void* q, uint32_t q_stride, const void* groups, uint32_t n_groups,
                        const void* sparse_rows, uint32_t n_sparse, const void* row_sp,
                        const void* idx, uint32_t idx_stride, const void* count, const void* bt,
                        uint32_t bt_stride, const void* pool, void* out, float scale,
                        void* part, uint32_t part_rows, void* stream) {
    if (n_groups) {
        pd_m5_mqa_dense_kernel<<<n_groups, 128, 0, (cudaStream_t)stream>>>(
            (const float*)q, q_stride, (const uint32_t*)groups, (const uint32_t*)row_sp,
            (const uint32_t*)bt, bt_stride, (const uint8_t*)pool, (float*)out, scale);
        int st = pd_launch_status();
        if (st) return st;
    }
    if (n_sparse) {
        PD_DEV_STATIC(bool, once, false);
        if (!once) {
            cudaFuncSetAttribute(pd_m5_mqa_sparse_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)PD_M5_SPARSE_SMEM);
            once = true;
        }
        // a small pass splits each row's keys over spans (`part` holds
        // part_rows rows of span partials)
        const bool split = part && n_sparse <= part_rows;
        pd_m5_mqa_sparse_kernel<<<dim3(n_sparse, split ? PD_M5_SPANS : 1u), 128, PD_M5_SPARSE_SMEM,
                                  (cudaStream_t)stream>>>(
            (const float*)q, q_stride, (const uint32_t*)sparse_rows, (const uint32_t*)row_sp,
            (const int32_t*)idx, idx_stride, (const uint32_t*)count, (const uint32_t*)bt, bt_stride,
            (const uint8_t*)pool, (float*)out, scale, split ? (float*)part : nullptr);
        if (split) {
            int st = pd_launch_status();
            if (st) return st;
            pd_m5_mqa_merge_kernel<<<n_sparse, 256, 0, (cudaStream_t)stream>>>(
                (const uint32_t*)sparse_rows, (const float*)part, (float*)out);
        }
        return pd_launch_status();
    }
    return 0;
}
