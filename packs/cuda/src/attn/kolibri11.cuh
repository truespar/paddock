// Kolibri 1.1's sparse attention (slots 1015-): the NVFP4 rounding its
// sparse layers were trained with.
//
// Kolibri 1.1 is Kolibri 1 with sparse attention in its full-attention
// layers, K / V shared between them and two dense lead layers. Its sparse
// layers store K and V rounded to NVFP4 and route on NVFP4-rounded queries
// and block keys (the checkpoint's kv_cache_qat): every group of 16 values
// takes scale = e4m3(max(amax / 6, 2^-9)) and value = scale * e2m1(x /
// scale). Both factors are short (e2m1 two significant bits, e4m3 four), so
// a rounded value is exact in f16 - the lane stores these layers' K / V in
// f16, where e4m3 storage would round them a second time.

// nearest e4m3 of x > 0, ties to even, saturated at 448. The arithmetic form:
// the cvt instructions agree with it, and it needs no arch gate.
__device__ __forceinline__ float pd_k11_e4m3(float x) {
    int e;
    frexpf(x, &e);
    // the 3 mantissa bits' spacing; subnormals below 2^-6 share 2^-9
    const int s = max(e - 4, -9);
    return fminf(ldexpf(rintf(ldexpf(x, -s)), s), 448.0f);
}

// nearest e2m1 of x, ties to even, saturated at 6
__device__ __forceinline__ float pd_k11_e2m1(float x) {
    const float a = fabsf(x);
    const float r = a <= 0.25f ? 0.0f
                  : a < 0.75f  ? 0.5f
                  : a <= 1.25f ? 1.0f
                  : a < 1.75f  ? 1.5f
                  : a <= 2.5f  ? 2.0f
                  : a < 3.5f   ? 3.0f
                  : a <= 5.0f  ? 4.0f
                               : 6.0f;
    return copysignf(r, x);
}

// slot 1015: n groups of 16 consecutive f32 values rounded to NVFP4 and back,
// in place. One thread a group. IEEE divisions throughout: a fast one moves
// values across the rounding ties.
__global__ void __launch_bounds__(256) pd_kolibri11_round_nvfp4_kernel(float* x, uint32_t n) {
    PD_PDL_ARM();
    const uint32_t g = blockIdx.x * 256u + threadIdx.x;
    if (g >= n) return;
    float* p = x + (size_t)g * 16u;
    float v[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = p[j];
        amax = fmaxf(amax, fabsf(v[j]));
    }
    const float s = pd_k11_e4m3(fmaxf(__fdiv_rn(amax, 6.0f), 0.001953125f));
    #pragma unroll
    for (int j = 0; j < 16; ++j) p[j] = pd_k11_e2m1(__fdiv_rn(v[j], s)) * s;
}

PD_EXPORT
int pd_kolibri11_round_nvfp4(void* x, uint32_t n_groups, void* stream) {
    if (n_groups == 0) return 0;
    pd_pdl_go(pd_kolibri11_round_nvfp4_kernel, dim3((n_groups + 255u) / 256u), 256, 0u,
              (cudaStream_t)stream, (float*)x, n_groups);
    return pd_launch_status();
}

// ---- the selection (slots 1016-1020) ----
//
// A sparse layer's query at position p attends to its first 8 keys, its last
// 128 (itself included) and the 2048 best of the rest, scored by
// sum over the 12 query heads of KV head 0 of relu(q_h . k) / (12 sqrt(128))
// - q and k NVFP4-rounded (the routing queries, the stored keys). Past 1024
// complete blocks of 16 positions, an indexer layer first keeps the 1024
// blocks whose mean key (NVFP4-rounded, a block summary) scores best, and
// the candidates are those blocks' keys; the full layers after it reuse its
// pool. A pool block of the paged cache IS a block here (16 positions), so a
// summary lives beside its pool block for as long as the block does.
//
// Ties take the earlier position (the reference model's rule). Every list is
// written in ascending position.

#define PD_K11_HD 128u
#define PD_K11_ROUTE 12u   // the query heads of KV head 0
#define PD_K11_SINK 8u
#define PD_K11_RECENT 128u

__device__ __forceinline__ void pd_k11_mma(float d[4], const uint32_t a[4], uint32_t b0,
                                           uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pd_k11_ldm4(uint32_t r[4], const void* p) {
    const unsigned sp = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sp));
}
__device__ __forceinline__ void pd_k11_ldm4t(uint32_t r[4], const void* p) {
    const unsigned sp = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sp));
}
__device__ __forceinline__ uint32_t pd_k11_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*)&h;
}
__device__ __forceinline__ void pd_k11_cp16(void* s, const void* g) {
    const unsigned sp = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sp), "l"(g) : "memory");
}
__device__ __forceinline__ void pd_k11_cp_wait() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
}

// the NVFP4 round of one value whose 16-value group spans the 16 lanes of a
// half-warp (lane l holds the group's value l % 16)
__device__ __forceinline__ float pd_k11_round_lane16(float v) {
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = pd_k11_e4m3(fmaxf(__fdiv_rn(amax, 6.0f), 0.001953125f));
    return pd_k11_e2m1(__fdiv_rn(v, s)) * s;
}

// slot 1016: the routing queries - each row's first 12 query heads of q (f32
// [rows][q_stride], normed), NVFP4-rounded, as f16 [rows][12][128] (exact).
// grid (rows, 12), 128 threads.
__global__ void __launch_bounds__(PD_K11_HD) pd_kolibri11_q_route_kernel(
        const float* q, __half* __restrict__ qr, uint32_t q_stride) {
    PD_PDL_ARM();
    const uint32_t row = blockIdx.x, e = blockIdx.y * PD_K11_HD + threadIdx.x;
    const float v = pd_pdl_after(q)[(size_t)row * q_stride + e];
    qr[(size_t)row * PD_K11_ROUTE * PD_K11_HD + e] = __float2half_rn(pd_k11_round_lane16(v));
}

PD_EXPORT
int pd_kolibri11_q_route(const void* q, void* qr, uint32_t q_stride, uint32_t rows, void* stream) {
    if (rows == 0) return 0;
    if (q_stride < PD_K11_ROUTE * PD_K11_HD) return cudaErrorInvalidValue;
    pd_pdl_go(pd_kolibri11_q_route_kernel, dim3(rows, PD_K11_ROUTE), PD_K11_HD, 0u,
              (cudaStream_t)stream, (const float*)q, (__half*)qr, q_stride);
    return pd_launch_status();
}

// slot 1017: block summaries - for each row i whose position completes a
// block ((pos + 1) % 16 == 0), the mean over the block's 16 positions of KV
// head 0 of the stored K (f16, NVFP4-rounded on store), NVFP4-rounded, into
// summ[pool block][128] (f16, exact). grid (rows), 128 threads.
__global__ void __launch_bounds__(PD_K11_HD) pd_kolibri11_block_summary_kernel(
        const __half* kpool, __half* __restrict__ summ, const uint32_t* pos,
        const uint32_t* slots, const uint32_t* bt, uint32_t bps, uint32_t kv_dim) {
    PD_PDL_ARM();
    const uint32_t i = blockIdx.x, d = threadIdx.x;
    const uint32_t p = pd_pdl_after(pos)[i];
    if (((p + 1u) & 15u) != 0u) return;
    const uint32_t blk = pd_pdl_after(bt)[(size_t)pd_pdl_after(slots)[i] * bps + (p >> 4)];
    const __half* kb = pd_pdl_after(kpool) + (size_t)blk * 16u * kv_dim + d;
    float s = 0.0f;
    #pragma unroll
    for (uint32_t t = 0; t < 16u; ++t) s += __half2float(kb[(size_t)t * kv_dim]);
    summ[(size_t)blk * PD_K11_HD + d] = __float2half_rn(pd_k11_round_lane16(s * 0.0625f));
}

PD_EXPORT
int pd_kolibri11_block_summary(const void* kpool, void* summ, const void* pos, const void* slots,
                               const void* bt, uint32_t bps, uint32_t kv_dim, uint32_t rows,
                               void* stream) {
    if (rows == 0) return 0;
    if (kv_dim < PD_K11_HD) return cudaErrorInvalidValue;
    pd_pdl_go(pd_kolibri11_block_summary_kernel, dim3(rows), PD_K11_HD, 0u, (cudaStream_t)stream,
              (const __half*)kpool, (__half*)summ, (const uint32_t*)pos, (const uint32_t*)slots,
              (const uint32_t*)bt, bps, kv_dim);
    return pd_launch_status();
}

// A row's candidates, per mode: 0 the positions [8, p - 128] (c -> 8 + c);
// 1 its pool's blocks ([rows][1 + n] u32: the count, then logical blocks in
// ascending order; c -> block[c / 16] * 16 + c % 16, valid in [8, p - 128]);
// 2 its complete blocks (c -> logical block c, end <= p).
struct PdK11Cand {
    uint32_t n;          // candidates
    const uint32_t* pl;  // mode 1: the pool's blocks
};
// (`pool` is read in mode 1 only, and may be null otherwise)
__device__ __forceinline__ PdK11Cand pd_k11_cand(uint32_t mode, uint32_t p, const uint32_t* pool,
                                                 uint32_t pool_stride, uint32_t row) {
    PdK11Cand c{0u, nullptr};
    if (mode == 0u) {
        c.n = p >= PD_K11_SINK + PD_K11_RECENT ? p - (PD_K11_SINK + PD_K11_RECENT) + 1u : 0u;
    } else if (mode == 1u) {
        const uint32_t* r = pool + (size_t)row * pool_stride;
        c.n = r[0] * 16u;
        c.pl = r + 1;
    } else {
        c.n = (p + 1u) >> 4;
    }
    return c;
}
// candidate c's position (modes 0 / 1), or its logical block (mode 2)
__device__ __forceinline__ uint32_t pd_k11_item(uint32_t mode, const PdK11Cand& c, uint32_t i) {
    return mode == 0u ? PD_K11_SINK + i : mode == 1u ? c.pl[i >> 4] * 16u + (i & 15u) : i;
}
__device__ __forceinline__ bool pd_k11_live(uint32_t mode, uint32_t p, uint32_t item) {
    return mode == 2u || (item >= PD_K11_SINK && item + PD_K11_RECENT <= p);
}

// slot 1018: the indexer's scores - per row, its candidates' scores into
// out[row][c] (f32, -inf where the candidate is not live; nothing past the
// row's count). Keys: KV head 0 of the K pool (f16 [blocks][16][kv_dim])
// for modes 0 / 1, the summaries ([blocks][128] f16) for mode 2. The 12
// heads' q . k on the tensor cores (f16 in, f32 out: the rounded values are
// exact in f16), then relu, the head sum and w. grid (rows, key tiles of
// 64), 128 threads: warp w takes tile keys 16w .. 16w + 15.
#define PD_K11_KT 64u
#define PD_K11_KS 136u  // smem row stride in halves (ldmatrix conflict-free)
__global__ void __launch_bounds__(128) pd_kolibri11_index_scores_kernel(
        const __half* qr, const __half* keys, uint32_t mode, const uint32_t* pos,
        const uint32_t* slots, const uint32_t* bt, uint32_t bps, uint32_t kv_dim,
        const uint32_t* pool, uint32_t pool_stride, float w, float* __restrict__ out,
        uint32_t out_stride) {
    __shared__ __align__(16) __half qs[16 * PD_K11_KS];
    __shared__ __align__(16) __half ks[PD_K11_KT * PD_K11_KS];
    PD_PDL_ARM();
    const uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t p = pd_pdl_after(pos)[row];
    const uint32_t* pl = mode == 1u ? pd_pdl_after(pool) : nullptr;
    const PdK11Cand cand = pd_k11_cand(mode, p, pl, pool_stride, row);
    const uint32_t c0 = blockIdx.y * PD_K11_KT;
    if (c0 >= cand.n) return;
    const uint32_t slot = pd_pdl_after(slots)[row];
    const uint32_t* btr = pd_pdl_after(bt) + (size_t)slot * bps;
    // the routing queries: rows 0-11, rows 12-15 zero (they add relu(0) = 0)
    const __half* qrow = pd_pdl_after(qr) + (size_t)row * PD_K11_ROUTE * PD_K11_HD;
    for (uint32_t e = tid; e < 16u * (PD_K11_HD / 8u); e += 128u) {
        const uint32_t h = e / (PD_K11_HD / 8u), j = (e % (PD_K11_HD / 8u)) * 8u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (h < PD_K11_ROUTE) v = *(const uint4*)(qrow + h * PD_K11_HD + j);
        *(uint4*)(qs + h * PD_K11_KS + j) = v;
    }
    // the key tile: thread t stages half of key t / 2 (8 x 16 B)
    {
        const uint32_t k = tid >> 1, half_ = (tid & 1u) * 64u;
        const uint32_t c = c0 + k;
        __half* dst = ks + k * PD_K11_KS + half_;
        if (c < cand.n) {
            const uint32_t item = pd_k11_item(mode, cand, c);
            const __half* src;
            if (mode == 2u) {
                src = pd_pdl_after(keys) + (size_t)btr[item] * PD_K11_HD + half_;
            } else {
                const uint32_t blk = btr[item >> 4];
                src = pd_pdl_after(keys) + ((size_t)blk * 16u + (item & 15u)) * kv_dim + half_;
            }
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) pd_k11_cp16(dst + j * 8u, src + j * 8u);
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) *(uint4*)(dst + j * 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    pd_k11_cp_wait();
    __syncthreads();
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (uint32_t kk = 0; kk < PD_K11_HD / 16u; ++kk) {
        uint32_t a[4], b[4];
        pd_k11_ldm4(a, qs + (lane & 15u) * PD_K11_KS + kk * 16u + (lane >> 4) * 8u);
        // matrices: (keys 0-7, dims lo), (keys 0-7, dims hi), (keys 8-15, lo), (keys 8-15, hi)
        const uint32_t kr = warp * 16u + (lane & 7u) + ((lane >> 4) << 3);
        pd_k11_ldm4(b, ks + kr * PD_K11_KS + kk * 16u + ((lane >> 3) & 1u) * 8u);
        pd_k11_mma(acc[0], a, b[0], b[1]);
        pd_k11_mma(acc[1], a, b[2], b[3]);
    }
    // relu, the head sum (rows g and g + 8 here, then across g), w
    const uint32_t t = lane & 3u;
    #pragma unroll
    for (uint32_t nt = 0; nt < 2u; ++nt) {
        float s0 = fmaxf(acc[nt][0], 0.0f) + fmaxf(acc[nt][2], 0.0f);
        float s1 = fmaxf(acc[nt][1], 0.0f) + fmaxf(acc[nt][3], 0.0f);
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (lane < 4u) {
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                const uint32_t c = c0 + warp * 16u + nt * 8u + t * 2u + j;
                if (c < cand.n) {
                    const bool live = pd_k11_live(mode, p, pd_k11_item(mode, cand, c));
                    out[(size_t)row * out_stride + c] = live ? (j ? s1 : s0) * w : -INFINITY;
                }
            }
        }
    }
}

PD_EXPORT
int pd_kolibri11_index_scores(const void* qr, const void* keys, uint32_t mode, const void* pos,
                              const void* slots, const void* bt, uint32_t bps, uint32_t kv_dim,
                              const void* pool, uint32_t pool_stride, float w, void* out,
                              uint32_t out_stride, uint32_t rows, uint32_t max_c, void* stream) {
    if (rows == 0 || max_c == 0) return 0;
    if (mode > 2u || kv_dim < PD_K11_HD || max_c > out_stride || (mode == 1u && !pool))
        return cudaErrorInvalidValue;
    const dim3 grid(rows, (max_c + PD_K11_KT - 1u) / PD_K11_KT);
    if (grid.y > 65535u) return cudaErrorInvalidValue;
    pd_pdl_go(pd_kolibri11_index_scores_kernel, grid, 128, 0u, (cudaStream_t)stream,
              (const __half*)qr, (const __half*)keys, mode, (const uint32_t*)pos,
              (const uint32_t*)slots, (const uint32_t*)bt, bps, kv_dim, (const uint32_t*)pool,
              pool_stride, w, (float*)out, out_stride);
    return pd_launch_status();
}

// order-preserving u32 key of an f32 (-inf the smallest of the live ones)
__device__ __forceinline__ uint32_t pd_k11_okey(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// exclusive scan of one value a thread across a 1024-thread CTA (and the total)
__device__ __forceinline__ uint32_t pd_k11_scan1024(uint32_t v, uint32_t* warp_tot,
                                                    uint32_t& total) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    uint32_t inc = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= (uint32_t)o) inc += n;
    }
    if (lane == 31u) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0u) {
        uint32_t t = warp_tot[lane], ti = t;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, ti, o);
            if (lane >= (uint32_t)o) ti += n;
        }
        warp_tot[lane] = ti - t;  // exclusive warp offsets
        if (lane == 31u) warp_tot[32] = ti;
    }
    __syncthreads();
    const uint32_t ex = warp_tot[warp] + inc - v;
    total = warp_tot[32];
    __syncthreads();
    return ex;
}

// slot 1019: per row, the top k of its candidates' scores (slot 1018's out),
// ties to the earlier candidate, as out [rows][1 + k] u32: the number of
// picks (the live candidates - score above -inf - when k or fewer are live),
// then the picks' items (positions; logical blocks in mode 2) in ascending
// candidate order. A radix select over the scores' order-preserving keys
// (four 8-bit digits from the top: the k-th key T and how many of the keys
// equal to it make the k), then one compaction in candidate order - every
// key above T and the earliest of those equal to it. grid (rows), 1024
// threads; deterministic (no atomics touch the order).
__global__ void __launch_bounds__(1024) pd_kolibri11_topk_kernel(
        const float* scores, uint32_t stride, uint32_t mode, const uint32_t* pos,
        const uint32_t* pool, uint32_t pool_stride, uint32_t k, uint32_t* __restrict__ out,
        uint32_t out_stride) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_tot[33];
    __shared__ uint32_t pick[2];  // the radix prefix, the keys equal to it still wanted
    PD_PDL_ARM();
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const uint32_t p = pd_pdl_after(pos)[row];
    const uint32_t* pl = mode == 1u ? pd_pdl_after(pool) : nullptr;
    const PdK11Cand cand = pd_k11_cand(mode, p, pl, pool_stride, row);
    const float* sr = pd_pdl_after(scores) + (size_t)row * stride;
    uint32_t* o = out + (size_t)row * out_stride;
    const uint32_t n = cand.n, ninf = pd_k11_okey(-INFINITY);
    uint32_t total;
    uint32_t live = 0;
    for (uint32_t i = tid; i < n; i += 1024u) live += pd_k11_okey(sr[i]) > ninf ? 1u : 0u;
    (void)pd_k11_scan1024(live, warp_tot, total);
    live = total;
    // T = the k-th largest key, take = the keys equal to T that complete the k
    uint32_t T = ninf, take = 0;
    if (live > k) {
        uint32_t prefix = 0, pmask = 0;
        if (tid == 0) pick[1] = k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (uint32_t b = tid; b < 256u; b += 1024u) hist[b] = 0;
            __syncthreads();
            for (uint32_t i = tid; i < n; i += 1024u) {
                const uint32_t key = pd_k11_okey(sr[i]);
                if ((key & pmask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t rem = pick[1], cum = 0;
                for (int b = 255; b >= 0; --b) {
                    if (cum + hist[b] >= rem) {
                        pick[0] = prefix | ((uint32_t)b << shift);
                        pick[1] = rem - cum;
                        break;
                    }
                    cum += hist[b];
                }
            }
            __syncthreads();
            prefix = pick[0];
            pmask |= 255u << shift;
        }
        T = prefix;
        take = pick[1];
    }
    // the compaction: thread t owns candidates [t * chunk, (t + 1) * chunk)
    const uint32_t chunk = (n + 1023u) / 1024u;
    const uint32_t lo = min(n, tid * chunk), hi = min(n, lo + chunk);
    uint32_t gt = 0, eq = 0;
    for (uint32_t i = lo; i < hi; ++i) {
        const uint32_t key = pd_k11_okey(sr[i]);
        gt += key > T ? 1u : 0u;
        eq += key == T ? 1u : 0u;
    }
    const uint32_t eq_before = pd_k11_scan1024(eq, warp_tot, total);
    const uint32_t eq_mine = eq_before >= take ? 0u : min(eq, take - eq_before);
    const uint32_t at = pd_k11_scan1024(gt + eq_mine, warp_tot, total);
    uint32_t w = at, eq_seen = 0;
    for (uint32_t i = lo; i < hi; ++i) {
        const uint32_t key = pd_k11_okey(sr[i]);
        bool chosen = key > T;
        if (key == T) {
            chosen = eq_seen < eq_mine;
            ++eq_seen;
        }
        if (chosen) o[1u + w++] = pd_k11_item(mode, cand, i);
    }
    if (tid == 0) o[0] = total;
}

PD_EXPORT
int pd_kolibri11_topk(const void* scores, uint32_t stride, uint32_t mode, const void* pos,
                      const void* pool, uint32_t pool_stride, uint32_t k, void* out,
                      uint32_t out_stride, uint32_t rows, void* stream) {
    if (rows == 0) return 0;
    if (mode > 2u || k == 0 || out_stride < k + 1u || (mode == 1u && !pool))
        return cudaErrorInvalidValue;
    pd_pdl_go(pd_kolibri11_topk_kernel, dim3(rows), 1024, 0u, (cudaStream_t)stream,
              (const float*)scores, stride, mode, (const uint32_t*)pos, (const uint32_t*)pool,
              pool_stride, k, (uint32_t*)out, out_stride);
    return pd_launch_status();
}

// slot 1020: the sparse layers' attention - per row at position p, over the
// keys it attends: its first min(8, p - 127) positions (the sinks short of
// its window), its last 128 (itself included) and its picks (slot 1019's
// [rows][1 + top_k] list, ascending, disjoint from both), out of the K / V
// pools (f16 [blocks][16][kv_dim]) via the block table. grid (rows, n_kv,
// splits), 128 threads: KV head g's 12 query heads as 16 tensor-core rows
// (4 zero), keys in tiles of 64 - warp w takes keys 16w .. 16w + 15 of each
// tile under its own online softmax - and the four warps folded at the end.
// splits == 1 writes out [rows][nh][128] f32 (q's layout); splits > 1 the
// decode combine's partials: o [nh][rows][splits][128], ml [..][2] (the
// unnormalized sums and their (max, denominator)).
// (the key rows' cache offsets for a whole split, resolved once up front: the
// tiles then issue their loads without a dependent global read each)
#define PD_K11_ATTN_KEYS (PD_K11_SINK + PD_K11_RECENT + 2048u)
#define PD_K11_ATTN_SMEM ((16u + 2u * PD_K11_KT) * PD_K11_KS * 2u + PD_K11_ATTN_KEYS * 4u)
__global__ void __launch_bounds__(128) pd_kolibri11_sparse_attn_kernel(
        const float* q, const __half* kpool, const __half* vpool, const uint32_t* pos,
        const uint32_t* slots, const uint32_t* bt, uint32_t bps, uint32_t kv_dim,
        const uint32_t* sel, uint32_t sel_stride, uint32_t nh, float scale,
        float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_ml) {
    extern __shared__ __align__(16) unsigned char pd_k11_smem[];
    __half* qs = (__half*)pd_k11_smem;
    __half* ks = qs + 16u * PD_K11_KS;
    __half* vs = ks + PD_K11_KT * PD_K11_KS;
    uint32_t* krow = (uint32_t*)(vs + PD_K11_KT * PD_K11_KS);  // [j1 - j0] cache rows
    PD_PDL_ARM();
    const uint32_t row = blockIdx.x, g = blockIdx.y, split = blockIdx.z, ns = gridDim.z;
    const uint32_t rows = gridDim.x;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t gq = PD_K11_ROUTE;  // query heads a KV head
    const uint32_t p = pd_pdl_after(pos)[row];
    const uint32_t* btr = pd_pdl_after(bt) + (size_t)pd_pdl_after(slots)[row] * bps;
    const uint32_t* sl = pd_pdl_after(sel) + (size_t)row * sel_stride;
    const uint32_t r0 = p >= PD_K11_RECENT - 1u ? p - (PD_K11_RECENT - 1u) : 0u;
    const uint32_t n_sink = min(PD_K11_SINK, r0), n_rec = p - r0 + 1u, n_sel = sl[0];
    const uint32_t n = n_sink + n_rec + n_sel;
    const uint32_t j0 = (uint32_t)((uint64_t)n * split / ns);
    const uint32_t j1 = (uint32_t)((uint64_t)n * (split + 1u) / ns);
    auto key_pos = [&](uint32_t j) -> uint32_t {
        return j < n_sink ? j : j < n_sink + n_rec ? r0 + (j - n_sink) : sl[1u + j - n_sink - n_rec];
    };
    // every key of the split as its cache row (block * 16 + offset)
    for (uint32_t j = j0 + tid; j < j1; j += 128u) {
        const uint32_t kp = key_pos(j);
        krow[j - j0] = btr[kp >> 4] * 16u + (kp & 15u);
    }
    // q: the group's 12 heads as f16, rows 12-15 zero
    const float* qrow = pd_pdl_after(q) + ((size_t)row * nh + g * gq) * PD_K11_HD;
    for (uint32_t e = tid; e < 16u * PD_K11_HD / 2u; e += 128u) {
        const uint32_t h = e / (PD_K11_HD / 2u), d = (e % (PD_K11_HD / 2u)) * 2u;
        uint32_t v = 0u;
        if (h < gq) v = pd_k11_h2(qrow[h * PD_K11_HD + d], qrow[h * PD_K11_HD + d + 1u]);
        *(uint32_t*)(qs + h * PD_K11_KS + d) = v;
    }
    const uint32_t t = lane & 3u, gr = lane >> 2;
    float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.0f, 0.0f};
    float o[16][4];
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    for (uint32_t jt = j0; jt < j1; jt += PD_K11_KT) {
        __syncthreads();  // the previous tile's readers are done (and q is staged)
        {
            const uint32_t kk = tid >> 1, half_ = (tid & 1u) * 64u, j = jt + kk;
            __half* dk = ks + kk * PD_K11_KS + half_;
            __half* dv = vs + kk * PD_K11_KS + half_;
            if (j < j1) {
                const size_t off = (size_t)krow[j - j0] * kv_dim + (size_t)g * PD_K11_HD + half_;
                const __half* srck = pd_pdl_after(kpool) + off;
                const __half* srcv = pd_pdl_after(vpool) + off;
                #pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) {
                    pd_k11_cp16(dk + c * 8u, srck + c * 8u);
                    pd_k11_cp16(dv + c * 8u, srcv + c * 8u);
                }
            } else {
                #pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) {
                    *(uint4*)(dk + c * 8u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(dv + c * 8u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        pd_k11_cp_wait();
        __syncthreads();
        // S = q k^T over the warp's 16 keys
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (uint32_t kk = 0; kk < PD_K11_HD / 16u; ++kk) {
            uint32_t a[4], b[4];
            pd_k11_ldm4(a, qs + (lane & 15u) * PD_K11_KS + kk * 16u + (lane >> 4) * 8u);
            const uint32_t kr = warp * 16u + (lane & 7u) + ((lane >> 4) << 3);
            pd_k11_ldm4(b, ks + kr * PD_K11_KS + kk * 16u + ((lane >> 3) & 1u) * 8u);
            pd_k11_mma(s[0], a, b[0], b[1]);
            pd_k11_mma(s[1], a, b[2], b[3]);
        }
        // scale, mask the keys past the split, the online softmax (rows gr, gr + 8)
        float mt[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (uint32_t nt = 0; nt < 2u; ++nt) {
            #pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t j = jt + warp * 16u + nt * 8u + t * 2u + (e & 1u);
                s[nt][e] = j < j1 ? s[nt][e] * scale : -INFINITY;
                mt[e >> 1] = fmaxf(mt[e >> 1], s[nt][e]);
            }
        }
        float corr[2];
        #pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
            const float mn = fmaxf(m_r[r], mt[r]);
            // (a row with nothing live yet keeps m = -inf: scale nothing)
            corr[r] = mn == -INFINITY ? 1.0f : __expf(m_r[r] - mn);
            m_r[r] = mn;
        }
        float ls[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t nt = 0; nt < 2u; ++nt) {
            #pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t r = e >> 1;
                const float pe = m_r[r] == -INFINITY ? 0.0f : __expf(s[nt][e] - m_r[r]);
                s[nt][e] = pe;
                ls[r] += pe;
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 1);
            ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 2);
            l_r[r] = l_r[r] * corr[r] + ls[r];
        }
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
            o[dt][0] *= corr[0];
            o[dt][1] *= corr[0];
            o[dt][2] *= corr[1];
            o[dt][3] *= corr[1];
        }
        // O += P v: P as the A operand (keys = k), v through ldmatrix.trans
        const uint32_t pa[4] = {pd_k11_h2(s[0][0], s[0][1]), pd_k11_h2(s[0][2], s[0][3]),
                                pd_k11_h2(s[1][0], s[1][1]), pd_k11_h2(s[1][2], s[1][3])};
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; dt += 2u) {
            uint32_t b[4];
            const uint32_t vr = warp * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
            pd_k11_ldm4t(b, vs + vr * PD_K11_KS + dt * 8u + (lane >> 4) * 8u);
            pd_k11_mma(o[dt], pa, b[0], b[1]);
            pd_k11_mma(o[dt + 1u], pa, b[2], b[3]);
        }
    }
    // fold the four warps: each stages its (m, l) and O rows, then thread
    // (row r, dims) sums them under the common max
    __syncthreads();
    float* fo = (float*)ks;                       // [4][16][128] f32
    float* fml = fo + 4u * 16u * PD_K11_HD;      // [4][16][2]
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        const uint32_t d = dt * 8u + t * 2u;
        fo[(warp * 16u + gr) * PD_K11_HD + d] = o[dt][0];
        fo[(warp * 16u + gr) * PD_K11_HD + d + 1u] = o[dt][1];
        fo[(warp * 16u + gr + 8u) * PD_K11_HD + d] = o[dt][2];
        fo[(warp * 16u + gr + 8u) * PD_K11_HD + d + 1u] = o[dt][3];
    }
    if (t == 0u) {
        fml[(warp * 16u + gr) * 2u] = m_r[0];
        fml[(warp * 16u + gr) * 2u + 1u] = l_r[0];
        fml[(warp * 16u + gr + 8u) * 2u] = m_r[1];
        fml[(warp * 16u + gr + 8u) * 2u + 1u] = l_r[1];
    }
    __syncthreads();
    for (uint32_t e = tid; e < gq * PD_K11_HD; e += 128u) {
        const uint32_t r = e / PD_K11_HD, d = e % PD_K11_HD;
        float M = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) M = fmaxf(M, fml[(w * 16u + r) * 2u]);
        float L = 0.0f, O = 0.0f;
        if (M != -INFINITY) {
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                const float mw = fml[(w * 16u + r) * 2u];
                if (mw == -INFINITY) continue;
                const float c = __expf(mw - M);
                L += c * fml[(w * 16u + r) * 2u + 1u];
                O += c * fo[(w * 16u + r) * PD_K11_HD + d];
            }
        }
        const uint32_t h = g * gq + r;
        if (ns == 1u) {
            out[((size_t)row * nh + h) * PD_K11_HD + d] = O / L;
        } else {
            const size_t pi = ((size_t)h * rows + row) * ns + split;
            part_o[pi * PD_K11_HD + d] = O;
            if (d == 0u) {
                part_ml[pi * 2u] = M;
                part_ml[pi * 2u + 1u] = L;
            }
        }
    }
}

PD_EXPORT
int pd_kolibri11_sparse_attn(const void* q, const void* kpool, const void* vpool, const void* pos,
                             const void* slots, const void* bt, uint32_t bps, uint32_t kv_dim,
                             const void* sel, uint32_t sel_stride, uint32_t nh, uint32_t n_kv,
                             float scale, void* out, void* part_o, void* part_ml,
                             uint32_t n_splits, uint32_t rows, void* stream) {
    if (rows == 0) return 0;
    if (nh != n_kv * PD_K11_ROUTE || kv_dim != n_kv * PD_K11_HD || n_splits == 0 ||
        sel_stride > PD_K11_ATTN_KEYS - PD_K11_SINK - PD_K11_RECENT + 1u ||
        (n_splits > 1u && (!part_o || !part_ml)) || (n_splits == 1u && !out))
        return cudaErrorInvalidValue;
    PD_DEV_STATIC(bool, attr, false);
    if (!attr) {
        cudaFuncSetAttribute(pd_kolibri11_sparse_attn_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, PD_K11_ATTN_SMEM);
        attr = true;
    }
    pd_pdl_go(pd_kolibri11_sparse_attn_kernel, dim3(rows, n_kv, n_splits), 128, PD_K11_ATTN_SMEM,
              (cudaStream_t)stream, (const float*)q, (const __half*)kpool, (const __half*)vpool,
              (const uint32_t*)pos, (const uint32_t*)slots, (const uint32_t*)bt, bps, kv_dim,
              (const uint32_t*)sel, sel_stride, nh, scale, (float*)out, (float*)part_o,
              (float*)part_ml);
    return pd_launch_status();
}

// slot 1021: slot 1018's mode 0 (the positions [8, p - 128]) for rows of ONE
// slot - a prompt pass of one sequence under the pool size, where every row's
// candidates are the same keys up to its own bound: 8 rows a CTA share each
// staged key tile (warp w scores rows 2w and 2w + 1 against all 64 keys),
// an eighth of the gather - and the 8 rows' queries staged once for 4 key
// tiles in turn. Same scores, bit for bit (the same mma sequence a key).
// grid (ceil(rows / 8), key spans of 256), 128 threads.
#define PD_K11_RG 8u
#define PD_K11_RT 4u  // key tiles a CTA walks
__global__ void __launch_bounds__(128) pd_kolibri11_index_scores_rows_kernel(
        const __half* qr, const __half* kpool, const uint32_t* pos, const uint32_t* slots,
        const uint32_t* bt, uint32_t bps, uint32_t kv_dim, float w, float* __restrict__ out,
        uint32_t out_stride, uint32_t rows) {
    extern __shared__ __align__(16) unsigned char pd_k11_rsmem[];
    __half* qs = (__half*)pd_k11_rsmem;           // [8 rows][16][KS]
    __half* ks = qs + PD_K11_RG * 16u * PD_K11_KS;  // [64][KS]
    PD_PDL_ARM();
    const uint32_t g0 = blockIdx.x * PD_K11_RG, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t cs = blockIdx.y * PD_K11_KT * PD_K11_RT;
    const uint32_t* ps = pd_pdl_after(pos);
    // the group's candidates run to its last row's bound (rows ascend in a pass)
    uint32_t nmax = 0;
    for (uint32_t i = 0; i < PD_K11_RG && g0 + i < rows; ++i) {
        const PdK11Cand c = pd_k11_cand(0u, ps[g0 + i], nullptr, 0u, 0u);
        nmax = max(nmax, c.n);
    }
    if (cs >= nmax) return;
    const uint32_t* btr = pd_pdl_after(bt) + (size_t)pd_pdl_after(slots)[g0] * bps;
    const __half* qsrc = pd_pdl_after(qr);
    for (uint32_t e = tid; e < PD_K11_RG * 16u * (PD_K11_HD / 8u); e += 128u) {
        const uint32_t rr = e / (16u * (PD_K11_HD / 8u)), h = (e / (PD_K11_HD / 8u)) % 16u;
        const uint32_t j = (e % (PD_K11_HD / 8u)) * 8u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (h < PD_K11_ROUTE && g0 + rr < rows)
            v = *(const uint4*)(qsrc + ((size_t)(g0 + rr) * PD_K11_ROUTE + h) * PD_K11_HD + j);
        *(uint4*)(qs + (rr * 16u + h) * PD_K11_KS + j) = v;
    }
    for (uint32_t c0 = cs; c0 < cs + PD_K11_KT * PD_K11_RT && c0 < nmax; c0 += PD_K11_KT) {
    __syncthreads();  // the previous tile's readers are done (and the queries staged)
    {
        const uint32_t k = tid >> 1, half_ = (tid & 1u) * 64u, c = c0 + k;
        __half* dst = ks + k * PD_K11_KS + half_;
        if (c < nmax) {
            const uint32_t item = PD_K11_SINK + c;
            const __half* src = pd_pdl_after(kpool)
                + ((size_t)btr[item >> 4] * 16u + (item & 15u)) * kv_dim + half_;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) pd_k11_cp16(dst + j * 8u, src + j * 8u);
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) *(uint4*)(dst + j * 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    pd_k11_cp_wait();
    __syncthreads();
    const uint32_t t = lane & 3u;
    #pragma unroll
    for (uint32_t rr = 0; rr < 2u; ++rr) {
        const uint32_t ri = warp * 2u + rr, row = g0 + ri;
        if (row >= rows) break;
        const uint32_t n = pd_k11_cand(0u, ps[row], nullptr, 0u, 0u).n;
        #pragma unroll
        for (uint32_t kq = 0; kq < 4u; ++kq) {  // the tile's 64 keys, 16 at a time
            float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (uint32_t kk = 0; kk < PD_K11_HD / 16u; ++kk) {
                uint32_t a[4], b[4];
                pd_k11_ldm4(a, qs + (ri * 16u + (lane & 15u)) * PD_K11_KS + kk * 16u + (lane >> 4) * 8u);
                const uint32_t kr = kq * 16u + (lane & 7u) + ((lane >> 4) << 3);
                pd_k11_ldm4(b, ks + kr * PD_K11_KS + kk * 16u + ((lane >> 3) & 1u) * 8u);
                pd_k11_mma(acc[0], a, b[0], b[1]);
                pd_k11_mma(acc[1], a, b[2], b[3]);
            }
            #pragma unroll
            for (uint32_t nt = 0; nt < 2u; ++nt) {
                float s0 = fmaxf(acc[nt][0], 0.0f) + fmaxf(acc[nt][2], 0.0f);
                float s1 = fmaxf(acc[nt][1], 0.0f) + fmaxf(acc[nt][3], 0.0f);
                #pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                }
                if (lane < 4u) {
                    #pragma unroll
                    for (uint32_t j = 0; j < 2u; ++j) {
                        const uint32_t c = c0 + kq * 16u + nt * 8u + t * 2u + j;
                        if (c < n) out[(size_t)row * out_stride + c] = (j ? s1 : s0) * w;
                    }
                }
            }
        }
    }
    }
}

PD_EXPORT
int pd_kolibri11_index_scores_rows(const void* qr, const void* kpool, const void* pos,
                                   const void* slots, const void* bt, uint32_t bps,
                                   uint32_t kv_dim, float w, void* out, uint32_t out_stride,
                                   uint32_t rows, uint32_t max_c, void* stream) {
    if (rows == 0 || max_c == 0) return 0;
    if (kv_dim < PD_K11_HD || max_c > out_stride) return cudaErrorInvalidValue;
    const uint32_t span = PD_K11_KT * PD_K11_RT;
    const dim3 grid((rows + PD_K11_RG - 1u) / PD_K11_RG, (max_c + span - 1u) / span);
    if (grid.y > 65535u) return cudaErrorInvalidValue;
    const uint32_t smem = (PD_K11_RG * 16u + PD_K11_KT) * PD_K11_KS * 2u;
    PD_DEV_STATIC(bool, attr, false);
    if (!attr) {
        cudaFuncSetAttribute(pd_kolibri11_index_scores_rows_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    pd_pdl_go(pd_kolibri11_index_scores_rows_kernel, grid, 128, smem, (cudaStream_t)stream,
              (const __half*)qr, (const __half*)kpool, (const uint32_t*)pos, (const uint32_t*)slots,
              (const uint32_t*)bt, bps, kv_dim, w, (float*)out, out_stride, rows);
    return pd_launch_status();
}

// ---- the union attention (slots 1022 / 1023): a prompt pass of one slot ----
//
// Neighbouring rows attend to mostly the same keys - their windows nearly
// coincide and their picks overlap (measured on prose: 84% of a row's keys
// are its predecessor's, 79% four rows apart) - while slot 1020 gathers every
// row's keys on its own and runs at the L2's rate. These two take PD_K11_UG
// rows at a time: 1022 merges their key lists into one ascending union (each
// key with a mask of the rows attending it), 1023 attends the group's 48 query
// rows over that union once, each row's scores masked to its own keys. The
// same keys and weights as 1020 a row; the sums run in another order.
#define PD_K11_UG 4u
#define PD_K11_UCAP (PD_K11_UG * (PD_K11_SINK + PD_K11_RECENT + 2048u))

// a row's attended keys in ascending order: its sinks, its picks, its window
__device__ __forceinline__ uint32_t pd_k11_row_key(uint32_t j, uint32_t n_sink, uint32_t n_sel,
                                                   uint32_t r0, const uint32_t* sl) {
    return j < n_sink ? j : j < n_sink + n_sel ? sl[1u + j - n_sink] : r0 + (j - n_sink - n_sel);
}

// slot 1022: the union of each group's rows' keys (rows g * 4 .. g * 4 + 3 of
// one slot; slot 1019's picks), as cache rows ascending in position, into
// urow [groups][PD_K11_UCAP] u32 + umask [groups][PD_K11_UCAP] u8 (bit i =
// the group's row i attends it), the count in ucount [groups]. One warp a
// group: lane i < 4 walks row i's list, each step takes the smallest head.
__global__ void __launch_bounds__(32) pd_kolibri11_union_kernel(
        const uint32_t* pos, const uint32_t* slots, const uint32_t* bt, uint32_t bps,
        const uint32_t* sel, uint32_t sel_stride, uint32_t rows, uint32_t* __restrict__ urow,
        uint8_t* __restrict__ umask, uint32_t* __restrict__ ucount) {
    PD_PDL_ARM();
    const uint32_t g = blockIdx.x, lane = threadIdx.x, row = g * PD_K11_UG + lane;
    const bool mine = lane < PD_K11_UG && row < rows;
    uint32_t n_sink = 0, n_sel = 0, r0 = 0, n = 0;
    const uint32_t* sl = nullptr;
    if (mine) {
        const uint32_t p = pd_pdl_after(pos)[row];
        sl = pd_pdl_after(sel) + (size_t)row * sel_stride;
        r0 = p >= PD_K11_RECENT - 1u ? p - (PD_K11_RECENT - 1u) : 0u;
        n_sink = min(PD_K11_SINK, r0);
        n_sel = sl[0];
        n = n_sink + n_sel + (p - r0 + 1u);
    }
    const uint32_t* btr =
        pd_pdl_after(bt) + (size_t)pd_pdl_after(slots)[g * PD_K11_UG] * bps;
    uint32_t j = 0, head = mine && n ? pd_k11_row_key(0, n_sink, n_sel, r0, sl) : 0xffffffffu;
    uint32_t* ur = urow + (size_t)g * PD_K11_UCAP;
    uint8_t* um = umask + (size_t)g * PD_K11_UCAP;
    uint32_t u = 0;
    for (;;) {
        uint32_t m = head;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) m = min(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (m == 0xffffffffu) break;
        const uint32_t bits = __ballot_sync(0xffffffffu, head == m);
        if (lane == 0) {
            ur[u] = btr[m >> 4] * 16u + (m & 15u);
            um[u] = (uint8_t)bits;
        }
        ++u;
        if (head == m) {
            ++j;
            head = j < n ? pd_k11_row_key(j, n_sink, n_sel, r0, sl) : 0xffffffffu;
        }
    }
    if (lane == 0) ucount[g] = u;
}

// slot 1023: the group's attention over its union - grid (groups, n_kv), 96
// threads: the group's 4 rows' 12 query heads of KV head g are 48 tensor-core
// rows, warp w owning rows 16w .. 16w + 15 (query row i is row i / 12's head
// i % 12); union keys in tiles of 64, each row's scores -inf where its mask
// bit is clear. out [rows][nh][128] f32.
#define PD_K11_UQ (PD_K11_UG * PD_K11_ROUTE)  // 48 query rows
#define PD_K11_UATTN_SMEM ((PD_K11_UQ + 2u * PD_K11_KT) * PD_K11_KS * 2u + PD_K11_KT)
__global__ void __launch_bounds__(96) pd_kolibri11_union_attn_kernel(
        const float* q, const __half* kpool, const __half* vpool, uint32_t kv_dim,
        const uint32_t* urow, const uint8_t* umask, const uint32_t* ucount, uint32_t nh,
        float scale, uint32_t rows, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char pd_k11_usmem[];
    __half* qs = (__half*)pd_k11_usmem;
    __half* ks = qs + PD_K11_UQ * PD_K11_KS;
    __half* vs = ks + PD_K11_KT * PD_K11_KS;
    uint8_t* tm = (uint8_t*)(vs + PD_K11_KT * PD_K11_KS);  // the tile's masks
    PD_PDL_ARM();
    const uint32_t grp = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t row0 = grp * PD_K11_UG;
    const uint32_t nu = pd_pdl_after(ucount)[grp];
    const uint32_t* ur = pd_pdl_after(urow) + (size_t)grp * PD_K11_UCAP;
    const uint8_t* um = pd_pdl_after(umask) + (size_t)grp * PD_K11_UCAP;
    // q: row ri's heads g * 12 .. g * 12 + 11 at tensor-core rows ri * 12 ..
    const float* qb = pd_pdl_after(q);
    for (uint32_t e = tid; e < PD_K11_UQ * PD_K11_HD / 2u; e += 96u) {
        const uint32_t qi = e / (PD_K11_HD / 2u), d = (e % (PD_K11_HD / 2u)) * 2u;
        const uint32_t ri = qi / PD_K11_ROUTE, h = g * PD_K11_ROUTE + qi % PD_K11_ROUTE;
        uint32_t v = 0u;
        if (row0 + ri < rows) {
            const float* qr = qb + ((size_t)(row0 + ri) * nh + h) * PD_K11_HD + d;
            v = pd_k11_h2(qr[0], qr[1]);
        }
        *(uint32_t*)(qs + qi * PD_K11_KS + d) = v;
    }
    const uint32_t t = lane & 3u, gr = lane >> 2;
    // this thread's two query rows (gr, gr + 8 of the warp's 16) and their rows' bits
    const uint32_t qa = warp * 16u + gr, qb8 = qa + 8u;
    const uint32_t bit_a = 1u << (qa / PD_K11_ROUTE), bit_b = 1u << (qb8 / PD_K11_ROUTE);
    float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.0f, 0.0f};
    float o[16][4];
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    for (uint32_t jt = 0; jt < nu; jt += PD_K11_KT) {
        __syncthreads();
        for (uint32_t e = tid; e < PD_K11_KT * 2u; e += 96u) {
            const uint32_t kk = e >> 1, half_ = (e & 1u) * 64u, j = jt + kk;
            __half* dk = ks + kk * PD_K11_KS + half_;
            __half* dv = vs + kk * PD_K11_KS + half_;
            if (j < nu) {
                const size_t off = (size_t)ur[j] * kv_dim + (size_t)g * PD_K11_HD + half_;
                const __half* srck = pd_pdl_after(kpool) + off;
                const __half* srcv = pd_pdl_after(vpool) + off;
                #pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) {
                    pd_k11_cp16(dk + c * 8u, srck + c * 8u);
                    pd_k11_cp16(dv + c * 8u, srcv + c * 8u);
                }
                if (half_ == 0u) tm[kk] = um[j];
            } else {
                #pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) {
                    *(uint4*)(dk + c * 8u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(dv + c * 8u) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (half_ == 0u) tm[kk] = 0u;
            }
        }
        pd_k11_cp_wait();
        __syncthreads();
        // S = q k^T: the warp's 16 query rows against the tile's 64 keys
        float s[8][4];
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        #pragma unroll
        for (uint32_t kk = 0; kk < PD_K11_HD / 16u; ++kk) {
            uint32_t a[4];
            pd_k11_ldm4(a, qs + (warp * 16u + (lane & 15u)) * PD_K11_KS + kk * 16u + (lane >> 4) * 8u);
            #pragma unroll
            for (uint32_t np = 0; np < 4u; ++np) {
                uint32_t b[4];
                const uint32_t kr = np * 16u + (lane & 7u) + ((lane >> 4) << 3);
                pd_k11_ldm4(b, ks + kr * PD_K11_KS + kk * 16u + ((lane >> 3) & 1u) * 8u);
                pd_k11_mma(s[np * 2u], a, b[0], b[1]);
                pd_k11_mma(s[np * 2u + 1u], a, b[2], b[3]);
            }
        }
        float mt[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
            #pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t kk = nt * 8u + t * 2u + (e & 1u);
                const uint32_t bit = e < 2u ? bit_a : bit_b;
                s[nt][e] = (tm[kk] & bit) ? s[nt][e] * scale : -INFINITY;
                mt[e >> 1] = fmaxf(mt[e >> 1], s[nt][e]);
            }
        }
        float corr[2];
        #pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
            const float mn = fmaxf(m_r[r], mt[r]);
            corr[r] = mn == -INFINITY ? 1.0f : __expf(m_r[r] - mn);
            m_r[r] = mn;
        }
        float ls[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
            #pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t r = e >> 1;
                const float pe = m_r[r] == -INFINITY ? 0.0f : __expf(s[nt][e] - m_r[r]);
                s[nt][e] = pe;
                ls[r] += pe;
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 1);
            ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 2);
            l_r[r] = l_r[r] * corr[r] + ls[r];
        }
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
            o[dt][0] *= corr[0];
            o[dt][1] *= corr[0];
            o[dt][2] *= corr[1];
            o[dt][3] *= corr[1];
        }
        // O += P v over the tile's 4 groups of 16 keys
        #pragma unroll
        for (uint32_t kq = 0; kq < 4u; ++kq) {
            const uint32_t pa[4] = {pd_k11_h2(s[2u * kq][0], s[2u * kq][1]),
                                    pd_k11_h2(s[2u * kq][2], s[2u * kq][3]),
                                    pd_k11_h2(s[2u * kq + 1u][0], s[2u * kq + 1u][1]),
                                    pd_k11_h2(s[2u * kq + 1u][2], s[2u * kq + 1u][3])};
            #pragma unroll
            for (uint32_t dt = 0; dt < 16u; dt += 2u) {
                uint32_t b[4];
                const uint32_t vr = kq * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
                pd_k11_ldm4t(b, vs + vr * PD_K11_KS + dt * 8u + (lane >> 4) * 8u);
                pd_k11_mma(o[dt], pa, b[0], b[1]);
                pd_k11_mma(o[dt + 1u], pa, b[2], b[3]);
            }
        }
    }
    // each query row's output; rows past the pass write nothing
    #pragma unroll
    for (uint32_t r = 0; r < 2u; ++r) {
        const uint32_t qi = r == 0u ? qa : qb8;
        const uint32_t ri = qi / PD_K11_ROUTE, h = g * PD_K11_ROUTE + qi % PD_K11_ROUTE;
        if (row0 + ri >= rows) continue;
        float* orow = out + ((size_t)(row0 + ri) * nh + h) * PD_K11_HD;
        const float inv = 1.0f / l_r[r];
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
            const uint32_t d = dt * 8u + t * 2u;
            orow[d] = o[dt][r * 2u] * inv;
            orow[d + 1u] = o[dt][r * 2u + 1u] * inv;
        }
    }
}

PD_EXPORT
int pd_kolibri11_union(const void* pos, const void* slots, const void* bt, uint32_t bps,
                       const void* sel, uint32_t sel_stride, uint32_t rows, void* urow,
                       void* umask, void* ucount, void* stream) {
    if (rows == 0) return 0;
    if (sel_stride > 2049u) return cudaErrorInvalidValue;
    pd_pdl_go(pd_kolibri11_union_kernel, dim3((rows + PD_K11_UG - 1u) / PD_K11_UG), 32, 0u,
              (cudaStream_t)stream, (const uint32_t*)pos, (const uint32_t*)slots,
              (const uint32_t*)bt, bps, (const uint32_t*)sel, sel_stride, rows, (uint32_t*)urow,
              (uint8_t*)umask, (uint32_t*)ucount);
    return pd_launch_status();
}

PD_EXPORT
int pd_kolibri11_union_attn(const void* q, const void* kpool, const void* vpool, uint32_t kv_dim,
                            const void* urow, const void* umask, const void* ucount, uint32_t nh,
                            uint32_t n_kv, float scale, uint32_t rows, void* out, void* stream) {
    if (rows == 0) return 0;
    if (nh != n_kv * PD_K11_ROUTE || kv_dim != n_kv * PD_K11_HD) return cudaErrorInvalidValue;
    PD_DEV_STATIC(bool, attr, false);
    if (!attr) {
        cudaFuncSetAttribute(pd_kolibri11_union_attn_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, PD_K11_UATTN_SMEM);
        attr = true;
    }
    pd_pdl_go(pd_kolibri11_union_attn_kernel, dim3((rows + PD_K11_UG - 1u) / PD_K11_UG, n_kv), 96,
              PD_K11_UATTN_SMEM, (cudaStream_t)stream, (const float*)q, (const __half*)kpool,
              (const __half*)vpool, kv_dim, (const uint32_t*)urow, (const uint8_t*)umask,
              (const uint32_t*)ucount, nh, scale, rows, (float*)out);
    return pd_launch_status();
}
