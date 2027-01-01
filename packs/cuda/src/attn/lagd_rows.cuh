// attn/lagd_rows.cuh - lagd for a spec verify chunk: R rows of ONE slot in a
// CTA, every KV tile staged once for all of them. Textually-included segment of
// the single pack translation unit, after attn/lagd.cuh (pd_lagd_cvt2, the
// class and the RR raw ring this copies) and attn/decode.cuh (pd_attn_cpa*,
// pd_ldm_x4, pd_fa_mma16); its launcher is the export at the end (slot 1113).
//
// Why. A DFlash verify round is k1 = 16 rows a slot, each a query of the same
// slot's KV at consecutive positions. lagd serves them as 16 independent rows:
// every row stages the slot's KV tiles again, and a row's tile is a serial
// chain - 4 score warps, a barrier, the fold, a barrier, the PV mma, a barrier
// - with half the CTA idle through the first two. GB10, Muse's 8 slots x 16
// rows at 2K context: ncu stalls barrier 3.7, wait 2.6, scoreboards 3.1 per
// issue, 0.31 instructions issued a scheduler, L2 throughput 18% - latency,
// not bytes. Here a CTA holds R rows of a slot over 4R warps: each tile is
// staged and expanded once, the score and fold phases run all R rows at once
// (4 warps a row), the PV phase gives each row 4 warps of 32 dims, and a tile
// costs three barriers for R rows instead of three a row.
//
// Class. Each row is lagd's arithmetic - the two f16 q planes, the three f16
// P planes, the same mma per tile, the same fold - over a different partition:
// the split ranges and tiles align to the group's union of positions (each
// row masks what lies outside its own window and causal bound), where lagd
// splits each row's own range. So the per-tile sums regroup: the class is
// lagd's, the bits are not. A row that has not met a live key yet keeps its
// running max at -inf; its correction is then 1, not exp(-inf - -inf).
//
// Shapes: hd 128, G 9..16 (the WIDE fragment halves), fp8 paged pools, rows in
// slot-major k1-chunks with k1 % R == 0 (a group never straddles two slots).

#define PD_LAGDR_SMEM(R) \
    ((R) * 2u * 16u * 136u * 2u + (R) * 3u * 16u * 40u * 2u + 2u * 32u * 136u * 2u + \
     2u * 2u * 32u * 128u)

template <uint32_t R>
__global__ void __launch_bounds__(R * 128u, 1) pd_attn_verify_lagd_kernel(
    const float* __restrict__ q, const __nv_fp8_e4m3* __restrict__ kc,
    const __nv_fp8_e4m3* __restrict__ vc, float* __restrict__ out_o,
    float* __restrict__ out_ml, const unsigned int* __restrict__ positions,
    const unsigned int* __restrict__ slots, const uint32_t* __restrict__ block_tables,
    uint32_t blocks_per_slot, uint32_t n_heads, uint32_t n_kv_heads, uint32_t kv_dim,
    uint32_t swa_window, uint32_t n_splits, uint32_t rows, float scale) {
#if PD_FA_OK
    constexpr uint32_t HD = 128u, TILE = 32u, NXQ = 2u, NXP = 3u, NSW = TILE / 8u;
    constexpr uint32_t row_e = HD + 8u, w_s = TILE + 8u;
    const uint32_t kvh = blockIdx.x, grp = blockIdx.y, sp = blockIdx.z;
    const uint32_t d = threadIdx.x, nth = blockDim.x;
    const uint32_t warp = d >> 5, lane = d & 31u;
    const uint32_t G = n_heads / n_kv_heads;
    const uint32_t r_w = warp / 4u;    // this warp's row in every phase
    const uint32_t q_w = warp % 4u;    // its score column block / its PV dim quarter

    extern __shared__ __align__(16) unsigned char lagdr_sm[];
    __half* s_qh = (__half*)lagdr_sm;                          // [R][NXQ][16][row_e]
    __half* s_wh = s_qh + (size_t)R * NXQ * 16u * row_e;       // [R][NXP][16][w_s]
    __half* s_kv = s_wh + (size_t)R * NXP * 16u * w_s;         // [K,V][TILE][row_e]
    unsigned char* s_raw = (unsigned char*)(s_kv + (size_t)2u * TILE * row_e);   // [2][K,V][TILE][HD]
    __shared__ float s_m[R][16], s_l[R][16], s_corr[R][16];
    __shared__ float s_pmax[R][NSW][16], s_psum[R][NSW][16];
    __shared__ uint32_t s_pos[R], s_first[R];

    const uint32_t b0 = grp * R;
    const uint32_t slot = slots ? slots[b0] : b0;
    if (d < R) {
        const uint32_t p = positions[b0 + d];
        s_pos[d] = p;
        s_first[d] = (swa_window > 0 && p + 1u > swa_window) ? p + 1u - swa_window : 0u;
    }
    __syncthreads();
    // the group's union [first_u, end_u), split into n_splits chunks
    uint32_t first_u = s_first[0], end_u = s_pos[0] + 1u;
    #pragma unroll
    for (uint32_t r = 1; r < R; ++r) {
        first_u = s_first[r] < first_u ? s_first[r] : first_u;
        end_u = s_pos[r] + 1u > end_u ? s_pos[r] + 1u : end_u;
    }
    const uint32_t n_u = end_u - first_u;
    const uint32_t chunk = (n_u + n_splits - 1u) / n_splits;
    const uint32_t lo = sp * chunk;
    const uint32_t hi = lo + chunk < n_u ? lo + chunk : n_u;
    const uint32_t* bt = block_tables + (size_t)slot * blocks_per_slot;

    // q planes per row: f16(q) and the exact residual q - f16(q)
    for (uint32_t i = d; i < R * 16u * row_e; i += nth) {
        const uint32_t r = i / (16u * row_e), rem = i % (16u * row_e);
        const uint32_t hh = rem / row_e, c = rem % row_e;
        const float v = (hh < G && c < HD)
            ? q[((size_t)(b0 + r) * n_heads + kvh * G + hh) * HD + c] : 0.0f;
        const __half h = __float2half(v);
        __half* qp = s_qh + (size_t)r * NXQ * 16u * row_e;
        qp[(size_t)hh * row_e + c] = h;
        qp[(size_t)16u * row_e + (size_t)hh * row_e + c] = __float2half(v - __half2float(h));
    }
    for (uint32_t i = d; i < R * NXP * 16u * w_s; i += nth) s_wh[i] = __half(0.f);
    if (d < R * 16u) { (&s_m[0][0])[d] = -INFINITY; (&s_l[0][0])[d] = 0.0f; }

    // PV o-frags: the warp's 32 dims of its row as four n8 subtiles
    float o_acc[4][4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i)
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) o_acc[i][j] = 0.0f;

    constexpr uint32_t lines = HD >> 4;   // 16-byte raw lines a row
    auto stage_raw = [&](uint32_t rs, uint32_t t0) {
        const uint32_t n_t = hi - t0 < TILE ? hi - t0 : TILE;
        unsigned char* rb = s_raw + (size_t)rs * 2u * TILE * HD;
        for (uint32_t i = d; i < 2u * TILE * lines; i += nth) {
            const uint32_t kvsel = i / (TILE * lines);
            const uint32_t j = i - kvsel * TILE * lines;
            const uint32_t p = j / lines, l = j - p * lines;
            unsigned char* dst = rb + ((size_t)kvsel * TILE + p) * HD + l * 16u;
            if (p < n_t) {
                const uint32_t gpos = first_u + t0 + p;
                const __nv_fp8_e4m3* src = (kvsel ? vc : kc)
                    + (size_t)bt[gpos >> 4] * 16u * kv_dim
                    + (size_t)(gpos & 15u) * kv_dim + (size_t)kvh * HD;
                pd_attn_cpa16(dst, (const char*)src + l * 16u);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        pd_attn_cpa_commit();
    };
    auto expand = [&](uint32_t rs) {
        const unsigned char* rb = s_raw + (size_t)rs * 2u * TILE * HD;
        for (uint32_t c = d; c < 2u * TILE * lines; c += nth) {
            const uint32_t kvsel = c / (TILE * lines);
            const uint32_t rem = c - kvsel * TILE * lines;
            const uint32_t p = rem / lines, j = rem - p * lines;
            const uint4 rw = *(const uint4*)(rb + ((size_t)kvsel * TILE + p) * HD + j * 16u);
            uint4 e0, e1;
            e0.x = pd_lagd_cvt2((unsigned short)rw.x);
            e0.y = pd_lagd_cvt2((unsigned short)(rw.x >> 16));
            e0.z = pd_lagd_cvt2((unsigned short)rw.y);
            e0.w = pd_lagd_cvt2((unsigned short)(rw.y >> 16));
            e1.x = pd_lagd_cvt2((unsigned short)rw.z);
            e1.y = pd_lagd_cvt2((unsigned short)(rw.z >> 16));
            e1.z = pd_lagd_cvt2((unsigned short)rw.w);
            e1.w = pd_lagd_cvt2((unsigned short)(rw.w >> 16));
            __half* wb = s_kv + ((size_t)kvsel * TILE + p) * row_e + (size_t)j * 16u;
            *(uint4*)wb = e0;
            *(uint4*)(wb + 8u) = e1;
        }
    };

    __syncthreads();
    if (lo < hi) stage_raw(0u, lo);
    if (lo + TILE < hi) stage_raw(1u, lo + TILE);
    uint32_t bf = 0;
    const __half* kbuf = s_kv;
    const __half* vbuf = s_kv + (size_t)TILE * row_e;
    const __half* qrow = s_qh + (size_t)r_w * NXQ * 16u * row_e;
    __half* wrow = s_wh + (size_t)r_w * NXP * 16u * w_s;
    const uint32_t pos_w = s_pos[r_w], first_w = s_first[r_w];
    for (uint32_t t0 = lo; t0 < hi; t0 += TILE, bf ^= 1u) {
        const uint32_t n_t = hi - t0 < TILE ? hi - t0 : TILE;
        if (t0 + TILE < hi) pd_attn_cpa_wait1(); else pd_attn_cpa_wait0();
        __syncthreads();   // the raw tile landed; the pane's last readers are done
        expand(bf);
        __syncthreads();
        if (t0 + 2u * TILE < hi) stage_raw(bf, t0 + 2u * TILE);

        // scores: warp (row r_w, columns [q_w * 8, +8)), both fragment halves
        float dfr[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t p0 = q_w * 8u;
        #pragma unroll
        for (uint32_t kk = 0; kk < HD; kk += 16u) {
            uint32_t af[4], ar[4], bfr[2];
            const __half* ap = qrow + (size_t)(lane & 15u) * row_e + kk + ((lane >> 4) ? 8u : 0u);
            pd_ldm_x4(af, (const unsigned char*)ap);
            pd_ldm_x4(ar, (const unsigned char*)(ap + (size_t)16u * row_e));
            const uint32_t kr = p0 + (lane & 7u);
            const __half* bp = kbuf + (size_t)kr * row_e + kk + (((lane >> 3) & 1u) ? 8u : 0u);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(bfr[0]), "=r"(bfr[1])
                         : "r"((unsigned)__cvta_generic_to_shared(bp)));
            pd_fa_mma16(dfr, af[0], af[1], af[2], af[3], bfr[0], bfr[1]);
            pd_fa_mma16(dfr, ar[0], ar[1], ar[2], ar[3], bfr[0], bfr[1]);
        }
        // the row's own window and causal bound, the tile's tail
        #pragma unroll
        for (uint32_t half = 0; half < 2u; ++half)
            #pragma unroll
            for (uint32_t cc = 0; cc < 2u; ++cc) {
                const uint32_t pp = p0 + 2u * (lane & 3u) + cc;
                const uint32_t ab = first_u + t0 + pp;
                dfr[half * 2u + cc] = (pp < n_t && ab >= first_w && ab <= pos_w)
                    ? dfr[half * 2u + cc] * scale : -INFINITY;
            }
        const uint32_t rr = lane >> 2;
        float pm = fmaxf(dfr[0], dfr[1]), pm1 = fmaxf(dfr[2], dfr[3]);
        #pragma unroll
        for (uint32_t off = 1; off <= 2; off <<= 1) {
            pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, off));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, off));
        }
        if ((lane & 3u) == 0) {
            if (rr < G) s_pmax[r_w][q_w][rr] = pm;
            if (8u + rr < G) s_pmax[r_w][q_w][8u + rr] = pm1;
        }
        __syncthreads();
        // fold + weights (lagd's, per row; -inf-safe correction)
        {
            auto fold_row = [&](uint32_t hrow, float d0, float d1, float& mnew, float& corr,
                                float& w0, float& w1) {
                float m = s_m[r_w][hrow];
                #pragma unroll
                for (uint32_t sw = 0; sw < NSW; ++sw) m = fmaxf(m, s_pmax[r_w][sw][hrow]);
                mnew = m;
                corr = m > -INFINITY ? __expf(s_m[r_w][hrow] - m) : 1.0f;
                w0 = d0 > -INFINITY ? __expf(d0 - m) : 0.f;
                w1 = d1 > -INFINITY ? __expf(d1 - m) : 0.f;
                const uint32_t pp = p0 + 2u * (lane & 3u);
                const __half h0 = __float2half(w0), h1 = __float2half(w1);
                *(__half2*)(wrow + (size_t)hrow * w_s + pp) = __halves2half2(h0, h1);
                const float e0 = w0 - __half2float(h0), e1 = w1 - __half2float(h1);
                const __half m0 = __float2half(e0), m1 = __float2half(e1);
                *(__half2*)(wrow + (size_t)16u * w_s + (size_t)hrow * w_s + pp) =
                    __halves2half2(m0, m1);
                *(__half2*)(wrow + (size_t)32u * w_s + (size_t)hrow * w_s + pp) =
                    __halves2half2(__float2half(e0 - __half2float(m0)),
                                   __float2half(e1 - __half2float(m1)));
            };
            float mnew = 0.f, corr = 1.f, w0 = 0.f, w1 = 0.f;
            if (rr < G) fold_row(rr, dfr[0], dfr[1], mnew, corr, w0, w1);
            float mnew1 = 0.f, corr1 = 1.f, w2 = 0.f, w3 = 0.f;
            if (8u + rr < G) fold_row(8u + rr, dfr[2], dfr[3], mnew1, corr1, w2, w3);
            float ps = w0 + w1, ps1 = w2 + w3;
            #pragma unroll
            for (uint32_t off = 1; off <= 2; off <<= 1) {
                ps += __shfl_xor_sync(0xffffffffu, ps, off);
                ps1 += __shfl_xor_sync(0xffffffffu, ps1, off);
            }
            if ((lane & 3u) == 0) {
                if (rr < G) {
                    s_psum[r_w][q_w][rr] = ps;
                    if (q_w == 0u) { s_corr[r_w][rr] = corr; s_m[r_w][rr] = mnew; }
                }
                if (8u + rr < G) {
                    s_psum[r_w][q_w][8u + rr] = ps1;
                    if (q_w == 0u) { s_corr[r_w][8u + rr] = corr1; s_m[r_w][8u + rr] = mnew1; }
                }
            }
        }
        __syncthreads();
        // o update: warp (row r_w, dims [q_w * 32, +32)); A = the row's P planes,
        // B = V rows transposed
        {
            const uint32_t n_base_w = q_w * 32u;
            const float c0 = rr < G ? s_corr[r_w][rr] : 1.0f;
            const float c1 = 8u + rr < G ? s_corr[r_w][8u + rr] : 1.0f;
            #pragma unroll
            for (uint32_t sub = 0; sub < 4u; ++sub) {
                o_acc[sub][0] *= c0; o_acc[sub][1] *= c0;
                o_acc[sub][2] *= c1; o_acc[sub][3] *= c1;
            }
            #pragma unroll
            for (uint32_t kk = 0; kk < TILE; kk += 16u) {
                uint32_t af[NXP][4];
                #pragma unroll
                for (uint32_t x = 0; x < NXP; ++x) {
                    const __half* ap = wrow + (size_t)x * 16u * w_s + (size_t)(lane & 15u) * w_s
                                     + kk + ((lane >> 4) ? 8u : 0u);
                    pd_ldm_x4(af[x], (const unsigned char*)ap);
                }
                #pragma unroll
                for (uint32_t sub = 0; sub < 4u; ++sub) {
                    uint32_t bfr[2];
                    const uint32_t vr = kk + (lane & 15u);
                    const __half* bp = vbuf + (size_t)vr * row_e + n_base_w + sub * 8u;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(bfr[0]), "=r"(bfr[1])
                                 : "r"((unsigned)__cvta_generic_to_shared(bp)));
                    #pragma unroll
                    for (uint32_t x = 0; x < NXP; ++x)
                        pd_fa_mma16(o_acc[sub], af[x][0], af[x][1], af[x][2], af[x][3], bfr[0], bfr[1]);
                }
            }
        }
        if (d < R * 16u) {
            const uint32_t r = d / 16u, hh = d % 16u;
            if (hh < G) {
                float ws = 0.0f;
                #pragma unroll
                for (uint32_t sw = 0; sw < NSW; ++sw) ws += s_psum[r][sw][hh];
                s_l[r][hh] = s_l[r][hh] * s_corr[r][hh] + ws;
            }
        }
        // the next tile's expand rewrites the pane: the top barrier orders it
    }
    __syncthreads();
    // partials in the production combine layout: [head][row][split][hd]
    {
        const uint32_t n_base_w = q_w * 32u, rr = lane >> 2, b = b0 + r_w;
        #pragma unroll
        for (uint32_t h2 = 0; h2 < 2u; ++h2) {
            const uint32_t hh = h2 * 8u + rr;
            if (hh >= G) continue;
            const size_t pidx = ((size_t)(kvh * G + hh) * rows + b) * n_splits + sp;
            #pragma unroll
            for (uint32_t sub = 0; sub < 4u; ++sub) {
                float* dst = out_o + pidx * HD + n_base_w + sub * 8u + 2u * (lane & 3u);
                dst[0] = o_acc[sub][2u * h2];
                dst[1] = o_acc[sub][2u * h2 + 1u];
            }
        }
    }
    if (d < R * 16u) {
        const uint32_t r = d / 16u, hh = d % 16u;
        if (hh < G) {
            const size_t pidx = ((size_t)(kvh * G + hh) * rows + b0 + r) * n_splits + sp;
            out_ml[pidx * 2 + 0] = s_m[r][hh];
            out_ml[pidx * 2 + 1] = s_l[r][hh];
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)out_o; (void)out_ml; (void)positions; (void)slots;
    (void)block_tables; (void)blocks_per_slot; (void)n_heads; (void)n_kv_heads; (void)kv_dim;
    (void)swa_window; (void)n_splits; (void)rows; (void)scale;
#endif
}

// Slot 1113: the verify partials of `rows` spec rows (slot-major k1-chunks)
// over fp8 paged pools - R = 4 rows of a slot a CTA - into lagd's partial
// layout for pd_attn_decode_batch_combine. -2 off its shapes (hd 128, G 9..16,
// fp8, k1 % 4, rows % k1): the caller keeps the per-row partial.
// Kill PADDOCK_NO_VERIFY_LAGDR.
PD_EXPORT
int pd_attn_verify_rows_paged(const void* q, const void* pool_k, const void* pool_v,
                              void* out_o, void* out_ml, const void* positions,
                              const void* slots, const void* block_tables,
                              uint32_t blocks_per_slot, uint32_t n_heads, uint32_t n_kv_heads,
                              uint32_t head_dim, uint32_t kv_dim, uint32_t swa_window,
                              uint32_t n_splits, uint32_t rows, uint32_t k1, float scale,
                              uint32_t kv_dtype, void* stream) {
    PD_DEV_STATIC(int, off, -1);
    if (off < 0) off = pd_env("PADDOCK_NO_VERIFY_LAGDR") ? 1 : 0;
    constexpr uint32_t R = 4u;
    const uint32_t G = n_kv_heads ? n_heads / n_kv_heads : 0u;
    // under 4 slots the per-row grid's extra CTAs win (GB10, Muse, us per-row
    // -> 4 rows: 1 slot SWA 2K 46.8 -> 55.4; 4 slots 161 -> 139 at 2K, 48.7 ->
    // 55.3 at 300 tokens; 8 slots 304 -> 244, global 32K 4560 -> 3386)
    if (off || head_dim != 128u || kv_dtype != PD_KV_FP8_E4M3 || G < 9u || G > 16u ||
        n_heads != n_kv_heads * G || k1 == 0u || (k1 % R) != 0u || rows < 64u ||
        (rows % k1) != 0u || n_splits == 0u)
        return -2;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(pd_attn_verify_lagd_kernel<R>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_LAGDR_SMEM(R));
        set = true;
    }
    dim3 grid(n_kv_heads, rows / R, n_splits);
    pd_attn_verify_lagd_kernel<R><<<grid, R * 128u, PD_LAGDR_SMEM(R), (cudaStream_t)stream>>>(
        (const float*)q, (const __nv_fp8_e4m3*)pool_k, (const __nv_fp8_e4m3*)pool_v,
        (float*)out_o, (float*)out_ml, (const unsigned int*)positions,
        (const unsigned int*)slots, (const uint32_t*)block_tables, blocks_per_slot, n_heads,
        n_kv_heads, kv_dim, swa_window, n_splits, rows, scale);
    return pd_launch_status();
}
