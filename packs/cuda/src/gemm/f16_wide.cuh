#pragma once
// gemm/f16_wide.cuh - the f16 ring's math on a 128 x 256 tile fed by TMA, for
// GB10 (cc 12.1). Needs f16_dense.cuh (pd_f16_mma, pd_f16_land, PdF16Qkv,
// pd_f16_blk_gb10) and tma_desc.cuh (pd_tmap_encode); included at the end of
// f16_dense.cuh, whose pd_f16_mma_blocked forward-declares pd_f16_wide and
// tries it first.
//
// Why a second tile. A 128 x 128 tile pulls 64 B of L2 -> SM traffic a
// m16n8k16, which at the ring's ~80 TF/s is the L2's whole class (~1.2-1.3
// TB/s on this die); 128 x 256 pulls 48 B. In the cp.async family a big tile
// was consumer-bound at one block an SM (one CTA barrier a K-step drains all
// eight warps' mma pipes), so this tile keeps no CTA barrier in its K loop:
//
// - two 48 KB stages of K 64 (a weight box 128 B x 128 rows and an
//   activation box 128 B x 256 rows, both SWIZZLE_128B - chunk c of row r at
//   c ^ (r & 7), conflict-free for ldmatrix), each with a full mbarrier (the
//   boxes' transaction bytes) and an empty one (eight warp arrivals);
// - the producer folded into warp 0 (one producer warp beside eight would
//   cap every thread at 168 registers): before step j it waits for step
//   j - 1's slot to empty and issues step j + 1 into it;
// - each warp crosses the proxy fence before releasing a slot it read
//   through ldmatrix (the async-proxy refill needs it - probed, not a timing
//   fix);
// - eight warps of 64 x 64, the ring's fragment maps and per-output k walk
//   (k16 steps in order, one mma chain), so every output is the ring's bits;
//   the landing is the ring's own (pd_f16_land).
//
// Measured (GB10, sustained rounds, L2-cold weights, bits equal to the ring
// at every shape): main loop alone 107-112 TF/s at K 1536 and 96 at K 8960.
// Muse tower at 8064 rows, ring -> wide: up + bias + erf-GELU halves 2745 ->
// 2608 us, down onto the f32 residual 3242 -> 2972, plain halves q|k|v 1429
// -> 1280; the W4A16 route (bf16, scaled f32): 6656 -> 4096 at 8192 rows
// 5417 -> 4789, 4096 -> 6656 at 2048 rows 1528 -> 1351. The landing is not
// overlapped with math at one block an SM - an f32 plane at K 1536 is
// DRAM-write bound and the ring's two blocks an SM hide that better, so f32
// landings take this tile only from K 4096.

#if defined(PD_BS_HOST) || defined(PD_TC5_HOST)
#define PD_F16_WIDE_HOST 1
#endif

#ifndef PD_F16_WIDE_RES_PF
#define PD_F16_WIDE_RES_PF 2u   // K-64 steps before the loop's end (the ring's 4 x K 32)
#endif

__device__ __forceinline__ void pd_f16w_wait(uint32_t mb, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n PD_F16W_WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra PD_F16W_WAIT;\n}\n" ::"r"(mb), "r"(parity) : "memory");
}

// byte offset of 16-byte chunk (kk / 8) of row r in a SWIZZLE_128B box of 128 B rows
__device__ __forceinline__ uint32_t pd_f16w_sw(uint32_t r, uint32_t kk) {
    return r * 128u + ((((kk >> 3) ^ r) & 7u) << 4);
}

template <bool H16, uint32_t EPI, bool BF>
__global__ void __launch_bounds__(256, 1) pd_f16_wide_kernel(
        const __grid_constant__ PdTmap amap, const __grid_constant__ PdTmap bmap,
        float* __restrict__ Y, float beta, uint32_t K, uint32_t M, uint32_t N, uint32_t gm,
        const float* __restrict__ bias, PdF16Qkv qv) {
#if PD_MMA_OK && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr uint32_t BM = 128u, BN = 256u, KT = 64u, ST = 2u, RG = 4u, CG = 8u, WR = 2u;
    constexpr uint32_t GM = 8u;   // raster: groups of GM row tiles, columns inside a group
    constexpr uint32_t AB = BM * KT * 2u, SB = (BM + BN) * KT * 2u;
    extern __shared__ __align__(1024) unsigned char pd_f16w_dyn[];
    __shared__ alignas(8) unsigned long long full[ST], empty[ST];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t wr = (warp % WR) * 64u, wc = (warp / WR) * 64u;
    // a wave covers a compact block: GM row tiles x every column tile of the
    // group, the row tiles fastest - scheduling only, never the k walk
    const uint32_t gn = (N + BN - 1u) / BN;
    const uint32_t grp = blockIdx.x / (GM * gn), in = blockIdx.x % (GM * gn);
    const uint32_t g0 = grp * GM, gsz = min(GM, gm - g0);
    const uint32_t row_base = (g0 + in % gsz) * BM, col_base = (in / gsz) * BN;
    auto sa = [](const void* p) { return (uint32_t)__cvta_generic_to_shared(p); };
    if (tid < ST) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&full[tid])));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 8;" ::"r"(sa(&empty[tid])));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    const uint32_t nk = K / KT;
    auto issue = [&](uint32_t j) {
        const uint32_t s = j % ST, mb = sa(&full[s]);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "r"(SB));
        const uint32_t da = sa(pd_f16w_dyn + s * SB), db = da + AB;
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];" ::"r"(da), "l"(&amap),
                     "r"((int)(j * KT * 2u)), "r"((int)row_base), "r"(mb) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];" ::"r"(db), "l"(&bmap),
                     "r"((int)(j * KT * 2u)), "r"((int)col_base), "r"(mb) : "memory");
    };
    if (tid == 0u)
        for (uint32_t j = 0; j < ST && j < nk; ++j) issue(j);

    // the ring's ldmatrix lane maps (A x4 a 16 x 16 tile, B x4 two column groups)
    const uint32_t l7 = lane & 7u;
    const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + l7, a_kof = (lane & 16u) ? 8u : 0u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u, bx_col = ((lane >> 4) & 1u) * 8u + l7;
    auto frags = [&](uint32_t s_a, uint32_t s_b, uint32_t ko, uint32_t (&a)[RG][4],
                     uint32_t (&b)[CG][2]) {
        #pragma unroll
        for (uint32_t rg = 0; rg < RG; ++rg) {
            const uint32_t addr = s_a + pd_f16w_sw(wr + rg * 16u + a_roff, ko + a_kof);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[rg][0]), "=r"(a[rg][1]), "=r"(a[rg][2]), "=r"(a[rg][3])
                         : "r"(addr));
        }
        #pragma unroll
        for (uint32_t cg = 0; cg < CG; cg += 2u) {
            const uint32_t addr = s_b + pd_f16w_sw(wc + cg * 8u + bx_col, ko + b_kof);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[cg][0]), "=r"(b[cg][1]), "=r"(b[cg + 1u][0]), "=r"(b[cg + 1u][1])
                         : "r"(addr));
        }
    };
    // BIAS_RES: ask the tile's residual lines into L2 a few steps before the
    // end, as the ring does (the landing reads them right after the last mma)
    const uint32_t res_at = nk > PD_F16_WIDE_RES_PF ? nk - PD_F16_WIDE_RES_PF : 0u;

    float acc[RG][CG][4] = {};
    for (uint32_t j = 0; j < nk; ++j) {
        const uint32_t s = j % ST;
        if (warp == 0u && j >= 1u && j - 1u + ST < nk) {
            if (lane == 0u) {
                pd_f16w_wait(sa(&empty[(j - 1u) % ST]), ((j - 1u) / ST) & 1u);
                issue(j - 1u + ST);
            }
            __syncwarp();
        }
        if constexpr (EPI == PD_F16_EPI_BIAS_RES) {
            if (j == res_at) {
                #pragma unroll
                for (uint32_t i = tid; i < BN * 4u; i += 256u) {
                    const uint32_t n = col_base + i / 4u, m = row_base + (i % 4u) * 32u;
                    if (n < N && m < M)
                        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(Y + (size_t)n * M + m));
                }
            }
        }
        pd_f16w_wait(sa(&full[s]), (j / ST) & 1u);
        const uint32_t s_a = sa(pd_f16w_dyn + s * SB), s_b = s_a + AB;
        uint32_t a[2][RG][4], b[2][CG][2];
        frags(s_a, s_b, 0u, a[0], b[0]);
        #pragma unroll
        for (uint32_t sk = 0; sk < KT / 16u; ++sk) {
            if (sk + 1u < KT / 16u)
                frags(s_a, s_b, (sk + 1u) * 16u, a[(sk + 1u) & 1u], b[(sk + 1u) & 1u]);
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                #pragma unroll
                for (uint32_t cg = 0; cg < CG; ++cg)
                    pd_f16_mma<BF>(acc[rg][cg], a[sk & 1u][rg], b[sk & 1u][cg]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0u)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(&empty[s])) : "memory");
    }
    pd_f16_land<RG, CG, false, H16, EPI>(acc, Y, nullptr, beta, M, N, bias, qv, row_base, col_base,
                                         wr, wc, g, t);
#else
    (void)Y; (void)beta; (void)K; (void)M; (void)N; (void)gm; (void)bias; (void)qv;
#endif
}

#ifdef PD_F16_WIDE_HOST
// a [rows][K] half plane as 128 B x box_rows boxes, SWIZZLE_128B (rows past
// the plane read as zeros: the tails' outputs are never stored)
static bool pd_f16_wide_map(CUtensorMap* m, const void* base, uint64_t K, uint64_t rows,
                            uint32_t box_rows) {
    pd_tmap_encode_fn enc = pd_tmap_encode();
    if (!enc || ((uintptr_t)base & 15u)) return false;
    const cuuint64_t gdim[2] = {K * 2u, rows};
    const cuuint64_t gstride[1] = {K * 2u};
    const cuuint32_t box[2] = {128u, box_rows};
    const cuuint32_t es[2] = {1u, 1u};
    return enc(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, (void*)base, gdim, gstride, box, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
#endif

// The wide tile's election and launch; -1 = not taken (the caller keeps its
// own tile). GB10 only (measured there), K % 64 == 0 (no K tail: a zero k16
// step past the ring's last one could turn a -0 sum into +0), at least one
// block an SM, f32 landings only from K 4096 (see above), and only the
// landings measured cheap: the plain ones, erf-GELU, the residual add and the
// scaled one. A per-element-heavy landing (the 2D-rope q|k|v: 1564 -> 1769
// us on this tile) stalls the tensor pipe for its whole length at one block
// an SM, where the ring's second block keeps computing.
template <uint32_t EPI>
constexpr bool pd_f16_wide_epi() {
    return EPI == PD_F16_EPI_NONE || EPI == PD_F16_EPI_GELU || EPI == PD_F16_EPI_BIAS_RES ||
           EPI == PD_F16_EPI_SCALE;
}

template <bool H16, uint32_t EPI, bool BF>
static int pd_f16_wide(const __half* w, const __half* x, void* y, float beta, unsigned K,
                       unsigned M, unsigned N, cudaStream_t st, const float* bias, PdF16Qkv qv) {
    if constexpr (!pd_f16_wide_epi<EPI>()) {
        (void)w; (void)x; (void)y; (void)beta; (void)K; (void)M; (void)N; (void)st; (void)bias;
        (void)qv;
        return -1;
    } else {
#ifndef PD_F16_WIDE_HOST
    (void)w; (void)x; (void)y; (void)beta; (void)K; (void)M; (void)N; (void)st; (void)bias;
    (void)qv;
    return -1;
#else
    static const int nsm = [] {
        if (!pd_f16_blk_gb10() || pd_env("PADDOCK_NO_F16_WIDE") != nullptr) return 0;
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n;
    }();
    if (nsm <= 0 || K == 0u || (K & 63u) != 0u || (!H16 && K < 4096u)) return -1;
    const uint32_t gm = (M + 127u) / 128u, gn = (N + 255u) / 256u;
    if (gm * gn < (uint32_t)nsm) return -1;
    CUtensorMap am, bm;
    if (!pd_f16_wide_map(&am, w, K, M, 128u) || !pd_f16_wide_map(&bm, x, K, N, 256u)) return -1;
    constexpr unsigned smem = 2u * (128u + 256u) * 128u;   // two 48 KB stages
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(pd_f16_wide_kernel<H16, EPI, BF>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    pd_f16_wide_kernel<H16, EPI, BF><<<gm * gn, 256u, smem, st>>>(am, bm, (float*)y, beta, K, M, N,
                                                                  gm, bias, qv);
    return (int)cudaGetLastError();
#endif
    }
}
