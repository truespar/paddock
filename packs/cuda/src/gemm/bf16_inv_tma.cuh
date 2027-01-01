// The wide launches of slot 1182 on a tile fed by TMA: gemm/bf16_inv.cuh's
// association, and so its bits. Included by pack.cu ahead of it (needs
// bf16_dense.cuh's mma and tma_desc.cuh's encoder).
//
// The cp.async tile's own warps issue its loads and then meet at two barriers
// a stage, so its feed and its math take turns: on an RTX PRO 6000 Blackwell
// (cc 12.0) a [2048 -> 4096] plane at 2048 rows takes 168 us in 192 x 128
// tiles, where the loads alone take 115 and the math alone 118. Here, as in
// gemm/f16_wide.cuh, two 40 KB stages of K 64 arrive by TMA - a weight box
// and an activation box, both SWIZZLE_128B (chunk c of row r at c ^ (r & 7)) -
// each announced by an mbarrier, a warp waits for the stage it needs and for
// nothing else, and warp 0 refills a stage once all eight have left it.
//
// A thread holds a slab's running sums beside the plane's (the association is
// slabs of PD_BF16_SQ_SLAB columns), 96 registers each: eight warps are the
// most the register file takes, and 24 of its 32 K outputs a tile.
#if defined(PD_BS_HOST) || defined(PD_TC5_HOST)
#define PD_BF16_IT_HOST 1
#endif

__device__ __forceinline__ void pd_bf16it_wait(uint32_t mb, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n PD_BF16IT_WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra PD_BF16IT_WAIT;\n}\n" ::"r"(mb), "r"(parity) : "memory");
}

// A block's ring: ST stages of KT columns of K, a box of BM weight rows and one
// of BN activation rows each. Every warp calls `take`, `mma` and `leave` for
// every stage, in order; warp 0 refills them in `take`.
template <uint32_t BM, uint32_t BN, uint32_t NW>
struct PdBf16Ring {
    static constexpr uint32_t KT = 64u, ST = 2u, AB = BM * KT * 2u, SB = (BM + BN) * KT * 2u, BYTES = ST * SB;
    static_assert(AB % 1024u == 0u && SB % 1024u == 0u, "box alignment");
    uint32_t nk = 0;   // stages in all
#if PD_BF16MMA_OK && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const PdTmap *w = nullptr, *x = nullptr;
    uint32_t base, bars, row0 = 0, col0 = 0, k0 = 0, lane, warp;

    __device__ __forceinline__ explicit PdBf16Ring(unsigned char* sm) {
        __shared__ alignas(8) unsigned long long mb[2u * ST];   // a stage's: filled, emptied
        const uint32_t tid = threadIdx.x;
        base = (uint32_t)__cvta_generic_to_shared(sm);
        bars = (uint32_t)__cvta_generic_to_shared(mb);
        lane = tid & 31u;
        warp = tid >> 5;
        if (tid < 2u * ST) {
            const uint32_t n = tid < ST ? 1u : NW;
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bars + tid * 8u), "r"(n));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        __syncthreads();
    }
    __device__ __forceinline__ void issue(uint32_t j) const {
        const uint32_t s = j % ST, mb = bars + s * 8u, da = base + s * SB, db = da + AB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "r"(SB));
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];" ::"r"(da), "l"(w), "r"((int)((k0 + j * KT) * 2u)),
                     "r"((int)row0), "r"(mb) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];" ::"r"(db), "l"(x), "r"((int)((k0 + j * KT) * 2u)),
                     "r"((int)col0), "r"(mb) : "memory");
    }
    // the tile at weight row `row`, activation row `col`, over K's `k` columns from `at` on
    __device__ __forceinline__ void open(const PdTmap& wm, const PdTmap& xm, uint32_t row, uint32_t col, uint32_t at,
                                         uint32_t k) {
        w = &wm; x = &xm; row0 = row; col0 = col; k0 = at; nk = k / KT;
        if (warp == 0u && lane == 0u)
            for (uint32_t j = 0; j < ST && j < nk; ++j) issue(j);
    }
    __device__ __forceinline__ void take(uint32_t j) const {
        if (warp == 0u && j >= 1u && j - 1u + ST < nk) {
            if (lane == 0u) {
                pd_bf16it_wait(bars + (ST + (j - 1u) % ST) * 8u, ((j - 1u) / ST) & 1u);
                issue(j - 1u + ST);
            }
            __syncwarp();
        }
        pd_bf16it_wait(bars + j % ST * 8u, (j / ST) & 1u);
    }
    // byte offset of the 16-byte chunk at column k of row r in a swizzled box
    __device__ __forceinline__ static uint32_t sw(uint32_t r, uint32_t k) {
        return r * 128u + ((((k >> 3) ^ r) & 7u) << 4);
    }
    // acc += the k16 step `sk` of stage j, for the warp's RG x CG fragments at (wr, wc)
    template <uint32_t RG, uint32_t CG>
    __device__ __forceinline__ void mma(float (&acc)[RG][CG][4], uint32_t j, uint32_t sk, uint32_t wr,
                                        uint32_t wc) const {
        static_assert(CG % 2u == 0u, "activation fragments come in pairs");
        const uint32_t s_a = base + j % ST * SB, s_b = s_a + AB, l7 = lane & 7u;
        const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + l7, a_kof = (lane & 16u) ? 8u : 0u;
        const uint32_t b_kof = (lane & 8u) ? 8u : 0u, b_col = ((lane >> 4) & 1u) * 8u + l7;
        uint32_t b[CG][2];
        #pragma unroll
        for (uint32_t cg = 0; cg < CG; cg += 2u)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[cg][0]), "=r"(b[cg][1]), "=r"(b[cg + 1u][0]), "=r"(b[cg + 1u][1])
                         : "r"(s_b + sw(wc + cg * 8u + b_col, sk * 16u + b_kof)));
        #pragma unroll
        for (uint32_t rg = 0; rg < RG; ++rg) {
            uint32_t a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(s_a + sw(wr + rg * 16u + a_roff, sk * 16u + a_kof)));
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg) pd_bf16m_mma(acc[rg][cg], a, b[cg]);
        }
    }
    __device__ __forceinline__ void leave(uint32_t j) const {
        // the refill must not pass this warp's reads of the stage
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0u)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bars + (ST + j % ST) * 8u) : "memory");
    }
#endif
};

// KS: a block of one slab (blockIdx.z), its sums into the split form's partials
// plane Y [slabs][N][M] as the cp.async tile leaves them.
template <uint32_t BM, uint32_t BN, uint32_t RG, uint32_t CG, bool KS = false>
__global__ void __launch_bounds__(256, 1) pd_bf16_inv_tma_kernel(
        const __grid_constant__ PdTmap wmap, const __grid_constant__ PdTmap xmap, const float* __restrict__ bias,
        float* __restrict__ Y, float* __restrict__ Yb, uint32_t K, uint32_t M, uint32_t N, uint32_t OQ) {
#if PD_BF16MMA_OK && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr uint32_t WM = RG * 16u, WN = CG * 8u, WR = BM / WM;
    static_assert(WR * WM == BM && BN / WN * WN == BN && WR * (BN / WN) == 8u, "eight warps cover the tile");
    extern __shared__ __align__(1024) unsigned char pd_bf16it_dyn[];
    PdBf16Ring<BM, BN, 8u> ring(pd_bf16it_dyn);
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = (warp % WR) * WM, wc = (warp / WR) * WN;
    const uint32_t row_base = blockIdx.x * BM, col_base = blockIdx.y * BN;
    const uint32_t k0 = KS ? blockIdx.z * PD_BF16_SQ_SLAB : 0u;
    ring.open(wmap, xmap, row_base, col_base, k0, KS ? min(K - k0, PD_BF16_SQ_SLAB) : K);
    float acc[RG][CG][4] = {}, sum[KS ? 1u : RG][KS ? 1u : CG][4] = {};
    for (uint32_t j = 0; j < ring.nk; ++j) {
        ring.take(j);
        #pragma unroll
        for (uint32_t sk = 0; sk < ring.KT / 16u; ++sk) ring.template mma<RG, CG>(acc, j, sk, wr, wc);
        ring.leave(j);
        if constexpr (!KS) {
            if ((((j + 1u) * ring.KT) & (PD_BF16_SQ_SLAB - 1u)) == 0u || j + 1u == ring.nk) {
                #pragma unroll
                for (uint32_t i = 0; i < RG * CG * 4u; ++i) {
                    float& a = acc[i / (CG * 4u)][i / 4u % CG][i & 3u];
                    sum[i / (CG * 4u)][i / 4u % CG][i & 3u] += a;
                    a = 0.0f;
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t rg = 0; rg < RG; ++rg)
        #pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t r = row_base + wr + rg * 16u + h * 8u + g;
            if (r >= M) continue;
            const float b = bias ? bias[r] : 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < CG * 2u; ++i) {
                const uint32_t c = col_base + wc + (i >> 1) * 8u + 2u * t + (i & 1u);
                if (c >= N) continue;
                if constexpr (KS) {
                    Y[((size_t)blockIdx.z * N + c) * M + r] = acc[rg][i >> 1][h * 2u + (i & 1u)];
                    continue;
                }
                const float v = sum[KS ? 0u : rg][KS ? 0u : i >> 1][h * 2u + (i & 1u)] + b;
                if (r < OQ) Y[(size_t)c * OQ + r] = v;
                else Yb[(size_t)c * (M - OQ) + (r - OQ)] = v;
            }
        }
#else
    (void)bias; (void)Y; (void)Yb; (void)K; (void)M; (void)N; (void)OQ;
#endif
}

#ifdef PD_BF16_IT_HOST
// [rows, K] bf16 as boxes of 128 B x box_rows, SWIZZLE_128B; rows past the
// plane read as zeros, and their outputs are not stored
static bool pd_bf16it_map(CUtensorMap* m, const void* base, uint64_t K, uint64_t rows, uint32_t box_rows) {
    pd_tmap_encode_fn enc = pd_tmap_encode();
    if (!enc || ((uintptr_t)base & 15u)) return false;
    const cuuint64_t gdim[2] = {K * 2u, rows}, gstride[1] = {K * 2u};
    const cuuint32_t box[2] = {128u, box_rows}, es[2] = {1u, 1u};
    return enc(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, (void*)base, gdim, gstride, box, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <uint32_t BM, uint32_t BN, uint32_t RG, uint32_t CG, bool KS = false>
static int pd_bf16_inv_tma_go(const void* w, const float* bias, const void* x, float* ya, float* yb, uint32_t K,
                              uint32_t oq, uint32_t m, uint32_t rows, uint32_t slabs, cudaStream_t st) {
    CUtensorMap wm, xm;
    if (!pd_bf16it_map(&wm, w, K, m, BM) || !pd_bf16it_map(&xm, x, K, rows, BN)) return -2;
    auto kern = pd_bf16_inv_tma_kernel<BM, BN, RG, CG, KS>;
    constexpr uint32_t smem = PdBf16Ring<BM, BN, 8u>::BYTES;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    const dim3 grid((m + BM - 1u) / BM, (rows + BN - 1u) / BN, KS ? slabs : 1u);
    kern<<<grid, 256u, smem, st>>>(wm, xm, bias, ya, yb, K, m, rows, oq);
    return (int)cudaGetLastError();
}
#endif
