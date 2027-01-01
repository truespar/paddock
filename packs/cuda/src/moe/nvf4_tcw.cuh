// moe/nvf4_tcw.cuh - the fragment-plane W4A16 tile with the WEIGHTS as the
// mma's B operand (tcw). Textually-included segment of the single pack
// translation unit, after moe/nvf4_expert.cuh (pd_nv4tcv_dec8, pd_nv4_sc2, pd_bf16m_mma,
// pd_nvf4_sk_reduce_kernel, pd_nvf4_sk_scratch) and gemm/f16_wide.cuh
// (pd_f16w_wait, pd_f16w_sw); pd_nvf4_tcvf forward-declares pd_nvf4_tcw and
// tries it first for bf16 activations.
//
// Why. tcv puts a weight 16-row group in each warp's A fragment and walks the
// batch columns as B: one ldmatrix.x2 a mma, a CTA barrier every K stage, and
// every warp issuing its share of the ring's cp.async. GB10 profile at 2048
// rows (Muse's q): 6.8 instructions an HMMA, two warps a scheduler, tensor
// pipe 62% - 77 TF/s against cuBLAS's 93 on plain bf16. tcw turns the tile
// around: the TOKENS are the A operand (ldmatrix.x4 off a TMA box, one x4
// feeding four mmas), each warp owns 32 weight rows as B fragments - the
// fragment-ordered plane's words already hold them (a 16-row group's u32
// carries rows g and g + 8 of k 2t, 2t + 1, 2t + 8, 2t + 9: two n8 B
// fragments) - and the K stages ride an mbarrier ring: the activation boxes
// by TMA, the stage's 8 KB weight block and 1 KB of scales as two 1D bulk
// copies (both contiguous in the plane), the weight block of a later stage
// asked into L2 by a 1D bulk prefetch. No CTA barrier in the K loop; warp 0
// lane 0 issues (f16_wide's shape). The mma is bit-symmetric under the
// operand swap (probed: 5.12M outputs, wide magnitude spread, 0 differ) and
// every output keeps tcv's k walk (k16 steps in order, one chain), so the
// unsplit tile is tcv's bits; the split one is tcv's split class.
//
// The orientation - tokens on A off a TMA box, dequantized weights on B, a
// warp spanning every token of the tile - is the one vLLM's humming W4A16
// kernels run on sm_120 (studied, Apache-2.0; this implementation is ours
// and reads our fragment-ordered planes).
//
// Shapes: any even M (a CTA's 128 weight rows = one fragment block a stage;
// the fragment plane is padded to whole tiles, the stores masked), K % 128; BMT tokens a tile (32 / 64 / 96 / 128), the batch masked at the
// store, rows past it zero-filled by TMA.

#if defined(PD_BS_HOST)
#define PD_TCW_HOST 1
#endif

#define PD_TCW_PF 4u   // stages ahead the weight block is asked into L2

// GROUPED launches (slot 1112): up to four fragment planes that read the same
// activations - Muse's q, output gate, k and v - stacked along M, plane p
// owning row tiles mt0[p] .. mt0[p + 1] and landing in its own y[p] at its own
// scale2 (np 0 = the plain single-plane launch). One launch fills the die
// where q and the gate alone are 32 row tiles on 48 SMs at verify widths.
struct PdTcwGrp {
    const uint8_t* data[4];
    const uint8_t* scale[4];
    float* y[4];
    float s2[4];
    uint32_t M[4];
    uint32_t mt0[5];
    uint32_t np;
    uint32_t o16m;   // bit p: plane p lands bf16 (slot 1120)
};
__device__ __forceinline__ uint32_t pd_tcw_plane(const PdTcwGrp& g, uint32_t m) {
    uint32_t p = 0u;
    while (p + 1u < g.np && m >= g.mt0[p + 1u]) ++p;
    return p;
}

// 4 x TS warps over the tile's 128 weight rows and BMT tokens: warp w takes
// rows (w % 4) x 32 and tokens (w / 4) x BMT / TS - TS warps decode the same
// B fragments (one cvt and one HMUL2 a pair on the feature targets), and the
// scheduler gets TS warps to issue from instead of one.
// PW: a 33rd..(4TS+1)th warp of its own issues the ring (waits each slot's
// empty barrier, refills it) - the consumers never stop to issue; else warp 0
// lane 0 issues between its own steps.
template <uint32_t BMT, uint32_t TS, bool SPLIT, bool PW>
__global__ void __launch_bounds__(TS * 128u + (PW ? 32u : 0u), 1) pd_nvf4_gemm_tcw_kernel(
        const __grid_constant__ PdTmap xmap, const uint8_t* __restrict__ data,
        const uint8_t* __restrict__ scale, const float* __restrict__ bias,
        float* __restrict__ Y, float scale2, uint32_t K, uint32_t M, uint32_t N, uint32_t t0,
        uint32_t tcount, uint32_t mpart, const __grid_constant__ PdTcwGrp grp, uint32_t o16) {
#if PD_BF16MMA_OK && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr uint32_t NW = 4u * TS, KT = 128u, ST = 2u, NSK = KT / 16u;
    constexpr uint32_t MBW = BMT / TS / 16u;           // mma blocks of tokens a warp
    constexpr uint32_t XB = BMT * 128u;                // one 64-k activation box
    constexpr uint32_t STB = 2u * XB + 8192u + 1024u;  // two boxes, the block, its scales
    static_assert(BMT % (16u * TS) == 0u && BMT <= 128u, "whole mma blocks a warp");
    static_assert(STB % 1024u == 0u, "SWIZZLE_128B boxes need 1 KB alignment");
    extern __shared__ __align__(1024) unsigned char pd_tcw_dyn[];
    __shared__ alignas(8) unsigned long long full[ST], empty[ST];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    auto sa = [](const void* p) { return (uint32_t)__cvta_generic_to_shared(p); };
    if (tid < ST) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&full[tid])));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(&empty[tid])), "r"(NW));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();

    const uint32_t nk = K / KT;
    uint32_t k_lo = 0u, nks = nk;
    if constexpr (SPLIT) {
        const uint32_t ck = (nk + gridDim.y - 1u) / gridDim.y;
        k_lo = blockIdx.y * ck;
        const uint32_t k_hi = (k_lo + ck) < nk ? (k_lo + ck) : nk;
        nks = k_hi > k_lo ? k_hi - k_lo : 0u;
    }
    // tiles t0 .. t0 + tcount of the flat (token tile, weight tile) order;
    // SPLIT's partials are [slice][N][mpart] from weight row t0 x 128 (a
    // single token tile when that is not 0 - the tail split)
    // the plane is padded to whole tiles (grouped: the stacked planes' tiles)
    const uint32_t mtiles = grp.np ? grp.mt0[grp.np] : (M + 127u) / 128u;
    const uint32_t total = tcount;
    const uint32_t mine = blockIdx.x < total ? (total - blockIdx.x + gridDim.x - 1u) / gridDim.x : 0u;
    const uint32_t J = mine * nks;   // this CTA's (tile, stage) steps
    if (J == 0u) return;

    // step j: tile blockIdx.x + (j / nks) * gridDim.x, stage k_lo + j % nks -
    // its weight block and scale record (grouped: in the tile's own plane)
    struct Src { const uint8_t* d; const uint8_t* s; };
    auto src_of = [&](uint32_t j) -> Src {
        const uint32_t tile = t0 + blockIdx.x + (j / nks) * gridDim.x;
        const uint32_t m = tile % mtiles;
        const uint32_t p = grp.np ? pd_tcw_plane(grp, m) : 0u;
        const size_t blk = (size_t)(m - (grp.np ? grp.mt0[p] : 0u)) * nk + k_lo + j % nks;
        return {(grp.np ? grp.data[p] : data) + blk * 8192u,
                (grp.np ? grp.scale[p] : scale) + blk * 1024u};
    };
    auto issue = [&](uint32_t j) {
        const uint32_t s = j % ST, mb = sa(&full[s]);
        const uint32_t tile = t0 + blockIdx.x + (j / nks) * gridDim.x;
        const Src src = src_of(j);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "r"(STB));
        const uint32_t d = sa(pd_tcw_dyn + s * STB);
        const int n0 = (int)((tile / mtiles) * BMT), kb = (int)((k_lo + j % nks) * KT * 2u);
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];" ::"r"(d), "l"(&xmap), "r"(kb), "r"(n0), "r"(mb)
                     : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];" ::"r"(d + XB), "l"(&xmap), "r"(kb + 128), "r"(n0),
                     "r"(mb) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1], 8192, [%2];" ::"r"(d + 2u * XB), "l"(src.d), "r"(mb)
                     : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1], 1024, [%2];" ::"r"(d + 2u * XB + 8192u), "l"(src.s),
                     "r"(mb) : "memory");
        if (j + PD_TCW_PF < J) {
            const Src pf = src_of(j + PD_TCW_PF);
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;" ::"l"(pf.d) : "memory");
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], 1024;" ::"l"(pf.s) : "memory");
        }
    };
    if constexpr (PW) {
        if (warp == NW) {   // the producer warp: the whole ring, then out
            if (lane == 0u) {
                for (uint32_t j = 0; j < PD_TCW_PF && j < J; ++j)
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;" ::"l"(src_of(j).d) : "memory");
                for (uint32_t j = 0; j < J; ++j) {
                    if (j >= ST) pd_f16w_wait(sa(&empty[j % ST]), ((j - ST) / ST) & 1u);
                    issue(j);
                }
            }
            return;
        }
    } else if (tid == 0u) {
        for (uint32_t j = 0; j < PD_TCW_PF && j < J; ++j)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;" ::"l"(src_of(j).d) : "memory");
        for (uint32_t j = 0; j < ST && j < J; ++j) issue(j);
    }

    // A (tokens): the 16 x 16 tile of mma block mb at k16 step sk, x4 lane map
    const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + (lane & 7u), a_kof = (lane & 16u) ? 8u : 0u;
    // B (weights): this warp's two 16-row groups; its token blocks
    const uint32_t grp0 = (warp % 4u) * 2u, mb0 = (warp / 4u) * MBW;
    float acc[MBW][4][4];
    uint32_t j = 0;
    for (uint32_t i = 0; i < mine; ++i) {
        const uint32_t tile = t0 + blockIdx.x + i * gridDim.x;
        #pragma unroll
        for (uint32_t mb = 0; mb < MBW; ++mb)
            #pragma unroll
            for (uint32_t nb = 0; nb < 4u; ++nb)
                #pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) acc[mb][nb][e] = 0.0f;
        for (uint32_t ks = 0; ks < nks; ++ks, ++j) {
            const uint32_t s = j % ST;
            if (!PW && warp == 0u && j >= 1u && j - 1u + ST < J) {
                if (lane == 0u) {
                    pd_f16w_wait(sa(&empty[(j - 1u) % ST]), ((j - 1u) / ST) & 1u);
                    issue(j - 1u + ST);
                }
                __syncwarp();
            }
            pd_f16w_wait(sa(&full[s]), (j / ST) & 1u);
            const unsigned char* sx = pd_tcw_dyn + s * STB;
            const uint32_t sxa = sa(sx);
            const unsigned char* sw = sx + 2u * XB;
            const unsigned char* ss = sw + 8192u;
            // the stage's scale records: rows g / g + 8 of both groups (8 B = 8 k16 steps)
            uint2 sv[2][2];
            #pragma unroll
            for (uint32_t q = 0; q < 2u; ++q) {
                const uint32_t r0 = (grp0 + q) * 16u + g;
                sv[q][0] = *reinterpret_cast<const uint2*>(ss + r0 * 8u);
                sv[q][1] = *reinterpret_cast<const uint2*>(ss + (r0 + 8u) * 8u);
            }
            #pragma unroll
            for (uint32_t sk = 0; sk < NSK; ++sk) {
                // B: two u32 words (one a group), four n8 fragments
                uint32_t b[4][2];
                #pragma unroll
                for (uint32_t q = 0; q < 2u; ++q) {
                    const uint32_t se0 = __byte_perm(sv[q][0].x, sv[q][0].y, sk) & 0xFFu;
                    const uint32_t se8 = __byte_perm(sv[q][1].x, sv[q][1].y, sk) & 0xFFu;
                    const uint32_t av = *reinterpret_cast<const uint32_t*>(
                        sw + ((((grp0 + q) * NSK + sk) * 8u + g) * 4u + t) * 4u);
                    uint32_t o[4];
                    pd_nv4tcv_dec8(av, pd_nv4_sc2(se0), pd_nv4_sc2(se8), o);
                    b[q * 2u][0] = o[0];        // row g, k 2t
                    b[q * 2u][1] = o[2];        // row g, k 2t + 8
                    b[q * 2u + 1u][0] = o[1];   // row g + 8
                    b[q * 2u + 1u][1] = o[3];
                }
                const uint32_t ko = sk * 16u + a_kof;
                const uint32_t xb = sxa + (ko >> 6) * XB;
                #pragma unroll
                for (uint32_t mb = 0; mb < MBW; ++mb) {
                    uint32_t a[4];
                    const uint32_t addr = xb + pd_f16w_sw((mb0 + mb) * 16u + a_roff, ko & 63u);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                                 : "r"(addr));
                    #pragma unroll
                    for (uint32_t nb = 0; nb < 4u; ++nb) pd_bf16m_mma(acc[mb][nb], a, b[nb]);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0u)
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(&empty[s])) : "memory");
        }
        // landing: tcv's order - acc * scale2, then the bias (SPLIT: raw partials,
        // rows of the stacked space); grouped tiles land in their own plane
        const uint32_t mg = tile % mtiles;
        const uint32_t pl = grp.np ? pd_tcw_plane(grp, mg) : 0u;
        const uint32_t Mp = grp.np ? grp.M[pl] : M;
        float* const Yp = grp.np ? grp.y[pl] : Y;
        const float s2p = grp.np ? grp.s2[pl] : scale2;
        const uint32_t grow0 = mg * 128u + (warp % 4u) * 32u;
        const uint32_t row0 = (mg - (grp.np ? grp.mt0[pl] : 0u)) * 128u + (warp % 4u) * 32u;
        const uint32_t n0 = (tile / mtiles) * BMT + mb0 * 16u;
        #pragma unroll
        for (uint32_t nb = 0; nb < 4u; ++nb) {
            const uint32_t r = row0 + nb * 8u + 2u * t, rg = grow0 + nb * 8u + 2u * t;
            if (r >= Mp) continue;   // the padded tile's rows (M is even: r + 1 < M too)
            float b0 = 0.0f, b1 = 0.0f;
            if (!SPLIT && bias) { b0 = bias[r]; b1 = bias[r + 1u]; }
            #pragma unroll
            for (uint32_t mb = 0; mb < MBW; ++mb) {
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint32_t n = n0 + mb * 16u + g + h * 8u;
                    if (n >= N) continue;
                    float v0 = acc[mb][nb][2u * h], v1 = acc[mb][nb][2u * h + 1u];
                    float* dst;
                    if constexpr (SPLIT) {
                        dst = Y + (size_t)blockIdx.y * N * mpart + (size_t)n * mpart + (rg - t0 * 128u);
                    } else {
                        v0 *= s2p; v1 *= s2p;
                        if (bias) { v0 += b0; v1 += b1; }
                        if (o16 || ((grp.o16m >> pl) & 1u)) {   // bf16: the f32 value, RN
                            *reinterpret_cast<__nv_bfloat162*>(
                                reinterpret_cast<__nv_bfloat16*>(Yp) + (size_t)n * Mp + r) =
                                __floats2bfloat162_rn(v0, v1);
                            continue;
                        }
                        dst = Yp + (size_t)n * Mp + r;
                    }
                    *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                }
            }
        }
    }
#else
    (void)data; (void)scale; (void)bias; (void)Y; (void)scale2; (void)K; (void)M; (void)N;
    (void)grp; (void)o16;
#endif
}

// The tail split's fold: pd_nvf4_sk_reduce_kernel's arithmetic (fixed slice
// order, then scale2, then the bias) over a compact [slice][N][mt] plane whose
// columns are output rows r0 .. r0 + mt of y [N][M].
__global__ void pd_tcw_tail_reduce_kernel(const float* __restrict__ part,
                                          const float* __restrict__ bias, float* __restrict__ y,
                                          float scale2, uint32_t N, uint32_t M, uint32_t r0,
                                          uint32_t mt, uint32_t sk, uint32_t o16 = 0u) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    const uint32_t n = N * mt;
    if (i >= n || r0 + i % mt >= M) return;   // past M: the padded tile, never written
    float s = part[i];
    for (uint32_t k = 1; k < sk; ++k) s += part[(size_t)k * n + i];
    float v = s * scale2;
    const uint32_t r = r0 + i % mt;
    if (bias) v += bias[r];
    if (o16)   // the bf16 landing (tcw's o16)
        reinterpret_cast<__nv_bfloat16*>(y)[(size_t)(i / mt) * M + r] = __float2bfloat16(v);
    else
        y[(size_t)(i / mt) * M + r] = v;
}

// The grouped launch's fold: the same arithmetic over a compact [slice][N][mt]
// plane whose columns are stacked rows r0 .. r0 + mt, each landing in its own
// plane at its own scale2 (no bias).
__global__ void pd_tcw_grp_reduce_kernel(const float* __restrict__ part,
                                         const __grid_constant__ PdTcwGrp grp, uint32_t N,
                                         uint32_t r0, uint32_t mt, uint32_t sk) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    const uint32_t n = N * mt;
    if (i >= n) return;
    const uint32_t rg = r0 + i % mt;
    const uint32_t p = pd_tcw_plane(grp, rg / 128u);
    const uint32_t r = rg - grp.mt0[p] * 128u;
    if (r >= grp.M[p]) return;
    float s = part[i];
    for (uint32_t k = 1; k < sk; ++k) s += part[(size_t)k * n + i];
    const size_t o = (size_t)(i / mt) * grp.M[p] + r;
    if ((grp.o16m >> p) & 1u)
        reinterpret_cast<__nv_bfloat16*>(grp.y[p])[o] = __float2bfloat16(s * grp.s2[p]);
    else
        grp.y[p][o] = s * grp.s2[p];
}

#ifdef PD_TCW_HOST
// the bf16 activation plane [N][K] as 128 B x BMT-row boxes, SWIZZLE_128B
// (rows past N read as zeros); a small cache keyed on (plane, rows, K, box)
static bool pd_tcw_xmap(const void* x, uint32_t K, uint32_t N, uint32_t bmt, CUtensorMap** out) {
    struct Ent { const void* p; uint32_t k, n, b; CUtensorMap m; };
    PD_DEV_STATIC_ARR(Ent, c, 64);
    PD_DEV_STATIC(uint32_t, cn, 0);
    for (uint32_t i = 0; i < (cn < 64u ? cn : 64u); ++i)
        if (c[i].p == x && c[i].k == K && c[i].n == N && c[i].b == bmt) { *out = &c[i].m; return true; }
    Ent& e = c[cn % 64u];
    pd_tmap_encode_fn enc = pd_tmap_encode();
    if (!enc || ((uintptr_t)x & 15u)) return false;
    const cuuint64_t gdim[2] = {(cuuint64_t)K * 2u, N};
    const cuuint64_t gstride[1] = {(cuuint64_t)K * 2u};
    const cuuint32_t box[2] = {128u, bmt};
    const cuuint32_t es[2] = {1u, 1u};
    if (enc(&e.m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, (void*)x, gdim, gstride, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    e.p = x; e.k = K; e.n = N; e.b = bmt;
    ++cn;
    *out = &e.m;
    return true;
}

// the tiles a launch covers: t0 .. t0 + tcount, SPLIT's partial row width
struct PdTcwSpan { uint32_t t0, tcount, mpart; };

template <uint32_t BMT, uint32_t TS, bool SPLIT, bool PW = true>
static int pd_tcw_go(const CUtensorMap* xm, const uint8_t* data, const uint8_t* scale,
                     const float* bias, float* y, float scale2, uint32_t K, uint32_t M, uint32_t N,
                     uint32_t grid, uint32_t sk, cudaStream_t st, PdTcwSpan sp,
                     const PdTcwGrp* grp = nullptr, uint32_t o16 = 0u) {
    constexpr uint32_t smem = 2u * (2u * BMT * 128u + 9216u);
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(pd_nvf4_gemm_tcw_kernel<BMT, TS, SPLIT, PW>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        set = true;
    }
    pd_nvf4_gemm_tcw_kernel<BMT, TS, SPLIT, PW><<<dim3(grid, SPLIT ? sk : 1u), TS * 128u + (PW ? 32u : 0u), smem, st>>>(
        *xm, data, scale, bias, y, scale2, K, M, N, sp.t0, sp.tcount, sp.mpart,
        grp ? *grp : PdTcwGrp{}, o16);
    return pd_launch_status();
}

// the token split: 1, 2 or 4 warps a 32-row group (one with 32 tokens)
template <uint32_t BMT, bool SPLIT>
static int pd_tcw_shape(uint32_t ts, const CUtensorMap* xm, const uint8_t* data,
                        const uint8_t* scale, const float* bias, float* y, float scale2, uint32_t K,
                        uint32_t M, uint32_t N, uint32_t grid, uint32_t sk, cudaStream_t st,
                        PdTcwSpan sp, const PdTcwGrp* grp = nullptr, uint32_t o16 = 0u) {
    if constexpr (BMT % 64u == 0u) {
        if (ts == 4u)
            return pd_tcw_go<BMT, 4u, SPLIT>(xm, data, scale, bias, y, scale2, K, M, N, grid, sk, st, sp, grp, o16);
    }
    if constexpr (BMT % 32u == 0u) {
        if (ts == 3u)   // bench: ts2 with the producer folded into warp 0
            return pd_tcw_go<BMT, 2u, SPLIT, false>(xm, data, scale, bias, y, scale2, K, M, N, grid, sk, st, sp, grp, o16);
        if (ts >= 2u)
            return pd_tcw_go<BMT, 2u, SPLIT>(xm, data, scale, bias, y, scale2, K, M, N, grid, sk, st, sp, grp, o16);
    }
    return pd_tcw_go<BMT, 1u, SPLIT>(xm, data, scale, bias, y, scale2, K, M, N, grid, sk, st, sp, grp, o16);
}

template <bool SPLIT>
static int pd_tcw_bmt(uint32_t bmt, uint32_t ts, const CUtensorMap* xm, const uint8_t* data,
                      const uint8_t* scale, const float* bias, float* y, float scale2, uint32_t K,
                      uint32_t M, uint32_t N, uint32_t grid, uint32_t sk, cudaStream_t st,
                      PdTcwSpan sp, const PdTcwGrp* grp = nullptr, uint32_t o16 = 0u) {
    switch (bmt) {
        case 32u: return pd_tcw_shape<32u, SPLIT>(ts, xm, data, scale, bias, y, scale2, K, M, N, grid, sk, st, sp, grp, o16);
        case 64u: return pd_tcw_shape<64u, SPLIT>(ts, xm, data, scale, bias, y, scale2, K, M, N, grid, sk, st, sp, grp, o16);
        case 96u: return pd_tcw_shape<96u, SPLIT>(ts, xm, data, scale, bias, y, scale2, K, M, N, grid, sk, st, sp, grp, o16);
        default: return pd_tcw_shape<128u, SPLIT>(ts, xm, data, scale, bias, y, scale2, K, M, N, grid, sk, st, sp, grp, o16);
    }
}

// bench / A-B surface: -1 elect, 0 off, else force BMT (32 / 64 / 96 / 128);
// pd_tcw_sk_override: -1 elect, else force the split count (0/1 = none);
// pd_tcw_shape_override: -1 elect, else the token split (1 / 2 / 4 warps a
// 32-row group)
static int pd_tcw_override = -1;
static int pd_tcw_sk_override = -1;
static int pd_tcw_shape_override = -1;

// The tcw election over bf16 activations; -1 = not taken (the caller keeps
// tcv). Fragment-ordered plane (the tc_tf layout), M % 128, K % 128, past
// 16 rows (the f32 entry's rows keep tcv: the same bits, one class a row).
// Kill: PADDOCK_NO_NVF4_TCW.
static int pd_nvf4_tcw(const uint8_t* data, const uint8_t* scale, const float* bias,
                       const void* x16, float* y, float scale2, uint32_t K, uint32_t M, uint32_t N,
                       cudaStream_t st, uint32_t o16) {
    static const bool off = pd_env("PADDOCK_NO_NVF4_TCW") != nullptr;
    if (pd_tcw_override == 0 || (pd_tcw_override < 0 && off)) return -1;
    if ((M & 1u) != 0 || (K & 127u) != 0 || N <= 16u) return -1;
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 48;
    }
    uint32_t bmt = pd_tcw_override > 0 ? (uint32_t)pd_tcw_override
                 : (N <= 32u ? 32u : N <= 64u ? 64u : N <= 96u ? 96u : 128u);
    const uint32_t ts = pd_tcw_shape_override > 0 ? (uint32_t)pd_tcw_shape_override : 2u;
    CUtensorMap* xm = nullptr;
    if (!pd_tcw_xmap(x16, K, N, bmt, &xm)) return -1;
    const uint32_t tiles = ((M + 127u) / 128u) * ((N + bmt - 1u) / bmt), nk = K / 128u;
    // split over K where the tiles leave SMs idle (at least 4 stages a slice)
    uint32_t sk = 0u;
    if (pd_tcw_sk_override >= 0) {
        sk = (uint32_t)pd_tcw_sk_override;
    } else if (tiles < (uint32_t)nsm) {
        sk = (uint32_t)nsm / tiles;
        if (sk > nk / 4u) sk = nk / 4u;
    }
    if (sk >= 2u) {   // every slice non-empty: the reduce reads each one
        const uint32_t ck = (nk + sk - 1u) / sk;
        sk = (nk + ck - 1u) / ck;
    }
    if (sk >= 2u && o16) return -1;   // the split fold lands f32 only
    if (sk >= 2u) {
        float* part = pd_nvf4_sk_scratch((size_t)sk * N * M, (size_t)8u * 64u * M, st);
        if (part) {
            const int rc = pd_tcw_bmt<true>(bmt, ts, xm, data, scale, bias, part, scale2, K, M,
                                            N, tiles, sk, st, PdTcwSpan{0u, tiles, M});
            if (rc != 0) return rc;
            const uint32_t n = N * M;
            pd_nvf4_sk_reduce_kernel<<<(n + 255u) / 256u, 256u, 0, st>>>(part, bias, y, scale2, n, M, sk);
            return pd_launch_status();
        }
    }
    // a thin last wave (one token tile, a few weight tiles past the SM
    // count: Muse's o at verify widths is 52 tiles on 48 SMs): the whole
    // waves unsplit - their bits are the unsplit tile's - then the tail's
    // tiles split over K across the die into a compact partial plane
    static const bool tail_off = pd_env("PADDOCK_NO_NVF4_TCW_TAIL") != nullptr;
    const uint32_t ntok = (N + bmt - 1u) / bmt;
    const uint32_t whole = (tiles / (uint32_t)nsm) * (uint32_t)nsm, tail = tiles - whole;
    if (!tail_off && pd_tcw_sk_override < 0 && ntok == 1u && whole > 0u && tail > 0u &&
        tail * 4u <= (uint32_t)nsm) {
        uint32_t ts2 = (uint32_t)nsm / tail;
        if (ts2 > nk / 2u) ts2 = nk / 2u;
        const uint32_t ck = (nk + ts2 - 1u) / ts2;
        ts2 = (nk + ck - 1u) / ck;
        const uint32_t mt = tail * 128u;
        float* part = ts2 >= 2u ? pd_nvf4_sk_scratch((size_t)ts2 * N * mt, (size_t)8u * 64u * M, st)
                                : nullptr;
        if (part) {
            int rc = pd_tcw_bmt<false>(bmt, ts, xm, data, scale, bias, y, scale2, K, M, N,
                                       (uint32_t)nsm, 1u, st, PdTcwSpan{0u, whole, M}, nullptr, o16);
            if (rc != 0) return rc;
            rc = pd_tcw_bmt<true>(bmt, ts, xm, data, scale, bias, part, scale2, K, M, N, tail, ts2,
                                  st, PdTcwSpan{whole, tail, mt});
            if (rc != 0) return rc;
            const uint32_t n = N * mt;
            pd_tcw_tail_reduce_kernel<<<(n + 255u) / 256u, 256u, 0, st>>>(part, bias, y, scale2, N, M,
                                                                          whole * 128u, mt, ts2, o16);
            return pd_launch_status();
        }
    }
    const uint32_t grid = tiles < (uint32_t)nsm ? tiles : (uint32_t)nsm;
    return pd_tcw_bmt<false>(bmt, ts, xm, data, scale, bias, y, scale2, K, M, N, grid, 1u, st,
                             PdTcwSpan{0u, tiles, M}, nullptr, o16);
}
#endif

// Slot 1112: tcw over up to four fragment planes that read the same bf16
// activations (x16 [N][K]) - plane p's out_dim M[p] (a multiple of 128),
// its global scale s2[p], its landing y[p] [N][M[p]] - in ONE launch. The
// stacked row tiles fill the die where each plane alone leaves SMs idle
// (Muse's q and output gate are 32 tiles each on 48 SMs at verify widths);
// a starved grid splits over K, a thin last wave splits its tail (up to half
// the SMs - a grouped tail is wider than a single plane's). Unsplit tiles
// carry the single-plane tile's bits, split ones its split class. -2 where
// it does not apply (the caller keeps the per-plane launches).
// Kill PADDOCK_NO_NVF4_TCW_GROUP.
PD_EXPORT
int pd_nvf4_tcw_group_o16(const void* x16, const void* const* data, const void* const* scale,
                          void* const* y, const float* s2, const uint32_t* M, uint32_t np,
                          uint32_t K, uint32_t N, uint32_t o16m, void* stream);
PD_EXPORT
int pd_nvf4_tcw_group(const void* x16, const void* const* data, const void* const* scale,
                      void* const* y, const float* s2, const uint32_t* M, uint32_t np, uint32_t K,
                      uint32_t N, void* stream) {
    return pd_nvf4_tcw_group_o16(x16, data, scale, y, s2, M, np, K, N, 0u, stream);
}

// Slot 1120: slot 1112 with plane p landing bf16 where bit p of o16m is set
// (the f32 landing rounded to nearest, in the plane's own storage) - q / k /
// v at the class a bf16-landing GEMM gives them, the gate beside them in f32.
PD_EXPORT
int pd_nvf4_tcw_group_o16(const void* x16, const void* const* data, const void* const* scale,
                          void* const* y, const float* s2, const uint32_t* M, uint32_t np,
                          uint32_t K, uint32_t N, uint32_t o16m, void* stream) {
#ifndef PD_TCW_HOST
    (void)x16; (void)data; (void)scale; (void)y; (void)s2; (void)M; (void)np; (void)K; (void)N;
    (void)o16m; (void)stream;
    return -2;
#else
    static const bool off = pd_env("PADDOCK_NO_NVF4_TCW_GROUP") != nullptr ||
                            pd_env("PADDOCK_NO_NVF4_TCW") != nullptr;
    if (off || pd_tcw_override == 0 || np < 2u || np > 4u || (K & 127u) != 0u || N <= 16u)
        return -2;
    // past two token tiles every token tile re-walks the stacked planes, which
    // must then stay L2-resident: GB10 (24 MB), cold, us per-plane -> grouped -
    // Muse's q|k|v (17.3 MB) wins everywhere (2048 rows 1492 -> 1291, 4096
    // 3017 -> 2563), q|gate|k|v (34.6 MB) loses past 256 rows (384 536 ->
    // 580, 2048 2670 -> 2773)
    PD_DEV_STATIC(int, l2, -1);
    if (l2 < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0)
            l2 = 24 << 20;
    }
    uint64_t wbytes = 0;
    for (uint32_t p = 0; p < np; ++p) wbytes += (uint64_t)M[p] * K * 9u / 16u;   // codes + scales
    if (N > 256u && wbytes * 4u > (uint64_t)l2 * 3u) return -2;
    PdTcwGrp g{};
    g.np = np;
    g.o16m = o16m;
    for (uint32_t p = 0; p < np; ++p) {
        if ((M[p] & 127u) != 0u || M[p] == 0u || !data[p] || !scale[p] || !y[p]) return -2;
        g.data[p] = (const uint8_t*)data[p];
        g.scale[p] = (const uint8_t*)scale[p];
        g.y[p] = (float*)y[p];
        g.s2[p] = s2[p];
        g.M[p] = M[p];
        g.mt0[p + 1u] = g.mt0[p] + M[p] / 128u;
    }
    const uint32_t mtiles = g.mt0[np], mtot = mtiles * 128u;
    cudaStream_t st = (cudaStream_t)stream;
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 48;
    }
    const uint32_t bmt = pd_tcw_override > 0 ? (uint32_t)pd_tcw_override
                       : (N <= 32u ? 32u : N <= 64u ? 64u : N <= 96u ? 96u : 128u);
    const uint32_t ts = pd_tcw_shape_override > 0 ? (uint32_t)pd_tcw_shape_override : 2u;
    CUtensorMap* xm = nullptr;
    if (!pd_tcw_xmap(x16, K, N, bmt, &xm)) return -2;
    const uint32_t ntok = (N + bmt - 1u) / bmt, tiles = mtiles * ntok, nk = K / 128u;
    auto fold = [&](const float* part, uint32_t r0, uint32_t mt, uint32_t sk) {
        const uint32_t n = N * mt;
        pd_tcw_grp_reduce_kernel<<<(n + 255u) / 256u, 256u, 0, st>>>(part, g, N, r0, mt, sk);
        return pd_launch_status();
    };
    // a starved grid: every tile split over K into the stacked partial plane
    if (tiles < (uint32_t)nsm) {
        uint32_t sk = (uint32_t)nsm / tiles;
        if (sk > nk / 4u) sk = nk / 4u;
        if (sk >= 2u) {
            const uint32_t ck = (nk + sk - 1u) / sk;
            sk = (nk + ck - 1u) / ck;
        }
        float* part = sk >= 2u ? pd_nvf4_sk_scratch((size_t)sk * N * mtot, (size_t)8u * 64u * mtot, st)
                               : nullptr;
        if (part) {
            const int rc = pd_tcw_bmt<true>(bmt, ts, xm, nullptr, nullptr, nullptr, part, 1.0f, K,
                                            mtot, N, tiles, sk, st, PdTcwSpan{0u, tiles, mtot}, &g);
            return rc != 0 ? rc : fold(part, 0u, mtot, sk);
        }
    }
    // a thin last wave: the whole waves unsplit, the tail split over K
    const uint32_t whole = (tiles / (uint32_t)nsm) * (uint32_t)nsm, tail = tiles - whole;
    if (ntok == 1u && whole > 0u && tail > 0u && tail * 2u <= (uint32_t)nsm) {
        uint32_t ts2 = (uint32_t)nsm / tail;
        if (ts2 > nk / 2u) ts2 = nk / 2u;
        const uint32_t ck = (nk + ts2 - 1u) / ts2;
        ts2 = (nk + ck - 1u) / ck;
        const uint32_t mt = tail * 128u;
        float* part = ts2 >= 2u ? pd_nvf4_sk_scratch((size_t)ts2 * N * mt, (size_t)8u * 64u * mtot, st)
                                : nullptr;
        if (part) {
            int rc = pd_tcw_bmt<false>(bmt, ts, xm, nullptr, nullptr, nullptr, nullptr, 1.0f, K, mtot,
                                       N, (uint32_t)nsm, 1u, st, PdTcwSpan{0u, whole, mtot}, &g);
            if (rc != 0) return rc;
            rc = pd_tcw_bmt<true>(bmt, ts, xm, nullptr, nullptr, nullptr, part, 1.0f, K, mtot, N,
                                  tail, ts2, st, PdTcwSpan{whole, tail, mt}, &g);
            return rc != 0 ? rc : fold(part, whole * 128u, mt, ts2);
        }
    }
    const uint32_t grid = tiles < (uint32_t)nsm ? tiles : (uint32_t)nsm;
    return pd_tcw_bmt<false>(bmt, ts, xm, nullptr, nullptr, nullptr, nullptr, 1.0f, K, mtot, N, grid,
                             1u, st, PdTcwSpan{0u, tiles, mtot}, &g);
#endif
}

// Slot 1115: tcw over a fragment plane and staged bf16 rows landed as BF16
// (y16 [N][M]: the f32 landing rounded to nearest - the projection class of a
// bf16 residual stream, whose norm would round an f32 landing to the same
// value on read). tcw's shapes only, no bias, never a general K-split; -2
// elsewhere, and the caller lands f32.
PD_EXPORT
int pd_nvf4_gemm_tc16_o16(const void* data, const void* scale, const void* x16, void* y16,
                          float scale2, uint32_t K, uint32_t M, uint32_t N, void* stream) {
#ifndef PD_TCW_HOST
    (void)data; (void)scale; (void)x16; (void)y16; (void)scale2; (void)K; (void)M; (void)N;
    (void)stream;
    return -2;
#else
    if (!data || !scale || !x16 || !y16 || N == 0u || (M & 1u) != 0u) return -2;
    const int rc = pd_nvf4_tcw((const uint8_t*)data, (const uint8_t*)scale, nullptr, x16,
                               (float*)y16, scale2, K, M, N, (cudaStream_t)stream, 1u);
    return rc == -1 ? -2 : rc;
#endif
}
