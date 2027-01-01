// moe/nvf4_sorted.cuh - NVFP4 MoE over the SORTED layout: the sorted expert
// GEMMs, the sm_100 sorted-tile weight-only bf16 arm, and the decode
// multi-task expert GEMVs.
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Split out of quant/nvf4.cuh (see moe/nvf4_expert.cuh for the
// split and the domain reasoning).
//
// Include after moe/nvf4_expert.cuh.
//
// The sm_100 sorted-tile arm here is arch-gated, so it compiles to empty
// bodies on sm_120 - changes in this file need an sm_100 build to be verified
// at all.
// ---- NVFP4 MoE expert GEMMs over the sorted layout  ------
// The GEMV pair above is warp-per-(slot, row) with no cross-token tiling -
// profiled at 91% of nemotron's bulk-prefill GPU time (nemo-prefill3). These
// two kernels are the prefill class: moe_align groups the routed (token,
// pick) pairs into BM=32 sorted blocks per expert, and each CTA runs a
// 128-output-row x 32-token block-scale MMA tile that reads the expert's
// weight strip once per block instead of once per slot. Skeleton is
// pd_mxfp4_gemm_nv4_kernel verbatim (cp.async commit-group double buffer,
// KC=128, 2 CTAs/SM, kind::mxf4nvf4 m16n8k64) with the token side narrowed
// 128 -> 32 and gathered/scattered through the moe_align layout - per-acc
// K-accumulation order is identical to the dense kernel (kt ascending, k64
// ascending), which is what the bit-exact unit gates lean on. NUMERIC CLASS:
// activations ride nvf4 (W4A4) instead of the GEMV pair's f32 (W4A16) -
// quality-gated at the model level; decode stays on the
// GEMV pair (b=1 is bandwidth-bound, kernel shape not weight class).
// The warp-specialized mbarrier form (gate_up_bs precedent) is the follow-up
// if profiling shows the per-chunk barrier turnaround binding at 2 CTAs/SM.
//
// Rung 7: both kernels are templated on KB = K-chunk depth in
// 32-element blocks (KC = KB*32). KB=4 is the original KC=128 geometry;
// KB=8 (KC=256) doubles the per-row read granularity - the stream-pattern
// facts (block_scale_quant.cuh): 64 B reads at ~1.4 KB row
// stride run 940 GB/s, 128 B reads 1580. Unlike A4B, the doubled tile still
// fits two CTAs/SM here (46080 B dynamic smem at KB=8, under the ~50 KB/
// block sm_120a ceiling), so the full-CTA-barrier double buffer keeps its
// co-resident turnaround hiding and no warp-specialized rewrite is needed.
// Flattened (kt, k64) accumulate order is identical across KB - the
// bit-exact unit gates hold for both instantiations.
// PADDOCK_NV4M_KC128=1 pins the KB=4 arm (A/B kill switch).
#define PD_NV4M_BM 32u
// KB*16 B packed fp4 + KB*2 e4m3 scale bytes, padded to 16 B (KB=4 -> 80,
// the original PD_F4_WROW; KB=8 -> 144)
#define PD_NV4M_WROW(KB) ((((KB) * 18u) + 15u) & ~15u)
// 16 B scale header (KB*2 bytes used) + KB*16 B packed fp4
#define PD_NV4M_YROW(KB) (16u + (KB) * 16u)
#define PD_NV4M_SMEM(KB) \
    (2u * 128u * PD_NV4M_WROW(KB) + 2u * PD_NV4M_BM * PD_NV4M_YROW(KB))

static inline uint32_t pd_nv4m_kb() {
    static const uint32_t kb =
        (pd_env("PADDOCK_NV4M_KC128") != nullptr) ? 4u : 8u;
    return kb;
}
// NOTE: the SFOLD arm below is COMPILE-TIME only and every production launch
// passes false. It is not env-selectable deliberately - it wins only where the
// die is under-filled (see the entry), and a switch that picks a
// regime is a missing structure, not a fix. An out-of-tree bench is the one
// caller that instantiates it true.

// Sorted-tile expert up + squared-relu, re-quantized to nvf4 in REGISTERS:
// fq/fs are sorted-position indexed ([nb*32, ff/2] + [nb*32, ff/16]) - the
// down kernel's direct B input, no gather. B rows gather token activations
// (xq/xs, pd_quantize_nvf4 planes) via sorted_row; PAD columns compute on
// zero-filled tiles and emit exact-zero blocks (scale byte 0). Epilogue
// order matches the GEMV: scale2[e] first, then relu, then square; the
// per-16-along-ff quantize is the bs_gu epilogue's shuffle scheme with the
// nvf4 scale pick (amax/6 RN-e4m3, exactly pd_nvf4_quant8's math).
// SFOLD folds the e4m3 scale planes into the same cp.async pipeline as the
// packed data (Q8_0's mmq family already stages its scales that way, via
// pd_cpa4p). Without it the scale bytes are plain global loads issued after
// cp.async.wait_group and before __syncthreads - one full memory latency per
// K-chunk that nothing prefetches, covered only by the other resident CTA.
// 4-byte grain, because KB*2=16 does not divide the scale row (in_dim 2688 ->
// n_k16 168, 1856 -> 116) while 4 always does; src_ok=false zero-fills,
// matching the synchronous path's `: 0u` exactly, so the staged bytes - and
// therefore the result - are identical either way.
template <uint32_t KB, bool SFOLD>
__global__ void __launch_bounds__(256, 2) pd_nvf4_moe_up_relu2_bs_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ sorted_row,
    const uint32_t* __restrict__ block_expert, const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs, uint8_t* __restrict__ fq,
    uint8_t* __restrict__ fs, uint32_t in_dim, uint32_t ff) {
#if PD_BS_OK
    constexpr uint32_t WROW = PD_NV4M_WROW(KB);
    constexpr uint32_t YROW = PD_NV4M_YROW(KB);
    const uint32_t blk = blockIdx.x;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t row_base = blockIdx.y * 128u;

    extern __shared__ unsigned char pd_bs_sh[];
    unsigned char* wb0 = pd_bs_sh;
    unsigned char* wb1 = wb0 + 128u * WROW;
    unsigned char* yb0 = wb1 + 128u * WROW;
    unsigned char* yb1 = yb0 + PD_NV4M_BM * YROW;
    __shared__ uint32_t tok[PD_NV4M_BM];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t n_kb = in_dim >> 5;
    const uint32_t n_k16 = in_dim >> 4;
    const uint32_t nk = (in_dim + KB * 32u - 1u) / (KB * 32u);
    const size_t wrow0 = (size_t)e * ff + row_base;
    const bool sfold = SFOLD && (n_k16 & 3u) == 0u;

    if (tid < PD_NV4M_BM) tok[tid] = sorted_row[(size_t)blk * PD_NV4M_BM + tid];
    __syncthreads();

    float acc[4][4] = {};

    #define PD_NV4M_ISSUE_W(dst, kt)                                                  \
        for (uint32_t u = tid; u < 128u * KB; u += 256u) {                            \
            const uint32_t row = u / KB, seg = u % KB;                                \
            const bool ok = (row_base + row) < ff && (kt) * KB + seg < n_kb;          \
            pd_cp_async16((int*)((dst) + row * WROW + seg * 16u),                     \
                          data + (wrow0 + row) * (size_t)(in_dim >> 1) +              \
                              (kt) * (KB * 16u) + seg * 16u,                          \
                          ok);                                                        \
        }
    #define PD_NV4M_ISSUE_Y(dst, kt)                                                  \
        for (uint32_t u = tid; u < PD_NV4M_BM * KB; u += 256u) {                      \
            const uint32_t col = u / KB, seg = u % KB;                                \
            const uint32_t r = tok[col];                                              \
            const bool ok = r != PD_MOE_PAD && (kt) * KB + seg < n_kb;                \
            pd_cp_async16((int*)((dst) + col * YROW + 16u + seg * 16u),               \
                          xq + ((size_t)(ok ? r : 0u) * in_dim >> 1) +                \
                              (kt) * (KB * 16u) + seg * 16u,                          \
                          ok);                                                        \
        }
    #define PD_NV4M_ISSUE_WS(dst, kt)                                                 \
        for (uint32_t u = tid; u < 128u * (KB / 2u); u += 256u) {                     \
            const uint32_t row = u / (KB / 2u), q = u % (KB / 2u);                    \
            const bool ok = (row_base + row) < ff &&                                  \
                            (kt) * (KB * 2u) + q * 4u + 4u <= n_k16;                  \
            pd_cpa4p((dst) + row * WROW + KB * 16u + q * 4u,                          \
                     scale + (wrow0 + row) * (size_t)n_k16 + (kt) * (KB * 2u) +       \
                         q * 4u,                                                      \
                     ok);                                                             \
        }
    #define PD_NV4M_ISSUE_YS(dst, kt)                                                 \
        for (uint32_t u = tid; u < PD_NV4M_BM * (KB / 2u); u += 256u) {               \
            const uint32_t col = u / (KB / 2u), q = u % (KB / 2u);                    \
            const uint32_t r = tok[col];                                              \
            const bool ok = r != PD_MOE_PAD &&                                        \
                            (kt) * (KB * 2u) + q * 4u + 4u <= n_k16;                  \
            pd_cpa4p((dst) + col * YROW + q * 4u,                                     \
                     xs + (size_t)(ok ? r : 0u) * n_k16 + (kt) * (KB * 2u) + q * 4u,  \
                     ok);                                                             \
        }

    PD_NV4M_ISSUE_W(wb0, 0u)
    PD_NV4M_ISSUE_Y(yb0, 0u)
    if (sfold) { PD_NV4M_ISSUE_WS(wb0, 0u) PD_NV4M_ISSUE_YS(yb0, 0u) }
    asm volatile("cp.async.commit_group;");
    for (uint32_t kt = 0; kt < nk; ++kt) {
        unsigned char* tw = (kt & 1u) ? wb1 : wb0;
        unsigned char* ty = (kt & 1u) ? yb1 : yb0;
        if (kt + 1u < nk) {
            PD_NV4M_ISSUE_W((kt & 1u) ? wb0 : wb1, kt + 1u)
            PD_NV4M_ISSUE_Y((kt & 1u) ? yb0 : yb1, kt + 1u)
            if (sfold) {
                PD_NV4M_ISSUE_WS((kt & 1u) ? wb0 : wb1, kt + 1u)
                PD_NV4M_ISSUE_YS((kt & 1u) ? yb0 : yb1, kt + 1u)
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        if (!sfold) {   // e4m3 scale planes: W KB*2 bytes/row, Y 32 rows x KB*2
            for (uint32_t u = tid; u < 128u * KB * 2u; u += 256u) {
                const uint32_t row = u / (KB * 2u), kb16 = u % (KB * 2u);
                const bool wok = (row_base + row) < ff && kt * (KB * 2u) + kb16 < n_k16;
                tw[row * WROW + KB * 16u + kb16] =
                    wok ? scale[(wrow0 + row) * (size_t)n_k16 + kt * (KB * 2u) + kb16]
                        : 0u;
            }
            for (uint32_t u = tid; u < PD_NV4M_BM * KB * 2u; u += 256u) {
                const uint32_t row = u / (KB * 2u), kb16 = u % (KB * 2u);
                const uint32_t r = tok[row];
                const bool yok = r != PD_MOE_PAD && kt * (KB * 2u) + kb16 < n_k16;
                ty[row * YROW + kb16] =
                    yok ? xs[(size_t)r * n_k16 + kt * (KB * 2u) + kb16] : 0u;
            }
        }
        __syncthreads();

        uint32_t am[2][KB / 2u][4], sa[2][KB / 2u];
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t r0 = i0 + n * 16u + g;
            const uint32_t rs = (tq & 1u) ? r0 + 8u : r0;
            #pragma unroll
            for (uint32_t k64 = 0; k64 < KB / 2u; ++k64) {
                pd_ldm_x4(am[n][k64],
                          tw + (i0 + n * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u)) *
                                  WROW +
                              k64 * 32u + (lane >> 4) * 16u);
                sa[n][k64] =
                    *(const uint32_t*)(tw + rs * WROW + KB * 16u + k64 * 4u);
            }
        }
        #pragma unroll
        for (uint32_t j0 = 0; j0 < PD_NV4M_BM; j0 += 16u) {
            uint32_t bm[2u * (KB / 2u)];
            #pragma unroll
            for (uint32_t q = 0; q < KB / 4u; ++q)
                pd_ldm_x4(bm + q * 4u, ty + (j0 + joff + (lane & 7u)) * YROW + 16u +
                                           q * 64u + (lane >> 3) * 16u);
            const unsigned char* ysr = ty + (j0 + joff + g) * YROW;
            #pragma unroll
            for (uint32_t k64 = 0; k64 < KB / 2u; ++k64) {
                const uint32_t sb = *(const uint32_t*)(ysr + k64 * 4u);
                #pragma unroll
                for (uint32_t n = 0; n < 2u; ++n)
                    pd_nv4_mma(acc[(j0 >> 3) + n], am[n][k64][0], am[n][k64][1],
                               am[n][k64][2], am[n][k64][3], bm[k64 * 2u],
                               bm[k64 * 2u + 1u], sa[n][k64], sb);
            }
        }
        __syncthreads();
    }
    #undef PD_NV4M_ISSUE_W
    #undef PD_NV4M_ISSUE_Y
    #undef PD_NV4M_ISSUE_WS
    #undef PD_NV4M_ISSUE_YS

    // epilogue: v = relu(acc * scale2[e])^2, then nvf4 quantize per 16 ALONG
    // ff (the bs_gu shuffle scheme): at fixed token column the 16-block's
    // values live on this tq's 8 lanes (rows g and g+8); lane g assembles
    // byte g from its neighbours' e2m1 codes. PAD columns emit exact zeros.
    const float s2 = scale2[e];
    const uint32_t tmask = 0x11111111u << tq;  // the 8 lanes of this tq column
    #pragma unroll
    for (uint32_t j0 = 0; j0 < PD_NV4M_BM; j0 += 16u) {
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t rb = row_base + i0 + n * 16u;  // 16-block base row
            #pragma unroll
            for (uint32_t qc = 0; qc < 2u; ++qc) {
                const uint32_t c = j0 + joff + 2u * tq + qc;
                const bool pad = tok[c] == PD_MOE_PAD;
                const float a0 = acc[(j0 >> 3) + n][qc] * s2;
                const float a1 = acc[(j0 >> 3) + n][qc + 2u] * s2;
                const float r0v = fmaxf(a0, 0.0f);
                const float r1v = fmaxf(a1, 0.0f);
                const float v0 = pad ? 0.0f : r0v * r0v;  // row rb + g
                const float v1 = pad ? 0.0f : r1v * r1v;  // row rb + 8 + g
                float a = fmaxf(v0, v1);
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 4));
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 8));
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 16));
                float inv;
                const unsigned sbyte = pd_nvf4_scale(a, &inv);
                const uint32_t n0 = pd_e2m1_rn(v0 * inv);
                const uint32_t n1 = pd_e2m1_rn(v1 * inv);
                // lane g assembles byte g of the block: elems (2g, 2g+1) -
                // rows rb+2g,+2g+1 for g<4 (the n0 plane), rb+8+.. for g>=4.
                // Shuffle both planes and select locally (a shfl source lane
                // contributes its evaluation of the operand).
                const uint32_t m = (g & 3u) * 2u;
                const uint32_t lo0 = __shfl_sync(0xffffffffu, n0, m * 4u + tq);
                const uint32_t hi0 = __shfl_sync(0xffffffffu, n0, (m + 1u) * 4u + tq);
                const uint32_t lo1 = __shfl_sync(0xffffffffu, n1, m * 4u + tq);
                const uint32_t hi1 = __shfl_sync(0xffffffffu, n1, (m + 1u) * 4u + tq);
                const uint32_t lo = (g < 4u) ? lo0 : lo1;
                const uint32_t hi = (g < 4u) ? hi0 : hi1;
                if (rb < ff) {
                    const size_t srow = (size_t)blk * PD_NV4M_BM + c;
                    fq[srow * (ff >> 1) + (rb >> 1) + g] =
                        (unsigned char)(lo | (hi << 4));
                    if (g == 0)
                        fs[srow * (ff >> 4) + (rb >> 4)] = (unsigned char)sbyte;
                }
            }
        }
    }
#else
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)block_expert;
    (void)xq; (void)xs; (void)fq; (void)fs; (void)in_dim; (void)ff;
#endif
}

// ---- sorted-tile NVFP4 gate+up+SwiGLU (the qwen4exp routed pair) ---------
//
// The relu2 twin above with a SECOND weight plane and a SwiGLU epilogue.
// Why it exists: qwen4exp served its NVFP4 routed experts on
// `pd_q4x_moe_gu_swiglu`, a warp-per-output-row dot4 GEMV taking f32
// activations - W4A16, no tensor core, unsorted `idx`, row-major planes. That
// is the weakest class in this file, and it is not what the checkpoint asks
// for: modelopt's `group_nvfp4_routed_experts` declares `input_activations`
// 4-bit group 16, i.e. W4A4. The GEMV was paying GEMV cost to deliver MORE
// precision than the export was quantized for. (The MTP head's experts really
// are W4A16 - `group_w4a16_nvfp4_mtp_routed_experts` - so that lane keeps the
// GEMV, which is why this is an election and not a replacement.)
//
// Measured before it, serve phase census on a 4-row walk: MoE 34.3% of the
// walk at ~193 GB/s while the lm_head on the same walk ran ~234 - a dot4 GEMV
// cannot reach the pipe the mma path does.
//
// Geometry is the relu2 kernel's verbatim (BM=32 token columns x 128 output
// rows, 256 threads, 2-stage cp.async ring, flattened (kt, k64) accumulate
// order) so the numbers are the same class. Two differences, both forced:
//   - TWO accumulator sets (gate and up), +16 registers a thread;
//   - TWO staged weight planes a stage, so the shared budget doubles on the
//     W side. KB=4 (WROW=80) lands the pair at 4*128*80 + 2*32*80 = 46080 B,
//     which is EXACTLY the relu2 kernel's KB=8 single-plane budget - so the
//     occupancy class is unchanged (2 CTAs/SM) and KB=8 is not offered here.
// The epilogue quantize is the relu2 kernel's, verbatim, only the value
// differs: `g * sigmoid(g) * u` against `relu(a)^2`, matching
// pd_q4x_moe_gu_swiglu's math exactly (no bias, no clamp, alpha 1, up_add 0 -
// "qwen plain silu(g)*u" in pd_bs_gu_epilogue's terms).
#define PD_NV4M_GU_SMEM(KB) \
    (4u * 128u * PD_NV4M_WROW(KB) + 2u * PD_NV4M_BM * PD_NV4M_YROW(KB))

// The gate|up epilogue, shared by both kernels below: v = silu(g) * u (or
// the relu2 twin's math under MODE 0/2), then the relu2 kernel's nvf4
// quantize per 16 ALONG ff, verbatim (same shuffle scheme, same
// pd_nvf4_scale pick). row0 = this warp's first output row, col0 = its first
// token column (pair offset included); its n8 tiles sit 16 apart from col0.
template <uint32_t MODE, uint32_t WN>
__device__ __forceinline__ void pd_nv4m_gu_epilogue(
    const float (&accg)[WN / 4u][4], const float (&accu)[WN / 4u][4],
    const uint32_t* tok, float s2g, float s2u, uint8_t* __restrict__ fq,
    uint8_t* __restrict__ fs, size_t srow0, uint32_t row0, uint32_t col0, uint32_t ff,
    float gs_out = 0.0f, float lim = 0.0f) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t tmask = 0x11111111u << tq;
    #pragma unroll
    for (uint32_t j0 = 0; j0 < 2u * WN; j0 += 16u) {
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t rb = row0 + n * 16u;
            #pragma unroll
            for (uint32_t qc = 0; qc < 2u; ++qc) {
                const uint32_t c = col0 + j0 + 2u * tq + qc;
                const bool pad = tok[c] == PD_MOE_PAD;
                const float g0 = accg[(j0 >> 3) + n][qc] * s2g;
                const float g1 = accg[(j0 >> 3) + n][qc + 2u] * s2g;
                const float u0 = accu[(j0 >> 3) + n][qc] * s2u;
                const float u1 = accu[(j0 >> 3) + n][qc + 2u] * s2u;
                float v0, v1;
                if (MODE == 3u) {
                    // the clamped SwiGLU: silu(min(g, lim)) * clamp(u, -lim, lim)
                    const float h0 = fminf(g0, lim), h1 = fminf(g1, lim);
                    v0 = pad ? 0.0f : h0 * (1.0f / (1.0f + __expf(-h0))) * fminf(fmaxf(u0, -lim), lim);
                    v1 = pad ? 0.0f : h1 * (1.0f / (1.0f + __expf(-h1))) * fminf(fmaxf(u1, -lim), lim);
                } else if (MODE == 1u) {
                    v0 = pad ? 0.0f : g0 * (1.0f / (1.0f + __expf(-g0))) * u0;
                    v1 = pad ? 0.0f : g1 * (1.0f / (1.0f + __expf(-g1))) * u1;
                } else {
                    // the relu2 twin's epilogue verbatim, on ONE plane: mode 0
                    // exercises accg, mode 2 exercises accu. The plumbing gate
                    // at mode 0 passed byte-identical while never touching
                    // accu at all, so mode 2 is what isolates the up half.
                    const float x0 = (MODE == 0u) ? g0 : u0;
                    const float x1 = (MODE == 0u) ? g1 : u1;
                    const float r0 = fmaxf(x0, 0.0f), r1 = fmaxf(x1, 0.0f);
                    v0 = pad ? 0.0f : r0 * r0;
                    v1 = pad ? 0.0f : r1 * r1;
                }
                // SwiGLU is signed, relu^2 is not - the twin takes the raw
                // max, so match it exactly under the gate
                float a = (MODE == 1u || MODE == 3u) ? fmaxf(fabsf(v0), fabsf(v1)) : fmaxf(v0, v1);
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 4));
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 8));
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 16));
                float inv;
                // gs_out > 0: the block scale against the down's calibrated
                // per-tensor global (the checkpoint's input scale) - the
                // ModelOpt W4A4 recipe; 0 keeps the block-only scale
                const unsigned sbyte = gs_out > 0.0f ? pd_nvf4_scale_gs(a, gs_out, &inv)
                                                     : pd_nvf4_scale(a, &inv);
                const uint32_t n0 = pd_e2m1_rn(v0 * inv);
                const uint32_t n1 = pd_e2m1_rn(v1 * inv);
                const uint32_t m = (g & 3u) * 2u;
                const uint32_t lo0 = __shfl_sync(0xffffffffu, n0, m * 4u + tq);
                const uint32_t hi0 = __shfl_sync(0xffffffffu, n0, (m + 1u) * 4u + tq);
                const uint32_t lo1 = __shfl_sync(0xffffffffu, n1, m * 4u + tq);
                const uint32_t hi1 = __shfl_sync(0xffffffffu, n1, (m + 1u) * 4u + tq);
                const uint32_t lo = (g < 4u) ? lo0 : lo1;
                const uint32_t hi = (g < 4u) ? hi0 : hi1;
                if (rb < ff) {
                    const size_t srow = srow0 + c;
                    fq[srow * (ff >> 1) + (rb >> 1) + g] =
                        (unsigned char)(lo | (hi << 4));
                    if (g == 0)
                        fs[srow * (ff >> 4) + (rb >> 4)] = (unsigned char)sbyte;
                }
            }
        }
    }
}

// GATE: with SWIGLU=false the epilogue computes relu(gate)^2 and IGNORES the
// up plane, which is exactly `pd_nvf4_moe_up_relu2_bs_kernel`'s math over the
// same staging, mma and quantize. A byte-compare of fq/fs against that kernel
// therefore separates THIS kernel's plumbing from its SwiGLU epilogue - the
// one question a pipeline-vs-pipeline rel-l2 cannot answer. Production always
// instantiates true; the bench instantiates both.
template <uint32_t KB, uint32_t MODE = 1u>   // 0 = relu2(gate), 1 = swiglu, 2 = relu2(up), 3 = swiglu clamped at lim
__global__ void __launch_bounds__(256, 2) pd_nvf4_moe_gu_swiglu_bs_kernel(
    const uint8_t* __restrict__ gdata, const uint8_t* __restrict__ gscale,
    const float* __restrict__ gscale2, const uint8_t* __restrict__ udata,
    const uint8_t* __restrict__ uscale, const float* __restrict__ uscale2,
    const uint32_t* __restrict__ sorted_row,
    const uint32_t* __restrict__ block_expert, const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs, uint8_t* __restrict__ fq,
    uint8_t* __restrict__ fs, uint32_t in_dim, uint32_t ff,
    const float* __restrict__ gs_out = nullptr, float lim = 0.0f) {
#if PD_BS_OK
    constexpr uint32_t WROW = PD_NV4M_WROW(KB);
    constexpr uint32_t YROW = PD_NV4M_YROW(KB);
    const uint32_t blk = blockIdx.x;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t row_base = blockIdx.y * 128u;

    extern __shared__ unsigned char pd_bs_sh[];
    unsigned char* wg0 = pd_bs_sh;
    unsigned char* wg1 = wg0 + 128u * WROW;
    unsigned char* wu0 = wg1 + 128u * WROW;
    unsigned char* wu1 = wu0 + 128u * WROW;
    unsigned char* yb0 = wu1 + 128u * WROW;
    unsigned char* yb1 = yb0 + PD_NV4M_BM * YROW;
    __shared__ uint32_t tok[PD_NV4M_BM];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t n_kb = in_dim >> 5;
    const uint32_t n_k16 = in_dim >> 4;
    const uint32_t nk = (in_dim + KB * 32u - 1u) / (KB * 32u);
    const size_t wrow0 = (size_t)e * ff + row_base;

    if (tid < PD_NV4M_BM) tok[tid] = sorted_row[(size_t)blk * PD_NV4M_BM + tid];
    __syncthreads();

    float accg[4][4] = {};
    float accu[4][4] = {};

    // one plane's packed rows for chunk `kt` (the relu2 kernel's ISSUE_W with
    // the plane as a parameter - both planes share every index)
    #define PD_GU_ISSUE_W(dst, src, kt)                                           \
        for (uint32_t u = tid; u < 128u * KB; u += 256u) {                        \
            const uint32_t row = u / KB, seg = u % KB;                            \
            const bool ok = (row_base + row) < ff && (kt) * KB + seg < n_kb;      \
            pd_cp_async16((int*)((dst) + row * WROW + seg * 16u),                 \
                          (src) + (wrow0 + row) * (size_t)(in_dim >> 1) +         \
                              (kt) * (KB * 16u) + seg * 16u,                      \
                          ok);                                                    \
        }
    #define PD_GU_ISSUE_Y(dst, kt)                                                \
        for (uint32_t u = tid; u < PD_NV4M_BM * KB; u += 256u) {                  \
            const uint32_t col = u / KB, seg = u % KB;                            \
            const uint32_t r = tok[col];                                          \
            const bool ok = r != PD_MOE_PAD && (kt) * KB + seg < n_kb;            \
            pd_cp_async16((int*)((dst) + col * YROW + 16u + seg * 16u),           \
                          xq + ((size_t)(ok ? r : 0u) * in_dim >> 1) +            \
                              (kt) * (KB * 16u) + seg * 16u,                      \
                          ok);                                                    \
        }

    PD_GU_ISSUE_W(wg0, gdata, 0u)
    PD_GU_ISSUE_W(wu0, udata, 0u)
    PD_GU_ISSUE_Y(yb0, 0u)
    asm volatile("cp.async.commit_group;");
    for (uint32_t kt = 0; kt < nk; ++kt) {
        unsigned char* tg = (kt & 1u) ? wg1 : wg0;
        unsigned char* tu = (kt & 1u) ? wu1 : wu0;
        unsigned char* ty = (kt & 1u) ? yb1 : yb0;
        if (kt + 1u < nk) {
            PD_GU_ISSUE_W((kt & 1u) ? wg0 : wg1, gdata, kt + 1u)
            PD_GU_ISSUE_W((kt & 1u) ? wu0 : wu1, udata, kt + 1u)
            PD_GU_ISSUE_Y((kt & 1u) ? yb0 : yb1, kt + 1u)
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        // e4m3 scale planes, both weights and the activation - plain global
        // loads like the relu2 kernel's !sfold arm (the SFOLD ring variant is
        // not offered here: the gu pair already spends its stage budget on the
        // second plane, so there is no spare ring capacity to fold into)
        for (uint32_t u = tid; u < 128u * KB * 2u; u += 256u) {
            const uint32_t row = u / (KB * 2u), kb16 = u % (KB * 2u);
            const bool wok = (row_base + row) < ff && kt * (KB * 2u) + kb16 < n_k16;
            const size_t so = (wrow0 + row) * (size_t)n_k16 + kt * (KB * 2u) + kb16;
            tg[row * WROW + KB * 16u + kb16] = wok ? gscale[so] : 0u;
            tu[row * WROW + KB * 16u + kb16] = wok ? uscale[so] : 0u;
        }
        for (uint32_t u = tid; u < PD_NV4M_BM * KB * 2u; u += 256u) {
            const uint32_t row = u / (KB * 2u), kb16 = u % (KB * 2u);
            const uint32_t r = tok[row];
            const bool yok = r != PD_MOE_PAD && kt * (KB * 2u) + kb16 < n_k16;
            ty[row * YROW + kb16] =
                yok ? xs[(size_t)r * n_k16 + kt * (KB * 2u) + kb16] : 0u;
        }
        __syncthreads();

        uint32_t amg[2][KB / 2u][4], amu[2][KB / 2u][4];
        uint32_t sag[2][KB / 2u], sau[2][KB / 2u];
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t r0 = i0 + n * 16u + g;
            const uint32_t rs = (tq & 1u) ? r0 + 8u : r0;
            const uint32_t wo =
                (i0 + n * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u)) * WROW;
            #pragma unroll
            for (uint32_t k64 = 0; k64 < KB / 2u; ++k64) {
                pd_ldm_x4(amg[n][k64], tg + wo + k64 * 32u + (lane >> 4) * 16u);
                pd_ldm_x4(amu[n][k64], tu + wo + k64 * 32u + (lane >> 4) * 16u);
                sag[n][k64] = *(const uint32_t*)(tg + rs * WROW + KB * 16u + k64 * 4u);
                sau[n][k64] = *(const uint32_t*)(tu + rs * WROW + KB * 16u + k64 * 4u);
            }
        }
        #pragma unroll
        for (uint32_t j0 = 0; j0 < PD_NV4M_BM; j0 += 16u) {
            uint32_t bm[2u * (KB / 2u)];
            #pragma unroll
            for (uint32_t q = 0; q < KB / 4u; ++q)
                pd_ldm_x4(bm + q * 4u, ty + (j0 + joff + (lane & 7u)) * YROW + 16u +
                                           q * 64u + (lane >> 3) * 16u);
            const unsigned char* ysr = ty + (j0 + joff + g) * YROW;
            #pragma unroll
            for (uint32_t k64 = 0; k64 < KB / 2u; ++k64) {
                const uint32_t sb = *(const uint32_t*)(ysr + k64 * 4u);
                #pragma unroll
                for (uint32_t n = 0; n < 2u; ++n) {
                    pd_nv4_mma(accg[(j0 >> 3) + n], amg[n][k64][0], amg[n][k64][1],
                               amg[n][k64][2], amg[n][k64][3], bm[k64 * 2u],
                               bm[k64 * 2u + 1u], sag[n][k64], sb);
                    pd_nv4_mma(accu[(j0 >> 3) + n], amu[n][k64][0], amu[n][k64][1],
                               amu[n][k64][2], amu[n][k64][3], bm[k64 * 2u],
                               bm[k64 * 2u + 1u], sau[n][k64], sb);
                }
            }
        }
        __syncthreads();
    }
    #undef PD_GU_ISSUE_W
    #undef PD_GU_ISSUE_Y

    pd_nv4m_gu_epilogue<MODE, 16u>(accg, accu, tok, gscale2[e], uscale2[e], fq, fs,
                                   (size_t)blk * PD_NV4M_BM, row_base + i0, joff, ff,
                                   gs_out != nullptr ? gs_out[e] : 0.0f, lim);
#else
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)sorted_row; (void)block_expert; (void)xq; (void)xs;
    (void)fq; (void)fs; (void)in_dim; (void)ff; (void)gs_out;
#endif
}

// The gate|up pair on an ST-deep ring over BT-token blocks: the kernel
// above's mma sequence a column and its epilogue, so every (token, slot)
// lands the bytes the kernel above lands at 32-token blocks.
// A chunk's scales ride the ring with its packed planes (one KB*2-byte copy a
// row, so in_dim % (KB*32) == 0 is required - every chunk is whole), and a chunk
// costs ONE barrier: wait for chunk kt, barrier (which also retires everyone's
// reads of the buffer chunk kt + ST - 1 lands in), issue it, compute kt.
#define PD_NV4M_GU_MS_SMEM(KB, BT, ST) \
    ((ST) * (2u * 128u * PD_NV4M_WROW(KB) + (BT) * PD_NV4M_YROW(KB)))
template <uint32_t KB, uint32_t BT, uint32_t WN, uint32_t ST, uint32_t PFW = 128u,
          uint32_t LA = 2u, uint32_t MODE = 1u>
__global__ void __launch_bounds__(4u * BT / WN * 32u,
                                  PD_NV4M_GU_MS_SMEM(KB, BT, ST) <= 46080u ? 2 : 1)
pd_nvf4_moe_gu_swiglu_ms_kernel(
    const uint8_t* __restrict__ gdata, const uint8_t* __restrict__ gscale,
    const float* __restrict__ gscale2, const uint8_t* __restrict__ udata,
    const uint8_t* __restrict__ uscale, const float* __restrict__ uscale2,
    const uint32_t* __restrict__ sorted_row,
    const uint32_t* __restrict__ block_expert, const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs, uint8_t* __restrict__ fq,
    uint8_t* __restrict__ fs, uint32_t in_dim, uint32_t ff,
    const float* __restrict__ gs_out = nullptr, float lim = 0.0f) {
#if PD_BS_OK
    constexpr uint32_t WROW = PD_NV4M_WROW(KB);
    constexpr uint32_t YROW = PD_NV4M_YROW(KB);
    constexpr uint32_t NT = 4u * BT / WN * 32u;
    constexpr uint32_t SS = 2u * 128u * WROW + BT * YROW;
    // 1-D grid, row tile fastest: the tiles of one token block run side by
    // side (its gathered rows are read from DRAM once, not once a tile) and
    // the blocks of one expert stay a few CTAs apart (its strip stays in L2)
    const uint32_t n_rt = (ff + 127u) / 128u;
    const uint32_t blk = blockIdx.x / n_rt;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t row_base = (blockIdx.x % n_rt) * 128u;

    extern __shared__ unsigned char pd_bs_sh[];
    __shared__ uint32_t tok[BT];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = ((warp >> 1) & 3u) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t tb = (warp >> 3) * (2u * WN);
    const uint32_t n_kb = in_dim >> 5;
    const uint32_t n_k16 = in_dim >> 4;
    const uint32_t nk = (in_dim + KB * 32u - 1u) / (KB * 32u);
    const size_t wrow0 = (size_t)e * ff + row_base;

    if (tid < BT) tok[tid] = sorted_row[(size_t)blk * BT + tid];

    // DRAM sees what is PREFETCHED, not what the ring copies: 64 B of each
    // 1280 B row a chunk streams ~200 GB/s on GB10, whole lines a window
    // ahead ~250. So the CTA's scale rows (contiguous, 128 x n_k16 B a plane)
    // go to L2 whole now, and each weight row PFW bytes at a time, LA windows
    // ahead of the ring; the ring's copies then hit L2.
    const uint32_t nrow = ff - row_base < 128u ? ff - row_base : 128u;
    {
        const uint8_t* s0 = gscale + wrow0 * n_k16;
        const uint8_t* s1 = uscale + wrow0 * n_k16;
        const uint32_t bytes = nrow * n_k16;
        for (uint32_t o = tid * 128u; o < bytes + 127u; o += NT * 128u) {
            const uint32_t oc = o < bytes ? o : bytes - 1u;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(s0 + oc));
            asm volatile("prefetch.global.L2 [%0];" ::"l"(s1 + oc));
        }
    }
    const uint32_t rowb = in_dim >> 1;
    auto prefetch_w = [&](uint32_t byte0) {
        constexpr uint32_t L = PFW ? PFW / 128u : 1u;   // lines a row a window
        for (uint32_t q = tid; q < nrow * L; q += NT) {
            const uint32_t row = q / L, l = q % L;
            if (byte0 + l * 128u >= rowb) continue;   // a row's tail window
            const size_t o = (wrow0 + row) * (size_t)rowb + byte0 + l * 128u;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(gdata + o));
            asm volatile("prefetch.global.L2 [%0];" ::"l"(udata + o));
        }
    };
    if constexpr (PFW != 0u) {
        #pragma unroll
        for (uint32_t w = 0; w < LA; ++w)
            if (w * PFW < rowb) prefetch_w(w * PFW);
    }
    __syncthreads();

    // Fixed issue slots, resolved once: the K loop only advances them by kt.
    // The token gather and the PAD tests read tok[] HERE, never in the loop -
    // an LDS there queues behind the chunk's ldmatrix and stalls the issue.
    // Scales go KB*2 bytes (one 8 or 16 B copy) a row a chunk; the launcher
    // guarantees in_dim % (KB*32) == 0. Work splits so no warp carries the whole tail:
    // W scales on threads [0, 128), Y scales on [128, 128 + BT), the Y rows
    // from NT/2 up, W rows on all.
    static_assert(KB == 4u || KB == 8u, "scale slots are one 8 or 16 B copy");
    constexpr uint32_t WI = 128u * KB / NT, YI = (BT * KB + NT - 1u) / NT;
    size_t woff[WI];
    uint32_t wdst[WI], wseg[WI];
    bool wrow_ok[WI];
    #pragma unroll
    for (uint32_t i = 0; i < WI; ++i) {
        const uint32_t u = tid + i * NT, row = u / KB;
        wseg[i] = u % KB;
        wdst[i] = row * WROW + wseg[i] * 16u;
        woff[i] = (wrow0 + row) * (size_t)(in_dim >> 1) + wseg[i] * 16u;
        wrow_ok[i] = row_base + row < ff;
    }
    const bool ws_on = tid < 128u && row_base + tid < ff;
    const size_t wsoff = (wrow0 + tid) * (size_t)n_k16;
    const uint32_t ysrow = tid - 128u;
    const bool ys_on = tid >= 128u && ysrow < BT && tok[ysrow < BT ? ysrow : 0u] != PD_MOE_PAD;
    const size_t ysoff = ys_on ? (size_t)tok[ysrow] * n_k16 : 0u;
    size_t yoff[YI];
    uint32_t ydst[YI], yseg[YI];
    bool y_on[YI];
    #pragma unroll
    for (uint32_t i = 0; i < YI; ++i) {
        const uint32_t u = (tid + NT / 2u) % NT + i * NT, col = u / KB;
        const uint32_t r = u < BT * KB ? tok[col] : PD_MOE_PAD;
        yseg[i] = u % KB;
        ydst[i] = col * YROW + 16u + yseg[i] * 16u;
        y_on[i] = r != PD_MOE_PAD;
        yoff[i] = y_on[i] ? (size_t)r * (in_dim >> 1) + yseg[i] * 16u : 0u;
        // a slot past the tile copies nothing and zero-fills nothing
        if (u >= BT * KB) ydst[i] = ~0u;
    }
    // n8 tiles that hold a live column (align fills a block's live rows first)
    bool tlive[2u * WN / 16u];
    #pragma unroll
    for (uint32_t j = 0; j < 2u * WN / 16u; ++j) tlive[j] = tok[tb + j * 16u + joff] != PD_MOE_PAD;

    // chunk kt -> its ring slot; PAD and out-of-range zero-fill
    auto issue = [&](uint32_t kt) {
        unsigned char* wg = pd_bs_sh + (kt % ST) * SS;
        unsigned char* wu = wg + 128u * WROW;
        unsigned char* yb = wu + 128u * WROW;
        #pragma unroll
        for (uint32_t i = 0; i < WI; ++i) {
            const bool ok = wrow_ok[i] && kt * KB + wseg[i] < n_kb;
            const size_t o = woff[i] + kt * (KB * 16u);
            pd_cp_async16((int*)(wg + wdst[i]), gdata + o, ok);
            pd_cp_async16((int*)(wu + wdst[i]), udata + o, ok);
        }
        auto scopy = [](unsigned char* d, const uint8_t* src, bool ok) {
            if constexpr (KB == 4u) pd_cpa8p(d, src, ok);
            else pd_cp_async16((int*)d, src, ok);
        };
        if (tid < 128u) {
            const size_t o = wsoff + kt * (KB * 2u);
            scopy(wg + tid * WROW + KB * 16u, gscale + o, ws_on);
            scopy(wu + tid * WROW + KB * 16u, uscale + o, ws_on);
        } else if (ysrow < BT) {
            scopy(yb + ysrow * YROW, xs + ysoff + kt * (KB * 2u), ys_on);
        }
        #pragma unroll
        for (uint32_t i = 0; i < YI; ++i) {
            if (ydst[i] == ~0u) continue;
            const bool ok = y_on[i] && kt * KB + yseg[i] < n_kb;
            pd_cp_async16((int*)(yb + ydst[i]), xq + yoff[i] + kt * (KB * 16u), ok);
        }
    };

    float accg[WN / 4u][4] = {};
    float accu[WN / 4u][4] = {};
    #pragma unroll
    for (uint32_t s = 0; s + 1u < ST; ++s) {
        if (s < nk) issue(s);
        asm volatile("cp.async.commit_group;");
    }
    for (uint32_t kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group %0;" ::"n"(ST - 2u));
        __syncthreads();
        if constexpr (PFW != 0u) {
            const uint32_t b0 = kt * (KB * 16u);
            if (b0 % PFW == 0u && b0 + LA * PFW < rowb) prefetch_w(b0 + LA * PFW);
        }
        if (kt + ST - 1u < nk) issue(kt + ST - 1u);
        asm volatile("cp.async.commit_group;");
        const unsigned char* tg = pd_bs_sh + (kt % ST) * SS;
        const unsigned char* tu = tg + 128u * WROW;
        const unsigned char* ty = tu + 128u * WROW;

        // k64 PAIRS outermost (one B ldmatrix covers a pair): an
        // accumulator still sees k64 ascending, and only one pair's A
        // fragments are live - what lets KB=8 fit
        #pragma unroll
        for (uint32_t kp = 0; kp < KB / 4u; ++kp) {
            uint32_t amg[2][2][4], amu[2][2][4];
            uint2 sag[2], sau[2];
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                const uint32_t r0 = i0 + n * 16u + g;
                const uint32_t rs = (tq & 1u) ? r0 + 8u : r0;
                const uint32_t wo =
                    (i0 + n * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u)) * WROW;
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint32_t k64 = kp * 2u + h;
                    pd_ldm_x4(amg[n][h], tg + wo + k64 * 32u + (lane >> 4) * 16u);
                    pd_ldm_x4(amu[n][h], tu + wo + k64 * 32u + (lane >> 4) * 16u);
                }
                sag[n] = *(const uint2*)(tg + rs * WROW + KB * 16u + kp * 8u);
                sau[n] = *(const uint2*)(tu + rs * WROW + KB * 16u + kp * 8u);
            }
            #pragma unroll
            for (uint32_t j0 = 0; j0 < 2u * WN; j0 += 16u) {
                if (!tlive[j0 / 16u]) continue;
                uint32_t bm[4];
                pd_ldm_x4(bm, ty + (tb + j0 + joff + (lane & 7u)) * YROW + 16u + kp * 64u +
                                  (lane >> 3) * 16u);
                const uint2 sbp = *(const uint2*)(ty + (tb + j0 + joff + g) * YROW + kp * 8u);
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint32_t sb = h ? sbp.y : sbp.x;
                    #pragma unroll
                    for (uint32_t n = 0; n < 2u; ++n) {
                        pd_nv4_mma(accg[(j0 >> 3) + n], amg[n][h][0], amg[n][h][1],
                                   amg[n][h][2], amg[n][h][3], bm[h * 2u], bm[h * 2u + 1u],
                                   h ? sag[n].y : sag[n].x, sb);
                        pd_nv4_mma(accu[(j0 >> 3) + n], amu[n][h][0], amu[n][h][1],
                                   amu[n][h][2], amu[n][h][3], bm[h * 2u], bm[h * 2u + 1u],
                                   h ? sau[n].y : sau[n].x, sb);
                    }
                }
            }
        }
    }
    pd_nv4m_gu_epilogue<MODE, WN>(accg, accu, tok, gscale2[e], uscale2[e], fq, fs,
                                  (size_t)blk * BT, row_base + i0, tb + joff, ff,
                                  gs_out != nullptr ? gs_out[e] : 0.0f, lim);
#else
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)sorted_row; (void)block_expert; (void)xq; (void)xs;
    (void)fq; (void)fs; (void)in_dim; (void)ff; (void)gs_out;
#endif
}

#ifdef PD_BS_HOST
// defined below with the relu2 twin's election - declared here because this
// launcher sits above it in the file
static bool pd_nv4t_arm();
#endif

static int pd_nvf4_moe_gu_swiglu_bs_go(const void* gdata, const void* gscale,
                                       const void* gscale2, const void* udata,
                                       const void* uscale, const void* uscale2,
                                       const void* sorted_row, const void* block_expert,
                                       const void* xq, const void* xs, void* fq, void* fs,
                                       uint32_t in_dim, uint32_t ff, uint32_t nblocks,
                                       const float* gs_out, void* stream) {
// PD_BS_HOST, not PD_BS_OK: the latter is the DEVICE arch guard and is false
// while the host half of this TU compiles, so guarding the launcher with it
// makes every call return cudaErrorNotSupported on a die that supports the
// kernel perfectly well. Measured the hard way - the first serve A/B of this
// pair failed every rep with CUDA 801 and the kernel never ran once.
#ifndef PD_BS_HOST
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)sorted_row; (void)block_expert; (void)xq; (void)xs;
    (void)fq; (void)fs; (void)in_dim; (void)ff; (void)nblocks; (void)gs_out; (void)stream;
    return cudaErrorNotSupported;
#else
    if (nblocks == 0 || ff == 0) return 0;
    // ARM: packed-fp4 tensor core only. The relu2 twin answers a die without
    // one by falling back to its weight-only bf16 tile arm; this pair has no
    // such twin, so it REFUSES rather than issue an mma that raises
    // illegal-instruction there. cc12-only as a set, the same law the _st
    // family carries - the caller keeps the W4A16 GEMV on every other die.
    if (pd_nv4t_arm()) return cudaErrorNotSupported;
    // the mma path needs whole 32-element K blocks and the epilogue whole
    // 16-row ff blocks; anything else belongs on the GEMV
    if ((in_dim & 31u) != 0 || (ff & 15u) != 0) return cudaErrorInvalidValue;
    constexpr uint32_t KB = 4u;   // see PD_NV4M_GU_SMEM: two planes at KB=8 would
                                  // halve occupancy for no extra reuse
    const uint32_t smem = PD_NV4M_GU_SMEM(KB);
    dim3 grid(nblocks, (ff + 127u) / 128u);
    cudaFuncSetAttribute(pd_nvf4_moe_gu_swiglu_bs_kernel<KB>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    pd_nvf4_moe_gu_swiglu_bs_kernel<KB, 1u><<<grid, 256, smem, (cudaStream_t)stream>>>(
        (const uint8_t*)gdata, (const uint8_t*)gscale, (const float*)gscale2,
        (const uint8_t*)udata, (const uint8_t*)uscale, (const float*)uscale2,
        (const uint32_t*)sorted_row, (const uint32_t*)block_expert,
        (const uint8_t*)xq, (const uint8_t*)xs, (uint8_t*)fq, (uint8_t*)fs,
        in_dim, ff, gs_out);
    return pd_launch_status();
#endif
}

PD_EXPORT
int pd_nvf4_moe_gu_swiglu_bs(const void* gdata, const void* gscale,
                             const void* gscale2, const void* udata,
                             const void* uscale, const void* uscale2,
                             const void* sorted_row, const void* block_expert,
                             const void* xq, const void* xs, void* fq, void* fs,
                             uint32_t in_dim, uint32_t ff, uint32_t nblocks,
                             void* stream) {
    return pd_nvf4_moe_gu_swiglu_bs_go(gdata, gscale, gscale2, udata, uscale, uscale2,
                                       sorted_row, block_expert, xq, xs, fq, fs, in_dim, ff,
                                       nblocks, nullptr, stream);
}

// slot 1084: slot 631 whose SwiGLU output is quantized against the down's
// calibrated global - `gs_out[e]`, the block's expert's (ModelOpt's 1 /
// input_scale, one per expert: a QAD export's spread up to 12x within a
// layer) - the W4A4 recipe the checkpoint's scales were made for. The gate /
// up `*scale2` planes the caller passes carry the input side's global
// (scale2 * input_scale), so the accumulators come out in real units; the
// down's carry its own the same way.
PD_EXPORT
int pd_nvf4_moe_gu_swiglu_bs_gs(const void* gdata, const void* gscale,
                                const void* gscale2, const void* udata,
                                const void* uscale, const void* uscale2,
                                const void* sorted_row, const void* block_expert,
                                const void* xq, const void* xs, void* fq, void* fs,
                                uint32_t in_dim, uint32_t ff, uint32_t nblocks,
                                const void* gs_out, void* stream) {
    if (gs_out == nullptr) return cudaErrorInvalidValue;
    return pd_nvf4_moe_gu_swiglu_bs_go(gdata, gscale, gscale2, udata, uscale, uscale2,
                                       sorted_row, block_expert, xq, xs, fq, fs, in_dim, ff,
                                       nblocks, (const float*)gs_out, stream);
}

// ---- sm_100 sorted-tile MoE: WEIGHT-ONLY bf16 tensor cores ----------------
// The datacenter-Blackwell arm of the *_bs pair.
//
// CORRECTED -- READ this before REUSING the old CLAIM. This block
// used to say "B200 has no NATIVE PACKED-FP4 TENSOR CORE", citing a raw-PTX
// probe that got illegal-instruction from
// `tcgen05.mma kind::mxf4nvf4`, and citing engines falling back to Marlin.
// Both halves are false:
//   - FlashInfer ships a CuteDSL NVFP4 GEMM for this die
//     (Sm100BlockScaledPersistentDenseGemmKernel), and that is what a tuned
//     NVFP4 decode path actually runs.
//   - The instruction runs here. A probe builds CUTLASS 4.5's
//     `KernelTmaWarpSpecialized1SmNvf4Sm100` for sm_100a and measures it on
//     this die: gate|up (n=34816,k=5120,m=32) 26.83 us, down
//     (n=5120,k=17408) 22.67 us, L2-honest 4-clone rotation.
// So the old probe was wrong about the hardware, not the hardware about the
// probe -- the likely cause is raw-PTX operand/scale-descriptor layout, which
// CUTLASS gets right. The weight-only bf16 arm below stays (it is still the
// right arm for a die with no fp4 MMA, and it is what the MoE lane ships),
// but "B200 cannot do packed fp4" must not be quoted from here again.
//
// Class of the arm below: weight-only, exactly like Marlin's.
//
// Class: W4A16-in-bf16. Both operands are dequantized nvf4 -- weights from
// (data, scale, scale2[e]) and activations from the caller's own
// (xq, xs) nvf4 planes -- folded to bf16 and fed to ordinary m16n8k16
// bf16 mma with f32 accumulate. The e2m1 x e4m3 product is exactly
// representable in bf16 (e2m1 carries <=3 significant bits, e4m3 4, and bf16
// has 8), so the dequant itself is lossless; only the accumulation order
// differs from the sm_120a hardware path, which is why this arm is
// tolerance-gated against the dense reference rather than bit-exact against
// the *_bs pair.
//
// ABI is the *_bs ABI verbatim, deliberately: has_nvf4_moe_bs() then reports
// true on this die, nemotron's class_ok passes, and forward.rs's prefill
// takes its `moe_bs` arm with no call-site change. That arm is the whole
// point -- the false arm runs nvf4_moe_up_relu2/down_acc, which are
// DECODE-class scalar FFMA kernels, over every prompt token, and that is
// where nemotron's 465 ms c1 TTFT goes.
//
// Geometry mirrors the sm_120a twin so the epilogue is reusable UNCHANGED:
// 256 threads, 128 weight rows x PD_NV4M_BM(32) sorted tokens per CTA, warp
// grid i0=(warp>>1)*32 / joff=(warp&1)*8. The m16n8 f32 accumulator layout is
// identical for every mma.sync K-size and input format -- c0/c1 are row g,
// c2/c3 row g+8, cols 2*tq+qc -- so acc[2*jg + rg] indexes exactly what the
// block-scale kernel's acc[(j0>>3)+n] did.
#if PD_NV4_OK && PD_BF16MMA_OK
#define PD_NV4T_OK 1
#else
#define PD_NV4T_OK 0
#endif

// smem: ST buffers of (128 weight rows + 32 token cols) x KPAD bf16
#define PD_NV4T_SMEM(ST, KT) \
    ((ST) * (128u + PD_NV4M_BM) * ((KT) + 8u) * (uint32_t)sizeof(__nv_bfloat16))

#ifdef PD_BS_HOST
// True when this die must take the weight-only bf16 tile arm: the block-scale
// *_bs kernels are sm_120a SASS, and no other die implements packed-fp4 MMA.
static bool pd_nv4t_arm() {
    static const bool v = [] {
        return !pd_dev_bs_sass() && pd_env("PADDOCK_NO_NV4TILE") == nullptr;
    }();
    return v;
}
// K-tile for the bf16 tile arm. KT sets how many contiguous BYTES of a weight
// row one k-step reads: KT nvf4 elements = KT/2 bytes. At KT=64 that is 32 B,
// so a warp's 32 threads touch EIGHT different rows as eight separate sectors
// - a c8 decode attribution had the up kernel at 171 us for ~100 MB of
// expert weights, i.e. 7% of the card's bandwidth. Wider KT trades smem (and so
// CTAs/SM) for coalescing and for fewer k-steps. Elected by measurement, not
// assumption; PADDOCK_NV4T_KT overrides for the A/B.
static uint32_t pd_nv4t_kt() {
    static const uint32_t v = [] {
        const char* e = pd_env("PADDOCK_NV4T_KT");
        if (e) { const uint32_t k = (uint32_t)atoi(e); if (k == 64u || k == 128u) return k; }
        return 128u;
    }();
    return v;
}
#endif

#if PD_NV4T_OK
// 16 nvf4 elements (one scale block) -> 16 bf16, s folded. The nibble decode
// is pd_nvf4_gemv's prmt pair verbatim (T0/T1), so this arm and the scalar
// lane dequantize bit-identically.
__device__ __forceinline__ void pd_nv4t_deq16(uint64_t wq, float s,
                                              __nv_bfloat16* out) {
    constexpr uint32_t T0 = 0x3C383000u, T1 = 0x4C484440u;
    #pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        const uint32_t wb = (uint32_t)(wq >> (16u * q)) & 0xFFFFu;
        const uint32_t v = (wb & 0xFu) | ((wb & 0xF0u) << 4)
                         | ((wb & 0xF00u) << 8) | ((wb & 0xF000u) << 12);
        const uint32_t mag = v & 0x07070707u;
        const uint32_t tt = (mag | (mag >> 4)) & 0x00FF00FFu;
        const uint32_t e4 = __byte_perm(T0, T1, (tt | (tt >> 8)) & 0xFFFFu)
                          | ((v & 0x08080808u) << 4);
        const __nv_fp8_e4m3* eb = reinterpret_cast<const __nv_fp8_e4m3*>(&e4);
        #pragma unroll
        for (uint32_t e = 0; e < 4u; ++e)
            out[q * 4u + e] = __float2bfloat16((float)eb[e] * s);
    }
}
#endif

template <uint32_t ST, uint32_t KT>
__global__ void __launch_bounds__(256) pd_nv4t_moe_up_relu2_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ sorted_row,
    const uint32_t* __restrict__ block_expert, const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs, uint8_t* __restrict__ fq,
    uint8_t* __restrict__ fs, uint32_t in_dim, uint32_t ff) {
#if PD_NV4T_OK
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t GPR = KT / 16u;                 // scale blocks per row
    constexpr uint32_t NTH = 256u;
    constexpr uint32_t WROWS = 128u;                   // weight rows per CTA
    constexpr uint32_t AIT = (WROWS * GPR + NTH - 1u) / NTH;
    constexpr uint32_t BIT = (PD_NV4M_BM * GPR + NTH - 1u) / NTH;
    static_assert(KT % 16u == 0u, "KT k16-multiple");

    const uint32_t blk = blockIdx.x;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t row_base = blockIdx.y * WROWS;

    extern __shared__ __align__(16) __nv_bfloat16 pd_nv4t_sh[];
    auto sh_w = reinterpret_cast<__nv_bfloat16(*)[WROWS * KPAD]>(pd_nv4t_sh);
    auto sh_y = reinterpret_cast<__nv_bfloat16(*)[PD_NV4M_BM * KPAD]>(
        pd_nv4t_sh + ST * WROWS * KPAD);
    __shared__ uint32_t tok[PD_NV4M_BM];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t n_kh = in_dim >> 1;                 // packed bytes per row
    const uint32_t n_k16 = in_dim >> 4;                // scale bytes per row
    const size_t wrow0 = (size_t)e * ff + row_base;
    const __nv_bfloat16 bzero = __float2bfloat16(0.0f);

    __shared__ uint32_t livemask;
    if (tid < PD_NV4M_BM) tok[tid] = sorted_row[(size_t)blk * PD_NV4M_BM + tid];
    __syncthreads();
    // OCCUPANCY GUARD. moe_align gives almost every expert its
    // own block, so at DECODE shapes the sorted plane is nearly empty: at
    // r=8, top-k 6 over 128 experts the c8 trace showed grid=(260,15) = 3900
    // CTAs carrying ~56 live rows across 260x32 = 8320 slots, i.e. 0.67%.
    // Blocks whose 32 slots are all pad were still running a full
    // 128x32xin_dim tile and writing zeros. Skipping them is safe because the
    // down half skips the same blocks (same tok[]), so nobody reads the fq/fs
    // this leaves unwritten.
    if (tid == 0) {
        uint32_t m = 0;
        for (uint32_t i = 0; i < PD_NV4M_BM; ++i)
            if (tok[i] != PD_MOE_PAD) m |= 1u << i;
        livemask = m;
    }
    __syncthreads();
    if (livemask == 0u) return;
    // per-8-column-group liveness: a warp's two n8 fragments. A group that is
    // all pad contributes only zeros, which the epilogue writes anyway from a
    // zero accumulator - so its B load and mma are pure waste.
    const bool jg_live[2] = {
        ((livemask >> (0u * 16u + joff)) & 0xFFu) != 0u,
        ((livemask >> (1u * 16u + joff)) & 0xFFu) != 0u};

    // split load/store so every long-latency global read of stage k+ST-1 is
    // in flight across compute(k) - the gemm_tc staging pattern
    uint64_t a_wq[AIT]; float a_s[AIT]; bool a_ok[AIT];
    uint64_t b_wq[BIT]; float b_s[BIT]; bool b_ok[BIT];
    auto stage_load = [&](uint32_t k0) {
        #pragma unroll
        for (uint32_t it = 0; it < AIT; ++it) {
            const uint32_t i = tid + it * NTH;
            const uint32_t row = i / GPR, g16 = (i % GPR) * 16u;
            const uint32_t gk = k0 + g16;
            const bool ok = i < WROWS * GPR && (row_base + row) < ff && gk < in_dim;
            a_ok[it] = ok;
            a_wq[it] = ok ? *reinterpret_cast<const uint64_t*>(
                                data + (wrow0 + row) * (size_t)n_kh + (gk >> 1))
                          : 0ull;
            a_s[it] = ok ? (float)reinterpret_cast<const __nv_fp8_e4m3&>(
                               scale[(wrow0 + row) * (size_t)n_k16 + (gk >> 4)])
                         : 0.0f;
        }
        #pragma unroll
        for (uint32_t it = 0; it < BIT; ++it) {
            const uint32_t i = tid + it * NTH;
            const uint32_t col = i / GPR, g16 = (i % GPR) * 16u;
            const uint32_t gk = k0 + g16;
            const uint32_t r = (i < PD_NV4M_BM * GPR) ? tok[col] : PD_MOE_PAD;
            const bool ok = i < PD_NV4M_BM * GPR && r != PD_MOE_PAD && gk < in_dim;
            b_ok[it] = ok;
            b_wq[it] = ok ? *reinterpret_cast<const uint64_t*>(
                                xq + (size_t)r * n_kh + (gk >> 1))
                          : 0ull;
            b_s[it] = ok ? (float)reinterpret_cast<const __nv_fp8_e4m3&>(
                               xs[(size_t)r * n_k16 + (gk >> 4)])
                         : 0.0f;
        }
    };
    auto stage_store = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t it = 0; it < AIT; ++it) {
            const uint32_t i = tid + it * NTH;
            if (i >= WROWS * GPR) continue;
            const uint32_t row = i / GPR, g16 = (i % GPR) * 16u;
            __nv_bfloat16 tmp[16];
            if (a_ok[it]) pd_nv4t_deq16(a_wq[it], a_s[it], tmp);
            else {
                #pragma unroll
                for (uint32_t z = 0; z < 16u; ++z) tmp[z] = bzero;
            }
            __nv_bfloat16* dst = &sh_w[buf][row * KPAD + g16];
            reinterpret_cast<int4*>(dst)[0] = reinterpret_cast<const int4*>(tmp)[0];
            reinterpret_cast<int4*>(dst)[1] = reinterpret_cast<const int4*>(tmp)[1];
        }
        #pragma unroll
        for (uint32_t it = 0; it < BIT; ++it) {
            const uint32_t i = tid + it * NTH;
            if (i >= PD_NV4M_BM * GPR) continue;
            const uint32_t col = i / GPR, g16 = (i % GPR) * 16u;
            __nv_bfloat16 tmp[16];
            if (b_ok[it]) pd_nv4t_deq16(b_wq[it], b_s[it], tmp);
            else {
                #pragma unroll
                for (uint32_t z = 0; z < 16u; ++z) tmp[z] = bzero;
            }
            __nv_bfloat16* dst = &sh_y[buf][col * KPAD + g16];
            reinterpret_cast<int4*>(dst)[0] = reinterpret_cast<const int4*>(tmp)[0];
            reinterpret_cast<int4*>(dst)[1] = reinterpret_cast<const int4*>(tmp)[1];
        }
    };

    const uint32_t l7 = lane & 7u;
    const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + l7;
    const uint32_t a_kof = (lane & 16u) ? 8u : 0u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u;
    // acc[2*jg + rg]: jg = token 16-block, rg = row half. This is exactly the
    // sm_120a kernel's acc[(j0>>3)+n], which is why its epilogue drops in.
    float acc[4][4] = {};
    auto compute = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t sk = 0; sk < KT / 16u; ++sk) {
            const uint32_t ko = sk * 16u;
            uint32_t a[2][4];
            #pragma unroll
            for (uint32_t rg = 0; rg < 2u; ++rg)
                pd_bf16m_ldm_x4(&sh_w[buf][(i0 + rg * 16u + a_roff) * KPAD + ko + a_kof],
                                a[rg][0], a[rg][1], a[rg][2], a[rg][3]);
            #pragma unroll
            for (uint32_t jg = 0; jg < 2u; ++jg) {
                if (!jg_live[jg]) continue;      // all-pad n8 group
                uint32_t b[2];
                pd_bf16m_ldm_x2(&sh_y[buf][(joff + jg * 16u + l7) * KPAD + ko + b_kof],
                                b[0], b[1]);
                #pragma unroll
                for (uint32_t rg = 0; rg < 2u; ++rg)
                    pd_bf16m_mma(acc[2u * jg + rg], a[rg], b);
            }
        }
    };

    #pragma unroll
    for (uint32_t s = 0; s < ST - 1u; ++s) {
        const uint32_t k0 = s * KT;
        if (k0 < in_dim) { stage_load(k0); stage_store(s); }
    }
    uint32_t p = 0;
    for (uint32_t k0 = 0; k0 < in_dim; k0 += KT) {
        const uint32_t pre = k0 + (ST - 1u) * KT;
        __syncthreads();
        if (pre < in_dim) stage_load(pre);
        compute(p);
        if (pre < in_dim) stage_store((p + ST - 1u) % ST);
        p = (p + 1u) % ST;
    }

    // epilogue: identical to the sm_120a *_bs kernel's (same fragment layout,
    // same shuffle scheme, same scale pick) so both arms emit byte-compatible
    // fq/fs planes for the down half.
    const float s2 = scale2[e];
    const uint32_t tmask = 0x11111111u << tq;
    #pragma unroll
    for (uint32_t jg = 0; jg < 2u; ++jg) {
        const uint32_t j0 = jg * 16u;
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t rb = row_base + i0 + n * 16u;
            #pragma unroll
            for (uint32_t qc = 0; qc < 2u; ++qc) {
                const uint32_t c = j0 + joff + 2u * tq + qc;
                const bool pad = tok[c] == PD_MOE_PAD;
                const float a0 = acc[2u * jg + n][qc] * s2;
                const float a1 = acc[2u * jg + n][qc + 2u] * s2;
                const float r0v = fmaxf(a0, 0.0f);
                const float r1v = fmaxf(a1, 0.0f);
                const float v0 = pad ? 0.0f : r0v * r0v;
                const float v1 = pad ? 0.0f : r1v * r1v;
                float a = fmaxf(v0, v1);
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 4));
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 8));
                a = fmaxf(a, __shfl_xor_sync(tmask, a, 16));
                float inv;
                const unsigned sbyte = pd_nvf4_scale(a, &inv);
                const uint32_t n0 = pd_e2m1_rn(v0 * inv);
                const uint32_t n1 = pd_e2m1_rn(v1 * inv);
                const uint32_t m = (g & 3u) * 2u;
                const uint32_t lo0 = __shfl_sync(0xffffffffu, n0, m * 4u + tq);
                const uint32_t hi0 = __shfl_sync(0xffffffffu, n0, (m + 1u) * 4u + tq);
                const uint32_t lo1 = __shfl_sync(0xffffffffu, n1, m * 4u + tq);
                const uint32_t hi1 = __shfl_sync(0xffffffffu, n1, (m + 1u) * 4u + tq);
                const uint32_t lo = (g < 4u) ? lo0 : lo1;
                const uint32_t hi = (g < 4u) ? hi0 : hi1;
                if (rb < ff) {
                    const size_t srw = (size_t)blk * PD_NV4M_BM + c;
                    fq[srw * (ff >> 1) + (rb >> 1) + g] =
                        (unsigned char)(lo | (hi << 4));
                    if (g == 0)
                        fs[srw * (ff >> 4) + (rb >> 4)] = (unsigned char)sbyte;
                }
            }
        }
    }
#else
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)block_expert;
    (void)xq; (void)xs; (void)fq; (void)fs; (void)in_dim; (void)ff;
#endif
}

PD_EXPORT
int pd_nvf4_moe_up_relu2_bs(const void* data, const void* scale,
                            const void* scale2, const void* sorted_row,
                            const void* block_expert, const void* xq,
                            const void* xs, void* fq, void* fs, uint32_t in_dim,
                            uint32_t ff, uint32_t nb, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)block_expert;
    (void)xq; (void)xs; (void)fq; (void)fs; (void)in_dim; (void)ff; (void)nb;
    (void)stream;
    return cudaErrorNotSupported;
#else
    if (ff == 0 || nb == 0) return 0;
    if ((in_dim & 31u) != 0 || (ff & 15u) != 0) return cudaErrorInvalidValue;
    dim3 grid(nb, (ff + 127u) / 128u);
    // ARM ELECTION. The block-scale kernels below are sm_120a SASS; any other
    // die (B200 included) has no packed-fp4 tensor core at all - kind::mxf4
    // and kind::mxf4nvf4 raise illegal-instruction there, measured with
    // with a raw-PTX probe. Those dies take the weight-only bf16
    // tile arm instead - the same class other engines fall back to (Marlin).
    // PADDOCK_NO_NV4TILE=1 pins the old behaviour for an A/B.
    if (pd_nv4t_arm()) {
        #define PD_NV4T_UP(KTV)                                                    \
            pd_nv4t_moe_up_relu2_kernel<2u, KTV><<<grid, 256,                      \
                                                   PD_NV4T_SMEM(2u, KTV),          \
                                                   (cudaStream_t)stream>>>(        \
                (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2, \
                (const uint32_t*)sorted_row, (const uint32_t*)block_expert,        \
                (const uint8_t*)xq, (const uint8_t*)xs, (uint8_t*)fq,              \
                (uint8_t*)fs, in_dim, ff)
        if (pd_nv4t_kt() == 128u && (in_dim & 127u) == 0u) {
            PD_DEV_STATIC(bool, at, false);
            if (!at) { cudaFuncSetAttribute(
                (const void*)pd_nv4t_moe_up_relu2_kernel<2u, 128u>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, PD_NV4T_SMEM(2u, 128u));
                at = true; }
            PD_NV4T_UP(128u);
        } else PD_NV4T_UP(64u);
        #undef PD_NV4T_UP
        return pd_launch_status();
    }
    if (pd_nv4m_kb() == 8u)
        pd_nvf4_moe_up_relu2_bs_kernel<8u, false><<<grid, 256, PD_NV4M_SMEM(8u),
                                                    (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)block_expert,
            (const uint8_t*)xq, (const uint8_t*)xs, (uint8_t*)fq, (uint8_t*)fs,
            in_dim, ff);
    else
        pd_nvf4_moe_up_relu2_bs_kernel<4u, false><<<grid, 256, PD_NV4M_SMEM(4u),
                                                    (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)block_expert,
            (const uint8_t*)xq, (const uint8_t*)xs, (uint8_t*)fq, (uint8_t*)fs,
            in_dim, ff);
    return pd_launch_status();
#endif
}

// Sorted-tile expert down -> weighted per-(token, slot) f32 partials. B is
// the up kernel's fq/fs output (sorted-position indexed, no gather); the
// epilogue scatters acc * topk_w[tok*kw + slt] * scale2[e] to
// part[(tok*np + slt + slot_off) * embd + r] - pd_moe_slot_combine folds the
// np partials per token in fixed slot order (deterministic, the down_mmq
// contract; no atomics per the numerics doctrine). topk_w NULL means 1.0
// (the shared-expert pass: its own trivial align, slot_off past the routed
// picks). PAD columns are skipped at scatter, so their garbage accs never
// land.
// P16 (slot 758): each weighted partial rounds to bf16 at the store - `part`
// holds bf16, half the plane - and pd_moe_slot_combine_bf16 folds it in f32,
// fixed slot order, ONTO the residual it is handed (the caller lands the
// shared expert there first). Same tile, mma and weight; only the store's
// width differs (the Q4_K down's slot-749 move).
template <uint32_t KB, bool SFOLD, bool P16 = false>
__global__ void __launch_bounds__(256, 2) pd_nvf4_moe_down_bs_kernel(  // SFOLD: see the up kernel
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ sorted_row,
    const uint32_t* __restrict__ sorted_slot,
    const uint32_t* __restrict__ block_expert, const float* __restrict__ topk_w,
    const uint8_t* __restrict__ fq, const uint8_t* __restrict__ fs,
    float* __restrict__ part, uint32_t ff, uint32_t embd, uint32_t kw,
    uint32_t np, uint32_t slot_off) {
#if PD_BS_OK
    constexpr uint32_t WROW = PD_NV4M_WROW(KB);
    constexpr uint32_t YROW = PD_NV4M_YROW(KB);
    const uint32_t blk = blockIdx.x;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t row_base = blockIdx.y * 128u;

    extern __shared__ unsigned char pd_bs_sh[];
    unsigned char* wb0 = pd_bs_sh;
    unsigned char* wb1 = wb0 + 128u * WROW;
    unsigned char* yb0 = wb1 + 128u * WROW;
    unsigned char* yb1 = yb0 + PD_NV4M_BM * YROW;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t n_kb = ff >> 5;
    const uint32_t n_k16 = ff >> 4;
    const uint32_t nk = (ff + KB * 32u - 1u) / (KB * 32u);
    const size_t wrow0 = (size_t)e * embd + row_base;
    const bool sfold = SFOLD && (n_k16 & 3u) == 0u;

    float acc[4][4] = {};

    #define PD_NV4M_ISSUE_W(dst, kt)                                                  \
        for (uint32_t u = tid; u < 128u * KB; u += 256u) {                            \
            const uint32_t row = u / KB, seg = u % KB;                                \
            const bool ok = (row_base + row) < embd && (kt) * KB + seg < n_kb;        \
            pd_cp_async16((int*)((dst) + row * WROW + seg * 16u),                     \
                          data + (wrow0 + row) * (size_t)(ff >> 1) +                  \
                              (kt) * (KB * 16u) + seg * 16u,                          \
                          ok);                                                        \
        }
    #define PD_NV4M_ISSUE_Y(dst, kt)                                                  \
        for (uint32_t u = tid; u < PD_NV4M_BM * KB; u += 256u) {                      \
            const uint32_t col = u / KB, seg = u % KB;                                \
            const bool ok = (kt) * KB + seg < n_kb;                                   \
            pd_cp_async16((int*)((dst) + col * YROW + 16u + seg * 16u),               \
                          fq + ((size_t)blk * PD_NV4M_BM + col) * (size_t)(ff >> 1) + \
                              (kt) * (KB * 16u) + seg * 16u,                          \
                          ok);                                                        \
        }
    #define PD_NV4M_ISSUE_WS(dst, kt)                                                 \
        for (uint32_t u = tid; u < 128u * (KB / 2u); u += 256u) {                     \
            const uint32_t row = u / (KB / 2u), q = u % (KB / 2u);                    \
            const bool ok = (row_base + row) < embd &&                                \
                            (kt) * (KB * 2u) + q * 4u + 4u <= n_k16;                  \
            pd_cpa4p((dst) + row * WROW + KB * 16u + q * 4u,                          \
                     scale + (wrow0 + row) * (size_t)n_k16 + (kt) * (KB * 2u) +       \
                         q * 4u,                                                      \
                     ok);                                                             \
        }
    #define PD_NV4M_ISSUE_YS(dst, kt)                                                 \
        for (uint32_t u = tid; u < PD_NV4M_BM * (KB / 2u); u += 256u) {               \
            const uint32_t row = u / (KB / 2u), q = u % (KB / 2u);                    \
            const bool ok = (kt) * (KB * 2u) + q * 4u + 4u <= n_k16;                  \
            pd_cpa4p((dst) + row * YROW + q * 4u,                                     \
                     fs + ((size_t)blk * PD_NV4M_BM + row) * n_k16 +                  \
                         (kt) * (KB * 2u) + q * 4u,                                   \
                     ok);                                                             \
        }

    PD_NV4M_ISSUE_W(wb0, 0u)
    PD_NV4M_ISSUE_Y(yb0, 0u)
    if (sfold) { PD_NV4M_ISSUE_WS(wb0, 0u) PD_NV4M_ISSUE_YS(yb0, 0u) }
    asm volatile("cp.async.commit_group;");
    for (uint32_t kt = 0; kt < nk; ++kt) {
        unsigned char* tw = (kt & 1u) ? wb1 : wb0;
        unsigned char* ty = (kt & 1u) ? yb1 : yb0;
        if (kt + 1u < nk) {
            PD_NV4M_ISSUE_W((kt & 1u) ? wb0 : wb1, kt + 1u)
            PD_NV4M_ISSUE_Y((kt & 1u) ? yb0 : yb1, kt + 1u)
            if (sfold) {
                PD_NV4M_ISSUE_WS((kt & 1u) ? wb0 : wb1, kt + 1u)
                PD_NV4M_ISSUE_YS((kt & 1u) ? yb0 : yb1, kt + 1u)
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        if (!sfold) {   // e4m3 scale planes: W KB*2 bytes/row, Y 32 rows x KB*2
            for (uint32_t u = tid; u < 128u * KB * 2u; u += 256u) {
                const uint32_t row = u / (KB * 2u), kb16 = u % (KB * 2u);
                const bool wok = (row_base + row) < embd && kt * (KB * 2u) + kb16 < n_k16;
                tw[row * WROW + KB * 16u + kb16] =
                    wok ? scale[(wrow0 + row) * (size_t)n_k16 + kt * (KB * 2u) + kb16]
                        : 0u;
            }
            for (uint32_t u = tid; u < PD_NV4M_BM * KB * 2u; u += 256u) {
                const uint32_t row = u / (KB * 2u), kb16 = u % (KB * 2u);
                const bool yok = kt * (KB * 2u) + kb16 < n_k16;
                ty[row * YROW + kb16] =
                    yok ? fs[((size_t)blk * PD_NV4M_BM + row) * n_k16 +
                             kt * (KB * 2u) + kb16]
                        : 0u;
            }
        }
        __syncthreads();

        uint32_t am[2][KB / 2u][4], sa[2][KB / 2u];
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t r0 = i0 + n * 16u + g;
            const uint32_t rs = (tq & 1u) ? r0 + 8u : r0;
            #pragma unroll
            for (uint32_t k64 = 0; k64 < KB / 2u; ++k64) {
                pd_ldm_x4(am[n][k64],
                          tw + (i0 + n * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u)) *
                                  WROW +
                              k64 * 32u + (lane >> 4) * 16u);
                sa[n][k64] =
                    *(const uint32_t*)(tw + rs * WROW + KB * 16u + k64 * 4u);
            }
        }
        #pragma unroll
        for (uint32_t j0 = 0; j0 < PD_NV4M_BM; j0 += 16u) {
            uint32_t bm[2u * (KB / 2u)];
            #pragma unroll
            for (uint32_t q = 0; q < KB / 4u; ++q)
                pd_ldm_x4(bm + q * 4u, ty + (j0 + joff + (lane & 7u)) * YROW + 16u +
                                           q * 64u + (lane >> 3) * 16u);
            const unsigned char* ysr = ty + (j0 + joff + g) * YROW;
            #pragma unroll
            for (uint32_t k64 = 0; k64 < KB / 2u; ++k64) {
                const uint32_t sb = *(const uint32_t*)(ysr + k64 * 4u);
                #pragma unroll
                for (uint32_t n = 0; n < 2u; ++n)
                    pd_nv4_mma(acc[(j0 >> 3) + n], am[n][k64][0], am[n][k64][1],
                               am[n][k64][2], am[n][k64][3], bm[k64 * 2u],
                               bm[k64 * 2u + 1u], sa[n][k64], sb);
            }
        }
        __syncthreads();
    }
    #undef PD_NV4M_ISSUE_W
    #undef PD_NV4M_ISSUE_Y
    #undef PD_NV4M_ISSUE_WS
    #undef PD_NV4M_ISSUE_YS

    // epilogue: weighted scatter to the per-(token, slot) partial rows -
    // the dense kernel's per-column writes with the sorted-layout target.
    const float s2 = scale2[e];
    #pragma unroll
    for (uint32_t j0 = 0; j0 < PD_NV4M_BM; j0 += 16u) {
        #pragma unroll
        for (uint32_t qc = 0; qc < 2u; ++qc) {
            const uint32_t c = j0 + joff + 2u * tq + qc;
            const uint32_t t = sorted_row[(size_t)blk * PD_NV4M_BM + c];
            if (t == PD_MOE_PAD) continue;
            const uint32_t slt = sorted_slot[(size_t)blk * PD_NV4M_BM + c];
            const float w =
                (topk_w ? topk_w[(size_t)t * kw + slt] : 1.0f) * s2;
            const size_t pbase = ((size_t)t * np + slt + slot_off) * embd;
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                const uint32_t r0 = row_base + i0 + n * 16u + g;
                const uint32_t r8 = r0 + 8u;
                const float v0 = acc[(j0 >> 3) + n][qc] * w;
                const float v8 = acc[(j0 >> 3) + n][qc + 2u] * w;
                if constexpr (P16) {
                    __nv_bfloat16* prow = reinterpret_cast<__nv_bfloat16*>(part) + pbase;
                    if (r0 < embd) prow[r0] = __float2bfloat16(v0);
                    if (r8 < embd) prow[r8] = __float2bfloat16(v8);
                } else {
                    float* prow = part + pbase;
                    if (r0 < embd) prow[r0] = v0;
                    if (r8 < embd) prow[r8] = v8;
                }
            }
        }
    }
#else
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)sorted_slot;
    (void)block_expert; (void)topk_w; (void)fq; (void)fs; (void)part; (void)ff;
    (void)embd; (void)kw; (void)np; (void)slot_off;
#endif
}

// The down on a resident activation tile: a CTA holds its BT sorted
// columns' whole K (fq/fs, ff/2 + ff/16 bytes a column) in shared memory and
// streams RPC row tiles of the expert's down strip through an ST-deep ring,
// one (row tile, K chunk) a step. The bs kernel above re-stages the columns
// for every 128-row tile and runs two K chunks a CTA at ff 512 - all
// pipeline fill. Same tile, same per-accumulator mma order, same bf16
// scatter: bit-identical part rows. ff % (KB*32) == 0 required.
__device__ __forceinline__ void pd_nv4m_part(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
__device__ __forceinline__ void pd_nv4m_part(__half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void pd_nv4m_part(float* p, float v) { *p = v; }
#define PD_NV4M_DN_MS_SMEM(KB, BT, ST, ff) \
    ((ST) * 128u * PD_NV4M_WROW(KB) + ((ff) / ((KB) * 32u)) * (BT) * PD_NV4M_YROW(KB))
template <uint32_t KB, uint32_t BT, uint32_t WN, uint32_t ST, uint32_t RPC,
          typename PT = __nv_bfloat16>
__global__ void __launch_bounds__(4u * BT / WN * 32u, 1) pd_nvf4_moe_down_ms_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ sorted_row,
    const uint32_t* __restrict__ sorted_slot,
    const uint32_t* __restrict__ block_expert, const float* __restrict__ topk_w,
    const uint8_t* __restrict__ fq, const uint8_t* __restrict__ fs,
    PT* __restrict__ part, uint32_t ff, uint32_t embd, uint32_t kw,
    uint32_t np, uint32_t slot_off) {
#if PD_BS_OK
    static_assert(KB == 8u, "16-byte scale slots: KB*2 == 16");
    constexpr uint32_t WROW = PD_NV4M_WROW(KB);
    constexpr uint32_t YROW = PD_NV4M_YROW(KB);
    constexpr uint32_t NT = 4u * BT / WN * 32u;
    // grid: row-tile group fastest (see the gate|up ring kernel)
    const uint32_t n_rt = (embd + 127u) / 128u;
    const uint32_t n_grp = (n_rt + RPC - 1u) / RPC;
    const uint32_t blk = blockIdx.x / n_grp;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t rt0 = (blockIdx.x % n_grp) * RPC;
    const uint32_t nrt = n_rt - rt0 < RPC ? n_rt - rt0 : RPC;
    const uint32_t nk = ff / (KB * 32u);
    const uint32_t steps = nrt * nk;

    extern __shared__ unsigned char pd_bs_sh[];
    unsigned char* yres = pd_bs_sh + ST * 128u * WROW;   // [nk][BT][YROW]
    __shared__ float colw[BT];
    __shared__ size_t colp[BT];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = ((warp >> 1) & 3u) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t tb = (warp >> 3) * (2u * WN);
    const uint32_t n_k16 = ff >> 4;
    const uint32_t rowb = ff >> 1;
    const size_t srow0 = (size_t)blk * BT;
    const float s2 = scale2[e];

    // the columns, whole K: chunk kt of column c at yres + (kt*BT + c)*YROW
    for (uint32_t u = tid; u < BT * nk * KB; u += NT) {
        const uint32_t c = u / (nk * KB), r = u % (nk * KB), kt = r / KB, seg = r % KB;
        pd_cp_async16((int*)(yres + (kt * BT + c) * YROW + 16u + seg * 16u),
                      fq + (srow0 + c) * (size_t)rowb + kt * (KB * 16u) + seg * 16u, true);
    }
    for (uint32_t u = tid; u < BT * nk; u += NT) {
        const uint32_t c = u / nk, kt = u % nk;
        pd_cp_async16((int*)(yres + (kt * BT + c) * YROW),
                      fs + (srow0 + c) * (size_t)n_k16 + kt * (KB * 2u), true);
    }
    if (tid < BT) {
        const uint32_t t = sorted_row[srow0 + tid];
        if (t == PD_MOE_PAD) {
            colw[tid] = 0.0f;
            colp[tid] = ~(size_t)0;
        } else {
            const uint32_t slt = sorted_slot[srow0 + tid];
            colw[tid] = (topk_w ? topk_w[(size_t)t * kw + slt] : 1.0f) * s2;
            colp[tid] = ((size_t)t * np + slt + slot_off) * embd;
        }
    }

    // ring step st -> (row tile rt0 + st / nk, chunk st % nk)
    auto issue = [&](uint32_t st) {
        unsigned char* wb = pd_bs_sh + (st % ST) * (128u * WROW);
        const uint32_t rb = (rt0 + st / nk) * 128u, kt = st % nk;
        const size_t wrow = (size_t)e * embd + rb;
        for (uint32_t u = tid; u < 128u * KB; u += NT) {
            const uint32_t row = u / KB, seg = u % KB;
            pd_cp_async16((int*)(wb + row * WROW + seg * 16u),
                          data + (wrow + row) * (size_t)rowb + kt * (KB * 16u) + seg * 16u,
                          rb + row < embd);
        }
        if (tid < 128u)
            pd_cp_async16((int*)(wb + tid * WROW + KB * 16u),
                          scale + (wrow + tid) * (size_t)n_k16 + kt * (KB * 2u),
                          rb + tid < embd);
    };
    // the next row tile's strip (contiguous: 128 rows x ff/2, then its
    // scales) goes to L2 a tile ahead of the ring
    auto prefetch_rt = [&](uint32_t rt) {
        const size_t wrow = (size_t)e * embd + rt * 128u;
        const uint32_t nrow = embd - rt * 128u < 128u ? embd - rt * 128u : 128u;
        const uint32_t db = nrow * rowb, sb = nrow * n_k16;
        for (uint32_t o = tid * 128u; o < db + sb; o += NT * 128u) {
            const uint8_t* p = o < db ? data + wrow * rowb + o : scale + wrow * n_k16 + (o - db);
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
        }
    };
    if (nrt > 1u) prefetch_rt(rt0 + 1u);
    #pragma unroll
    for (uint32_t s = 0; s + 1u < ST; ++s) {
        if (s < steps) issue(s);
        asm volatile("cp.async.commit_group;");
    }
    // n8 tiles holding a live column (align fills a block's live rows first)
    __syncthreads();   // colw/colp
    bool tlive[2u * WN / 16u];
    #pragma unroll
    for (uint32_t j = 0; j < 2u * WN / 16u; ++j)
        tlive[j] = colp[tb + j * 16u + joff] != ~(size_t)0;

    float acc[WN / 4u][4] = {};
    for (uint32_t st = 0; st < steps; ++st) {
        asm volatile("cp.async.wait_group %0;" ::"n"(ST - 2u));
        __syncthreads();
        const uint32_t kt = st % nk, rt = rt0 + st / nk;
        if (kt == 0u && st / nk + 2u < nrt) prefetch_rt(rt + 2u);
        if (st + ST - 1u < steps) issue(st + ST - 1u);
        asm volatile("cp.async.commit_group;");
        const unsigned char* tw = pd_bs_sh + (st % ST) * (128u * WROW);
        const unsigned char* ty = yres + kt * BT * YROW;

        #pragma unroll
        for (uint32_t kp = 0; kp < KB / 4u; ++kp) {
            uint32_t am[2][2][4];
            uint2 sa[2];
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                const uint32_t r0 = i0 + n * 16u + g;
                const uint32_t rs = (tq & 1u) ? r0 + 8u : r0;
                const uint32_t wo =
                    (i0 + n * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u)) * WROW;
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h)
                    pd_ldm_x4(am[n][h], tw + wo + (kp * 2u + h) * 32u + (lane >> 4) * 16u);
                sa[n] = *(const uint2*)(tw + rs * WROW + KB * 16u + kp * 8u);
            }
            #pragma unroll
            for (uint32_t j0 = 0; j0 < 2u * WN; j0 += 16u) {
                if (!tlive[j0 / 16u]) continue;
                uint32_t bm[4];
                pd_ldm_x4(bm, ty + (tb + j0 + joff + (lane & 7u)) * YROW + 16u + kp * 64u +
                                  (lane >> 3) * 16u);
                const uint2 sbp = *(const uint2*)(ty + (tb + j0 + joff + g) * YROW + kp * 8u);
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    #pragma unroll
                    for (uint32_t n = 0; n < 2u; ++n)
                        pd_nv4_mma(acc[(j0 >> 3) + n], am[n][h][0], am[n][h][1], am[n][h][2],
                                   am[n][h][3], bm[h * 2u], bm[h * 2u + 1u],
                                   h ? sa[n].y : sa[n].x, h ? sbp.y : sbp.x);
                }
            }
        }
        if (kt + 1u == nk) {
            // the row tile is whole: the bs kernel's weighted bf16 scatter
            #pragma unroll
            for (uint32_t j0 = 0; j0 < 2u * WN; j0 += 16u) {
                #pragma unroll
                for (uint32_t qc = 0; qc < 2u; ++qc) {
                    const uint32_t c = tb + j0 + joff + 2u * tq + qc;
                    const size_t pb = colp[c];
                    if (pb == ~(size_t)0) continue;
                    const float w = colw[c];
                    #pragma unroll
                    for (uint32_t n = 0; n < 2u; ++n) {
                        const uint32_t r0 = rt * 128u + i0 + n * 16u + g;
                        const uint32_t r8 = r0 + 8u;
                        if (r0 < embd) pd_nv4m_part(part + pb + r0, acc[(j0 >> 3) + n][qc] * w);
                        if (r8 < embd)
                            pd_nv4m_part(part + pb + r8, acc[(j0 >> 3) + n][qc + 2u] * w);
                    }
                }
            }
            #pragma unroll
            for (uint32_t j = 0; j < WN / 4u; ++j)
                acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }
    }
#else
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)sorted_slot;
    (void)block_expert; (void)topk_w; (void)fq; (void)fs; (void)part; (void)ff;
    (void)embd; (void)kw; (void)np; (void)slot_off;
#endif
}

// sm_100 weight-only twin of the down half - see the up kernel's header for
// why this die gets a bf16 arm at all. Same tile geometry and same acc[4][4]
// fragment layout; the differences are only which planes feed the operands:
//   A = down weights for expert e, `embd` rows, K = ff
//   B = the up half's fq/fs, indexed by SORTED POSITION with no gather (that
//       is the *_bs contract: fq is [nb*PD_NV4M_BM, ff/2])
// and the epilogue, which is the block-scale kernel's weighted scatter
// verbatim rather than a requantize.
template <uint32_t ST, uint32_t KT>
__global__ void __launch_bounds__(256) pd_nv4t_moe_down_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ sorted_row,
    const uint32_t* __restrict__ sorted_slot,
    const uint32_t* __restrict__ block_expert, const float* __restrict__ topk_w,
    const uint8_t* __restrict__ fq, const uint8_t* __restrict__ fs,
    float* __restrict__ part, uint32_t ff, uint32_t embd, uint32_t kw,
    uint32_t np, uint32_t slot_off) {
#if PD_NV4T_OK
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t GPR = KT / 16u;
    constexpr uint32_t NTH = 256u;
    constexpr uint32_t WROWS = 128u;
    constexpr uint32_t AIT = (WROWS * GPR + NTH - 1u) / NTH;
    constexpr uint32_t BIT = (PD_NV4M_BM * GPR + NTH - 1u) / NTH;

    const uint32_t blk = blockIdx.x;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t row_base = blockIdx.y * WROWS;

    extern __shared__ __align__(16) __nv_bfloat16 pd_nv4t_sh[];
    auto sh_w = reinterpret_cast<__nv_bfloat16(*)[WROWS * KPAD]>(pd_nv4t_sh);
    auto sh_y = reinterpret_cast<__nv_bfloat16(*)[PD_NV4M_BM * KPAD]>(
        pd_nv4t_sh + ST * WROWS * KPAD);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t n_kh = ff >> 1;
    const uint32_t n_k16 = ff >> 4;
    const size_t wrow0 = (size_t)e * embd + row_base;
    const __nv_bfloat16 bzero = __float2bfloat16(0.0f);

    // same occupancy guard as the up half - see its note. This half writes
    // only for non-pad tokens, so an all-pad block writes nothing at all and
    // skipping it is a pure saving.
    __shared__ uint32_t tokd[PD_NV4M_BM];
    __shared__ uint32_t livemask;
    if (tid < PD_NV4M_BM) tokd[tid] = sorted_row[(size_t)blk * PD_NV4M_BM + tid];
    __syncthreads();
    if (tid == 0) {
        uint32_t m = 0;
        for (uint32_t i = 0; i < PD_NV4M_BM; ++i)
            if (tokd[i] != PD_MOE_PAD) m |= 1u << i;
        livemask = m;
    }
    __syncthreads();
    if (livemask == 0u) return;
    const bool jg_live[2] = {
        ((livemask >> (0u * 16u + joff)) & 0xFFu) != 0u,
        ((livemask >> (1u * 16u + joff)) & 0xFFu) != 0u};

    uint64_t a_wq[AIT]; float a_s[AIT]; bool a_ok[AIT];
    uint64_t b_wq[BIT]; float b_s[BIT]; bool b_ok[BIT];
    auto stage_load = [&](uint32_t k0) {
        #pragma unroll
        for (uint32_t it = 0; it < AIT; ++it) {
            const uint32_t i = tid + it * NTH;
            const uint32_t row = i / GPR, g16 = (i % GPR) * 16u;
            const uint32_t gk = k0 + g16;
            const bool ok = i < WROWS * GPR && (row_base + row) < embd && gk < ff;
            a_ok[it] = ok;
            a_wq[it] = ok ? *reinterpret_cast<const uint64_t*>(
                                data + (wrow0 + row) * (size_t)n_kh + (gk >> 1))
                          : 0ull;
            a_s[it] = ok ? (float)reinterpret_cast<const __nv_fp8_e4m3&>(
                               scale[(wrow0 + row) * (size_t)n_k16 + (gk >> 4)])
                         : 0.0f;
        }
        #pragma unroll
        for (uint32_t it = 0; it < BIT; ++it) {
            const uint32_t i = tid + it * NTH;
            const uint32_t col = i / GPR, g16 = (i % GPR) * 16u;
            const uint32_t gk = k0 + g16;
            const bool ok = i < PD_NV4M_BM * GPR && gk < ff;
            const size_t srw = (size_t)blk * PD_NV4M_BM + col;
            b_ok[it] = ok;
            b_wq[it] = ok ? *reinterpret_cast<const uint64_t*>(
                                fq + srw * n_kh + (gk >> 1))
                          : 0ull;
            b_s[it] = ok ? (float)reinterpret_cast<const __nv_fp8_e4m3&>(
                               fs[srw * n_k16 + (gk >> 4)])
                         : 0.0f;
        }
    };
    auto stage_store = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t it = 0; it < AIT; ++it) {
            const uint32_t i = tid + it * NTH;
            if (i >= WROWS * GPR) continue;
            const uint32_t row = i / GPR, g16 = (i % GPR) * 16u;
            __nv_bfloat16 tmp[16];
            if (a_ok[it]) pd_nv4t_deq16(a_wq[it], a_s[it], tmp);
            else {
                #pragma unroll
                for (uint32_t z = 0; z < 16u; ++z) tmp[z] = bzero;
            }
            __nv_bfloat16* dst = &sh_w[buf][row * KPAD + g16];
            reinterpret_cast<int4*>(dst)[0] = reinterpret_cast<const int4*>(tmp)[0];
            reinterpret_cast<int4*>(dst)[1] = reinterpret_cast<const int4*>(tmp)[1];
        }
        #pragma unroll
        for (uint32_t it = 0; it < BIT; ++it) {
            const uint32_t i = tid + it * NTH;
            if (i >= PD_NV4M_BM * GPR) continue;
            const uint32_t col = i / GPR, g16 = (i % GPR) * 16u;
            __nv_bfloat16 tmp[16];
            if (b_ok[it]) pd_nv4t_deq16(b_wq[it], b_s[it], tmp);
            else {
                #pragma unroll
                for (uint32_t z = 0; z < 16u; ++z) tmp[z] = bzero;
            }
            __nv_bfloat16* dst = &sh_y[buf][col * KPAD + g16];
            reinterpret_cast<int4*>(dst)[0] = reinterpret_cast<const int4*>(tmp)[0];
            reinterpret_cast<int4*>(dst)[1] = reinterpret_cast<const int4*>(tmp)[1];
        }
    };

    const uint32_t l7 = lane & 7u;
    const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + l7;
    const uint32_t a_kof = (lane & 16u) ? 8u : 0u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u;
    float acc[4][4] = {};
    auto compute = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t sk = 0; sk < KT / 16u; ++sk) {
            const uint32_t ko = sk * 16u;
            uint32_t a[2][4];
            #pragma unroll
            for (uint32_t rg = 0; rg < 2u; ++rg)
                pd_bf16m_ldm_x4(&sh_w[buf][(i0 + rg * 16u + a_roff) * KPAD + ko + a_kof],
                                a[rg][0], a[rg][1], a[rg][2], a[rg][3]);
            #pragma unroll
            for (uint32_t jg = 0; jg < 2u; ++jg) {
                if (!jg_live[jg]) continue;      // all-pad n8 group
                uint32_t b[2];
                pd_bf16m_ldm_x2(&sh_y[buf][(joff + jg * 16u + l7) * KPAD + ko + b_kof],
                                b[0], b[1]);
                #pragma unroll
                for (uint32_t rg = 0; rg < 2u; ++rg)
                    pd_bf16m_mma(acc[2u * jg + rg], a[rg], b);
            }
        }
    };

    #pragma unroll
    for (uint32_t s = 0; s < ST - 1u; ++s) {
        const uint32_t k0 = s * KT;
        if (k0 < ff) { stage_load(k0); stage_store(s); }
    }
    uint32_t p = 0;
    for (uint32_t k0 = 0; k0 < ff; k0 += KT) {
        const uint32_t pre = k0 + (ST - 1u) * KT;
        __syncthreads();
        if (pre < ff) stage_load(pre);
        compute(p);
        if (pre < ff) stage_store((p + ST - 1u) % ST);
        p = (p + 1u) % ST;
    }

    // epilogue: the block-scale kernel's weighted scatter, verbatim
    const float s2 = scale2[e];
    #pragma unroll
    for (uint32_t jg = 0; jg < 2u; ++jg) {
        const uint32_t j0 = jg * 16u;
        #pragma unroll
        for (uint32_t qc = 0; qc < 2u; ++qc) {
            const uint32_t c = j0 + joff + 2u * tq + qc;
            const uint32_t t = sorted_row[(size_t)blk * PD_NV4M_BM + c];
            if (t == PD_MOE_PAD) continue;
            const uint32_t slt = sorted_slot[(size_t)blk * PD_NV4M_BM + c];
            const float w = (topk_w ? topk_w[(size_t)t * kw + slt] : 1.0f) * s2;
            float* prow = part + ((size_t)t * np + slt + slot_off) * embd;
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                const uint32_t r0 = row_base + i0 + n * 16u + g;
                const uint32_t r8 = r0 + 8u;
                if (r0 < embd) prow[r0] = acc[2u * jg + n][qc] * w;
                if (r8 < embd) prow[r8] = acc[2u * jg + n][qc + 2u] * w;
            }
        }
    }
#else
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)sorted_slot;
    (void)block_expert; (void)topk_w; (void)fq; (void)fs; (void)part; (void)ff;
    (void)embd; (void)kw; (void)np; (void)slot_off;
#endif
}

PD_EXPORT
int pd_nvf4_moe_down_bs(const void* data, const void* scale, const void* scale2,
                        const void* sorted_row, const void* sorted_slot,
                        const void* block_expert, const void* topk_w,
                        const void* fq, const void* fs, void* part, uint32_t ff,
                        uint32_t embd, uint32_t kw, uint32_t np,
                        uint32_t slot_off, uint32_t nb, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)sorted_slot;
    (void)block_expert; (void)topk_w; (void)fq; (void)fs; (void)part; (void)ff;
    (void)embd; (void)kw; (void)np; (void)slot_off; (void)nb; (void)stream;
    return cudaErrorNotSupported;
#else
    if (embd == 0 || nb == 0) return 0;
    if ((ff & 31u) != 0 || np == 0) return cudaErrorInvalidValue;
    dim3 grid(nb, (embd + 127u) / 128u);
    if (pd_nv4t_arm()) {   // see the up half's election note
        #define PD_NV4T_DN(KTV)                                                    \
            pd_nv4t_moe_down_kernel<2u, KTV><<<grid, 256,                          \
                                               PD_NV4T_SMEM(2u, KTV),              \
                                               (cudaStream_t)stream>>>(            \
                (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2, \
                (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,         \
                (const uint32_t*)block_expert, (const float*)topk_w,               \
                (const uint8_t*)fq, (const uint8_t*)fs, (float*)part, ff, embd,    \
                kw, np, slot_off)
        if (pd_nv4t_kt() == 128u && (ff & 127u) == 0u) {
            PD_DEV_STATIC(bool, at, false);
            if (!at) { cudaFuncSetAttribute(
                (const void*)pd_nv4t_moe_down_kernel<2u, 128u>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, PD_NV4T_SMEM(2u, 128u));
                at = true; }
            PD_NV4T_DN(128u);
        } else PD_NV4T_DN(64u);
        #undef PD_NV4T_DN
        return pd_launch_status();
    }
    if (pd_nv4m_kb() == 8u)
        pd_nvf4_moe_down_bs_kernel<8u, false><<<grid, 256, PD_NV4M_SMEM(8u),
                                                (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,
            (const uint32_t*)block_expert, (const float*)topk_w,
            (const uint8_t*)fq, (const uint8_t*)fs, (float*)part, ff, embd, kw,
            np, slot_off);
    else
        pd_nvf4_moe_down_bs_kernel<4u, false><<<grid, 256, PD_NV4M_SMEM(4u),
                                                (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,
            (const uint32_t*)block_expert, (const float*)topk_w,
            (const uint8_t*)fq, (const uint8_t*)fs, (float*)part, ff, embd, kw,
            np, slot_off);
    return pd_launch_status();
#endif
}

// Slot 758: pd_nvf4_moe_down_bs with bf16 partials (the P16 store above) -
// half the partial plane's write here and its read in the fold. Kolibri's
// 384-expert down at 4096 rows lands rows * 6 * 2560 partials a layer (252 MB
// as f32), against a 283 MB weight sweep. The packed-fp4 tensor-core die
// only: a die on the weight-only bf16 tile arm keeps the f32 entry
// (cudaErrorNotSupported here).
PD_EXPORT
int pd_nvf4_moe_down_bs_b16(const void* data, const void* scale, const void* scale2,
                            const void* sorted_row, const void* sorted_slot,
                            const void* block_expert, const void* topk_w,
                            const void* fq, const void* fs, void* part, uint32_t ff,
                            uint32_t embd, uint32_t kw, uint32_t np,
                            uint32_t slot_off, uint32_t nb, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)sorted_slot;
    (void)block_expert; (void)topk_w; (void)fq; (void)fs; (void)part; (void)ff;
    (void)embd; (void)kw; (void)np; (void)slot_off; (void)nb; (void)stream;
    return cudaErrorNotSupported;
#else
    if (embd == 0 || nb == 0) return 0;
    if ((ff & 31u) != 0 || np == 0) return cudaErrorInvalidValue;
    if (pd_nv4t_arm()) return cudaErrorNotSupported;
    dim3 grid(nb, (embd + 127u) / 128u);
    if (pd_nv4m_kb() == 8u)
        pd_nvf4_moe_down_bs_kernel<8u, false, true><<<grid, 256, PD_NV4M_SMEM(8u),
                                                      (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,
            (const uint32_t*)block_expert, (const float*)topk_w,
            (const uint8_t*)fq, (const uint8_t*)fs, (float*)part, ff, embd, kw,
            np, slot_off);
    else
        pd_nvf4_moe_down_bs_kernel<4u, false, true><<<grid, 256, PD_NV4M_SMEM(4u),
                                                      (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,
            (const uint32_t*)block_expert, (const float*)topk_w,
            (const uint8_t*)fq, (const uint8_t*)fs, (float*)part, ff, embd, kw,
            np, slot_off);
    return pd_launch_status();
#endif
}

// Slots 830 / 831: the sorted W4A4 pair over pd_moe_align_bm(64) blocks -
// the ring kernels (gate|up: 64-token tile, 3-deep ring, scale rows and
// weight lines prefetched to L2; down: the 64 columns' whole K resident,
// the expert's row tiles streamed through one ring). Arguments as slots 631
// and 758, `nb` counting 64-row blocks. Every fq/fs byte and every bf16
// partial equals what the BM=32 pair lands for the same (token, slot).
// Shape laws (the caller keeps the BM=32 pair otherwise): gate|up
// in_dim % 128 == 0 and ff % 16 == 0; down ff % 256 == 0 with the resident
// columns in shared memory (ff <= 1024).
#ifdef PD_BS_HOST
static uint32_t pd_nv4m_ms_sms() {
    static const uint32_t v = [] {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n > 0 ? (uint32_t)n : 48u;
    }();
    return v;
}
#endif

PD_EXPORT
int pd_nvf4_moe_gu_swiglu_ms(const void* gdata, const void* gscale,
                             const void* gscale2, const void* udata,
                             const void* uscale, const void* uscale2,
                             const void* sorted_row, const void* block_expert,
                             const void* xq, const void* xs, void* fq, void* fs,
                             uint32_t in_dim, uint32_t ff, uint32_t nblocks,
                             void* stream) {
#ifndef PD_BS_HOST
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)sorted_row; (void)block_expert; (void)xq; (void)xs;
    (void)fq; (void)fs; (void)in_dim; (void)ff; (void)nblocks; (void)stream;
    return cudaErrorNotSupported;
#else
    if (nblocks == 0 || ff == 0) return 0;
    if (pd_nv4t_arm()) return cudaErrorNotSupported;
    if ((in_dim & 127u) != 0 || (ff & 15u) != 0) return cudaErrorInvalidValue;
    auto k = pd_nvf4_moe_gu_swiglu_ms_kernel<4u, 64u, 16u, 3u>;
    constexpr uint32_t smem = PD_NV4M_GU_MS_SMEM(4u, 64u, 3u);
    PD_DEV_ONCE(bool, attr, cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) ==
        cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    k<<<nblocks * ((ff + 127u) / 128u), 512, smem, (cudaStream_t)stream>>>(
        (const uint8_t*)gdata, (const uint8_t*)gscale, (const float*)gscale2,
        (const uint8_t*)udata, (const uint8_t*)uscale, (const float*)uscale2,
        (const uint32_t*)sorted_row, (const uint32_t*)block_expert,
        (const uint8_t*)xq, (const uint8_t*)xs, (uint8_t*)fq, (uint8_t*)fs,
        in_dim, ff, nullptr, 0.0f);
    return pd_launch_status();
#endif
}

PD_EXPORT
int pd_nvf4_moe_down_ms_b16(const void* data, const void* scale, const void* scale2,
                            const void* sorted_row, const void* sorted_slot,
                            const void* block_expert, const void* topk_w,
                            const void* fq, const void* fs, void* part, uint32_t ff,
                            uint32_t embd, uint32_t kw, uint32_t np,
                            uint32_t slot_off, uint32_t nb, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)sorted_slot;
    (void)block_expert; (void)topk_w; (void)fq; (void)fs; (void)part; (void)ff;
    (void)embd; (void)kw; (void)np; (void)slot_off; (void)nb; (void)stream;
    return cudaErrorNotSupported;
#else
    if (embd == 0 || nb == 0) return 0;
    if ((ff & 255u) != 0 || ff > 1024u || np == 0) return cudaErrorInvalidValue;
    if (pd_nv4t_arm()) return cudaErrorNotSupported;
    const uint32_t smem = PD_NV4M_DN_MS_SMEM(8u, 64u, 3u, ff);
    const uint32_t n_rt = (embd + 127u) / 128u;
    // a CTA walks every row tile of its block once the blocks alone fill the
    // die four times over; short launches split the strip five tiles a CTA
    const bool whole = nb >= 4u * pd_nv4m_ms_sms();
    auto k = whole ? pd_nvf4_moe_down_ms_kernel<8u, 64u, 16u, 3u, 20u>
                   : pd_nvf4_moe_down_ms_kernel<8u, 64u, 16u, 3u, 5u>;
    const uint32_t rpc = whole ? 20u : 5u;
    PD_DEV_ONCE(bool, attr, cudaFuncSetAttribute(pd_nvf4_moe_down_ms_kernel<8u, 64u, 16u, 3u, 20u>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)PD_NV4M_DN_MS_SMEM(8u, 64u, 3u, 1024u)) == cudaSuccess &&
        cudaFuncSetAttribute(pd_nvf4_moe_down_ms_kernel<8u, 64u, 16u, 3u, 5u>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)PD_NV4M_DN_MS_SMEM(8u, 64u, 3u, 1024u)) == cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    k<<<nb * ((n_rt + rpc - 1u) / rpc), 512, smem, (cudaStream_t)stream>>>(
        (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
        (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,
        (const uint32_t*)block_expert, (const float*)topk_w, (const uint8_t*)fq,
        (const uint8_t*)fs, (__nv_bfloat16*)part, ff, embd, kw, np, slot_off);
    return pd_launch_status();
#endif
}

// Slots 1184 / 1185: the ring pair at the block and partial of the caller's
// walk, for a wide die. `bm` 32 with f32 partials lands slots 631 / 1084 and
// 408's bits (a tick's), `bm` 64 with f16 partials is the prompt walk's: its
// partials are half the bytes to scatter, and the fold (slot 1074) finds them
// in L2. `bm` 32 with f16 partials has that pair's bits, for a family whose
// prompts and ticks share a launch. gs_out as slot 1084's, null = block scales
// alone.
//
// The tiles are the ones that won on an RTX PRO 6000 Max-Q (188 SMs), where a
// launch is a few CTAs an SM: 256-wide K chunks in a two-deep ring, one CTA an
// SM. GB10's three-deep ring of 128-wide chunks (slot 830) loses there. us a
// launch, 256 experts, top-8, 2048 -> ff 256 -> 2048 (one of two ranks), cold
// weights, this pair against the bs pair:
//   tokens      8      32     128    1024    2048
//   gate|up   37/17   83/60  146/100  150/117  237/138
//   down      11/8    33/27   62/47    96/62   169/94
//   fold                              12/8     98/15
// Shape laws: gate|up in_dim % 256 == 0, ff % 16 == 0; down ff % 256 == 0 up
// to 1024. -2 = declined (shape, or a die without the packed-fp4 mma).
PD_EXPORT
int pd_nvf4_moe_gu_swiglu_ring(const void* gdata, const void* gscale, const void* gscale2,
                               const void* udata, const void* uscale, const void* uscale2,
                               const void* sorted_row, const void* block_expert, const void* xq,
                               const void* xs, void* fq, void* fs, uint32_t in_dim, uint32_t ff,
                               uint32_t nblocks, uint32_t bm, const void* gs_out, void* stream) {
#ifndef PD_BS_HOST
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale; (void)uscale2;
    (void)sorted_row; (void)block_expert; (void)xq; (void)xs; (void)fq; (void)fs; (void)in_dim;
    (void)ff; (void)nblocks; (void)bm; (void)gs_out; (void)stream;
    return -2;
#else
    if (nblocks == 0 || ff == 0) return 0;
    if (pd_nv4t_arm() || (in_dim & 255u) != 0 || (ff & 15u) != 0 || (bm != 32u && bm != 64u))
        return -2;
    // a tick's few CTAs start together and gain nothing from an L2 window
    auto k32 = pd_nvf4_moe_gu_swiglu_ms_kernel<8u, 32u, 16u, 2u, 0u, 1u>;
    auto k64 = pd_nvf4_moe_gu_swiglu_ms_kernel<8u, 64u, 16u, 2u>;
    constexpr uint32_t s32 = PD_NV4M_GU_MS_SMEM(8u, 32u, 2u), s64 = PD_NV4M_GU_MS_SMEM(8u, 64u, 2u);
    PD_DEV_ONCE(bool, attr,
                cudaFuncSetAttribute(k32, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s32) ==
                        cudaSuccess &&
                    cudaFuncSetAttribute(k64, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)s64) == cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    const bool wide = bm == 64u;
    (wide ? k64 : k32)<<<nblocks * ((ff + 127u) / 128u), wide ? 512 : 256, wide ? s64 : s32,
                         (cudaStream_t)stream>>>(
        (const uint8_t*)gdata, (const uint8_t*)gscale, (const float*)gscale2,
        (const uint8_t*)udata, (const uint8_t*)uscale, (const float*)uscale2,
        (const uint32_t*)sorted_row, (const uint32_t*)block_expert, (const uint8_t*)xq,
        (const uint8_t*)xs, (uint8_t*)fq, (uint8_t*)fs, in_dim, ff, (const float*)gs_out, 0.0f);
    return pd_launch_status();
#endif
}

PD_EXPORT
int pd_nvf4_moe_down_ring(const void* data, const void* scale, const void* scale2,
                          const void* sorted_row, const void* sorted_slot,
                          const void* block_expert, const void* topk_w, const void* fq,
                          const void* fs, void* part, uint32_t ff, uint32_t embd, uint32_t kw,
                          uint32_t np, uint32_t slot_off, uint32_t nb, uint32_t bm, uint32_t half,
                          void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)sorted_row; (void)sorted_slot;
    (void)block_expert; (void)topk_w; (void)fq; (void)fs; (void)part; (void)ff; (void)embd;
    (void)kw; (void)np; (void)slot_off; (void)nb; (void)bm; (void)half; (void)stream;
    return -2;
#else
    if (embd == 0 || nb == 0) return 0;
    if (np == 0) return cudaErrorInvalidValue;
    // the (block, partial) pairs a walk runs
    const bool wide = bm == 64u && half != 0u;
    if (pd_nv4t_arm() || ff == 0 || (ff & 255u) != 0 || ff > 1024u || !(wide || bm == 32u))
        return -2;
    auto k32 = pd_nvf4_moe_down_ms_kernel<8u, 32u, 16u, 2u, 4u, float>;
    auto k32h = pd_nvf4_moe_down_ms_kernel<8u, 32u, 16u, 2u, 4u, __half>;
    auto k64 = pd_nvf4_moe_down_ms_kernel<8u, 64u, 16u, 2u, 8u, __half>;
    PD_DEV_ONCE(bool, attr,
                cudaFuncSetAttribute(k32, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)PD_NV4M_DN_MS_SMEM(8u, 32u, 2u, 1024u)) == cudaSuccess &&
                    cudaFuncSetAttribute(k32h, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)PD_NV4M_DN_MS_SMEM(8u, 32u, 2u, 1024u)) ==
                        cudaSuccess &&
                    cudaFuncSetAttribute(k64, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)PD_NV4M_DN_MS_SMEM(8u, 64u, 2u, 1024u)) ==
                        cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    const uint32_t n_rt = (embd + 127u) / 128u, rpc = wide ? 8u : 4u;
    const uint32_t grid = nb * ((n_rt + rpc - 1u) / rpc);
    const uint32_t smem =
        wide ? PD_NV4M_DN_MS_SMEM(8u, 64u, 2u, ff) : PD_NV4M_DN_MS_SMEM(8u, 32u, 2u, ff);
    if (wide)
        k64<<<grid, 512, smem, (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,
            (const uint32_t*)block_expert, (const float*)topk_w, (const uint8_t*)fq,
            (const uint8_t*)fs, (__half*)part, ff, embd, kw, np, slot_off);
    else if (half)
        k32h<<<grid, 256, smem, (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,
            (const uint32_t*)block_expert, (const float*)topk_w, (const uint8_t*)fq,
            (const uint8_t*)fs, (__half*)part, ff, embd, kw, np, slot_off);
    else
        k32<<<grid, 256, smem, (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)sorted_row, (const uint32_t*)sorted_slot,
            (const uint32_t*)block_expert, (const float*)topk_w, (const uint8_t*)fq,
            (const uint8_t*)fs, (float*)part, ff, embd, kw, np, slot_off);
    return pd_launch_status();
#endif
}

// ---- decode multi-task NVFP4 MoE expert GEMVs (decode rung) ------
// The GEMV pair above launches each MoE layer as four small grids at decode
// (routed up 1392 CTAs, shared up 464, the two down legs 336 each with the
// k picks walked SERIALLY inside one warp) - measured
// at 337-688 GB/s effective against the same dot4 walk's 1076 GB/s on
// the wave-dense lm_head launch: the walk is fine, the grids are starved.
// These two kernels fuse each layer to two wave-dense launches:
//   up_mt:     one task per output row across all k routed slots AND the
//              shared expert (task space k*ff_r + ff_s).
//   down_part: one task per (slot, out row) - the k-serial in-warp fold is
//              split across slots, each writing its PRE-WEIGHTED partial to
//              part[slot*embd + r]; pd_moe_slot_combine then folds the np
//              slot planes in fixed ascending order into the residual.
// Rung-4b shape: CTA per TASK, the 4 warps split the K walk (warp w takes
// k0 = w*128, +512, ...) with a fixed ascending-warp combine through shared
// memory. The warp-per-task form measured 848/700 GB/s = 82%/70% of the dot4
// walk's 1076 ceiling, and both numbers are exactly waves/ceil(waves) of the
// 9024-warp capacity (1.65 and 2.09 waves) - pure wave tail. x4 the warps
// puts the tails at 6.6/8.3 waves (94%/93%). Deterministic fixed-order
// summation throughout, but the grouping differs from the warp-per-task form
// (and from the GEMV pair), so the gates are rel-to-rms + the token battery,
// with determinism still bit-gated (the rung-4a precedent class).
// 128-thread CTAs (4 warps): finer wave granularity at decode grids, per the
// Q8_0 GEMV block-width result.

__global__ void pd_nvf4_moe_up_relu2_mt_kernel(
    const uint8_t* __restrict__ rdata, const uint8_t* __restrict__ rscale,
    const float* __restrict__ rscale2, const uint8_t* __restrict__ sdata,
    const uint8_t* __restrict__ sscale, const float* __restrict__ sscale2,
    const uint32_t* __restrict__ idx, const float* __restrict__ x,
    float* __restrict__ act, uint32_t in_dim, uint32_t ff_r, uint32_t ff_s,
    uint32_t k) {
#if PD_NV4_OK
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t task = blockIdx.x;
    const uint32_t ntask = k * ff_r + ff_s;
    if (task >= ntask) return;
    const uint8_t* row;
    const uint8_t* srow;
    float s2;
    if (task < k * ff_r) {
        const uint32_t slot = task / ff_r, r = task - slot * ff_r;
        const uint32_t e = idx[slot];
        row = rdata + ((size_t)e * ff_r + r) * (in_dim >> 1);
        srow = rscale + ((size_t)e * ff_r + r) * (in_dim >> 4);
        s2 = rscale2[e];
    } else {
        const uint32_t r = task - k * ff_r;
        row = sdata + (size_t)r * (in_dim >> 1);
        srow = sscale + (size_t)r * (in_dim >> 4);
        s2 = sscale2[0];
    }
    __shared__ float psum[4];
    float acc = 0.0f;
    // full 128-steps only in the pipelined loop; the (at most one) partial
    // step lands on exactly one warp and runs guarded after - same per-lane
    // element sequence as the old in-loop break, without its 24% pipelining
    // tax (see pd_nvf4_gemv_kernel)
    const uint32_t full = in_dim & ~127u;
    uint32_t k0 = warp * 128u;
    #pragma unroll 4
    for (; k0 < full; k0 += 512u) acc += pd_nvf4_dot4(row, srow, x, k0 + lane * 4u);
    if (k0 < in_dim) {
        const uint32_t el = k0 + lane * 4u;
        if (el < in_dim) acc += pd_nvf4_dot4(row, srow, x, el);
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) psum[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float total = ((psum[0] + psum[1]) + psum[2]) + psum[3];
        const float v = fmaxf(total * s2, 0.0f);
        act[task] = v * v;
    }
#else
    (void)rdata; (void)rscale; (void)rscale2; (void)sdata; (void)sscale;
    (void)sscale2; (void)idx; (void)x; (void)act; (void)in_dim; (void)ff_r;
    (void)ff_s; (void)k;
#endif
}

PD_EXPORT
int pd_nvf4_moe_up_relu2_mt(const void* rdata, const void* rscale,
                            const void* rscale2, const void* sdata,
                            const void* sscale, const void* sscale2,
                            const void* idx, const void* x, void* act,
                            uint32_t in_dim, uint32_t ff_r, uint32_t ff_s,
                            uint32_t k, void* stream) {
#ifndef PD_BS_HOST
    (void)rdata; (void)rscale; (void)rscale2; (void)sdata; (void)sscale;
    (void)sscale2; (void)idx; (void)x; (void)act; (void)in_dim; (void)ff_r;
    (void)ff_s; (void)k; (void)stream;
    return cudaErrorNotSupported;
#else
    if (ff_r == 0 || k == 0) return 0;
    if ((in_dim & 31u) != 0) return cudaErrorInvalidValue;
    // CTA per task, 4 warps splitting K
    const uint32_t grid = k * ff_r + ff_s;
    pd_nvf4_moe_up_relu2_mt_kernel<<<grid, 128u, 0,
                                     (cudaStream_t)stream>>>(
        (const uint8_t*)rdata, (const uint8_t*)rscale, (const float*)rscale2,
        (const uint8_t*)sdata, (const uint8_t*)sscale, (const float*)sscale2,
        (const uint32_t*)idx, (const float*)x, (float*)act, in_dim, ff_r,
        ff_s, k);
    return pd_launch_status();
#endif
}

__global__ void pd_nvf4_moe_down_part_kernel(
    const uint8_t* __restrict__ rdata, const uint8_t* __restrict__ rscale,
    const float* __restrict__ rscale2, const uint8_t* __restrict__ sdata,
    const uint8_t* __restrict__ sscale, const float* __restrict__ sscale2,
    const uint32_t* __restrict__ idx, const float* __restrict__ topk_w,
    const float* __restrict__ act, float* __restrict__ part, uint32_t ff_r,
    uint32_t ff_s, uint32_t embd, uint32_t k) {
#if PD_NV4_OK
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t task = blockIdx.x;
    if (task >= (k + 1u) * embd) return;
    const uint32_t slot = task / embd, r = task - slot * embd;
    const uint8_t* row;
    const uint8_t* srow;
    const float* xrow;
    float w;
    uint32_t kk;
    if (slot < k) {
        const uint32_t e = idx[slot];
        w = topk_w[slot] * rscale2[e];
        row = rdata + ((size_t)e * embd + r) * (ff_r >> 1);
        srow = rscale + ((size_t)e * embd + r) * (ff_r >> 4);
        xrow = act + (size_t)slot * ff_r;
        kk = ff_r;
    } else {
        w = sscale2[0];
        row = sdata + (size_t)r * (ff_s >> 1);
        srow = sscale + (size_t)r * (ff_s >> 4);
        xrow = act + (size_t)k * ff_r;
        kk = ff_s;
    }
    // the down_acc fold shape per warp (walk, then w per lane, then reduce)
    // over the warp's K quarter; fixed ascending-warp combine, then the
    // 0.0f + acc write
    __shared__ float psum[4];
    float p = 0.0f;
    // same tail hoist as up_mt above (kk = ff_r 1856 does have a live
    // 64-wide tail here - it lands on one warp's guarded step)
    const uint32_t full = kk & ~127u;
    uint32_t k0 = warp * 128u;
    #pragma unroll 4
    for (; k0 < full; k0 += 512u) p += pd_nvf4_dot4(row, srow, xrow, k0 + lane * 4u);
    if (k0 < kk) {
        const uint32_t el = k0 + lane * 4u;
        if (el < kk) p += pd_nvf4_dot4(row, srow, xrow, el);
    }
    float acc = w * p;
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) psum[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0)
        part[task] = 0.0f + (((psum[0] + psum[1]) + psum[2]) + psum[3]);
#else
    (void)rdata; (void)rscale; (void)rscale2; (void)sdata; (void)sscale;
    (void)sscale2; (void)idx; (void)topk_w; (void)act; (void)part; (void)ff_r;
    (void)ff_s; (void)embd; (void)k;
#endif
}

PD_EXPORT
int pd_nvf4_moe_down_part(const void* rdata, const void* rscale,
                          const void* rscale2, const void* sdata,
                          const void* sscale, const void* sscale2,
                          const void* idx, const void* topk_w, const void* act,
                          void* part, uint32_t ff_r, uint32_t ff_s,
                          uint32_t embd, uint32_t k, void* stream) {
#ifndef PD_BS_HOST
    (void)rdata; (void)rscale; (void)rscale2; (void)sdata; (void)sscale;
    (void)sscale2; (void)idx; (void)topk_w; (void)act; (void)part; (void)ff_r;
    (void)ff_s; (void)embd; (void)k; (void)stream;
    return cudaErrorNotSupported;
#else
    if (embd == 0 || k == 0) return 0;
    if ((ff_r & 31u) != 0 || (ff_s & 31u) != 0) return cudaErrorInvalidValue;
    // CTA per task, 4 warps splitting K
    const uint32_t grid = (k + 1u) * embd;
    pd_nvf4_moe_down_part_kernel<<<grid, 128u, 0,
                                   (cudaStream_t)stream>>>(
        (const uint8_t*)rdata, (const uint8_t*)rscale, (const float*)rscale2,
        (const uint8_t*)sdata, (const uint8_t*)sscale, (const float*)sscale2,
        (const uint32_t*)idx, (const float*)topk_w, (const float*)act,
        (float*)part, ff_r, ff_s, embd, k);
    return pd_launch_status();
#endif
}

// Slot 1198: slots 1084 and 1184 with a clamped SwiGLU - silu(min(g, lim)) *
// clamp(u, -lim, lim), g and u in real units (their `*scale2` carry the input
// side's global) - the routed experts of Hy4.1-flash. `ring`: slot 1184's
// launch over `bm`-token blocks, else slot 1084's (bm 32); the same bytes a
// (token, slot) either way. -2 = declined, by shape or die.
PD_EXPORT
int pd_nvf4_moe_gu_swiglu_lim(const void* gdata, const void* gscale, const void* gscale2,
                              const void* udata, const void* uscale, const void* uscale2,
                              const void* sorted_row, const void* block_expert, const void* xq,
                              const void* xs, void* fq, void* fs, uint32_t in_dim, uint32_t ff,
                              uint32_t nblocks, uint32_t bm, const void* gs_out, float lim,
                              uint32_t ring, void* stream) {
#ifndef PD_BS_HOST
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale; (void)uscale2;
    (void)sorted_row; (void)block_expert; (void)xq; (void)xs; (void)fq; (void)fs; (void)in_dim;
    (void)ff; (void)nblocks; (void)bm; (void)gs_out; (void)lim; (void)ring; (void)stream;
    return -2;
#else
    if (nblocks == 0 || ff == 0) return 0;
    if (pd_nv4t_arm() || (ff & 15u) != 0 || !gs_out) return -2;
    if (ring ? ((in_dim & 255u) != 0 || (bm != 32u && bm != 64u)) : ((in_dim & 31u) != 0 || bm != 32u))
        return -2;
    auto k32 = pd_nvf4_moe_gu_swiglu_ms_kernel<8u, 32u, 16u, 2u, 0u, 1u, 3u>;
    auto k64 = pd_nvf4_moe_gu_swiglu_ms_kernel<8u, 64u, 16u, 2u, 128u, 2u, 3u>;
    auto kb = pd_nvf4_moe_gu_swiglu_bs_kernel<4u, 3u>;
    constexpr uint32_t s32 = PD_NV4M_GU_MS_SMEM(8u, 32u, 2u), s64 = PD_NV4M_GU_MS_SMEM(8u, 64u, 2u);
    constexpr uint32_t sb = PD_NV4M_GU_SMEM(4u);
    PD_DEV_ONCE(bool, attr,
                cudaFuncSetAttribute(k32, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s32) ==
                        cudaSuccess &&
                    cudaFuncSetAttribute(k64, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)s64) == cudaSuccess &&
                    cudaFuncSetAttribute(kb, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)sb) == cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    const uint32_t nr = (ff + 127u) / 128u;
    const bool wide = ring && bm == 64u;
    (ring ? (wide ? k64 : k32) : kb)<<<ring ? dim3(nblocks * nr) : dim3(nblocks, nr), wide ? 512 : 256,
                                       ring ? (wide ? s64 : s32) : sb, (cudaStream_t)stream>>>(
        (const uint8_t*)gdata, (const uint8_t*)gscale, (const float*)gscale2,
        (const uint8_t*)udata, (const uint8_t*)uscale, (const float*)uscale2,
        (const uint32_t*)sorted_row, (const uint32_t*)block_expert, (const uint8_t*)xq,
        (const uint8_t*)xs, (uint8_t*)fq, (uint8_t*)fs, in_dim, ff, (const float*)gs_out, lim);
    return pd_launch_status();
#endif
}
