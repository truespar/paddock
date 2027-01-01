// quant/nvf4_f4w.cuh - f4w: the W4A4 NVFP4 prefill tile at 128 weight rows x
// 256 tokens, warp-specialized and persistent. Textually-included segment of
// the single pack translation unit, after quant/nvf4_f4t2.cuh (the f4t4 /
// f4t2s maps, pd_nv4_mma, pd_ldm_x4, the raster, the blocked loaders).
//
// Why. At prefill widths the f4 tiles are bound by the L2 -> shared-memory
// stream, not the tensor pipe: f4t2's 128 x 128 tile pulls 18 KB a 128-K step
// for 2.1 M MACs and runs Muse's gate|up near 286 TF/s, where a tile twice as
// wide in tokens pulls 27 KB for twice the MACs - a quarter fewer bytes a MAC.
// CUTLASS's sm120 block-scaled GEMM (studied, not used) runs exactly that
// shape (256 x 128 x 128, three stages, a producer warp ahead of two consumer
// warpgroups) at ~369 TF/s on the same planes. This is our version of the
// shape, written for the epilogues the engine needs:
//   - a 3-deep ring of 24 KB data stages (the 8 KB weight box, two 8 KB
//     activation boxes - the f4t4 / f4t2 maps unchanged, 128 token rows
//     each) and a 2-deep ring of 6 KB scale pairs (a TMA box inner must be
//     >= 16 B, so scales land a pair of 128-K stages at a time, as on f4t2);
//     the last warp to release a slot issues its refill three stages on -
//     into the next tile when this one is ending, so the ring is full while
//     the epilogue runs. (A dedicated producer warp makes 9 warps, which the
//     four schedulers split 3-2-2-2: 168 registers a thread and spills.);
//   - 8 warps, each 64 weight rows x 64 tokens (4 x 8 mma blocks, 128 f32
//     accumulators a thread), f4t's fragment plan and per-acc K order -
//     every output sums its k64 products in the same order as f4t / f4t2, so
//     the bits are theirs;
//   - persistent over the raster (pd_f4_tile_rc, batch tiles of 256) at one
//     CTA an SM.
// SPLIT (the gate and up planes of slot 1105): a warp's four mma row blocks
// are 32 gate features and the SAME 32 up features (blocks 0-1 gate, 2-3 up),
// so the swiglu pairs sit in one thread and the epilogue never parks. At one
// CTA an SM nothing hides the epilogue, so it is written for the issue slots
// and branch-free, every value slot 1102's (swiglu of acc * scale2,
// pd_nvf4_scale_gs, pd_e2m1_rn):
//   - silu's IEEE division without its slow-path branch (pd_silu_bf), the
//     e2m1 nibble in the die's convert (pd_e2m1_hw) - each equal to the
//     reference on all 2^32 inputs;
//   - the block scale as a byte max: e4m3(gs * amax / 6) is monotone in amax,
//     so the byte of the 16-feature max is the max of the lanes' own bytes -
//     four blocks' bytes ride one 3-step __vmaxu4 butterfly - and gs / sf
//     comes from a 128-entry table each CTA divides once;
//   - the nibbles reduce-scatter over the 8 lanes of a column (even lanes
//     keep the first token, odd the second, then pairs and quads gather): 3
//     shuffles for 16 codes x 2 tokens where an OR butterfly takes 12.
// A consumer warp whose 64 tokens all sit past `batch` skips its mma work
// (the ragged last batch tile runs at a 64-row grain), and an activation box
// wholly past `batch` is never loaded.
#define PD_F4W_ST 3u                                  // data stages in flight
#define PD_F4W_WD (128u * 64u)                        // weight box a stage
#define PD_F4W_YD (256u * 64u)                        // activation boxes a stage
#define PD_F4W_STAGE (PD_F4W_WD + PD_F4W_YD)          // 24 KB
#define PD_F4W_WS (128u * 16u)                        // weight scales a pair
#define PD_F4W_YS (256u * 16u)                        // activation scales a pair
#define PD_F4W_PAIR (PD_F4W_WS + PD_F4W_YS)           // 6 KB
#define PD_F4W_NW 8u                                  // 4 token groups x 2 weight-row groups
#define PD_F4W_SMEM (PD_F4W_ST * PD_F4W_STAGE + 2u * PD_F4W_PAIR + 64u + 512u)   // 86592 (+ barriers, release counters, SPLIT's gs / sf table)

#if PD_BS_OK
// two 8 x 16 B matrices: lanes 0-7 address the first, 8-15 the second
__device__ __forceinline__ void pd_f4w_ldm_x2(uint32_t r[2], const unsigned char* p) {
    const unsigned sp = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(sp));
}

__device__ __forceinline__ void pd_f4w_wait(uint32_t mb, uint32_t parity) {
    asm volatile(
        "{\n\t.reg .pred P;\n"
        "PD_F4W_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
        "@!P bra PD_F4W_WAIT_%=;\n\t}" ::"r"(mb), "r"(parity) : "memory");
}

// silu(g) = g / (1 + expf(-g)) as the IEEE quotient, without the division's
// slow-path branch (a call per value serializes the epilogue): the reciprocal
// and two-step correction of the division's own fast path, a 2^-64 rescale
// where 1 + expf(-g) passes 2^126 (the approximate reciprocal would flush),
// and selects for g / inf, a signed zero and inf / 1. Bit-equal to the
// reference expression on all 2^32 inputs (NaN payloads aside).
__device__ __forceinline__ float pd_silu_bf(float g) {
    const float b = 1.0f + expf(-g);
    const bool big = b >= 0x1p126f;
    const float bs = big ? b * 0x1p-64f : b;
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(bs));
    const float t = fmaf(-bs, r, 1.0f);
    const float r2 = fmaf(r, t, r);
    const float q0 = fmaf(g, r2, 0.0f);
    const float e = fmaf(-bs, q0, g);
    float q = fmaf(r2, e, q0);
    q = big ? q * 0x1p-64f : q;
    q = b == __int_as_float(0x7f800000) ? g * 0.0f : q;
    return (g == 0.0f || g == __int_as_float(0x7f800000)) ? g : q;
}

// pd_e2m1_rn(v) in the die's convert. + 0.0f turns -0 into +0 (pd_e2m1_rn
// reads -0 as zero, the convert as minus zero); every other input rounds the
// same - all 2^32 inputs compared.
__device__ __forceinline__ uint32_t pd_e2m1_hw(float v) {
    uint16_t d;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }"
        : "=h"(d) : "f"(0.0f), "f"(v + 0.0f));
    return d & 15u;
}
#endif

// EPI 0: y = acc * scale2 at [batch, out_dim] (f4t's f32 landing, no bias).
// EPI 1 (SPLIT only): the swiglu codes q [batch, ff/2] / qs [batch, ff/16]
// against the static scale gs, as slot 1105. EPI 2: none (bench-only).
// EPI 3: EPI 0's values landed as bf16 (rounded to nearest - slot 1116).
template <int EPI, bool SPLIT>
__global__ void __launch_bounds__(PD_F4W_NW * 32u, 1) pd_nvf4_gemm_f4w_kernel(
    const __grid_constant__ PdTmap wdm, const __grid_constant__ PdTmap wsm,
    const __grid_constant__ PdTmap ydm, const __grid_constant__ PdTmap ysm,
    const __grid_constant__ PdTmap wdm2, const __grid_constant__ PdTmap wsm2,
    unsigned char* __restrict__ qo, unsigned char* __restrict__ qs, float scale2, float gs,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch, uint32_t gb, uint32_t blk) {
#if PD_BS_OK
    static_assert(EPI != 1 || SPLIT, "the swiglu codes pair a split gate|up tile");
    constexpr uint32_t NW = PD_F4W_NW, WR = NW / 4u;   // weight-row groups
    constexpr uint32_t WROWS = 128u / WR;              // a warp's weight rows
    constexpr uint32_t MB = WROWS / 16u;               // its mma row blocks
    extern __shared__ __align__(1024) unsigned char pd_f4w_sh[];
    unsigned char* pairs = pd_f4w_sh + PD_F4W_ST * PD_F4W_STAGE;
    unsigned long long* mb = (unsigned long long*)(pairs + 2u * PD_F4W_PAIR);   // full[3]
    uint32_t* rel = (uint32_t*)(mb + PD_F4W_ST);                                // releases a slot
    float* itab = (float*)(pd_f4w_sh + PD_F4W_SMEM - 512u);                     // EPI 1: gs / sf by byte
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t nk = in_dim >> 7;                  // 128-K stages (in_dim % 256: nk even)
    const uint32_t nct = (batch + 255u) >> 8, nrt = out_dim >> 7;
    const uint32_t ntiles = nct * nrt;
    const uint32_t m0 = (uint32_t)__cvta_generic_to_shared(mb);
    auto full = [&](uint32_t s) { return m0 + s * 8u; };
    if (tid < PD_F4W_ST) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full(tid)));
        rel[tid] = 0u;
    }
    if constexpr (EPI == 1) {
        if (tid < 128u) {   // pd_nvf4_scale_gs's inverse for every scale byte amax can make
            __nv_fp8_e4m3 sx;
            sx.__x = (unsigned char)tid;
            const float sf = (float)sx;
            itab[tid] = sf != 0.0f ? gs / sf : 0.0f;
        }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    auto tile_rc = [&](uint32_t t, uint32_t& rb, uint32_t& cb) {
        pd_f4_tile_rc(t, nct, nrt, gb, rb, cb);
        cb *= 2u;   // the raster counts batch tiles; these are 256 wide
    };
    // this CTA's stage qq: tile blockIdx.x + (qq / nk) x grid, k step qq % nk
    auto issue = [&](uint32_t qq) {
        const uint32_t t = blockIdx.x + (qq / nk) * gridDim.x, kt = qq % nk;
        if (t >= ntiles) return;
        uint32_t rb, cb;
        tile_rc(t, rb, cb);
        const bool y2 = cb + 128u < batch;   // the second activation box holds rows
        const int f0 = SPLIT ? (int)(rb >> 1) : (int)rb;
        const uint32_t s = qq % PD_F4W_ST;
        const bool even = (kt & 1u) == 0u;
        const uint32_t ybytes = y2 ? PD_F4W_YD : PD_F4W_YD / 2u;
        const uint32_t tx = PD_F4W_WD + ybytes +
                            (even ? PD_F4W_WS + (y2 ? PD_F4W_YS : PD_F4W_YS / 2u) : 0u);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full(s)), "r"(tx));
        const uint32_t wd = (uint32_t)__cvta_generic_to_shared(pd_f4w_sh + s * PD_F4W_STAGE);
        const uint32_t yd = wd + PD_F4W_WD;
        const int ck = (int)(kt * 64u);
        pd_f4b_load<128u>(wd, &wdm, ck, f0, full(s), blk);
        if constexpr (SPLIT) pd_f4b_load<128u>(wd + 64u * 64u, &wdm2, ck, f0, full(s), blk);
        pd_f4b_load<128u>(yd, &ydm, ck, (int)cb, full(s), 0u);
        if (y2) pd_f4b_load<128u>(yd + 128u * 64u, &ydm, ck, (int)cb + 128, full(s), 0u);
        if (even) {
            const uint32_t ws =
                (uint32_t)__cvta_generic_to_shared(pairs + ((qq >> 1) & 1u) * PD_F4W_PAIR);
            const uint32_t ys = ws + PD_F4W_WS;
            const int sk16 = (int)((kt >> 1) * 16u);
            pd_f4b_load<16u>(ws, &wsm, sk16, f0, full(s), blk);
            if constexpr (SPLIT) pd_f4b_load<16u>(ws + 64u * 16u, &wsm2, sk16, f0, full(s), blk);
            pd_f4b_load<16u>(ys, &ysm, sk16, (int)cb, full(s), 0u);
            if (y2) pd_f4b_load<16u>(ys + 128u * 16u, &ysm, sk16, (int)cb + 128, full(s), 0u);
        }
    };
    if (tid == 0u)
        for (uint32_t qq = 0; qq < PD_F4W_ST; ++qq) issue(qq);
    __syncwarp();   // warp 0 reconverges behind its issuing lane

    // ---------------- the tiles ----------------
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t wr = warp % WR, wc = warp / WR;
    // the tile row of mma row block b (SPLIT: the first MB / 2 blocks gate
    // features, the rest the same up features)
    auto rowblk = [&](uint32_t b) -> uint32_t {
        return SPLIT ? ((b / (MB / 2u)) * 64u + wr * (WROWS / 2u) + (b % (MB / 2u)) * 16u)
                     : (wr * WROWS + b * 16u);
    };
    uint32_t q = 0u;
    for (uint32_t t = blockIdx.x; t < ntiles; t += gridDim.x) {
        uint32_t rb, cb;
        tile_rc(t, rb, cb);
        const uint32_t tok0 = cb + wc * 64u;
        const bool live = tok0 < batch;   // warp-uniform
        float acc[MB][8][4];
        #pragma unroll
        for (uint32_t b = 0; b < MB; ++b)
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j)
                #pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) acc[b][j][e] = 0.0f;
        for (uint32_t kt = 0; kt < nk; ++kt, ++q) {
            const uint32_t s = q % PD_F4W_ST;
            pd_f4w_wait(full(s), (q / PD_F4W_ST) & 1u);
            if (live) {
                const unsigned char* tw = pd_f4w_sh + s * PD_F4W_STAGE;
                const unsigned char* ty = tw + PD_F4W_WD;
                const unsigned char* tws = pairs + ((q >> 1) & 1u) * PD_F4W_PAIR;
                const unsigned char* tys = tws + PD_F4W_WS;
                const uint32_t sb8 = (kt & 1u) * 8u;
                uint32_t am[MB][2][4], sa[MB][2];
                #pragma unroll
                for (uint32_t b = 0; b < MB; ++b) {
                    const uint32_t r0 = rowblk(b) + g;
                    const uint32_t rs = (tq & 1u) ? r0 + 8u : r0;
                    const uint32_t rr = rowblk(b) + ((lane >> 3) & 1u) * 8u + (lane & 7u);
                    #pragma unroll
                    for (uint32_t k64 = 0; k64 < 2u; ++k64) {
                        const uint32_t c = k64 * 2u + (lane >> 4);
                        pd_ldm_x4(am[b][k64], tw + rr * 64u + ((c ^ ((rr >> 1) & 3u)) * 16u));
                        sa[b][k64] = *(const uint32_t*)(tws + rs * 16u + sb8 + k64 * 4u);
                    }
                }
                // every B fragment of the stage, then the k64 halves over
                // all 32 accumulators: an accumulator's next product
                // issues 32 mma later
                uint32_t bm[8][4], sb[8][2];
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t col = wc * 64u + j * 8u + (lane & 7u);
                    const uint32_t cy = lane >> 3;
                    pd_ldm_x4(bm[j], ty + col * 64u + ((cy ^ ((col >> 1) & 3u)) * 16u));
                    const unsigned char* ysr = tys + (wc * 64u + j * 8u + g) * 16u + sb8;
                    sb[j][0] = *(const uint32_t*)(ysr);
                    sb[j][1] = *(const uint32_t*)(ysr + 4u);
                }
                #pragma unroll
                for (uint32_t k64 = 0; k64 < 2u; ++k64)
                    #pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j)
                        #pragma unroll
                        for (uint32_t b = 0; b < MB; ++b)
                            pd_nv4_mma(acc[b][j], am[b][k64][0], am[b][k64][1], am[b][k64][2],
                                       am[b][k64][3], bm[j][k64 * 2u], bm[j][k64 * 2u + 1u],
                                       sa[b][k64], sb[j][k64]);
            }
            // release: the last of the NW warps out of slot s issues stage q + 3
            // into it (f4t2's last-arriver issue - nobody waits on an empty)
            __syncwarp();
            if (lane == 0u) {
                const uint32_t old = atomicAdd(&rel[s], 1u);
                if (((old + 1u) % NW) == 0u) issue(q + PD_F4W_ST);
            }
            __syncwarp();
        }
        if (!live) continue;
        if constexpr (EPI == 2) {   // bench-only (PD_F4T_PROBE): the mainloop's own time
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t b = 0; b < MB; ++b)
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) sum += acc[b][j][0] + acc[b][j][3];
            ((float*)qo)[(size_t)blockIdx.x * NW * 32u + tid] = sum;
        } else if constexpr (EPI == 0 || EPI == 3) {
            // one element store: f32, or the same value rounded to bf16
            auto st = [&](size_t i, float v) {
                if constexpr (EPI == 0) ((float*)qo)[i] = v;
                else ((__nv_bfloat16*)qo)[i] = __float2bfloat16(v);
            };
            #pragma unroll
            for (uint32_t b = 0; b < MB; ++b) {
                const uint32_t r0 = rb + rowblk(b) + g, r8 = r0 + 8u;
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t c0 = tok0 + j * 8u + 2u * tq;
                    const float v00 = acc[b][j][0] * scale2, v01 = acc[b][j][1] * scale2;
                    const float v10 = acc[b][j][2] * scale2, v11 = acc[b][j][3] * scale2;
                    if (r0 < out_dim) {
                        if (c0 < batch) st((size_t)c0 * out_dim + r0, v00);
                        if (c0 + 1u < batch) st((size_t)(c0 + 1u) * out_dim + r0, v01);
                    }
                    if (r8 < out_dim) {
                        if (c0 < batch) st((size_t)c0 * out_dim + r8, v10);
                        if (c0 + 1u < batch) st((size_t)(c0 + 1u) * out_dim + r8, v11);
                    }
                }
            }
        } else {
            const uint32_t ff = out_dim >> 1;
            #pragma unroll
            for (uint32_t b = 0; b < MB / 2u; ++b) {
                const uint32_t pb = (rb >> 1) + wr * (WROWS / 2u) + b * 16u;   // the 16-feature block
                #pragma unroll
                for (uint32_t j = 0; j < 8u; j += 2u) {
                    float v[2][4];   // [j, j + 1][(g, c0) (g, c1) (g + 8, c0) (g + 8, c1)]
                    #pragma unroll
                    for (uint32_t h = 0; h < 2u; ++h)
                        #pragma unroll
                        for (uint32_t e = 0; e < 4u; ++e) {
                            const float gg = acc[b][j + h][e] * scale2;
                            const float uu = acc[b + MB / 2u][j + h][e] * scale2;
                            v[h][e] = pd_silu_bf(gg) * uu;
                        }
                    // the four blocks' scale bytes (j, j + 1 x c0, c1), byte 2h + c
                    uint32_t sb = 0u;
                    #pragma unroll
                    for (uint32_t h = 0; h < 2u; ++h)
                        #pragma unroll
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const float a = fmaxf(fabsf(v[h][c]), fabsf(v[h][c + 2u]));
                            __nv_fp8_e4m3 sx;
                            sx.__x = __nv_fp8_e4m3(gs * (a * (1.0f / 6.0f))).__x;
                            sb |= (uint32_t)sx.__x << (8u * (2u * h + c));
                        }
                    #pragma unroll
                    for (uint32_t m = 4u; m <= 16u; m <<= 1)
                        sb = __vmaxu4(sb, __shfl_xor_sync(0xffffffffu, sb, m));
                    #pragma unroll
                    for (uint32_t h = 0; h < 2u; ++h) {
                        const float i0 = itab[(sb >> (16u * h)) & 0xFFu];
                        const float i1 = itab[(sb >> (16u * h + 8u)) & 0xFFu];
                        const uint32_t n0 = pd_e2m1_hw(__fmul_rn(v[h][0], i0));
                        const uint32_t n1 = pd_e2m1_hw(__fmul_rn(v[h][1], i1));
                        const uint32_t n2 = pd_e2m1_hw(__fmul_rn(v[h][2], i0));
                        const uint32_t n3 = pd_e2m1_hw(__fmul_rn(v[h][3], i1));
                        // even g keeps c0 and hands c1's two codes to g + 1 (odd g
                        // the reverse); then g / g + 2 and g / g + 4 gather, so
                        // lane g = 0 ends with c0's 16 codes and g = 1 with c1's
                        const uint32_t t = g & 1u, ga = g ^ 1u, g0 = g & ~1u;
                        uint32_t rcv = __shfl_xor_sync(0xffffffffu, t ? (n0 | (n2 << 4)) : (n1 | (n3 << 4)), 4);
                        uint32_t lo = ((t ? n1 : n0) << (4u * g)) | ((rcv & 15u) << (4u * ga));
                        uint32_t hi = ((t ? n3 : n2) << (4u * g)) | ((rcv >> 4) << (4u * ga));
                        rcv = __shfl_xor_sync(0xffffffffu,
                                              ((lo >> (4u * g0)) & 0xFFu) | (((hi >> (4u * g0)) & 0xFFu) << 8), 8);
                        const uint32_t sh = (4u * (g0 + 2u)) & 31u;   // (lanes 6 / 7 keep nothing)
                        lo |= (rcv & 0xFFu) << sh;
                        hi |= ((rcv >> 8) & 0xFFu) << sh;
                        rcv = __shfl_xor_sync(0xffffffffu, (lo >> 16) | (hi & 0xFFFF0000u), 16);
                        lo |= rcv << 16;
                        hi |= rcv & 0xFFFF0000u;
                        const uint32_t c = tok0 + (j + h) * 8u + 2u * tq + g;
                        if (g < 2u && pb < ff && c < batch) {
                            *(uint2*)(qo + (size_t)c * (ff >> 1) + (pb >> 1)) = make_uint2(lo, hi);
                            qs[(size_t)c * (ff >> 4) + (pb >> 4)] = (unsigned char)(sb >> (16u * h + 8u * g));
                        }
                    }
                }
            }
        }
    }
#else
    (void)wdm; (void)wsm; (void)ydm; (void)ysm; (void)wdm2; (void)wsm2; (void)qo; (void)qs;
    (void)scale2; (void)gs; (void)in_dim; (void)out_dim; (void)batch; (void)gb; (void)blk;
#endif
}

#ifdef PD_BS_HOST
// Rows from which f4t's f32 landing takes f4w (bench override; 0 = never).
// GB10, Muse's down 6656 x 19968, cold, us f4t -> f4w (8 warps), bit-
// identical: blocked planes 1024 rows 990 -> 938, 1926 2000 -> 1799, 2048
// 2079 -> 1930, 4096 4096 -> 3706; row-major 1024 946 -> 1047 (a loss),
// 2048 2131 -> 1986. Kill PADDOCK_NO_NVF4_F4W.
static int pd_f4w_rows = -1;
static uint32_t pd_f4w_min_rows(bool blocked) {
    static const bool off = pd_env("PADDOCK_NO_NVF4_F4W") != nullptr;
    if (pd_f4w_rows >= 0) return pd_f4w_rows ? (uint32_t)pd_f4w_rows : 0xffffffffu;
    return off ? 0xffffffffu : (blocked ? 1024u : 1536u);
}
// Whether slot 1105's codes take f4w at `batch` rows (bench override
// pd_f4w_swq_rows: -1 default, 0 never, > 0 from that many rows). GB10,
// Muse's gate|up 6656 -> 2 x 19968, cold, us f4t2 -> f4w, bit-identical:
// blocked planes 448 rows 867 -> 767, 512 954 -> 903, 768 1442 -> 1304, 1024
// 1924 -> 1805, 1792 3347 -> 2922, 2048 3739 -> 3273, 4096 7345 -> 6742;
// row-major 1024 1906 -> 1720, 2048 3716 -> 3327. f4t2 keeps the widths where
// a mostly empty last 256-token tile costs f4w a wave it cannot spread (576
// rows 1193 -> 1229, 640 even, 384 753 -> 1041). Kill PADDOCK_NO_NVF4_F4W_SWQ.
static int pd_f4w_swq_rows = -1;
static bool pd_f4w_swq_takes(uint32_t batch) {
    static const bool off = pd_env("PADDOCK_NO_NVF4_F4W_SWQ") != nullptr;
    if (pd_f4w_swq_rows >= 0) return pd_f4w_swq_rows > 0 && batch >= (uint32_t)pd_f4w_swq_rows;
    return !off && batch >= 448u && (batch <= 512u || batch >= 704u);
}

template <int EPI, bool SPLIT>
static int pd_f4w_go(const CUtensorMap* wdm, const CUtensorMap* wsm, const CUtensorMap* ydm,
                     const CUtensorMap* ysm, const CUtensorMap* wdm2, const CUtensorMap* wsm2,
                     unsigned char* q, unsigned char* qs, float scale2, float gs, uint32_t in_dim,
                     uint32_t out_dim, uint32_t batch, uint32_t blk, cudaStream_t st) {
    PD_DEV_STATIC(int, sms, 0);
    PD_DEV_STATIC(bool, set, false);
    if (!sms) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        if (sms <= 0) sms = 1;
    }
    if (!set) {
        cudaFuncSetAttribute(pd_nvf4_gemm_f4w_kernel<EPI, SPLIT>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_F4W_SMEM);
        set = true;
    }
    const uint32_t nct = (batch + 255u) >> 8, ntiles = nct * (out_dim >> 7);
    const uint32_t grid = ntiles < (uint32_t)sms ? ntiles : (uint32_t)sms;
    uint32_t gb = pd_f4_raster_gb(in_dim, 2u * nct) / 2u;   // the raster's 128-row tiles, halved
    if (gb < 1u) gb = 1u;
    pd_nvf4_gemm_f4w_kernel<EPI, SPLIT><<<grid, PD_F4W_NW * 32u, PD_F4W_SMEM, st>>>(
        *wdm, *wsm, *ydm, *ysm, *wdm2, *wsm2, q, qs, scale2, gs, in_dim, out_dim, batch, gb, blk);
    return pd_launch_status();
}

// f4t's f32 landing on f4w (no bias): bit-identical to pd_nvf4_gemm_f4t.
// in_dim % 256, out_dim % 128; NotSupported elsewhere (the caller keeps f4t).
static int pd_f4w_f32(const void* data, const void* scale, const void* xq, const void* xs, float* y,
                      float scale2, uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                      cudaStream_t st) {
    const bool blk = pd_nvf4_blocked(data, scale);
    if ((in_dim & 255u) != 0u || (out_dim & 127u) != 0u || batch < pd_f4w_min_rows(blk))
        return cudaErrorNotSupported;
    CUtensorMap *wdm, *wsm, *ydm, *ysm;
    if (!pd_f4t4_maps(data, scale, xq, xs, in_dim, out_dim, batch, &wdm, &wsm, &ydm, &ysm))
        return cudaErrorNotSupported;
    return pd_f4w_go<0, false>(wdm, wsm, ydm, ysm, wdm, wsm, (unsigned char*)y, nullptr, scale2,
                               0.0f, in_dim, out_dim, batch, blk ? 1u : 0u, st);
}

// The same landing as bf16 (EPI 3): rn(pd_f4w_f32's values), element for
// element. NotSupported off f4w's shapes and rows.
static int pd_f4w_o16(const void* data, const void* scale, const void* xq, const void* xs,
                      void* y16, float scale2, uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                      cudaStream_t st) {
    const bool blk = pd_nvf4_blocked(data, scale);
    if ((in_dim & 255u) != 0u || (out_dim & 127u) != 0u || batch < pd_f4w_min_rows(blk))
        return cudaErrorNotSupported;
    CUtensorMap *wdm, *wsm, *ydm, *ysm;
    if (!pd_f4t4_maps(data, scale, xq, xs, in_dim, out_dim, batch, &wdm, &wsm, &ydm, &ysm))
        return cudaErrorNotSupported;
    return pd_f4w_go<3, false>(wdm, wsm, ydm, ysm, wdm, wsm, (unsigned char*)y16, nullptr,
                                   scale2, 0.0f, in_dim, out_dim, batch, blk ? 1u : 0u, st);
}

// slot 1105's codes on f4w (the gate / up planes as f4t2s maps them).
static int pd_f4w_swq2(const CUtensorMap* gd, const CUtensorMap* gsm, const CUtensorMap* ud,
                       const CUtensorMap* usm, const CUtensorMap* ydm, const CUtensorMap* ysm,
                       unsigned char* q, unsigned char* qs, float scale2, float gs, uint32_t in_dim,
                       uint32_t ff, uint32_t batch, uint32_t blk, cudaStream_t st) {
    return pd_f4w_go<1, true>(gd, gsm, ydm, ysm, ud, usm, q, qs, scale2, gs, in_dim, 2u * ff, batch,
                              blk, st);
}
#endif

// Slot 1116: f4t's f32 landing (pd_nvf4_gemm_f4t, no bias) landed as BF16 on
// f4w - the projection class of a bf16 residual stream, whose norm rounds an
// f32 landing to the same value on read. f4w's shapes and rows only; -2
// elsewhere, and the caller lands f32.
PD_EXPORT
int pd_nvf4_gemm_f4_o16(const void* data, const void* scale, const void* xq, const void* xs,
                        void* y16, float scale2, uint32_t in_dim, uint32_t out_dim,
                        uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)xq; (void)xs; (void)y16; (void)scale2; (void)in_dim;
    (void)out_dim; (void)batch; (void)stream;
    return -2;
#else
    if (!data || !scale || !xq || !xs || !y16 || batch == 0u || out_dim == 0u) return -2;
    const int rc = pd_f4w_o16(data, scale, xq, xs, y16, scale2, in_dim, out_dim, batch,
                              (cudaStream_t)stream);
    return rc == cudaErrorNotSupported ? -2 : rc;
#endif
}
