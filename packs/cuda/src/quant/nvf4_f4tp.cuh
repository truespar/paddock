// quant/nvf4_f4tp.cuh - the persistent SWQ f4t (f4tp), an opt-in kept to
// re-test on the next die. Textually-included segment of the single pack
// translation unit, right after quant/nvf4.cuh (f4t's maps, PdTmap,
// pd_ldm_x4, pd_nv4_mma, pd_nvf4_scale, pd_e2m1_rn) and before
// quant/nvf4_f4t2.cuh, whose SWQ launcher elects it under
// PADDOCK_NVF4_F4T_PERSIST; split out of quant/nvf4.cuh to keep it under its
// ratchet.

// ---- f4tp: the PERSISTENT SWQ f4t (2026-09-11, GB10 session 21) - FALSIFIED,
// kept as an opt-in (PADDOCK_NVF4_F4T_PERSIST=1) to re-test on the next die.
// One CTA per SM walks tiles blockIdx.x + i*gridDim.x with f4t's ring (two
// 256-K stages, laid out per stage: wdat | wsc | ydat | ysc, 36 KB each,
// 1024-aligned), f4t's fragment plan and per-acc K order, and session 20's
// parked epilogue (all twelve warps) between tiles. What persistence could
// buy: the CTA launch and ramp amortized over ~45 tiles, and the producer
// asking the TMA unit to PREFETCH the next tile's first two stages into L2
// (cp.async.bulk.prefetch.tensor) before it joins the epilogue. Measured on
// GB10: NEUTRAL (1468 vs 1473 us at 1k rows, bit-identical) - the block
// scheduler already back-fills, and a tile's first stages are already
// L2-warm (eight column-tile CTAs share each weight row block). The in-loop
// prefetch (PF = 2) LOSES 12% at prefill width. The two cuts measured before
// this one, both bit-identical, tried the real thing - a warp-specialized
// epilogue overlapped under the next mainloop: (1) products parked in ring
// region 1, three worker warps quantizing while the ring refills - the
// producer must wait on the drain before refilling region 1 and the ring
// stalls, +17% at 1k rows (+11% with prefetch); (2) raw accumulators parked
// to a per-CTA L2-resident global scratch, the ring never touched, the
// workers doing the whole silu+quant - +51%: three warps cannot drain 512
// blocks under a 24 us mainloop, and 168 regs x 384 threads is the SM's
// whole register file, so there are no more warps to give them. Ring + park
// do not fit in this die's 99 KB either (72 + 64, or 72 + 32 for products).
// Gates: in_dim % 256, out_dim % 256, batch any (masked at the store).
#define PD_F4TP_REGION 36864u
#define PD_F4TP_SMEM (2u * PD_F4TP_REGION + 32u)

template <uint32_t PF>
__global__ void __launch_bounds__(384, 1) pd_nvf4_gemm_f4tp_kernel(
    const __grid_constant__ PdTmap wdm, const __grid_constant__ PdTmap wsm,
    const __grid_constant__ PdTmap ydm, const __grid_constant__ PdTmap ysm,
    unsigned char* __restrict__ qo, unsigned char* __restrict__ qs, float scale2,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch, uint32_t ntiles) {
#if PD_BS_OK
    extern __shared__ __align__(1024) unsigned char pd_f4tp_sh[];
    unsigned long long* mb = (unsigned long long*)(pd_f4tp_sh + 2u * PD_F4TP_REGION);
    const uint32_t tid = threadIdx.x;
    const uint32_t nk = in_dim >> 8;
    const uint32_t nct = ((batch + 127u) & ~127u) >> 7;
    const uint32_t ff = out_dim >> 1;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    float* otile = (float*)pd_f4tp_sh;   // the park: [128 cols][132 f32] across both regions

    if (tid == 0u) {
        const uint32_t m0 = (uint32_t)__cvta_generic_to_shared(mb);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" ::"r"(m0));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" ::"r"(m0 + 8u));
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    asm volatile("bar.sync 0, 384;");

    uint32_t ph = 0u, kt = 0u;
    for (uint32_t tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int row_base = (int)((tile / nct) * 128u), col_base = (int)((tile % nct) * 128u);
        float acc[16][4] = {};
        if (warp == 8u) {
            // ---------------- producer: warp 8, lane 0 issues ----------------
            for (uint32_t k = 0; k < nk; ++k, ++kt) {
                const uint32_t b = kt & 1u;
                if (kt >= 2u) asm volatile("bar.sync %0, 288;" ::"r"(1u + b) : "memory");   // region b released
                const uint32_t m = (uint32_t)__cvta_generic_to_shared(mb) + b * 8u;
                if (lane == 0u) {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(m),
                                 "r"(2u * PD_F4T_STAGE));
                    const uint32_t r0 = (uint32_t)__cvta_generic_to_shared(pd_f4tp_sh + b * PD_F4TP_REGION);
                    const int ck = (int)(k * 128u), sk16 = (int)(k * 16u);
                    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3}], [%4];" ::"r"(r0), "l"(&wdm), "r"(ck), "r"(row_base), "r"(m) : "memory");
                    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3}], [%4];" ::"r"(r0 + 16384u), "l"(&wsm), "r"(sk16), "r"(row_base), "r"(m) : "memory");
                    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3}], [%4];" ::"r"(r0 + 18432u), "l"(&ydm), "r"(ck), "r"(col_base), "r"(m) : "memory");
                    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3}], [%4];" ::"r"(r0 + 34816u), "l"(&ysm), "r"(sk16), "r"(col_base), "r"(m) : "memory");
                    if constexpr (PF > 0u) {
                        // Unconditional: the stage index is CLAMPED to the last stage
                        // instead of guarded. A guard here made ptxas emit a uniform-
                        // predicated UTMAPF (`@!UP1 UTMAPF.L2.2D`) that this die
                        // rejects with "illegal instruction" (sm_121a, CUDA 13.3;
                        // compute-sanitizer, 2026-09-11) - the unpredicated form runs.
                        const uint32_t kp = (k + PF < nk) ? k + PF : nk - 1u;
                        const int pck = (int)(kp * 128u), psk = (int)(kp * 16u);
                        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];"
                                     ::"l"(&wdm), "r"(pck), "r"(row_base) : "memory");
                        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];"
                                     ::"l"(&wsm), "r"(psk), "r"(row_base) : "memory");
                    }
                } else {
                    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(m));
                }
            }
            // the next tile's first two stages into L2 while this tile's
            // epilogue runs (clamped coordinates: never predicated, see above)
            const uint32_t nt = tile + gridDim.x;
            const uint32_t ntc = nt < ntiles ? nt : tile;
            const int nrb = (int)((ntc / nct) * 128u), ncb = (int)((ntc % nct) * 128u);
            if (lane == 0u) {
                #pragma unroll
                for (uint32_t k = 0; k < 2u; ++k) {
                    const int ck = (int)(k * 128u), sk16 = (int)(k * 16u);
                    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(&wdm), "r"(ck), "r"(nrb) : "memory");
                    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(&wsm), "r"(sk16), "r"(nrb) : "memory");
                    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(&ydm), "r"(ck), "r"(ncb) : "memory");
                    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(&ysm), "r"(sk16), "r"(ncb) : "memory");
                }
            }
        } else if (warp < 8u) {
            // ---------------- consumers: warps 0-7 ----------------
            for (uint32_t k = 0; k < nk; ++k, ++kt) {
                const uint32_t b = kt & 1u;
                const uint32_t m = (uint32_t)__cvta_generic_to_shared(mb) + b * 8u;
                asm volatile(
                    "{\n\t.reg .pred P;\n"
                    "PD_F4TP_WAIT_%=:\n\t"
                    "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
                    "@!P bra PD_F4TP_WAIT_%=;\n\t}" ::"r"(m), "r"((ph >> b) & 1u) : "memory");
                ph ^= 1u << b;
                const unsigned char* tw = pd_f4tp_sh + b * PD_F4TP_REGION;
                const unsigned char* tws = tw + 16384u;
                const unsigned char* ty = tw + 18432u;
                const unsigned char* tys = tw + 34816u;
                #pragma unroll
                for (uint32_t kh = 0; kh < 2u; ++kh) {
                    const uint32_t sb8 = kh * 8u;
                    uint32_t am[2][2][4], sa[2][2];
                    #pragma unroll
                    for (uint32_t n = 0; n < 2u; ++n) {
                        const uint32_t r0 = i0 + n * 16u + g;
                        const uint32_t rs = (tq & 1u) ? r0 + 8u : r0;
                        const uint32_t rr = i0 + n * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u);
                        #pragma unroll
                        for (uint32_t k64 = 0; k64 < 2u; ++k64) {
                            const uint32_t c = kh * 4u + k64 * 2u + (lane >> 4);
                            pd_ldm_x4(am[n][k64], tw + rr * 128u + ((c ^ (rr & 7u)) * 16u));
                            sa[n][k64] = *(const uint32_t*)(tws + rs * 16u + sb8 + k64 * 4u);
                        }
                    }
                    #pragma unroll
                    for (uint32_t j0 = 0; j0 < 128u; j0 += 16u) {
                        const uint32_t col = j0 + joff + (lane & 7u);
                        const uint32_t cy = kh * 4u + (lane >> 3);
                        uint32_t bm[4];
                        pd_ldm_x4(bm, ty + col * 128u + ((cy ^ (col & 7u)) * 16u));
                        const unsigned char* ysr = tys + (j0 + joff + g) * 16u + sb8;
                        #pragma unroll
                        for (uint32_t k64 = 0; k64 < 2u; ++k64) {
                            const uint32_t sbv = *(const uint32_t*)(ysr + k64 * 4u);
                            #pragma unroll
                            for (uint32_t n = 0; n < 2u; ++n)
                                pd_nv4_mma(acc[(j0 >> 3) + n], am[n][k64][0], am[n][k64][1],
                                           am[n][k64][2], am[n][k64][3], bm[k64 * 2u],
                                           bm[k64 * 2u + 1u], sa[n][k64], sbv);
                        }
                    }
                }
                asm volatile("bar.arrive %0, 288;" ::"r"(1u + b) : "memory");
            }
        }
        // ---------------- session 20's parked epilogue, all twelve warps ----------------
        asm volatile("bar.sync 7, 384;" ::: "memory");   // consumers past their last ring read; loads all landed
        if (tid < 256u) {
            #pragma unroll
            for (uint32_t j0 = 0; j0 < 128u; j0 += 16u) {
                const uint32_t cl = j0 + joff + 2u * tq;
                #pragma unroll
                for (uint32_t n = 0; n < 2u; ++n) {
                    const uint32_t rl = i0 + n * 16u + g;
                    otile[cl * 132u + rl] = acc[(j0 >> 3) + n][0] * scale2;
                    otile[(cl + 1u) * 132u + rl] = acc[(j0 >> 3) + n][1] * scale2;
                    otile[cl * 132u + rl + 8u] = acc[(j0 >> 3) + n][2] * scale2;
                    otile[(cl + 1u) * 132u + rl + 8u] = acc[(j0 >> 3) + n][3] * scale2;
                }
            }
        }
        asm volatile("bar.sync 7, 384;" ::: "memory");
        for (uint32_t it = tid; it < 512u; it += 384u) {
            const uint32_t cl = it & 127u, blk = it >> 7;
            const uint32_t c = (uint32_t)col_base + cl;
            const uint32_t pb = ((uint32_t)row_base + blk * 32u) >> 1;
            if (c >= batch || pb >= ff) continue;
            const float* src = otile + cl * 132u + blk * 32u;
            float v[16];
            #pragma unroll
            for (uint32_t h = 0; h < 8u; ++h) {
                const float4 p = *(const float4*)(src + h * 4u);   // g, u, g, u
                v[2u * h] = (p.x / (1.0f + expf(-p.x))) * p.y;
                v[2u * h + 1u] = (p.z / (1.0f + expf(-p.z))) * p.w;
            }
            float amax = fabsf(v[0]);
            #pragma unroll
            for (uint32_t k = 1; k < 16u; ++k) amax = fmaxf(amax, fabsf(v[k]));
            float inv;
            const unsigned sbyte = pd_nvf4_scale(amax, &inv);
            uint32_t lo = 0u, hi = 0u;
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) {
                lo |= pd_e2m1_rn(v[k] * inv) << (4u * k);
                hi |= pd_e2m1_rn(v[8u + k] * inv) << (4u * k);
            }
            *(uint2*)(qo + (size_t)c * (ff >> 1) + (pb >> 1)) = make_uint2(lo, hi);
            qs[(size_t)c * (ff >> 4) + (pb >> 4)] = (unsigned char)sbyte;
        }
        asm volatile("bar.sync 7, 384;" ::: "memory");   // the park is read out before the ring refills
    }
#else
    (void)wdm; (void)wsm; (void)ydm; (void)ysm; (void)qo; (void)qs; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)ntiles;
#endif
}

#ifdef PD_BS_HOST
template <uint32_t PF>
static int pd_f4tp_run(const CUtensorMap* wdm, const CUtensorMap* wsm, const CUtensorMap* ydm,
                       const CUtensorMap* ysm, unsigned char* q, unsigned char* qs, float scale2,
                       uint32_t in_dim, uint32_t out_dim, uint32_t batch, uint32_t grid,
                       uint32_t ntiles, cudaStream_t stream) {
    PD_DEV_STATIC(int, smem_set, 0);
    if (!smem_set) {
        cudaFuncSetAttribute(pd_nvf4_gemm_f4tp_kernel<PF>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_F4TP_SMEM);
        smem_set = 1;
    }
    pd_nvf4_gemm_f4tp_kernel<PF><<<grid, 384, PD_F4TP_SMEM, stream>>>(
        *wdm, *wsm, *ydm, *ysm, q, qs, scale2, in_dim, out_dim, batch, ntiles);
    return pd_launch_status();
}

// The persistent SWQ launch by in-loop L2-prefetch depth (0 = none, 2 = two
// stages ahead as f4tn; the next-tile prefetch is always on).
static int pd_f4tp_variant(uint32_t pf, const void* data, const void* scale, const void* xq,
                           const void* xs, void* q, void* qs, float scale2, uint32_t in_dim,
                           uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 255u) != 0 || (out_dim & 255u) != 0) return cudaErrorInvalidValue;
    PD_DEV_STATIC(int, sms, 0);
    if (!sms) { cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); if (sms <= 0) sms = 1; }
    CUtensorMap *wdm, *wsm, *ydm, *ysm;
    if (!pd_f4t_maps(data, scale, xq, xs, in_dim, out_dim, batch, &wdm, &wsm, &ydm, &ysm))
        return cudaErrorNotSupported;
    const uint32_t batch_pad = (batch + 127u) & ~127u;
    const uint32_t ntiles = ((out_dim + 127u) / 128u) * (batch_pad >> 7);
    const uint32_t grid = ntiles < (uint32_t)sms ? ntiles : (uint32_t)sms;
    cudaStream_t st = (cudaStream_t)stream;
    switch (pf) {
        case 0u: return pd_f4tp_run<0u>(wdm, wsm, ydm, ysm, (unsigned char*)q, (unsigned char*)qs, scale2, in_dim, out_dim, batch, grid, ntiles, st);
        case 2u: return pd_f4tp_run<2u>(wdm, wsm, ydm, ysm, (unsigned char*)q, (unsigned char*)qs, scale2, in_dim, out_dim, batch, grid, ntiles, st);
        default: return cudaErrorInvalidValue;
    }
}
#define PD_F4TP_PF 0u
#endif
