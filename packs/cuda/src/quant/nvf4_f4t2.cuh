// quant/nvf4_f4t2.cuh - the SWQ tile at two CTAs per SM (f4t2) and the SWQ
// launcher that elects it (slot 533). Textually-included segment of the single
// pack translation unit, right after quant/nvf4.cuh (PdTmap, pd_ldm_x4,
// pd_nv4_mma, the f4t/f4t4 maps and launchers, pd_nvf4_scale, pd_e2m1_rn);
// split out of quant/nvf4.cuh to keep it under its ratchet.

// ---- f4t2: the SWQ tile at two CTAs per SM (2026-09-11, GB10 session 22) -----
// Session 21 priced why the SWQ epilogue cannot be overlapped inside one CTA
// on this die: ring + park exceed the 99 KB block cap, and 168 registers x
// 384 threads is the register file. The structure left was two CTAs per SM,
// so that one CTA's epilogue runs while the other's mainloop streams. The
// budget per CTA is then <= 49 KB of smem and <= 128 registers at 256
// threads (launch_bounds(256, 2)):
//   - 8 warps, all consumers, f4t's exact fragment plan and per-acc K order
//     (bit-exact vs f4t / f4t4 / f4c); no producer warps - warp 0 lane 0
//     issues the TMA ring and waits on "empty" mbarriers (one arrive per
//     warp after its last read of a slot) before refilling;
//   - f4t4's 128-K loader: 64-byte data boxes under the 64B swizzle, the
//     e4m3 scales per PAIR of stages (a TMA box inner must be >= 16 B),
//     two data slots (2 x 2 x 8 KB) and two scale pair-slots (2 x 2 x 2 KB)
//     = 40 KB; the pair-slot WAR follows from the data-slot WAR;
//   - session 20's parked SWQ epilogue in two 64-column halves (a half
//     park is 33.8 KB, inside the 40 KB ring): park, quantize one 16-pair
//     block per thread (256 blocks per half over 256 threads), repeat.
// Per CTA the ring holds one 18 KB load in flight while one stage computes
// - half f4t's bytes in flight - but the SM holds two such CTAs, so the
// SM's stream is f4t's, and when one CTA parks and quantizes the other has
// the tensor pipe and the TMA unit to itself. Measured on GB10 (cold, the
// fused gate|up plane, bench/nv4_f4t_epi_probe.cu): 1157 us at 1024 rows
// against the parked single-CTA kernel's 1504 (-23%, 316 TF/s with the
// swiglu and the e2m1 quant in the epilogue), 2233 vs 2923 at 2048, 679 vs
// 812 at 512. Its mainloop alone runs 1020 us (f4t's 1111: two CTAs with 18
// KB in flight each beat one with 36 KB), and its epilogue exposes 137 us
// of the 393 the parked kernel exposes; the same kernel forced to one CTA
// per SM is 1614 us - the overlap made visible. Two traps on the way:
// a dynamic half index into acc[] sent the
// accumulators through local memory (the half loop is unrolled), and a
// waiting issuer lane diverged from its warp (the last-arriver issue
// below). 128 registers, 0 spills. Gates: in_dim % 256, out_dim % 256,
// batch any (columns >= batch masked at the store).
#define PD_F4T2_WD (128u * 64u)     // 8 KB data box per stage
#define PD_F4T2_SC (128u * 16u)     // 2 KB scale box per pair
#define PD_F4T2_SMEM (2u * 2u * PD_F4T2_WD + 2u * 2u * PD_F4T2_SC + 32u)   // 40992

// SPLIT (slot 1105): the gate and up planes stay two row-major planes (no
// interleaved copy) - a tile's 128 weight rows are 64 gate rows from wdm /
// wsm and the same 64 features' up rows from wdm2 / wsm2 (64-row boxes, the
// same bytes a stage), so warps 0-3 hold gate sums and 4-7 up sums and the
// epilogue pairs park row j with row j + 64. The swiglu value and the quant
// are slot 1102's (pd_swiglu_quantize_nvf4_gs: the static scale gs), so the
// codes are the split GEMMs + 1102's codes: same per-acc K order, same
// landing product, same expression.
// EPI 0 (the down projection's f32 landing): f4t's fragment epilogue
// verbatim - y = acc * scale2 at [batch, out_dim], no bias - with `qo` carrying
// y. A 52-tile plane (Muse's down at verify widths) then runs every tile at
// once over 96 CTA seats instead of 48 + a 4-tile second wave on f4t.
template <int EPI, bool SPLIT = false>   // EPI 0 = f32 landing; 1 = the parked SWQ epilogue; 2 = none (bench-only, PD_F4T_PROBE: the mainloop's own time)
__global__ void __launch_bounds__(256, 2) pd_nvf4_gemm_f4t2_kernel(
    const __grid_constant__ PdTmap wdm, const __grid_constant__ PdTmap wsm,
    const __grid_constant__ PdTmap ydm, const __grid_constant__ PdTmap ysm,
    unsigned char* __restrict__ qo, unsigned char* __restrict__ qs, float scale2,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch,
    const __grid_constant__ PdTmap wdm2, const __grid_constant__ PdTmap wsm2, float gs,
    uint32_t gb, uint32_t pf, uint32_t blk) {
#if PD_BS_OK
    extern __shared__ __align__(1024) unsigned char pd_f4t2_sh[];
    unsigned char* wdat = pd_f4t2_sh;                              // 2 x 8 KB
    unsigned char* ydat = pd_f4t2_sh + 2u * PD_F4T2_WD;            // 2 x 8 KB
    unsigned char* wsc = pd_f4t2_sh + 4u * PD_F4T2_WD;             // 2 x 2 KB
    unsigned char* ysc = wsc + 2u * PD_F4T2_SC;                    // 2 x 2 KB
    unsigned long long* mb = (unsigned long long*)(ysc + 2u * PD_F4T2_SC);   // full[2]
    uint32_t* rel = (uint32_t*)(mb + 2);                                     // release counters per slot

    const uint32_t tid = threadIdx.x;
    const uint32_t nk = in_dim >> 7;   // 128-K stages (launcher gates in_dim % 256: nk even)
    const uint32_t batch_pad = (batch + 127u) & ~127u;
    const uint32_t nct = batch_pad >> 7;
    uint32_t row_base, col_base;
    pd_f4_tile_rc(blockIdx.x, nct, (out_dim + 127u) >> 7, gb, row_base, col_base);
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t m0 = (uint32_t)__cvta_generic_to_shared(mb);

    if (tid == 0u) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(m0));          // full[0]
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(m0 + 8u));     // full[1]
        asm volatile("fence.mbarrier_init.release.cluster;");
        rel[0] = 0u; rel[1] = 0u;
    }
    __syncthreads();

    // the issue of stage kt into data slot kt & 1 (+ the pair's scales on even kt)
    auto issue = [&](uint32_t kt) {
        const uint32_t s = kt & 1u, p = (kt >> 1) & 1u;
        const bool even = (kt & 1u) == 0u;
        const uint32_t m = m0 + s * 8u;
        const uint32_t tx = 2u * PD_F4T2_WD + (even ? 2u * PD_F4T2_SC : 0u);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(m), "r"(tx));
        const uint32_t wd = (uint32_t)__cvta_generic_to_shared(wdat + s * PD_F4T2_WD);
        const uint32_t yd = (uint32_t)__cvta_generic_to_shared(ydat + s * PD_F4T2_WD);
        const int ck = (int)(kt * 64u);
        if constexpr (SPLIT) {
            const int f0 = (int)(row_base >> 1);
            pd_f4b_load<128u>(wd, &wdm, ck, f0, m, blk);
            pd_f4b_load<128u>(wd + 64u * 64u, &wdm2, ck, f0, m, blk);
        } else {
            pd_f4b_load<128u>(wd, &wdm, ck, (int)row_base, m, blk);
        }
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];" ::"r"(yd), "l"(&ydm), "r"(ck), "r"((int)col_base), "r"(m) : "memory");
        if (even) {
            const uint32_t ws = (uint32_t)__cvta_generic_to_shared(wsc + p * PD_F4T2_SC);
            const uint32_t ys = (uint32_t)__cvta_generic_to_shared(ysc + p * PD_F4T2_SC);
            const int sk16 = (int)((kt >> 1) * 16u);
            if constexpr (SPLIT) {
                const int f0 = (int)(row_base >> 1);
                pd_f4b_load<16u>(ws, &wsm, sk16, f0, m, blk);
                pd_f4b_load<16u>(ws + 64u * 16u, &wsm2, sk16, f0, m, blk);
            } else {
                pd_f4b_load<16u>(ws, &wsm, sk16, (int)row_base, m, blk);
            }
            asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                         " [%0], [%1, {%2, %3}], [%4];" ::"r"(ys), "l"(&ysm), "r"(sk16), "r"((int)col_base), "r"(m) : "memory");
        }
        // pf: stage kt + pf's weight boxes (and its pair's scales) into L2
        // ahead of the ring - f4tn's stream-ahead (pd_f4_prefetch_stages)
        if (pf && kt + pf < nk) {
            const uint32_t kp = kt + pf;
            const int pck = (int)(kp * 64u), psk = (int)((kp >> 1) * 16u);
            const int r0 = SPLIT ? (int)(row_base >> 1) : (int)row_base;
            pd_f4b_prefetch<128u>(&wdm, pck, r0, blk);
            if (SPLIT) pd_f4b_prefetch<128u>(&wdm2, pck, r0, blk);
            if ((kp & 1u) == 0u) {
                pd_f4b_prefetch<16u>(&wsm, psk, r0, blk);
                if (SPLIT) pd_f4b_prefetch<16u>(&wsm2, psk, r0, blk);
            }
        }
    };
    if (tid == 0u) { issue(0u); if (nk > 1u) issue(1u); }
    __syncwarp();   // warp 0 reconverges behind its issuing lane before the collective loads

    float acc[16][4] = {};
    uint32_t fph = 0u;   // full parities, bit s
    for (uint32_t kt = 0; kt < nk; ++kt) {
        const uint32_t s = kt & 1u, p = (kt >> 1) & 1u;
        const uint32_t sb8 = (kt & 1u) * 8u;
        const uint32_t m = m0 + s * 8u;
        asm volatile(
            "{\n\t.reg .pred P;\n"
            "PD_F4T2_WAIT_%=:\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
            "@!P bra PD_F4T2_WAIT_%=;\n\t}" ::"r"(m), "r"((fph >> s) & 1u) : "memory");
        fph ^= 1u << s;

        const unsigned char* tw = wdat + s * PD_F4T2_WD;
        const unsigned char* ty = ydat + s * PD_F4T2_WD;
        const unsigned char* tws = wsc + p * PD_F4T2_SC;
        const unsigned char* tys = ysc + p * PD_F4T2_SC;

        uint32_t am[2][2][4], sa[2][2];
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t r0 = i0 + n * 16u + g;
            const uint32_t rs = (tq & 1u) ? r0 + 8u : r0;
            const uint32_t rr = i0 + n * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u);
            #pragma unroll
            for (uint32_t k64 = 0; k64 < 2u; ++k64) {
                const uint32_t c = k64 * 2u + (lane >> 4);                    // 16 B chunk 0..3
                pd_ldm_x4(am[n][k64], tw + rr * 64u + ((c ^ ((rr >> 1) & 3u)) * 16u));
                sa[n][k64] = *(const uint32_t*)(tws + rs * 16u + sb8 + k64 * 4u);
            }
        }
        #pragma unroll
        for (uint32_t j0 = 0; j0 < 128u; j0 += 16u) {
            const uint32_t col = j0 + joff + (lane & 7u);
            const uint32_t cy = (lane >> 3);                                  // 0..3
            uint32_t bm[4];
            pd_ldm_x4(bm, ty + col * 64u + ((cy ^ ((col >> 1) & 3u)) * 16u));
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
        // Release slot s: each warp's lane 0 counts itself out after every
        // lane's last read of the slot, and the last warp to release it issues
        // the refill (stage kt + 2) - nobody waits. (The first cut had lane 0
        // of warp 0 spin on an "empty" mbarrier: with independent thread
        // scheduling its lanes 1-31 ran on into the next stage's ldmatrix /
        // mma.sync while it spun - the bench never showed a byte, the PPL
        // example gave three answers in three runs - and once reconverged
        // with a __syncwarp the whole warp stalled behind the slowest warp
        // every stage: 1257 us at 1k rows against 1132. The last-arriver
        // issue keeps the divergence window to the issue itself.)
        __syncwarp();
        if (lane == 0u) {
            const uint32_t old = atomicAdd(&rel[s], 1u);
            if (((old + 1u) & 7u) == 0u && kt + 2u < nk) issue(kt + 2u);
        }
        __syncwarp();
    }

    if constexpr (EPI == 0) {
        float* y = (float*)qo;
        #pragma unroll
        for (uint32_t j0 = 0; j0 < 128u; j0 += 16u) {
            const uint32_t c0 = col_base + j0 + joff + 2u * tq;
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                const uint32_t r0 = row_base + i0 + n * 16u + g;
                const uint32_t r8 = r0 + 8u;
                const float v00 = acc[(j0 >> 3) + n][0] * scale2, v01 = acc[(j0 >> 3) + n][1] * scale2;
                const float v10 = acc[(j0 >> 3) + n][2] * scale2, v11 = acc[(j0 >> 3) + n][3] * scale2;
                if (r0 < out_dim) {
                    if (c0 < batch) y[(size_t)c0 * out_dim + r0] = v00;
                    if (c0 + 1u < batch) y[(size_t)(c0 + 1u) * out_dim + r0] = v01;
                }
                if (r8 < out_dim) {
                    if (c0 < batch) y[(size_t)c0 * out_dim + r8] = v10;
                    if (c0 + 1u < batch) y[(size_t)(c0 + 1u) * out_dim + r8] = v11;
                }
            }
        }
        return;
    }
    if constexpr (EPI == 2) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) sum += acc[i][0] + acc[i][1] + acc[i][2] + acc[i][3];
        ((float*)qo)[(size_t)blockIdx.x * 256u + tid] = sum;
        return;
    }
    // ---------------- the parked SWQ epilogue, two 64-column halves ----------------
    // (unrolled: a dynamic half index would send acc through local memory)
    const uint32_t ff = out_dim >> 1;
    float* otile = (float*)pd_f4t2_sh;   // [64 cols][132 f32] = 33.8 KB inside the 40 KB ring
    #pragma unroll
    for (uint32_t half = 0; half < 2u; ++half) {
        __syncthreads();   // every warp is past its last ring read (half 0) / park read (half 1)
        #pragma unroll
        for (uint32_t j0 = 0; j0 < 64u; j0 += 16u) {
            const uint32_t cl = j0 + joff + 2u * tq;           // local column within the half
            const uint32_t ai = ((j0 + half * 64u) >> 3);
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                const uint32_t rl = i0 + n * 16u + g;
                otile[cl * 132u + rl] = acc[ai + n][0] * scale2;
                otile[(cl + 1u) * 132u + rl] = acc[ai + n][1] * scale2;
                otile[cl * 132u + rl + 8u] = acc[ai + n][2] * scale2;
                otile[(cl + 1u) * 132u + rl + 8u] = acc[ai + n][3] * scale2;
            }
        }
        __syncthreads();
        {
            const uint32_t cl = tid & 63u, blk = tid >> 6;     // 256 blocks over 256 threads
            const uint32_t c = col_base + half * 64u + cl;
            // block's first output (multiple of 16): pairs 2j/2j+1 interleaved,
            // or SPLIT's park rows blk*16.. (gate) and 64 + blk*16.. (up)
            const uint32_t pb = SPLIT ? (row_base >> 1) + blk * 16u : (row_base + blk * 32u) >> 1;
            if (c < batch && pb < ff) {
                float v[16];
                if constexpr (SPLIT) {
                    const float* gsrc = otile + cl * 132u + blk * 16u;
                    #pragma unroll
                    for (uint32_t h = 0; h < 4u; ++h) {
                        const float4 gg = *(const float4*)(gsrc + h * 4u);
                        const float4 uu = *(const float4*)(gsrc + 64u + h * 4u);
                        v[4u * h] = (gg.x / (1.0f + expf(-gg.x))) * uu.x;
                        v[4u * h + 1u] = (gg.y / (1.0f + expf(-gg.y))) * uu.y;
                        v[4u * h + 2u] = (gg.z / (1.0f + expf(-gg.z))) * uu.z;
                        v[4u * h + 3u] = (gg.w / (1.0f + expf(-gg.w))) * uu.w;
                    }
                } else {
                    const float* src = otile + cl * 132u + blk * 32u;
                    #pragma unroll
                    for (uint32_t h = 0; h < 8u; ++h) {
                        const float4 pr = *(const float4*)(src + h * 4u);   // g, u, g, u
                        v[2u * h] = (pr.x / (1.0f + expf(-pr.x))) * pr.y;
                        v[2u * h + 1u] = (pr.z / (1.0f + expf(-pr.z))) * pr.w;
                    }
                }
                float amax = fabsf(v[0]);
                #pragma unroll
                for (uint32_t k = 1; k < 16u; ++k) amax = fmaxf(amax, fabsf(v[k]));
                float inv;
                const unsigned sbyte = SPLIT ? pd_nvf4_scale_gs(amax, gs, &inv) : pd_nvf4_scale(amax, &inv);
                uint32_t lo = 0u, hi = 0u;
                #pragma unroll
                for (uint32_t k = 0; k < 8u; ++k) {
                    lo |= pd_e2m1_rn(v[k] * inv) << (4u * k);
                    hi |= pd_e2m1_rn(v[8u + k] * inv) << (4u * k);
                }
                *(uint2*)(qo + (size_t)c * (ff >> 1) + (pb >> 1)) = make_uint2(lo, hi);
                qs[(size_t)c * (ff >> 4) + (pb >> 4)] = (unsigned char)sbyte;
            }
        }
    }
#else
    (void)wdm; (void)wsm; (void)ydm; (void)ysm; (void)qo; (void)qs; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)wdm2; (void)wsm2; (void)gs;
#endif
}

#ifdef PD_BS_HOST
// CTAs per SM the driver grants the f4t2 kernel at PD_F4T2_SMEM (2 on GB10).
static int pd_f4t2_occupancy(void) {
    PD_DEV_STATIC(int, n, -1);
    if (n < 0) {
        cudaFuncSetAttribute(pd_nvf4_gemm_f4t2_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_F4T2_SMEM);
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, pd_nvf4_gemm_f4t2_kernel<1>, 256, PD_F4T2_SMEM) != cudaSuccess) n = 0;
    }
    return n;
}

// epi: 1 = shipped, 2 = bench-only no-epilogue; smem_pad: extra dynamic smem
// requested (bench-only) to force one CTA per SM for the A/B.
template <int EPI>
static int pd_f4t2_run(const CUtensorMap* wdm, const CUtensorMap* wsm, const CUtensorMap* ydm,
                       const CUtensorMap* ysm, unsigned char* q, unsigned char* qs, float scale2,
                       uint32_t in_dim, uint32_t out_dim, uint32_t batch, uint32_t ntiles,
                       uint32_t smem, cudaStream_t stream, uint32_t blk = 0u) {
    PD_DEV_STATIC(uint32_t, smem_set, 0);
    if (smem_set < smem) {
        cudaFuncSetAttribute(pd_nvf4_gemm_f4t2_kernel<EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        smem_set = smem;
    }
    pd_nvf4_gemm_f4t2_kernel<EPI><<<ntiles, 256, smem, stream>>>(
        *wdm, *wsm, *ydm, *ysm, q, qs, scale2, in_dim, out_dim, batch, *wdm, *wsm, 0.0f,
        pd_f4_raster_gb(in_dim, ((batch + 127u) & ~127u) >> 7), pd_f4_prefetch_stages(batch), blk);
    return pd_launch_status();
}

static int pd_f4t2_variant_probe(int epi, uint32_t smem_pad, const void* data, const void* scale,
                                 const void* xq, const void* xs, void* q, void* qs, float scale2,
                                 uint32_t in_dim, uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 255u) != 0 || (out_dim & 255u) != 0) return cudaErrorInvalidValue;
    CUtensorMap *wdm, *wsm, *ydm, *ysm;
    if (!pd_f4t4_maps(data, scale, xq, xs, in_dim, out_dim, batch, &wdm, &wsm, &ydm, &ysm))
        return cudaErrorNotSupported;
    const uint32_t batch_pad = (batch + 127u) & ~127u;
    const uint32_t ntiles = ((out_dim + 127u) / 128u) * (batch_pad >> 7);
    const uint32_t smem = PD_F4T2_SMEM + smem_pad;
    cudaStream_t st = (cudaStream_t)stream;
    switch (epi) {
        case 1: return pd_f4t2_run<1>(wdm, wsm, ydm, ysm, (unsigned char*)q, (unsigned char*)qs, scale2, in_dim, out_dim, batch, ntiles, smem, st);
#ifdef PD_F4T_PROBE
        case 2: return pd_f4t2_run<2>(wdm, wsm, ydm, ysm, (unsigned char*)q, (unsigned char*)qs, scale2, in_dim, out_dim, batch, ntiles, smem, st);
#endif
        default: return cudaErrorInvalidValue;
    }
}

static int pd_f4t2_variant(const void* data, const void* scale, const void* xq, const void* xs,
                           void* q, void* qs, float scale2, uint32_t in_dim, uint32_t out_dim,
                           uint32_t batch, void* stream) {
    return pd_f4t2_variant_probe(1, 0u, data, scale, xq, xs, q, qs, scale2, in_dim, out_dim, batch, stream);
}
// f4t's f32 landing on the f4t2 tile (EPI 0): the same per-acc K order and
// the same `acc * scale2` stores - bit-identical to pd_nvf4_gemm_f4t - at two
// CTAs an SM. No bias; in_dim % 256 and out_dim % 256 (the f4t2 loader);
// NotSupported elsewhere and the caller keeps f4t.
static int pd_f4t2_f32(const void* data, const void* scale, const void* xq, const void* xs,
                       float* y, float scale2, uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                       cudaStream_t st) {
    if ((in_dim & 255u) != 0 || (out_dim & 255u) != 0 || pd_f4t2_occupancy() < 2)
        return cudaErrorNotSupported;
    CUtensorMap *wdm, *wsm, *ydm, *ysm;
    if (!pd_f4t4_maps(data, scale, xq, xs, in_dim, out_dim, batch, &wdm, &wsm, &ydm, &ysm))
        return cudaErrorNotSupported;
    const uint32_t ntiles = (out_dim / 128u) * (((batch + 127u) & ~127u) >> 7);
    return pd_f4t2_run<0>(wdm, wsm, ydm, ysm, (unsigned char*)y, nullptr, scale2, in_dim, out_dim,
                          batch, ntiles, PD_F4T2_SMEM, st, pd_nvf4_blocked(data, scale) ? 1u : 0u);
}

// Default election of f4t2 for the SWQ launcher on dies under 128 SMs (the
// measured one); PADDOCK_NVF4_F4T2=1|0 pins it either way.
#define PD_F4T2_SMALL_DIE_DEFAULT 1
#endif

// f4t with the swiglu + nvf4-quant epilogue over an INTERLEAVED gate|up plane
// (out_dim = 2*ff, rows 2j/2j+1 = gate_j/up_j): writes the down GEMM's
// activation planes q [batch, ff/2] and qs [batch, ff/16] directly -- no f32
// landing. Same geometry gates as f4t; out_dim % 256 == 0 keeps every warp's
// 32 rows one whole 16-pair block. Bit-identical to f4t + pd_swiglu_fused_nvf4
// on the plain plane (bench/nv4_swq_cmp.cu).
PD_EXPORT
int pd_nvf4_gemm_f4t_swq(const void* data, const void* scale, const void* xq,
                         const void* xs, void* q, void* qs, float scale2,
                         uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                         void* stream) {
    if (pd_nvf4_blocked(data, scale)) return -2;   // blocked planes: the f4 TMA tiles only
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)xq; (void)xs; (void)q; (void)qs;
    (void)scale2; (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    // The persistent twin (session 21) is OPT-IN: measured neutral on GB10
    // (its comment has the ledger); PADDOCK_NVF4_F4T_PERSIST=1 elects it
    // where its geometry holds, PADDOCK_NO_NVF4_F4T_PARK=1 pins the fragment
    // epilogue of the single-tile kernel.
    static const bool persist = pd_env("PADDOCK_NVF4_F4T_PERSIST") != nullptr;
    if (persist && (in_dim & 255u) == 0 && (out_dim & 255u) == 0 && batch != 0 && out_dim != 0) {
        return pd_f4tp_variant(PD_F4TP_PF, data, scale, xq, xs, q, qs, scale2, in_dim, out_dim, batch, stream);
    }
    // f4t2 (session 22): two CTAs per SM, the epilogue of one under the
    // mainloop of the other - the default on dies under 128 SMs where it
    // was measured, when the driver grants the second CTA.
    static const int f4t2_pin = pd_env("PADDOCK_NVF4_F4T2") ? (pd_env("PADDOCK_NVF4_F4T2")[0] != '0') : -1;
    PD_DEV_STATIC(int, sms, 0);
    if (!sms) { cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); if (sms <= 0) sms = 1; }
    const bool f4t2_on = f4t2_pin >= 0 ? (f4t2_pin != 0) : (PD_F4T2_SMALL_DIE_DEFAULT && sms < 128 && pd_f4t2_occupancy() >= 2);
    if (f4t2_on && pd_f4t_epi_default() == 1 && (in_dim & 255u) == 0 && (out_dim & 255u) == 0 && batch != 0 && out_dim != 0)
        return pd_f4t2_variant(data, scale, xq, xs, q, qs, scale2, in_dim, out_dim, batch, stream);
    return pd_f4t_variant(true, pd_f4t_epi_default(), data, scale, nullptr, xq, xs, nullptr, q,
                          qs, scale2, in_dim, out_dim, batch, stream);
#endif
}

#ifdef PD_BS_HOST
// SPLIT's weight maps: a plane's rows as 64-row boxes (half the f4t2 tile's
// 128 rows from each of gate and up) - data 64 B under the 64B swizzle,
// scales the 16 B pair boxes - and the activations' maps as f4t4 builds them.
static bool pd_f4t2s_map(CUtensorMap* m, const void* base, uint64_t inner, uint64_t rows,
                         uint32_t box_inner, uint32_t box_rows, CUtensorMapSwizzle swz) {
    pd_tmap_encode_fn enc = pd_tmap_encode();
    if (!enc || ((uintptr_t)base & 15u) || (inner & 15u)) return false;
    const cuuint64_t gdim[2] = {inner, rows};
    const cuuint64_t gstride[1] = {inner};
    const cuuint32_t box[2] = {box_inner, box_rows};
    const cuuint32_t es[2] = {1u, 1u};
    return enc(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, (void*)base, gdim, gstride, box, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct PdF4t2sW { const void* d; const void* s; uint32_t k, f; CUtensorMap dm, sm; };
static bool pd_f4t2s_wmaps(const void* data, const void* scale, uint32_t in_dim, uint32_t ff,
                           CUtensorMap** dm, CUtensorMap** sm) {
    PD_DEV_STATIC_ARR(PdF4t2sW, wc, 512);   // gate and up of every layer of a model
    PD_DEV_STATIC(uint32_t, wn, 0);
    for (uint32_t i = 0; i < wn; ++i)
        if (wc[i].d == data && wc[i].s == scale && wc[i].k == in_dim && wc[i].f == ff) {
            *dm = &wc[i].dm; *sm = &wc[i].sm;
            return true;
        }
    PdF4t2sW& e = wc[wn % 512u];
    if (pd_nvf4_blocked(data, scale)) {   // 64 B x 64 rows: a quarter of a chunk's block
        if (!pd_tmap_blk(&e.dm, data, ff, in_dim, 128u, 64u, 64u, CU_TENSOR_MAP_SWIZZLE_64B) ||
            !pd_tmap_blk(&e.sm, scale, ff, in_dim, 16u, 16u, 64u, CU_TENSOR_MAP_SWIZZLE_NONE))
            return false;
    } else if (!pd_f4t2s_map(&e.dm, data, in_dim >> 1, ff, 64u, 64u, CU_TENSOR_MAP_SWIZZLE_64B) ||
               !pd_f4t2s_map(&e.sm, scale, in_dim >> 4, ff, 16u, 64u, CU_TENSOR_MAP_SWIZZLE_NONE))
        return false;
    e.d = data; e.s = scale; e.k = in_dim; e.f = ff;
    wn = wn < 512u ? wn + 1u : wn;
    *dm = &e.dm; *sm = &e.sm;
    return true;
}
#endif

#ifdef PD_BS_HOST
// f4w (quant/nvf4_f4w.cuh): slot 1105's codes on the 128 x 256 tile, the
// same bytes, at the widths pd_f4w_swq_takes names
static bool pd_f4w_swq_takes(uint32_t batch);
static int pd_f4w_swq2(const CUtensorMap*, const CUtensorMap*, const CUtensorMap*,
                       const CUtensorMap*, const CUtensorMap*, const CUtensorMap*, unsigned char*,
                       unsigned char*, float, float, uint32_t, uint32_t, uint32_t, uint32_t,
                       cudaStream_t);
#endif

// 1105: f4t2's SWQ tile over TWO planes - the gate and up projections of a
// SiLU-gated FFN as their own row-major NVFP4 planes (ff rows each, one shared
// global scale), the input rows' codes xq / xs - landing the down
// projection's activations quantized against ITS static input scale (gs =
// 1 / input_scale, slot 971's spelling): q [batch, ff/2] e2m1 pairs, qs
// [batch, ff/16] e4m3. The codes equal f4 GEMM gate + f4 GEMM up (each
// landing sums x scale2) + slot 1102 - neither f32 plane is ever written.
// in_dim % 256, ff % 64; the two-CTAs-an-SM geometry only (NotSupported
// elsewhere: the caller keeps the split path).
PD_EXPORT
int pd_nvf4_gemm_f4t_swq2_gs(const void* gdata, const void* gscale, const void* udata,
                             const void* uscale, const void* xq, const void* xs, void* q,
                             void* qs, float scale2, float gs, uint32_t in_dim, uint32_t ff,
                             uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)gdata; (void)gscale; (void)udata; (void)uscale; (void)xq; (void)xs; (void)q;
    (void)qs; (void)scale2; (void)gs; (void)in_dim; (void)ff; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (ff == 0u || batch == 0u) return 0;
    if ((in_dim & 255u) != 0u || (ff & 63u) != 0u) return cudaErrorInvalidValue;
    if (pd_f4t2_occupancy() < 2) return cudaErrorNotSupported;
    const uint32_t gblk = pd_nvf4_blocked(gdata, gscale) ? 1u : 0u;
    if (gblk != (pd_nvf4_blocked(udata, uscale) ? 1u : 0u)) return -2;   // one layout a pair
    CUtensorMap *gd, *gsm, *ud, *usm, *wdm_unused, *wsm_unused, *ydm, *ysm;
    if (!pd_f4t2s_wmaps(gdata, gscale, in_dim, ff, &gd, &gsm) ||
        !pd_f4t2s_wmaps(udata, uscale, in_dim, ff, &ud, &usm) ||
        !pd_f4t4_maps(gdata, gscale, xq, xs, in_dim, 2u * ff, batch, &wdm_unused, &wsm_unused,
                      &ydm, &ysm))
        return cudaErrorNotSupported;
    if (pd_f4w_swq_takes(batch))   // f4w, the same codes
        return pd_f4w_swq2(gd, gsm, ud, usm, ydm, ysm, (unsigned char*)q, (unsigned char*)qs,
                           scale2, gs, in_dim, ff, batch, gblk, (cudaStream_t)stream);
    const uint32_t batch_pad = (batch + 127u) & ~127u;
    const uint32_t ntiles = (2u * ff / 128u) * (batch_pad >> 7);
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(pd_nvf4_gemm_f4t2_kernel<1, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_F4T2_SMEM);
        set = true;
    }
    pd_nvf4_gemm_f4t2_kernel<1, true><<<ntiles, 256, PD_F4T2_SMEM, (cudaStream_t)stream>>>(
        *gd, *gsm, *ydm, *ysm, (unsigned char*)q, (unsigned char*)qs, scale2, in_dim, 2u * ff,
        batch, *ud, *usm, gs, pd_f4_raster_gb(in_dim, batch_pad >> 7),
        pd_f4_prefetch_stages(batch), gblk);
    return pd_launch_status();
#endif
}
