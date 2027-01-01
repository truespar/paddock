// moe/nvf4_expert.cuh - NVFP4 MoE expert consumers: the modelopt-checkpoint
// expert GEMMs, the persistent raw-ring twin, and the tile-major / fragment
// plane twins.
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Split out of quant/nvf4.cuh (5680 lines against the ~2500
// ceiling, decision 3). Cut on that
// file's own banners; all three pieces sit under the ceiling.
//
// Lives under moe/ by domain (the layout law), next to moe/nvf4_st.cuh - even
// though its helpers come from quant/nvf4.cuh. Format lane and op domain point
// different ways here; the layout law follows the OP.
//
// Include after quant/nvf4.cuh - uses its quantizers and mma/dot4w helpers -
// and before moe/nvf4_sorted.cuh. Nothing here is used by quant/nvf4.cuh; the
// dependency runs one way. Basename is nvf4_expert, not nvf4, deliberately:
// quant/nvf4.cuh already owns that name and two `nvf4.cuh` in one TU is a
// reader trap even though the include paths disambiguate.
// ---- NVFP4 MoE expert consumers (nemotron_h_moe) ---------------
// Expert planes are one contiguous residency per role (row of expert e at
// e*ff + r - the house MoE layout), scales flat alongside, and scale2 is a
// per-EXPERT f32 array (modelopt quantizes each expert separately; folding the
// per-expert factor into e4m3 would be lossy, so it rides the epilogue).
// The K walk is pd_nvf4_gemv's warp-coherent step verbatim.

// The arithmetic half of pd_nvf4_dot4, taking the 16-bit weight word and
// scale byte already loaded - the expression is dot4's verbatim, so any
// caller that hands it the same wb/sb/x[e..e+3] lands the identical f32.
// The fragment-layout twins use this: their weight words come out of the
// permuted blocks via prmt instead of a row-pointer u16 load.
__device__ __forceinline__ float pd_nvf4_dot4w(uint32_t wb, uint32_t sb,
                                               const float* __restrict__ x,
                                               uint32_t e) {
#if PD_NV4_OK
    constexpr uint32_t T0 = 0x3C383000u, T1 = 0x4C484440u;
    const float s = (float)reinterpret_cast<const __nv_fp8_e4m3&>(sb);
    const float4 xv = *reinterpret_cast<const float4*>(x + e);
    const uint32_t v = (wb & 0xFu) | ((wb & 0xF0u) << 4)
                     | ((wb & 0xF00u) << 8) | ((wb & 0xF000u) << 12);
    const uint32_t mag = v & 0x07070707u;
    const uint32_t t = (mag | (mag >> 4)) & 0x00FF00FFu;
    const uint32_t e4 = __byte_perm(T0, T1, (t | (t >> 8)) & 0xFFFFu)
                      | ((v & 0x08080808u) << 4);
    const __nv_fp8_e4m3* eb = reinterpret_cast<const __nv_fp8_e4m3*>(&e4);
    return s * ((float)eb[0] * xv.x + (float)eb[1] * xv.y
              + (float)eb[2] * xv.z + (float)eb[3] * xv.w);
#else
    (void)wb; (void)sb; (void)x; (void)e;
    return 0.0f;
#endif
}

// 16-element twin of pd_nvf4_dot4. `dot4` loads a uint16_t per call, so a warp
// walking it issues a SIXTY-FOUR byte access - half a cache line - and the down
// projection needs five of those per row. This loads a uint2 (8 B, 32 nibbles'
// worth of addressing but 16 elements of payload) so a warp covers 256 B, and
// all 16 elements share one scale byte (the block size is 16), so the scale
// load is one byte per lane instead of four.
//
// `e` must be 16-aligned. Element ORDER inside the dot is unchanged
// (ascending, four at a time through pd_nvf4_dot4w) - what changes is which
// lane owns which elements, i.e. the partition, hence the warp-local
// summation order. Same sanctioned reorder class as the multi-row bf16 GEMV.
__device__ __forceinline__ float pd_nvf4_dot16(const uint8_t* __restrict__ row,
                                               const uint8_t* __restrict__ srow,
                                               const float* __restrict__ x,
                                               uint32_t e) {
#if PD_NV4_OK
    const uint2 wv = *reinterpret_cast<const uint2*>(row + (e >> 1));
    const uint32_t sb = (uint32_t)srow[e >> 4];
    float a = pd_nvf4_dot4w(wv.x & 0xFFFFu, sb, x, e);
    a += pd_nvf4_dot4w(wv.x >> 16, sb, x, e + 4u);
    a += pd_nvf4_dot4w(wv.y & 0xFFFFu, sb, x, e + 8u);
    a += pd_nvf4_dot4w(wv.y >> 16, sb, x, e + 12u);
    return a;
#else
    (void)row; (void)srow; (void)x; (void)e;
    return 0.0f;
#endif
}

// Decode the 4 adjacent-packed e2m1 nibbles at row[e>>1] against scale byte
// srow[e>>4] and dot with x[e..e+3] - shared by the up/down kernels below.
__device__ __forceinline__ float pd_nvf4_dot4(const uint8_t* __restrict__ row,
                                              const uint8_t* __restrict__ srow,
                                              const float* __restrict__ x,
                                              uint32_t e) {
#if PD_NV4_OK
    const uint32_t wb = (uint32_t)*reinterpret_cast<const uint16_t*>(row + (e >> 1));
    return pd_nvf4_dot4w(wb, (uint32_t)srow[e >> 4], x, e);
#else
    (void)row; (void)srow; (void)x; (void)e;
    return 0.0f;
#endif
}

// Row-batched twin of pd_nvf4_gemv_kernel (stage A):
// x [batch, in_dim] f32, y [batch, out_dim], grid.y = row. Same warp-
// coherent walk (pd_nvf4_dot4 is that step verbatim), same hoisted tail -
// bit-exact per row vs the 1-row kernel. Weight bytes re-stream per row
// (no cross-row tile), which is fine at the small decode widths this
// serves; a W4A16 GEMM tile is the follow-up if lm_head ever binds
// at width.
//
// TM=true reads the TILE-MAJOR plane layout (the lm_head repack
// rung): row o's 64 weight bytes for K-step k0 live at block
// (o/128 * nk + k0/128), offset (o%128)*64, and its 8 scale bytes at the
// same block index * 8. The pointers are REBASED per step so pd_nvf4_dot4's
// e-relative indexing - and with it the whole FMA walk and reduction - stays
// verbatim: bit-exact vs TM=false on the same logical plane. Requires
// in_dim % 128 == 0 (launcher-gated), so the ragged tail never runs.
template <bool TM = false>
__global__ void pd_nvf4_gemv_batch_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x,
    float* __restrict__ y, float scale2, uint32_t in_dim, uint32_t out_dim) {
#if PD_NV4_OK
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o = blockIdx.x * (blockDim.x >> 5) + warp;
    if (o >= out_dim) return;
    const uint8_t* row = data;
    const uint8_t* srow = scale;
    size_t trb = 0;  // TM: (tile*nk + 0)*128 + row-in-tile, the block-0 slot
    if constexpr (TM) {
        trb = (size_t)(o >> 7) * (in_dim >> 7) * 128u + (o & 127u);
    } else {
        row += (size_t)o * (in_dim >> 1);
        srow += (size_t)o * (in_dim >> 4);
    }
    const float* xr = x + (size_t)blockIdx.y * in_dim;
    float acc = 0.0f;
    const uint32_t full = in_dim & ~127u;
    #pragma unroll 4
    for (uint32_t k0 = 0; k0 < full; k0 += 128u) {
        if constexpr (TM) {
            // step block = trb + (k0/128)*128 rows; subtracting the row-major
            // in-step offset keeps dot4's `e`-based indexing correct
            const size_t stp = trb + (size_t)(k0 >> 7) * 128u;
            acc += pd_nvf4_dot4(data + stp * 64u - (k0 >> 1),
                                scale + stp * 8u - (k0 >> 4), xr,
                                k0 + lane * 4u);
        } else {
            acc += pd_nvf4_dot4(row, srow, xr, k0 + lane * 4u);
        }
    }
    if constexpr (!TM) {
        if (full < in_dim) {
            const uint32_t e = full + lane * 4u;
            if (e < in_dim) acc += pd_nvf4_dot4(row, srow, xr, e);
        }
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) {
        float v = acc * scale2;
        if (bias) v += bias[o];
        y[(size_t)blockIdx.y * out_dim + o] = v;
    }
#else
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim;
#endif
}

PD_EXPORT
int pd_nvf4_gemv_batch(const void* data, const void* scale, const void* bias,
                       const void* x, void* y, float scale2, uint32_t in_dim,
                       uint32_t out_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 31u) != 0) return cudaErrorInvalidValue;
    const uint32_t rows_per_cta = 8u;
    dim3 grid((out_dim + rows_per_cta - 1u) / rows_per_cta, batch);
    pd_nvf4_gemv_batch_kernel<false><<<grid, rows_per_cta * 32u, 0,
                                       (cudaStream_t)stream>>>(
        (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
        (const float*)x, (float*)y, scale2, in_dim, out_dim);
    return pd_launch_status();
#endif
}

// FRAGMENT-layout gemv (the fragment rung): the plane's 8 KB
// (tile, stage) blocks are permuted to [w:8][k16:8][g:8][u32 t0..t3] with
// u32 = [row g byte t, row g+8 byte t, row g byte 4+t, row g+8 byte 4+t]
// (scales stay tile-major [row][8B] per block). The gemv reshapes to match:
// one CTA per 16-row group (blockIdx.x = tile*8 + w), and each warp owns
// the ROW PAIR (16w+j, 16w+j+8) - the pair's weight words live in the same
// u64s (only the extracted byte differs) and the pair shares each x float4,
// so one u64 + one float4 feed two rows' FMA chains. Per row the chain is
// pd_nvf4_dot4w over elements 4l..4l+3 in ascending k0 - dot4's expression
// and order verbatim - so each output row is BIT-EXACT vs the row-major
// gemv. Per stage a CTA touches exactly its contiguous 1 KB slice
// (offsets w*1024..+1024), so the DRAM walk is sequential per CTA and the
// plane streams once. Requires in_dim % 128 == 0 (the layout's contract).
__global__ void pd_nvf4_gemv_batch_tf_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x,
    float* __restrict__ y, float scale2, uint32_t in_dim, uint32_t out_dim) {
#if PD_NV4_OK
    const uint32_t j = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t grp = blockIdx.x;              // tile*8 + w
    const size_t tile = grp >> 3;
    const uint32_t w = grp & 7u;
    const uint32_t rA = grp * 16u + j;            // g = j, low half
    const uint32_t rB = rA + 8u;                  // high half of the pair
    const uint32_t nk = in_dim >> 7;
    // lane l covers elements 4l..4l+3 = bytes 2l, 2l+1 of the stage row:
    // k16 group sk = l>>2, u32 pair t = (l&1)*2, byte half hb = (l>>1)&1
    const uint32_t sk = lane >> 2;
    const uint32_t tp = (lane & 1u) * 2u;
    const uint32_t hb = (lane >> 1) & 1u;
    // prmt selectors building the u16 [byte 2l, byte 2l+1] for each row:
    // byte q of u32 t, byte q of u32 t+1 (q = hb*2 + row-half)
    const uint32_t qA = hb * 2u;
    const uint32_t selA = qA | ((qA + 4u) << 4);
    const uint32_t selB = (qA + 1u) | ((qA + 5u) << 4);
    const float* xr = x + (size_t)blockIdx.y * in_dim;
    float accA = 0.0f, accB = 0.0f;
    #pragma unroll 4
    for (uint32_t ks = 0; ks < nk; ++ks) {
        const uint8_t* blk = data + (((tile * nk + ks) << 13) | (w << 10));
        const uint2 v = *reinterpret_cast<const uint2*>(
            blk + sk * 128u + j * 16u + tp * 4u);
        const uint8_t* sblk = scale + ((tile * nk + ks) << 10) + w * 128u;
        const uint32_t sA = sblk[j * 8u + sk];
        const uint32_t sB = sblk[(j + 8u) * 8u + sk];
        const uint32_t e = ks * 128u + lane * 4u;
        accA += pd_nvf4_dot4w(__byte_perm(v.x, v.y, selA) & 0xFFFFu, sA, xr, e);
        accB += pd_nvf4_dot4w(__byte_perm(v.x, v.y, selB) & 0xFFFFu, sB, xr, e);
    }
    for (uint32_t s = 16; s > 0; s >>= 1) {
        accA += __shfl_down_sync(0xffffffffu, accA, s);
        accB += __shfl_down_sync(0xffffffffu, accB, s);
    }
    if (lane == 0) {
        if (rA < out_dim) {
            float vv = accA * scale2;
            if (bias) vv += bias[rA];
            y[(size_t)blockIdx.y * out_dim + rA] = vv;
        }
        if (rB < out_dim) {
            float vv = accB * scale2;
            if (bias) vv += bias[rB];
            y[(size_t)blockIdx.y * out_dim + rB] = vv;
        }
    }
#else
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim;
#endif
}

PD_EXPORT
int pd_nvf4_gemv_batch_tf(const void* data, const void* scale,
                          const void* bias, const void* x, void* y,
                          float scale2, uint32_t in_dim, uint32_t out_dim,
                          uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 127u) != 0) return cudaErrorInvalidValue;
    // one CTA per 16-row group over the PADDED plane (pad rows are
    // zero-filled and their stores are guarded)
    const uint32_t mt = (out_dim + 127u) / 128u;
    dim3 grid(mt * 8u, batch);
    pd_nvf4_gemv_batch_tf_kernel<<<grid, 256u, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
        (const float*)x, (float*)y, scale2, in_dim, out_dim);
    return pd_launch_status();
#endif
}

// Multi-row W4A16 twin: decode each weight fragment once and dot
// it against up to BR resident activation rows. The follow-up the gemv_batch
// comment above promised - at c32 it was re-streaming the
// 177 MB lm_head plane per ROW (med 4.19 ms per 32-row tick, 15.9% of GPU
// time). grid.y tiles the batch in BR-row groups, so the plane streams
// ceil(batch/BR) times instead of `batch` times. The K walk, per-row FMA
// order and shuffle reduction are pd_nvf4_gemv_batch's verbatim - bit-exact
// per row vs that kernel (and so vs the 1-row gemv).
//
// BN/KS: BN output rows per warp against the staged tile, and KS
// 128-element sub-steps staged per barrier. The first cut's 21 syncthreads
// pairs per CTA (one per 128-K step) fenced the weight stream to one 64 B
// load in flight per warp per interval - measured 113 GB/s at the lm_head
// shape while the barrier-free single-row gemv does 1076 on the same plane.
// The KS-wide span cuts the barrier count by KS, and all KS x BN weight
// words + scale bytes are staged into register arrays before any
// consumption (the qwen pf7 lesson: ptxas serializes memory loops through
// one temp cluster unless the loads land in distinct staging slots), so a
// warp keeps KS*BN 64 B weight loads in flight per interval. The per-row
// FMA chain (ks ascending = the same K order) and reduction stay verbatim
// -> still bit-exact per row at every (BN, KS). Thin planes keep BN=1 via
// the launcher's width gate (a 256-wide plane at BN=4 would be 8 CTAs).
// TM=true is the same tile-major read as pd_nvf4_gemv_batch_kernel<TM>:
// only where the weight word and scale byte come from changes - the staged
// register arrays, the FMA chain and the reduction are shared code, so the
// TM arm is bit-exact vs TM=false on the same logical plane. Requires
// in_dim % 128 == 0 (launcher-gated). FRAG=true reads the FRAGMENT-ordered
// blocks instead (see pd_nvf4_gemv_batch_tf_kernel for the layout): the
// weight u16 comes out of a u64 via prmt, the scale byte keeps the
// tile-major addressing (scales are not fragment-permuted) - still the
// same staged arrays and FMA chain, so still bit-exact.
// The body, on block (bx, by): the kernel below runs it on its own block,
// pd_nvf4_gemm_mr3_kernel on the plane a fused grid's block falls in.
template <uint32_t BR, uint32_t BN, uint32_t KS, bool TM, bool FRAG>
__device__ __forceinline__ void pd_nvf4_mr_body(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x,
    float* __restrict__ y, float scale2, uint32_t in_dim, uint32_t out_dim,
    uint32_t batch, uint32_t bx, uint32_t by) {
#if PD_NV4_OK
    constexpr uint32_t T0 = 0x3C383000u, T1 = 0x4C484440u;
    constexpr uint32_t SPAN = KS * 128u;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o0 = (bx * (blockDim.x >> 5) + warp) * BN;
    const uint32_t r0 = by * BR;
    // x K-span staged in smem once per CTA per barrier interval - v1 had
    // every warp re-reading the tile from L2 (8x redundant) and measured
    // 110 GB/s; the weight stream must be the only long-latency stream.
    // [BR][SPAN] f32 = 8 KB at KS=1, 32 KB at KS=4 (still under the 48 KB
    // static window; occupancy is register-bound either way).
    __shared__ float xs[BR][SPAN];
    float acc[BN][BR];
    #pragma unroll
    for (uint32_t n = 0; n < BN; ++n)
        #pragma unroll
        for (uint32_t i = 0; i < BR; ++i) acc[n][i] = 0.0f;
    for (uint32_t k0 = 0; k0 < in_dim; k0 += SPAN) {
        __syncthreads();
        // 256 threads x BR*SPAN elems: thread t loads elems t, t+256, ...
        for (uint32_t idx = threadIdx.x; idx < BR * SPAN; idx += blockDim.x) {
            const uint32_t ri = idx / SPAN, ci = idx % SPAN;
            xs[ri][ci] = (r0 + ri < batch && k0 + ci < in_dim)
                ? x[(size_t)(r0 + ri) * in_dim + k0 + ci]
                : 0.0f;
        }
        __syncthreads();
        // stage all sub-steps' weight words + scale bytes, then consume
        uint32_t wbv[KS][BN];
        float sv[KS][BN];
        #pragma unroll
        for (uint32_t ks = 0; ks < KS; ++ks) {
            const uint32_t e = k0 + ks * 128u + lane * 4u;
            #pragma unroll
            for (uint32_t n = 0; n < BN; ++n) {
                const bool ok = o0 + n < out_dim && e < in_dim;
                if constexpr (FRAG) {
                    // fragment block of stage e>>7; the row's byte pair
                    // (e>>1, +1) sits in u32s t, t+1 at byte q
                    const uint32_t oo = o0 + n;
                    const uint32_t el = (e >> 1) & 63u;   // stage-row byte
                    const uint32_t skf = el >> 3;
                    const uint32_t tf_ = el & 3u;         // even: t of pair
                    const uint32_t qf = (((el >> 2) & 1u) << 1)
                                      | ((oo >> 3) & 1u);
                    const size_t blkb =
                        (((size_t)(oo >> 7) * (in_dim >> 7) + (e >> 7))
                         << 13) | (((oo >> 4) & 7u) << 10);
                    const size_t trs =
                        ((size_t)(oo >> 7) * (in_dim >> 7) + (e >> 7))
                            * 128u + (oo & 127u);
                    if (ok) {
                        const uint2 vv = *reinterpret_cast<const uint2*>(
                            data + blkb + skf * 128u + (oo & 7u) * 16u
                            + tf_ * 4u);
                        wbv[ks][n] = __byte_perm(vv.x, vv.y,
                                                 qf | ((qf + 4u) << 4))
                                   & 0xFFFFu;
                        sv[ks][n] = (float)reinterpret_cast<
                            const __nv_fp8_e4m3&>(
                                scale[trs * 8u + ((e >> 4) & 7u)]);
                    } else {
                        wbv[ks][n] = 0u;
                        sv[ks][n] = 0.0f;
                    }
                } else if constexpr (TM) {
                    // block (o/128 * nk + e/128), row-in-tile o%128; in-block
                    // byte offsets are e's low bits (lane*2 / lane/4)
                    const uint32_t oo = o0 + n;
                    const size_t tr =
                        ((size_t)(oo >> 7) * (in_dim >> 7) + (e >> 7)) * 128u
                        + (oo & 127u);
                    wbv[ks][n] = ok
                        ? (uint32_t)*reinterpret_cast<const uint16_t*>(
                              data + tr * 64u + ((e >> 1) & 63u))
                        : 0u;
                    sv[ks][n] = ok
                        ? (float)reinterpret_cast<const __nv_fp8_e4m3&>(
                              scale[tr * 8u + ((e >> 4) & 7u)])
                        : 0.0f;
                } else {
                    const uint8_t* row =
                        data + (size_t)(o0 + n) * (in_dim >> 1);
                    const uint8_t* srow =
                        scale + (size_t)(o0 + n) * (in_dim >> 4);
                    wbv[ks][n] = ok
                        ? (uint32_t)*reinterpret_cast<const uint16_t*>(
                              row + (e >> 1))
                        : 0u;
                    sv[ks][n] = ok
                        ? (float)reinterpret_cast<const __nv_fp8_e4m3&>(
                              srow[e >> 4])
                        : 0.0f;
                }
            }
        }
        #pragma unroll
        for (uint32_t ks = 0; ks < KS; ++ks) {
            const uint32_t e = k0 + ks * 128u + lane * 4u;
            if (e >= in_dim) continue;
            const uint32_t c = ks * 128u + lane * 4u;
            #pragma unroll
            for (uint32_t n = 0; n < BN; ++n) {
                const uint32_t wb = wbv[ks][n];
                const float s = sv[ks][n];
                const uint32_t v = (wb & 0xFu) | ((wb & 0xF0u) << 4)
                                 | ((wb & 0xF00u) << 8) | ((wb & 0xF000u) << 12);
                const uint32_t mag = v & 0x07070707u;
                const uint32_t t = (mag | (mag >> 4)) & 0x00FF00FFu;
                const uint32_t e4 = __byte_perm(T0, T1, (t | (t >> 8)) & 0xFFFFu)
                                  | ((v & 0x08080808u) << 4);
                const __nv_fp8_e4m3* eb =
                    reinterpret_cast<const __nv_fp8_e4m3*>(&e4);
                #pragma unroll
                for (uint32_t i = 0; i < BR; ++i) {
                    // the per-row gemv walk's expression VERBATIM (same
                    // contraction shape -> bit-exact per row); the smem tile
                    // only moves where x is read from, never the arithmetic
                    acc[n][i] += s * ((float)eb[0] * xs[i][c]
                                    + (float)eb[1] * xs[i][c + 1u]
                                    + (float)eb[2] * xs[i][c + 2u]
                                    + (float)eb[3] * xs[i][c + 3u]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t n = 0; n < BN; ++n) {
        if (o0 + n >= out_dim) return;
        #pragma unroll
        for (uint32_t i = 0; i < BR; ++i) {
            float a = acc[n][i];
            for (uint32_t s = 16; s > 0; s >>= 1)
                a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0 && r0 + i < batch) {
                float v = a * scale2;
                if (bias) v += bias[o0 + n];
                y[(size_t)(r0 + i) * out_dim + o0 + n] = v;
            }
        }
    }
#else
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)bx; (void)by;
#endif
}

template <uint32_t BR, uint32_t BN, uint32_t KS, bool TM = false,
          bool FRAG = false>
__global__ void pd_nvf4_gemm_mr_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x,
    float* __restrict__ y, float scale2, uint32_t in_dim, uint32_t out_dim,
    uint32_t batch) {
    pd_nvf4_mr_body<BR, BN, KS, TM, FRAG>(data, scale, bias, x, y, scale2, in_dim, out_dim,
                                          batch, blockIdx.x, blockIdx.y);
}

// Up to three Row planes over the SAME activation rows in one launch (slot
// 927): q|k|v, a gate|up pair. Block b of the fused grid runs the plane its
// range holds, on that plane's own block index - the per-plane kernel's body
// verbatim, so every row is its bits (and the 1-row GEMV's); one launch's
// ramp and tail instead of three. Staging a CTA's rows whole in shared
// memory instead was measured and lost on every single plane (x then came
// through L1 per lane, and the FMA walk bound) - kept as this.
struct PdNvMr3 {
    const uint8_t* data[3];
    const uint8_t* scale[3];
    float* y[3];
    float scale2[3];
    uint32_t out_dim[3];
    uint32_t start[4];   // block prefix: plane p owns [start[p], start[p + 1])
};

template <uint32_t BR, uint32_t BN, uint32_t KS>
__global__ void pd_nvf4_gemm_mr3_kernel(const PdNvMr3 p, const float* __restrict__ x,
                                        uint32_t in_dim, uint32_t batch) {
    const uint32_t b = blockIdx.x;
    const uint32_t pl = b < p.start[1] ? 0u : (b < p.start[2] ? 1u : 2u);
    pd_nvf4_mr_body<BR, BN, KS, false, false>(p.data[pl], p.scale[pl], nullptr, x, p.y[pl],
                                              p.scale2[pl], in_dim, p.out_dim[pl], batch,
                                              b - p.start[pl], blockIdx.y);
}

// Ring twin of pd_nvf4_mr_body for row planes at 2..4 rows, on GB10 at 2..32
// (pd_nvf4_mrs_rows). The body above stages x per K-span behind a barrier and
// only then issues that span's weight loads, so every span pays an L2 trip and
// a DRAM trip back to back;
// at 4 rows Flint's q|k|v ran 140 GB/s on it. Here the CTA's weight rows
// (codes + scales) and x stream through an NST-deep cp.async ring, NST - 1
// spans ahead, one barrier a span. Each lane reads its u16 / scale byte out
// of the staged span at the offsets the body reads gmem at, then runs the
// body's FMA expression, lane partition and reduction verbatim - bit-exact
// per row with it (and so with the 1-row GEMV's class). Requires in_dim %
// (KS * 128) == 0 (launcher-gated). GB10, Flint's planes at 4 rows:
// q|k|v 43.1 -> 33.2 us, shared gate|up 18.4 -> 14.3, o 26.3 -> 22.1, head
// 799 -> 748; the 1024-wide shared down 8.2 -> 10.3 (its four spans are all
// prologue) - hence the in_dim gate at the launchers.
template <uint32_t BR, uint32_t BN, uint32_t KS, uint32_t NST>
struct PdNvMrsCfg {
    static constexpr uint32_t R = 8u * BN, SPAN = KS * 128u;
    static constexpr uint32_t CB = R * SPAN / 2u, SB = R * SPAN / 16u, XB = BR * SPAN * 4u;
    static constexpr uint32_t STAGE = CB + SB + XB;
    static constexpr uint32_t SMEM = NST * STAGE;
};

template <uint32_t BR, uint32_t BN, uint32_t KS, uint32_t NST>
__device__ __forceinline__ void pd_nvf4_mrs_body(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x,
    float* __restrict__ y, float scale2, uint32_t in_dim, uint32_t out_dim,
    uint32_t batch, uint32_t bx, uint32_t by, unsigned char* sm) {
#if PD_NV4_OK
    using C = PdNvMrsCfg<BR, BN, KS, NST>;
    constexpr uint32_t T0 = 0x3C383000u, T1 = 0x4C484440u;
    constexpr uint32_t SPAN = C::SPAN, R = C::R;
    static_assert(SPAN % 256u == 0u, "whole 16 B scale chunks a row");
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t ob = bx * R;   // the CTA's first output row
    const uint32_t o0 = ob + warp * BN;
    const uint32_t r0 = by * BR;
    const uint32_t nspan = in_dim / SPAN;
    // span sp into ring slot sp % NST: R rows of codes and scales, BR rows
    // of x; rows past out_dim / batch zero-fill
    auto issue = [&](uint32_t sp) {
        unsigned char* st = sm + (size_t)(sp % NST) * C::STAGE;
        const uint32_t k0 = sp * SPAN;
        constexpr uint32_t CCH = SPAN / 32u, SCH = SPAN / 256u, XCH = SPAN / 4u;
        for (uint32_t i = threadIdx.x; i < R * CCH; i += 256u) {
            const uint32_t rr = i / CCH, c = i % CCH;
            const bool ok = ob + rr < out_dim;
            pd_cp_async16(st + rr * (SPAN / 2u) + c * 16u,
                          data + (size_t)(ok ? ob + rr : 0u) * (in_dim >> 1) + (k0 >> 1) + c * 16u,
                          ok);
        }
        for (uint32_t i = threadIdx.x; i < R * SCH; i += 256u) {
            const uint32_t rr = i / SCH, c = i % SCH;
            const bool ok = ob + rr < out_dim;
            pd_cp_async16(st + C::CB + rr * (SPAN / 16u) + c * 16u,
                          scale + (size_t)(ok ? ob + rr : 0u) * (in_dim >> 4) + (k0 >> 4) + c * 16u,
                          ok);
        }
        for (uint32_t i = threadIdx.x; i < BR * XCH; i += 256u) {
            const uint32_t ri = i / XCH, c = i % XCH;
            const bool ok = r0 + ri < batch;
            pd_cp_async16(st + C::CB + C::SB + (ri * SPAN + c * 4u) * 4u,
                          x + (size_t)(ok ? r0 + ri : 0u) * in_dim + k0 + c * 4u, ok);
        }
    };
    float acc[BN][BR];
    #pragma unroll
    for (uint32_t n = 0; n < BN; ++n)
        #pragma unroll
        for (uint32_t i = 0; i < BR; ++i) acc[n][i] = 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s + 1u < NST; ++s) {
        if (s < nspan) issue(s);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    for (uint32_t sp = 0; sp < nspan; ++sp) {
        asm volatile("cp.async.wait_group %0;" ::"n"(NST - 2u) : "memory");
        // span sp landed for every thread; the slot span sp + NST - 1 takes
        // was last read in iteration sp - 1, which every warp is past
        __syncthreads();
        if (sp + NST - 1u < nspan) issue(sp + NST - 1u);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const unsigned char* st = sm + (size_t)(sp % NST) * C::STAGE;
        const float(*xs)[SPAN] = reinterpret_cast<const float(*)[SPAN]>(st + C::CB + C::SB);
        uint32_t wbv[KS][BN];
        float sv[KS][BN];
        #pragma unroll
        for (uint32_t ks = 0; ks < KS; ++ks) {
            #pragma unroll
            for (uint32_t n = 0; n < BN; ++n) {
                const uint32_t rr = warp * BN + n, el = ks * 128u + lane * 4u;
                wbv[ks][n] = *reinterpret_cast<const uint16_t*>(st + rr * (SPAN / 2u) + (el >> 1));
                sv[ks][n] = (float)reinterpret_cast<const __nv_fp8_e4m3&>(
                    st[C::CB + rr * (SPAN / 16u) + (el >> 4)]);
            }
        }
        #pragma unroll
        for (uint32_t ks = 0; ks < KS; ++ks) {
            const uint32_t c = ks * 128u + lane * 4u;
            #pragma unroll
            for (uint32_t n = 0; n < BN; ++n) {
                const uint32_t wb = wbv[ks][n];
                const float s = sv[ks][n];
                const uint32_t v = (wb & 0xFu) | ((wb & 0xF0u) << 4)
                                 | ((wb & 0xF00u) << 8) | ((wb & 0xF000u) << 12);
                const uint32_t mag = v & 0x07070707u;
                const uint32_t t = (mag | (mag >> 4)) & 0x00FF00FFu;
                const uint32_t e4 = __byte_perm(T0, T1, (t | (t >> 8)) & 0xFFFFu)
                                  | ((v & 0x08080808u) << 4);
                const __nv_fp8_e4m3* eb = reinterpret_cast<const __nv_fp8_e4m3*>(&e4);
                #pragma unroll
                for (uint32_t i = 0; i < BR; ++i) {
                    // pd_nvf4_mr_body's expression verbatim
                    acc[n][i] += s * ((float)eb[0] * xs[i][c]
                                    + (float)eb[1] * xs[i][c + 1u]
                                    + (float)eb[2] * xs[i][c + 2u]
                                    + (float)eb[3] * xs[i][c + 3u]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t n = 0; n < BN; ++n) {
        if (o0 + n >= out_dim) return;
        #pragma unroll
        for (uint32_t i = 0; i < BR; ++i) {
            float a = acc[n][i];
            for (uint32_t s = 16; s > 0; s >>= 1)
                a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0 && r0 + i < batch) {
                float v = a * scale2;
                if (bias) v += bias[o0 + n];
                y[(size_t)(r0 + i) * out_dim + o0 + n] = v;
            }
        }
    }
#else
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)bx; (void)by; (void)sm;
#endif
}

template <uint32_t BR, uint32_t BN, uint32_t KS, uint32_t NST>
__global__ void __launch_bounds__(256) pd_nvf4_gemm_mrs_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x,
    float* __restrict__ y, float scale2, uint32_t in_dim, uint32_t out_dim,
    uint32_t batch) {
    extern __shared__ __align__(16) unsigned char pd_mrs_sm[];
    pd_nvf4_mrs_body<BR, BN, KS, NST>(data, scale, bias, x, y, scale2, in_dim, out_dim, batch,
                                      blockIdx.x, blockIdx.y, pd_mrs_sm);
}

// slot 927's fused planes on the ring body (same plane walk as
// pd_nvf4_gemm_mr3_kernel; start[] counts R = 8 * BN rows a block)
template <uint32_t BR, uint32_t BN, uint32_t KS, uint32_t NST>
__global__ void __launch_bounds__(256) pd_nvf4_gemm_mrs3_kernel(
    const PdNvMr3 p, const float* __restrict__ x, uint32_t in_dim, uint32_t batch) {
    extern __shared__ __align__(16) unsigned char pd_mrs_sm[];
    const uint32_t b = blockIdx.x;
    const uint32_t pl = b < p.start[1] ? 0u : (b < p.start[2] ? 1u : 2u);
    pd_nvf4_mrs_body<BR, BN, KS, NST>(p.data[pl], p.scale[pl], nullptr, x, p.y[pl],
                                      p.scale2[pl], in_dim, p.out_dim[pl], batch,
                                      b - p.start[pl], blockIdx.y, pd_mrs_sm);
}

#ifdef PD_BS_HOST
// The ring twin's election: row planes at 2..32 rows on GB10 (cc 12.1, where
// the tiles below were measured; 2..4 rows at a tile of 4 on every other die,
// the election before them) whose K walks whole 512-element spans and is at
// least four of them (a 1024-wide K is all prologue). Kill:
// PADDOCK_NO_NV4_MRS. PADDOCK_NV4_MRS_ROWS = the last row count it takes
// (4..32; 4 is the election before the exact tiles, on any die); another
// value is said and the election stands.
static inline uint32_t pd_nvf4_mrs_rows() {
    static const uint32_t r = [] {
        const uint32_t elected = pd_f16_blk_gb10() ? 32u : 4u;
        const char* v = pd_env("PADDOCK_NV4_MRS_ROWS");
        if (v == nullptr) return elected;
        char* end = nullptr;
        const long n = strtol(v, &end, 10);
        if (end == v || *end != '\0' || n < 4 || n > 32) {
            fprintf(stderr,
                    "[nv4-mrs] PADDOCK_NV4_MRS_ROWS=%s is no row count in 4..32: %u stands\n", v,
                    elected);
            return elected;
        }
        return (uint32_t)n;
    }();
    return r;
}
static inline bool pd_nvf4_mrs_ok(uint32_t in_dim, uint32_t batch) {
    static const bool off = pd_env("PADDOCK_NO_NV4_MRS") != nullptr;
    return !off && batch >= 2u && batch <= pd_nvf4_mrs_rows() && in_dim % 512u == 0u &&
           in_dim >= 2048u;
}
#define PD_NV4_MRS_BN 2u
// The ring twin's tile at a row count: exactly the rows to 16, two tiles of
// half the rows each to 32 (the image streamed twice). The FMA loop walks
// every resident row of its tile whether the batch has it or not, so a tile of
// 8 under five rows issued eight rows' arithmetic - and the staged body that
// took 5 rows and up before this also waits on a barrier a span. That was the
// walk's step at 5, 9 and 17 rows: GB10, us a launch over cold planes, the
// staged tiles of 8 / 16 / two passes against these (q|k|v [2048 -> 8192], 9.4
// MB, 39 us at 240 GB/s; then the lm_head, 286 MB, 1192 us):
//   rows        2     3     4     5     8     9    12    16    17    24    32
//   before   46.3  47.2  49.4  68.1  70.1 115.2 121.3 129.0 219.0 223.6 231.1
//   tiles    43.9  47.1  46.6  48.2  55.0  56.0  74.2  87.3 105.2 136.7 171.8
//   head     1242  1225  1226  1755  1885  3357  3418  3503  6530  6678  6984
//   tiles    1164  1187  1246  1325  1430  1526  1890  2355  3084  3886  4908
// Past ~6 rows a plane is no longer the bus's but the FMA issue rate's (~4 us
// a row a 9 MB plane); every row count the same bits (the row gate walks them
// all). A tile of 2 or 3 needs K in whole 1024-element spans.
static inline uint32_t pd_nvf4_mrs_tile(uint32_t batch, uint32_t in_dim) {
    if (pd_nvf4_mrs_rows() <= 4u) return 4u;
    if (batch <= 3u && in_dim % 1024u == 0u) return batch;
    return batch <= 4u ? 4u : (batch <= 16u ? batch : (batch + 1u) / 2u);
}
// The ring's span (KS * 128 elements) and depth at a tile. A span's x is BR
// rows of f32, so a tall tile stages mostly x, and what decides is whether two
// blocks still fit an SM: GB10 gives a block 99 KiB of shared memory and an SM
// as much, and in a sweep every shape fell off where its ring came to half of
// that (512-element spans three deep at 6 rows, two deep at 11; 256-element
// ones three deep at 15). Under that line the most bytes in flight win:
// 1024-element spans at 2 and 3 rows (215 GB/s on q|k|v at 2, 246 on the
// lm_head), 512 at 4, 5, 9 and 10, 256 elsewhere. None of it moves a bit: a
// span is how much is staged at a time, the FMA chain a row is the same walk
// along K.
template <uint32_t BR>
struct PdNvMrsPick {
    static constexpr uint32_t KS =
        BR <= 3u ? 8u : (BR <= 5u ? 4u : (BR <= 8u ? 2u : (BR <= 10u ? 4u : 2u)));
    static constexpr uint32_t NST =
        BR <= 3u ? 2u : (BR <= 8u ? 3u : (BR <= 10u ? 2u : (BR <= 14u ? 3u : 2u)));
    using C = PdNvMrsCfg<BR, PD_NV4_MRS_BN, KS, NST>;
    static_assert(2u * C::SMEM <= 99u * 1024u, "two blocks an SM where a block has 99 KiB");
};

// A ring-twin instance's launch-time setup: tiles of 10 and of 14 stage more
// than the 48 KB a kernel has unasked. A refused set is this launch's failure:
// its status says so.
#define PD_MRS_SMEM(KERNEL, BYTES)                                                         \
    do {                                                                                   \
        if ((BYTES) > 48u * 1024u) {                                                       \
            static bool set = false;                                                       \
            if (!set) {                                                                    \
                cudaFuncSetAttribute(KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize,  \
                                     (int)(BYTES));                                        \
                set = true;                                                                \
            }                                                                              \
        }                                                                                  \
    } while (0)

template <uint32_t BR>
static void pd_nvf4_mrs_go(const void* data, const void* scale, const void* bias,
                           const void* x, void* y, float scale2, uint32_t in_dim,
                           uint32_t out_dim, uint32_t batch, cudaStream_t st) {
    using P = PdNvMrsPick<BR>;
    using C = typename P::C;
    PD_MRS_SMEM((pd_nvf4_gemm_mrs_kernel<BR, PD_NV4_MRS_BN, P::KS, P::NST>), C::SMEM);
    pd_nvf4_gemm_mrs_kernel<BR, PD_NV4_MRS_BN, P::KS, P::NST>
        <<<dim3((out_dim + C::R - 1u) / C::R, (batch + BR - 1u) / BR), 256, C::SMEM, st>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias, (const float*)x,
            (float*)y, scale2, in_dim, out_dim, batch);
}

// slot 927's fused planes at tile BR (its batches end at 8 rows)
template <uint32_t BR>
static void pd_nvf4_mrs3_go(const PdNvMr3& p, const void* x, uint32_t in_dim, uint32_t batch,
                            cudaStream_t st) {
    using P = PdNvMrsPick<BR>;
    using C = typename P::C;
    PD_MRS_SMEM((pd_nvf4_gemm_mrs3_kernel<BR, PD_NV4_MRS_BN, P::KS, P::NST>), C::SMEM);
    pd_nvf4_gemm_mrs3_kernel<BR, PD_NV4_MRS_BN, P::KS, P::NST>
        <<<dim3(p.start[3], (batch + BR - 1u) / BR), 256, C::SMEM, st>>>(p, (const float*)x,
                                                                         in_dim, batch);
}
#undef PD_MRS_SMEM

// A tile the launchers below have no instance of. Their callers elected the
// rows (pd_nvf4_mrs_ok; slot 927 takes 8 at most), so this is no caller's
// argument but pd_nvf4_mrs_tile's mistake, and it is said as one.
static int pd_nvf4_mrs_no_tile(uint32_t batch, uint32_t in_dim) {
    fprintf(stderr, "[nv4-mrs] no instance of the tile of %u for %u rows over %u\n",
            pd_nvf4_mrs_tile(batch, in_dim), batch, in_dim);
    return (int)cudaErrorInvalidValue;
}

// The ring twin at `batch` rows (pd_nvf4_mrs_ok said yes): its tile's
// instance. Every tile is the same FMA chain a row and the same reduction,
// so a row's bits do not move with the tile.
static int pd_nvf4_mrs_launch(const void* data, const void* scale, const void* bias,
                              const void* x, void* y, float scale2, uint32_t in_dim,
                              uint32_t out_dim, uint32_t batch, cudaStream_t st) {
    switch (pd_nvf4_mrs_tile(batch, in_dim)) {
#define PD_MRS_TILE(BR)                                                                  \
    case BR:                                                                             \
        pd_nvf4_mrs_go<BR>(data, scale, bias, x, y, scale2, in_dim, out_dim, batch, st); \
        break;
        PD_MRS_TILE(2u) PD_MRS_TILE(3u) PD_MRS_TILE(4u) PD_MRS_TILE(5u) PD_MRS_TILE(6u)
        PD_MRS_TILE(7u) PD_MRS_TILE(8u) PD_MRS_TILE(9u) PD_MRS_TILE(10u) PD_MRS_TILE(11u)
        PD_MRS_TILE(12u) PD_MRS_TILE(13u) PD_MRS_TILE(14u) PD_MRS_TILE(15u) PD_MRS_TILE(16u)
#undef PD_MRS_TILE
        default: return pd_nvf4_mrs_no_tile(batch, in_dim);
    }
    return pd_launch_status();
}

static int pd_nvf4_mrs3_launch(const PdNvMr3& p, const void* x, uint32_t in_dim,
                               uint32_t batch, cudaStream_t st) {
    switch (pd_nvf4_mrs_tile(batch, in_dim)) {
#define PD_MRS_TILE(BR)                                    \
    case BR:                                               \
        pd_nvf4_mrs3_go<BR>(p, x, in_dim, batch, st);      \
        break;
        PD_MRS_TILE(2u) PD_MRS_TILE(3u) PD_MRS_TILE(4u) PD_MRS_TILE(5u) PD_MRS_TILE(6u)
        PD_MRS_TILE(7u) PD_MRS_TILE(8u)
#undef PD_MRS_TILE
        default: return pd_nvf4_mrs_no_tile(batch, in_dim);
    }
    return pd_launch_status();
}

// Launch election shared by the three layout launchers (row / _tm / _tf -
// the arms differ only in where the weight word and scale byte come from).
//
// batch >= 9: the b16/b32 election (BR=16; BN=2 on the wide planes, KS=1).
// batch 2..8 (a spec round's small-row planes - the DFlash drafter's MLPs
// and fc bands, the verify rows' heads on other lanes): the FMA loop walks all BR resident rows whether they
// exist or not, so a 4-row call under BR=16 paid 16 rows of the issue-bound
// FFMA work. The tile is fitted instead (BR 4 / 8), and with the dead rows
// gone the class turns latency-bound, which is what BN (rows sharing the
// staged x) and KS (weight loads in flight per barrier) move. Measured on
// GB10 (bench/nv4mr_small_batch_gb10_bench.cu, DRAM-honest clone rotation):
// BR16 -> fitted BN2/KS2 at b4 fc band 55 -> 153 GB/s, gate/up 90 -> 176,
// down 62 -> 171, lm_head 94 -> 198; b8 58 -> 113..150. BN=2 halves the CTA
// count, so it is taken only while the grid still covers the die twice
// (GB10's 48 SMs at a 2688-wide plane yes, a 188-SM part no). Every arm
// keeps each row's FMA chain (ks ascending) and reduction verbatim - still
// bit-exact per row vs the gemv.
template <uint32_t BR, uint32_t BN, uint32_t KS, bool TM, bool FRAG>
static int pd_nvf4_mr_go(const void* data, const void* scale, const void* bias,
                         const void* x, void* y, float scale2, uint32_t in_dim,
                         uint32_t out_dim, uint32_t batch, cudaStream_t st) {
    constexpr uint32_t rows_per_cta = 8u;
    dim3 grid((out_dim + rows_per_cta * BN - 1u) / (rows_per_cta * BN),
              (batch + BR - 1u) / BR);
    pd_nvf4_gemm_mr_kernel<BR, BN, KS, TM, FRAG>
        <<<grid, rows_per_cta * 32u, 0, st>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
            (const float*)x, (float*)y, scale2, in_dim, out_dim, batch);
    return pd_launch_status();
}

template <bool TM, bool FRAG>
static int pd_nvf4_mr_launch(const void* data, const void* scale,
                             const void* bias, const void* x, void* y,
                             float scale2, uint32_t in_dim, uint32_t out_dim,
                             uint32_t batch, cudaStream_t st) {
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 148;
    }
#define PD_MR_GO(BR, BN, KS)                                                  \
    pd_nvf4_mr_go<BR, BN, KS, TM, FRAG>(data, scale, bias, x, y, scale2,      \
                                        in_dim, out_dim, batch, st)
    if constexpr (!TM && !FRAG) {
        if (pd_nvf4_mrs_ok(in_dim, batch))
            return pd_nvf4_mrs_launch(data, scale, bias, x, y, scale2, in_dim, out_dim, batch,
                                      st);
    }
    if (batch <= 8u) {
        const bool bn2 = (out_dim + 15u) / 16u >= 2u * (uint32_t)nsm;
        // four rows on the wide planes: KS 4 (Flint's o 28.1 -> 26.5 us, its
        // head 833 -> 805 us on GB10, bench/flint_dec_gemv_gb10_bench.cu)
        if (batch <= 4u) return bn2 ? PD_MR_GO(4u, 2u, 4u) : PD_MR_GO(4u, 1u, 2u);
        return bn2 ? PD_MR_GO(8u, 2u, 2u) : PD_MR_GO(8u, 1u, 2u);
    }
    // width gate: wide planes (the lm_head class) run the BN=2 arm - the
    // election measured at the vocab shape: b1k1 1710 us,
    // b2k1 1204, b2k2/b2k4 ~1155, b4 worse (occupancy). At b2k1: Issue
    // Slots Busy 63.6% vs DRAM 17% - this scalar-FMA W4A16 class is
    // COMPUTE-bound at batch 16, so ~1.15 ms is its structural floor at the
    // lm_head shape (the KS barrier-thinning axis is a wash for the same
    // reason). Going lower needs a tensor-core head class (exact-dequant
    // bf16 or W4A4) - a numeric class change behind a quality gate, not a
    // knob here. Thin planes keep BN=1 so the grid stays dense.
    return out_dim >= 4096u ? PD_MR_GO(16u, 2u, 1u) : PD_MR_GO(16u, 1u, 1u);
#undef PD_MR_GO
}
#endif

PD_EXPORT
int pd_nvf4_gemm_mr(const void* data, const void* scale, const void* bias,
                    const void* x, void* y, float scale2, uint32_t in_dim,
                    uint32_t out_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 31u) != 0) return cudaErrorInvalidValue;
    return pd_nvf4_mr_launch<false, false>(data, scale, bias, x, y, scale2,
                                           in_dim, out_dim, batch,
                                           (cudaStream_t)stream);
#endif
}

// 927: up to three Row planes (in_dim shared; out_dim[i] = 0 skips plane i)
// over the same batch <= 8 rows, one launch - pd_nvf4_gemm_mr's small-batch
// election (BR 4 / 8, KS 2) at one BN for the whole grid.
PD_EXPORT
int pd_nvf4_gemm_mr3(const void* d0, const void* s0, float f0, void* y0, uint32_t n0,
                     const void* d1, const void* s1, float f1, void* y1, uint32_t n1,
                     const void* d2, const void* s2, float f2, void* y2, uint32_t n2,
                     const void* x, uint32_t in_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)d0; (void)s0; (void)f0; (void)y0; (void)n0; (void)d1; (void)s1; (void)f1; (void)y1;
    (void)n1; (void)d2; (void)s2; (void)f2; (void)y2; (void)n2; (void)x; (void)in_dim;
    (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (batch == 0 || n0 + n1 + n2 == 0) return 0;
    if ((in_dim & 31u) != 0 || batch > 8u) return cudaErrorInvalidValue;
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 148;
    }
    PdNvMr3 p = {};
    const void* ds[3] = {d0, d1, d2};
    const void* ss[3] = {s0, s1, s2};
    void* ys[3] = {y0, y1, y2};
    const float fs[3] = {f0, f1, f2};
    const uint32_t ns[3] = {n0, n1, n2};
    uint32_t total = 0;
    for (int i = 0; i < 3; ++i) total += ns[i];
    cudaStream_t st = (cudaStream_t)stream;
    if (pd_nvf4_mrs_ok(in_dim, batch)) {
        constexpr uint32_t R = 8u * PD_NV4_MRS_BN;   // PdNvMrsCfg's rows a block, at every tile
        p.start[0] = 0;
        for (int i = 0; i < 3; ++i) {
            p.data[i] = (const uint8_t*)ds[i];
            p.scale[i] = (const uint8_t*)ss[i];
            p.y[i] = (float*)ys[i];
            p.scale2[i] = fs[i];
            p.out_dim[i] = ns[i];
            p.start[i + 1] = p.start[i] + (ns[i] + R - 1u) / R;
        }
        return pd_nvf4_mrs3_launch(p, x, in_dim, batch, st);
    }
    // BN 2 while the fused grid still covers the die twice (the per-plane
    // width gate, over the whole launch; BN never moves a row's bits)
    const bool bn2 = (total + 15u) / 16u >= 2u * (uint32_t)nsm;
    const uint32_t per = 8u * (bn2 ? 2u : 1u);
    p.start[0] = 0;
    for (int i = 0; i < 3; ++i) {
        p.data[i] = (const uint8_t*)ds[i];
        p.scale[i] = (const uint8_t*)ss[i];
        p.y[i] = (float*)ys[i];
        p.scale2[i] = fs[i];
        p.out_dim[i] = ns[i];
        p.start[i + 1] = p.start[i] + (ns[i] + per - 1u) / per;
    }
    const uint32_t br = batch <= 4u ? 4u : 8u;
    dim3 grid(p.start[3], (batch + br - 1u) / br);
    if (br == 4u) {
        if (bn2) pd_nvf4_gemm_mr3_kernel<4u, 2u, 2u><<<grid, 256, 0, st>>>(p, (const float*)x, in_dim, batch);
        else pd_nvf4_gemm_mr3_kernel<4u, 1u, 2u><<<grid, 256, 0, st>>>(p, (const float*)x, in_dim, batch);
    } else {
        if (bn2) pd_nvf4_gemm_mr3_kernel<8u, 2u, 2u><<<grid, 256, 0, st>>>(p, (const float*)x, in_dim, batch);
        else pd_nvf4_gemm_mr3_kernel<8u, 1u, 2u><<<grid, 256, 0, st>>>(p, (const float*)x, in_dim, batch);
    }
    return pd_launch_status();
#endif
}

// Tensor-core head class. The scalar mr kernel above is
// ISSUE-bound at batch (63.6% issue slots vs 17% DRAM at the lm_head
// shape), so its ~1.15 ms is a class floor - the contraction has to move
// onto the tensor pipe to go lower. This twin is pd_bf16_gemm_mma_kernel's
// ring/compute/store VERBATIM with the A-stage swapped for an NVFP4 dequant:
// packed e2m1 nibbles + e4m3 per-16 scales load once per element (u64 per
// 16-element scale block), decode to bf16 into the shared A tile, and every
// k16 fragment feeds m16n8k16 bf16 mma instead of BR scalar FFMA chains.
//
// Numerics: an e2m1 value (2-bit mantissa) times an e4m3 scale (3-bit
// mantissa) carries at most 5 mantissa bits, so the staged bf16 weights are
// exact dequants of the checkpoint plane - the only class change is the
// activation cast f32->bf16, the same cast bf16 serving applies to
// every hidden state before its lm_head GEMM, so this concedes nothing
// to that class. scale2 stays a f32 epilogue multiply on the
// f32 accumulator, ordered exactly like the mr epilogue (acc*scale2 then
// +bias). Not bit-comparable to the mr kernel on general inputs (mma k16
// trees reassociate the sum) - the unit gate pins it two ways: bit-exact on
// integer-lattice inputs (where every accumulation order is exact in f32)
// and tolerance-gated on gaussian inputs.
template <uint32_t BM, uint32_t BN, uint32_t NWARP, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG>
__global__ void __launch_bounds__(NWARP * 32) pd_nvf4_gemm_tc_kernel(
        const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
        const float* __restrict__ bias, const float* __restrict__ X,
        float* __restrict__ Y, float scale2, uint32_t K, uint32_t M,
        uint32_t N) {
#if PD_BF16MMA_OK
    constexpr uint32_t T0 = 0x3C383000u, T1 = 0x4C484440u;
    constexpr uint32_t NTH = NWARP * 32u;
    constexpr uint32_t WM = RG * 16u;      // warp tile rows
    constexpr uint32_t WN = CG * 8u;       // warp tile cols
    constexpr uint32_t WR = BM / WM;       // warp-rows in the CTA tile
    constexpr uint32_t WC = BN / WN;       // warp-cols in the CTA tile
    constexpr uint32_t NSUBK = KT / 16u;   // k16 sub-tiles per stage
    constexpr uint32_t KPAD = KT + 8u;     // padded shared K-stride (bf16s)
    constexpr uint32_t GPR = KT / 16u;     // 16-elem scale blocks per row
    constexpr uint32_t H8PR = KT / 8u;     // 8-elem groups per B row
    constexpr uint32_t AIT = (BM * GPR + NTH - 1u) / NTH;  // A groups/thread
    static_assert(WR * WC == NWARP, "warp grid");
    static_assert(WM * WR == BM && WN * WC == BN, "tile cover");
    static_assert(KT % 16u == 0u, "KT k16-multiple");
    static_assert(ST >= 2u && ST <= 4u, "stage count (ring only)");

    extern __shared__ __align__(16) __nv_bfloat16 pd_nv4tc_dyn[];
    auto sh_a = reinterpret_cast<__nv_bfloat16(*)[BM * KPAD]>(pd_nv4tc_dyn);
    auto sh_b = reinterpret_cast<__nv_bfloat16(*)[BN * KPAD]>(pd_nv4tc_dyn +
                                                              ST * BM * KPAD);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t wr = (warp % WR) * WM;
    const uint32_t wc = (warp / WR) * WN;
    const uint32_t row_base = blockIdx.x * BM;
    const uint32_t col_base = blockIdx.y * BN;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);

    // Split stage: LOAD pulls the packed u64s + e4m3 scale bytes + B float4s
    // into registers (all AIT+BIT long-latency loads in flight per thread -
    // the qwen pf7 staging-array lesson); STORE decodes and lands them in
    // shared. The main loop puts compute() between the two, so the whole
    // DRAM latency of stage k+ST-1 hides under stage k's mma work - the
    // plain-load substitute for the cp.async overlap the bf16 twin gets for
    // free (cp.async cannot feed a dequant). K%16==0 (launcher gate) means
    // an A scale-block or B 8-group is always fully in or fully out of K.
    constexpr uint32_t BIT = (BN * H8PR + NTH - 1u) / NTH;
    uint64_t a_wq[AIT];
    float a_s[AIT];
    bool a_ok[AIT];
    float4 b_v0[BIT], b_v1[BIT];
    bool b_ok[BIT];
    auto stage_load = [&](uint32_t k0) {
        #pragma unroll
        for (uint32_t it = 0; it < AIT; ++it) {
            const uint32_t i = tid + it * NTH;
            const uint32_t row = i / GPR, g16 = (i % GPR) * 16u;
            const uint32_t gr = row_base + row, gk = k0 + g16;
            const bool ok = i < BM * GPR && gr < M && gk < K;
            a_ok[it] = ok;
            a_wq[it] = ok ? *reinterpret_cast<const uint64_t*>(
                                data + (size_t)gr * (K >> 1) + (gk >> 1))
                          : 0ull;
            a_s[it] = ok ? (float)reinterpret_cast<const __nv_fp8_e4m3&>(
                               scale[(size_t)gr * (K >> 4) + (gk >> 4)])
                         : 0.0f;
        }
        #pragma unroll
        for (uint32_t it = 0; it < BIT; ++it) {
            const uint32_t i = tid + it * NTH;
            const uint32_t col = i / H8PR, h8 = (i % H8PR) * 8u, gk = k0 + h8;
            const bool ok =
                i < BN * H8PR && (col_base + col) < N && gk < K;
            b_ok[it] = ok;
            if (ok) {
                const float* src = X + (size_t)(col_base + col) * K + gk;
                b_v0[it] = *reinterpret_cast<const float4*>(src);
                b_v1[it] = *reinterpret_cast<const float4*>(src + 4);
            }
        }
    };
    auto stage_store = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t it = 0; it < AIT; ++it) {
            const uint32_t i = tid + it * NTH;
            if (i >= BM * GPR) continue;
            const uint32_t row = i / GPR, g16 = (i % GPR) * 16u;
            __nv_bfloat16* dst = &sh_a[buf][row * KPAD + g16];
            __nv_bfloat16 tmp[16];
            if (a_ok[it]) {
                const uint64_t wq = a_wq[it];
                const float s = a_s[it];
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    // 4 nibbles -> 4 e4m3 bytes, the mr kernel's decode
                    // verbatim; then exact f32 s-fold + exact bf16 cast
                    const uint32_t wb = (uint32_t)(wq >> (16u * q)) & 0xFFFFu;
                    const uint32_t v = (wb & 0xFu) | ((wb & 0xF0u) << 4)
                                     | ((wb & 0xF00u) << 8)
                                     | ((wb & 0xF000u) << 12);
                    const uint32_t mag = v & 0x07070707u;
                    const uint32_t tt = (mag | (mag >> 4)) & 0x00FF00FFu;
                    const uint32_t e4 =
                        __byte_perm(T0, T1, (tt | (tt >> 8)) & 0xFFFFu)
                        | ((v & 0x08080808u) << 4);
                    const __nv_fp8_e4m3* eb =
                        reinterpret_cast<const __nv_fp8_e4m3*>(&e4);
                    #pragma unroll
                    for (uint32_t e = 0; e < 4u; ++e)
                        tmp[q * 4u + e] =
                            __float2bfloat16((float)eb[e] * s);
                }
            } else {
                #pragma unroll
                for (uint32_t e = 0; e < 16u; ++e) tmp[e] = zero;
            }
            reinterpret_cast<int4*>(dst)[0] =
                reinterpret_cast<const int4*>(tmp)[0];
            reinterpret_cast<int4*>(dst)[1] =
                reinterpret_cast<const int4*>(tmp)[1];
        }
        #pragma unroll
        for (uint32_t it = 0; it < BIT; ++it) {
            const uint32_t i = tid + it * NTH;
            if (i >= BN * H8PR) continue;
            const uint32_t col = i / H8PR, h8 = (i % H8PR) * 8u;
            __nv_bfloat16* dst = &sh_b[buf][col * KPAD + h8];
            if (b_ok[it]) {
                const float4 v0 = b_v0[it], v1 = b_v1[it];
                __nv_bfloat16 tmpb[8] = {
                    __float2bfloat16(v0.x), __float2bfloat16(v0.y),
                    __float2bfloat16(v0.z), __float2bfloat16(v0.w),
                    __float2bfloat16(v1.x), __float2bfloat16(v1.y),
                    __float2bfloat16(v1.z), __float2bfloat16(v1.w)};
                *reinterpret_cast<int4*>(dst) =
                    *reinterpret_cast<const int4*>(tmpb);
            } else {
                #pragma unroll
                for (uint32_t e = 0; e < 8u; ++e) dst[e] = zero;
            }
        }
    };

    const uint32_t l7 = lane & 7u;
    const uint32_t a_roff = ((lane & 8u) ? 8u : 0u) + l7;
    const uint32_t a_kof = (lane & 16u) ? 8u : 0u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u;

    float acc[RG][CG][4] = {};
    auto compute = [&](uint32_t buf) {
        #pragma unroll
        for (uint32_t sk = 0; sk < NSUBK; ++sk) {
            const uint32_t ko = sk * 16u;
            uint32_t a[RG][4];
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                pd_bf16m_ldm_x4(
                    &sh_a[buf][(wr + rg * 16u + a_roff) * KPAD + ko + a_kof],
                    a[rg][0], a[rg][1], a[rg][2], a[rg][3]);
            uint32_t b[CG][2];
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg)
                pd_bf16m_ldm_x2(
                    &sh_b[buf][(wc + cg * 8u + l7) * KPAD + ko + b_kof],
                    b[cg][0], b[cg][1]);
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg)
                #pragma unroll
                for (uint32_t cg = 0; cg < CG; ++cg)
                    pd_bf16m_mma(acc[rg][cg], a[rg], b[cg]);
        }
    };

    // ST-deep ring, one barrier per K-step: sync -> issue stage k+ST-1's
    // loads -> compute(k) on shared while they fly -> decode+store. The
    // barrier at the top of step i orders both hazards: the store of buffer
    // b in step i-1 vs compute(b) in a later step (RAW, >=1 sync between),
    // and compute(b) in step i-1 vs the store overwriting b in step i (WAR
    // - with ST=2 the buffer computed in step i-1 is exactly the one
    // restaged in step i).
    #pragma unroll
    for (uint32_t s = 0; s < ST - 1u; ++s) {
        const uint32_t k0 = s * KT;
        if (k0 < K) {
            stage_load(k0);
            stage_store(s);
        }
    }
    uint32_t p = 0;
    for (uint32_t k0 = 0; k0 < K; k0 += KT) {
        const uint32_t pre = k0 + (ST - 1u) * KT;
        __syncthreads();
        if (pre < K) stage_load(pre);
        compute(p);
        if (pre < K) stage_store((p + ST - 1u) % ST);
        p = (p + 1u) % ST;
    }

    // store: element (m=out row, n=batch col) -> Y[n*M + m]. The epilogue is
    // the mr kernel's VERBATIM order - acc*scale2, then bias only when one
    // exists (an unconditional +0.0 would flip a -0.0 accumulator and break
    // the lattice bit-exactness gate).
    const bool hb = bias != nullptr;
    #pragma unroll
    for (uint32_t rg = 0; rg < RG; ++rg) {
        const uint32_t r0 = row_base + wr + rg * 16u + g;
        const uint32_t r8 = r0 + 8u;
        const float b0 = (hb && r0 < M) ? bias[r0] : 0.0f;
        const float b8 = (hb && r8 < M) ? bias[r8] : 0.0f;
        #pragma unroll
        for (uint32_t cg = 0; cg < CG; ++cg) {
            const uint32_t c0 = col_base + wc + cg * 8u + 2u * t;
            const uint32_t c1 = c0 + 1u;
            #pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t r = (e < 2u) ? r0 : r8;
                const uint32_t c = (e & 1u) ? c1 : c0;
                if (r < M && c < N) {
                    float v = acc[rg][cg][e] * scale2;
                    if (hb) v += (e < 2u) ? b0 : b8;
                    Y[(size_t)c * M + r] = v;
                }
            }
        }
    }
#else
    (void)data; (void)scale; (void)bias; (void)X; (void)Y; (void)scale2;
    (void)K; (void)M; (void)N;
#endif
}

#ifdef PD_BS_HOST
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG>
static int pd_nvf4_tc_cfg(const uint8_t* data, const uint8_t* scale,
                          const float* bias, const float* x, float* y,
                          float scale2, uint32_t in_dim, uint32_t out_dim,
                          uint32_t batch, cudaStream_t st) {
    constexpr uint32_t KPAD = KT + 8u;
    constexpr uint32_t smem = ST * (BM * KPAD + BN * KPAD) * 2u;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(pd_nvf4_gemm_tc_kernel<BM, BN, NW, ST, KT, RG, CG>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    dim3 grid((out_dim + BM - 1u) / BM, (batch + BN - 1u) / BN);
    pd_nvf4_gemm_tc_kernel<BM, BN, NW, ST, KT, RG, CG><<<grid, NW * 32u, smem,
                                                         st>>>(
        data, scale, bias, x, y, scale2, in_dim, out_dim, batch);
    return pd_launch_status();
}
#endif

// ---- persistent raw-ring twin (lm_head rung) ----
//
// The tc kernel above runs the 131072x2688 b32 head at ~280 us = ~48% of the
// measured 1484 GB/s roof, where a marlin-class schedule moves the same
// 198 MB at ~93% of it. Profiling attributes the difference to the
// SCHEDULE, not the class: 1024 one-shot CTAs at 1 CTA/SM re-pay the ring
// prologue every wave, and the register-staged plain loads make stage_store
// a hard wait that the ST=2 ring can't hide. This twin keeps the tc kernel's
// math bit-for-bit and replaces the schedule with marlin's design points -
// the same ones pd_kquant_w4a8_pipe_kernel already proved on this die:
//   - the ring stages RAW bytes (packed nibbles + e4m3 scale records + f32
//     activations) via cp.async - 27.5 KB/stage instead of 87 KB decoded, no
//     decode-then-store round trip, and the copy retires asynchronously so
//     nothing waits on DRAM but the ring depth itself (ST=3 ~ 2 stages of
//     lookahead);
//   - the dequant moves into the mma loop, per fragment register: an
//     m16n8k16 A register holds 2 k-adjacent elements, which is exactly one
//     packed byte, so a fragment is 4 shared byte-loads + one __byte_perm
//     against the same T0/T1 e4m3 table, the same f32 scale fold, and the
//     same rn bf16 cast as stage_store - identical staged values, and ALU
//     that dual-issues under the tensor pipe instead of serializing after it;
//   - One persistent CTA per SM walks row tiles (strided), so the prologue
//     is paid once per ~5.5 tiles instead of per tile, and the warp grid
//     flips to RG=1/CG=4 (8 warp-rows, 1 warp-col) so every A byte is
//     decoded exactly once per CTA (the tc grid's WC=2 decodes A twice).
// Accumulation order (k16 sub-tiles ascending, stages ascending, same mma
// chain per output element) and the epilogue are the tc kernel's verbatim,
// so the output is BIT-IDENTICAL to pd_nvf4_gemm_tc_kernel - the probe and
// the unit gate both memcmp the two. Launcher gates K % KT == 0 (no k-tail
// in the hot loop; every served NVFP4 plane has K % 32 == 0 and the lm_head
// K = 2688 = 21*128), everything else falls back to the tc config above.
// Kill switch: PADDOCK_NO_NVF4_TCP.

// 8-byte predicated cp.async for the scale records (KT/16 = 8 B per row per
// stage; 16 B copies would misalign on odd k0/16 offsets). src-size 0
// zero-fills without dereferencing gmem.
__device__ __forceinline__ void pd_nv4_cpa8(void* smem, const void* gmem,
                                            bool ok) {
#if PD_BF16MMA_OK
    const unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(sm),
                 "l"(gmem), "r"(ok ? 8u : 0u));
#endif
}

#if PD_BF16MMA_OK
// one packed byte -> one A fragment register (2 adjacent bf16 weights): the
// tc stage_store decode restricted to a nibble pair. Same T0/T1 table, same
// sign lift, same f32 scale multiply, same round-to-nearest bf16 cast
// (__floats2bfloat162_rn is the paired form of __float2bfloat16 - both rn),
// so the fragment bits match what ldmatrix would read off a staged tile.
__device__ __forceinline__ uint32_t pd_nv4tcp_dec2(uint32_t by, float s) {
    constexpr uint32_t T0 = 0x3C383000u, T1 = 0x4C484440u;
    const uint32_t sel = (by & 7u) | (((by >> 4) & 7u) << 4);
    const uint32_t e4 = __byte_perm(T0, T1, sel) | ((by & 0x08u) << 4)
                      | ((by & 0x80u) << 8);
    const __nv_fp8_e4m3* eb = reinterpret_cast<const __nv_fp8_e4m3*>(&e4);
    const __nv_bfloat162 v =
        __floats2bfloat162_rn((float)eb[0] * s, (float)eb[1] * s);
    return reinterpret_cast<const uint32_t&>(v);
}
#endif

#if PD_BF16MMA_OK
// v2 fragment decode (the fragment-order rung): the e2m1 pair decodes
// STRAIGHT to bf16 through two byte tables - TH/TL hold the hi/lo bytes of
// the exact bf16 encoding of each e2m1 magnitude - and the e4m3 block scale
// multiplies in bf16. Both factors are exact in bf16 and the product
// carries <= 5 mantissa bits, so __hmul2's rn of an exact product lands the
// same bits as pd_nv4tcp_dec2's f32-multiply-then-rn path: bit-identical
// fragments, ~11 ops instead of ~16, and the two f8->f32 converts + two
// FMULs + pack collapse into one HMUL2. `s2` is the scale broadcast as
// bf16x2 (hoisted by the caller).
__device__ __forceinline__ uint32_t pd_nv4tcv_dec2(uint32_t by, uint32_t s2) {
    constexpr uint32_t TH0 = 0x3F3F3F00u, TH1 = 0x40404040u;
    constexpr uint32_t TL0 = 0xC0800000u, TL1 = 0xC0804000u;
    const uint32_t sel = (by & 7u) | (((by >> 4) & 7u) << 4);
    const uint32_t hb = __byte_perm(TH0, TH1, sel);
    const uint32_t lb = __byte_perm(TL0, TL1, sel);
    uint32_t r = __byte_perm(lb, hb, 0x5140u)
               | ((by & 0x08u) << 12) | ((by & 0x80u) << 24);
    const __nv_bfloat162 v =
        __hmul2(reinterpret_cast<const __nv_bfloat162&>(r),
                reinterpret_cast<const __nv_bfloat162&>(s2));
    return reinterpret_cast<const uint32_t&>(v);
}
#endif

// The die converts e2m1 and e4m3 to bf16 itself on the block-scale feature
// targets (sm_120a / sm_121a: cvt.rn.bf16x2.e2m1x2 / .e4m3x2) - one
// instruction a pair where the table decode above takes ~11. Both are exact
// (every e2m1 and e4m3 value is a bf16), so the fragment bits do not move:
// probed on GB10, every code byte x every non-NaN scale byte and every scale
// byte, 0 mismatches. Elsewhere the table decode.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define PD_NV4_CVT 1
#else
#define PD_NV4_CVT 0
#endif

#if PD_BF16MMA_OK
// an e4m3 scale byte as bf16x2 {s, s}
__device__ __forceinline__ uint32_t pd_nv4_sc2(uint32_t se) {
#if PD_NV4_CVT
    uint32_t r;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)(se * 0x0101u)));
    return r;
#else
    const float s = (float)reinterpret_cast<const __nv_fp8_e4m3&>(se);
    const __nv_bfloat162 b = __floats2bfloat162_rn(s, s);
    return reinterpret_cast<const uint32_t&>(b);
#endif
}

// a fragment word's four code bytes as four bf16x2, bytes 0 / 2 scaled by
// s0, bytes 1 / 3 by s8 (a 16-row group's rows g and g + 8): o[i] = byte i
__device__ __forceinline__ void pd_nv4tcv_dec8(uint32_t w, uint32_t s0, uint32_t s8,
                                               uint32_t (&o)[4]) {
#if PD_NV4_CVT
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]) : "r"(w));
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const __nv_bfloat162 v =
            __hmul2(reinterpret_cast<const __nv_bfloat162&>(o[i]),
                    reinterpret_cast<const __nv_bfloat162&>((i & 1u) ? s8 : s0));
        o[i] = reinterpret_cast<const uint32_t&>(v);
    }
#else
    o[0] = pd_nv4tcv_dec2(w & 0xFFu, s0);
    o[1] = pd_nv4tcv_dec2((w >> 8) & 0xFFu, s8);
    o[2] = pd_nv4tcv_dec2((w >> 16) & 0xFFu, s0);
    o[3] = pd_nv4tcv_dec2(w >> 24, s8);
#endif
}
#endif

// The fragment-order rung's probe kernel: tcp's persistent
// raw-ring over the TILE-MAJOR layout, with two restructures the marlin
// comparison pointed at. (1) A decodes via pd_nv4tcv_dec2 (bf16 tables +
// HMUL2 - bit-identical fragments, far fewer ops). (2) BONCE=true drops the
// f32 B ring entirely: B converts f32->bf16 COOPERATIVELY once per stage
// into a 2-slot shared bf16 tile (read back via ldmatrix - the proven
// BREG fragment path), sourced straight from global f32 X, which is
// L2-resident at every decode batch (b32 x 2688 x 4 = 344 KB). That kills
// the 8x per-warp B re-read (73% of tcp's L1 wavefronts, WC=1) without
// BREG's register staging, needs no extra barrier (the conversion for step
// ks+1 runs during step ks; the tile-step syncthreads already orders the
// cross-warp visibility), and shrinks the stage enough that ST=2 fits two
// CTAs per SM (MINB=2) - the occupancy door the BREG arms couldn't afford.
// REPK layout only: the row-major tc/tcp family keeps serving the untiled
// planes.
//
// FRAG=true additionally reads a FRAGMENT-ORDERED block: the 8 KB (tile,
// stage) block is permuted OFFLINE to [w:8][k16:8][g:8][u32 t0..t3], each
// u32 = the 4 bytes lane (g,t) feeds its a0..a3 fragment registers - one
// conflict-free LDS.32 per (sk, rg) replaces two LDS.64 + two dynamic
// prmts, the A stage drops its padding (8 KB flat, sequential cp.async),
// and ST=3 fits 2 CTAs/SM. Same bytes, same decode, same bits.
//
// X16=true (with BONCE) takes the activations ALREADY bf16 - `X` is then a
// bf16 [N, K] plane, reinterpreted - and streams them into the stage ring
// by cp.async beside A. BONCE's per-stage conversion reads 4 B an element
// from L2 with plain loads inside the k loop: at 64 verify rows that is 32
// KB a CTA-stage beside 9 KB of weights (Muse's head at 64 rows ran 32 TF/s),
// and its latency sits in line with the math. The caller's one conversion
// (the same __float2bfloat16) makes the bits identical; the ring holds ST
// B slots where BONCE held 2, the same bytes at ST=2.
template <uint32_t BM, uint32_t BN, uint32_t NWARP, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG, bool BONCE = false, uint32_t MINB = 1u,
          bool FRAG = false, bool SPLIT = false, uint32_t PF = 0u,
          bool X16 = false>
__global__ void __launch_bounds__(NWARP * 32, MINB) pd_nvf4_gemm_tcv_kernel(
        const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
        const float* __restrict__ bias, const float* __restrict__ X,
        float* __restrict__ Y, float scale2, uint32_t K, uint32_t M,
        uint32_t N) {
#if PD_BF16MMA_OK
    constexpr uint32_t NTH = NWARP * 32u;
    constexpr uint32_t WM = RG * 16u, WN = CG * 8u;
    constexpr uint32_t WR = BM / WM, WC = BN / WN;
    constexpr uint32_t NSUBK = KT / 16u;
    constexpr uint32_t ARS = KT / 2u + 16u;
    constexpr uint32_t SRS = KT / 16u;
    constexpr uint32_t BRS = KT + 4u;   // f32 B ring (only when !BONCE)
    constexpr uint32_t BKP = KT + 8u;   // bf16 B tile stride (tc's KPAD)
    // FRAG stages are the flat 8 KB block (lane u32s are already
    // conflict-free: word = const + lane); row-wise stages keep the pad
    constexpr uint32_t ABYT = FRAG ? BM * (KT / 2u) : BM * ARS;
    constexpr uint32_t SBYT = BM * SRS;
    constexpr uint32_t ACH = BM * (KT / 32u);
    constexpr uint32_t BCH = BN * (KT / 4u);
    static_assert(WR * WC == NWARP, "warp grid");
    static_assert(WM * WR == BM && WN * WC == BN, "tile cover");
    static_assert(ST >= 2u && ST <= 4u, "ring depth");
    static_assert(BM <= NTH, "one scale record per thread");
    static_assert(!FRAG || RG == 1u, "frag u32 packs one 16-row group");
    static_assert(!SPLIT || BONCE, "the split arm stages B once");
    static_assert(!X16 || BONCE, "bf16 activations ride the BONCE tile");
    const __nv_bfloat16* const X16p = reinterpret_cast<const __nv_bfloat16*>(X);

    extern __shared__ __align__(16) uint8_t pd_nv4tcv_dyn[];
    uint8_t* const sa = pd_nv4tcv_dyn;
    uint8_t* const ss = sa + (size_t)ST * ABYT;
    float* const sb = reinterpret_cast<float*>(ss + (size_t)ST * SBYT);
    __nv_bfloat16* const sbh =
        reinterpret_cast<__nv_bfloat16*>(ss + (size_t)ST * SBYT);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t l7 = lane & 7u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u;
    const uint32_t wr = (warp % WR) * WM;
    const uint32_t wc = (warp / WR) * WN;
    const uint32_t nk = K / KT;
    // SPLIT (starved grids at verify widths): grid.y slices the K-stage
    // walk, each slice writes RAW partials (no scale2, no bias) at slice
    // stride N * M, pd_nvf4_sk_reduce_kernel folds them in fixed order - the
    // tcp split's class.
    uint32_t k_lo = 0, nks = nk;
    if constexpr (SPLIT) {
        const uint32_t ck = (nk + gridDim.y - 1u) / gridDim.y;
        k_lo = blockIdx.y * ck;
        const uint32_t k_hi = (k_lo + ck) < nk ? (k_lo + ck) : nk;
        nks = k_hi > k_lo ? k_hi - k_lo : 0u;
    }
    const uint32_t mtiles = (M + BM - 1u) / BM;
    const uint32_t ntiles = (N + BN - 1u) / BN;
    const bool hb = bias != nullptr;

    for (uint32_t tile = blockIdx.x; tile < mtiles * ntiles;
         tile += gridDim.x) {
        const uint32_t row_base = (tile % mtiles) * BM;
        const uint32_t col_base = (tile / mtiles) * BN;
        float acc_[RG][CG][4] = {};

        auto stage = [&](uint32_t k0, uint32_t buf) {
            const size_t blk = (size_t)(row_base / BM) * nk + k0 / KT;
            #pragma unroll
            for (uint32_t it = 0; it < (ACH + NTH - 1u) / NTH; ++it) {
                const uint32_t i = tid + it * NTH;
                if (i < ACH) {
                    if constexpr (FRAG) {
                        pd_bf16m_cpa16(sa + buf * ABYT + i * 16u,
                                       data + blk * (BM * (KT >> 1))
                                           + i * 16u,
                                       true);
                    } else {
                        const uint32_t row = i / (KT / 32u),
                                       ch = i % (KT / 32u);
                        pd_bf16m_cpa16(sa + buf * ABYT + row * ARS + ch * 16u,
                                       data + (blk * BM + row) * (KT >> 1)
                                           + ch * 16u,
                                       true);
                    }
                }
            }
            if (tid < BM)
                pd_nv4_cpa8(ss + buf * SBYT + tid * SRS,
                            scale + (blk * BM + tid) * (KT >> 4), true);
            if constexpr (X16) {
                #pragma unroll
                for (uint32_t it = 0; it < (BN * (KT / 8u) + NTH - 1u) / NTH;
                     ++it) {
                    const uint32_t i = tid + it * NTH;
                    if (i < BN * (KT / 8u)) {
                        const uint32_t col = i / (KT / 8u),
                                       h8 = (i % (KT / 8u)) * 8u;
                        const uint32_t gc = col_base + col;
                        pd_bf16m_cpa16(&sbh[(size_t)buf * BN * BKP + col * BKP + h8],
                                       X16p + (size_t)(gc < N ? gc : 0u) * K + k0 + h8,
                                       gc < N);
                    }
                }
            }
            if constexpr (!BONCE) {
                #pragma unroll
                for (uint32_t it = 0; it < (BCH + NTH - 1u) / NTH; ++it) {
                    const uint32_t i = tid + it * NTH;
                    if (i < BCH) {
                        const uint32_t col = i / (KT / 4u), ch = i % (KT / 4u);
                        const uint32_t gc = col_base + col;
                        pd_bf16m_cpa16(sb + (size_t)buf * BN * BRS + col * BRS
                                           + ch * 4u,
                                       X + (size_t)gc * K + k0 + ch * 4u,
                                       gc < N);
                    }
                }
            }
            pd_bf16m_cpa_commit();
        };

        // BONCE: cooperative f32->bf16 conversion of one stage's B tile,
        // straight from global X (L2-hot at decode widths) into slot
        // (k0/KT)&1 - the same __float2bfloat16 per element as tc's
        // stage_store, so ldmatrix reads the identical fragment bits.
        auto b_conv = [&](uint32_t k0, uint32_t slot) {
            #pragma unroll
            for (uint32_t it = 0; it < (BN * (KT / 8u) + NTH - 1u) / NTH;
                 ++it) {
                const uint32_t i = tid + it * NTH;
                if (i >= BN * (KT / 8u)) continue;
                const uint32_t col = i / (KT / 8u), h8 = (i % (KT / 8u)) * 8u;
                __nv_bfloat16* dst =
                    &sbh[(size_t)slot * BN * BKP + col * BKP + h8];
                if (col_base + col < N) {
                    const float* src =
                        X + (size_t)(col_base + col) * K + k0 + h8;
                    const float4 v0 = *reinterpret_cast<const float4*>(src);
                    const float4 v1 =
                        *reinterpret_cast<const float4*>(src + 4);
                    __nv_bfloat16 tmpb[8] = {
                        __float2bfloat16(v0.x), __float2bfloat16(v0.y),
                        __float2bfloat16(v0.z), __float2bfloat16(v0.w),
                        __float2bfloat16(v1.x), __float2bfloat16(v1.y),
                        __float2bfloat16(v1.z), __float2bfloat16(v1.w)};
                    *reinterpret_cast<int4*>(dst) =
                        *reinterpret_cast<const int4*>(tmpb);
                } else {
                    #pragma unroll
                    for (uint32_t e = 0; e < 8u; ++e)
                        dst[e] = __float2bfloat16(0.0f);
                }
            }
        };

        auto compute = [&](uint32_t buf, uint32_t ks) {
            const uint8_t* const Ar = sa + buf * ABYT;
            const uint8_t* const Sr = ss + buf * SBYT;
            const float* const Br = sb + (size_t)buf * BN * BRS;
            const __nv_bfloat16* const Bh =
                sbh + (size_t)(X16 ? buf : (ks & 1u)) * BN * BKP;
            uint2 sv0[RG], sv8[RG];
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg) {
                const uint32_t r0 = wr + rg * 16u + g;
                sv0[rg] = *reinterpret_cast<const uint2*>(Sr + r0 * SRS);
                sv8[rg] =
                    *reinterpret_cast<const uint2*>(Sr + (r0 + 8u) * SRS);
            }
            #pragma unroll
            for (uint32_t sk = 0; sk < NSUBK; ++sk) {
                const uint32_t ko = sk * 16u;
                uint32_t a[RG][4];
                #pragma unroll
                for (uint32_t rg = 0; rg < RG; ++rg) {
                    const uint32_t r0 = wr + rg * 16u + g, r8 = r0 + 8u;
                    const uint32_t se0 =
                        __byte_perm(sv0[rg].x, sv0[rg].y, sk) & 0xFFu;
                    const uint32_t se8 =
                        __byte_perm(sv8[rg].x, sv8[rg].y, sk) & 0xFFu;
                    const uint32_t s0u = pd_nv4_sc2(se0);
                    const uint32_t s8u = pd_nv4_sc2(se8);
                    if constexpr (FRAG) {
                        // one conflict-free LDS.32: word = const + lane
                        const uint32_t av = *reinterpret_cast<const uint32_t*>(
                            Ar + ((((warp % WR) * NSUBK + sk) * 8u + g) * 4u
                                  + t) * 4u);
                        pd_nv4tcv_dec8(av, s0u, s8u, a[rg]);
                    } else {
                        const uint2 av0 = *reinterpret_cast<const uint2*>(
                            Ar + r0 * ARS + 8u * sk);
                        const uint2 av8 = *reinterpret_cast<const uint2*>(
                            Ar + r8 * ARS + 8u * sk);
                        const uint32_t psel = 0x40u + t * 0x11u;
                        const uint32_t p0 = __byte_perm(av0.x, av0.y, psel);
                        const uint32_t p8 = __byte_perm(av8.x, av8.y, psel);
                        a[rg][0] = pd_nv4tcv_dec2(p0 & 0xFFu, s0u);
                        a[rg][1] = pd_nv4tcv_dec2(p8 & 0xFFu, s8u);
                        a[rg][2] = pd_nv4tcv_dec2((p0 >> 8) & 0xFFu, s0u);
                        a[rg][3] = pd_nv4tcv_dec2((p8 >> 8) & 0xFFu, s8u);
                    }
                }
                uint32_t b[CG][2];
                if constexpr (BONCE) {
                    #pragma unroll
                    for (uint32_t cg = 0; cg < CG; ++cg)
                        pd_bf16m_ldm_x2(
                            &Bh[(wc + cg * 8u + l7) * BKP + ko + b_kof],
                            b[cg][0], b[cg][1]);
                } else {
                    #pragma unroll
                    for (uint32_t cg = 0; cg < CG; ++cg) {
                        const float* c = Br + (wc + cg * 8u + g) * BRS + ko;
                        const __nv_bfloat162 b0 =
                            __floats2bfloat162_rn(c[2u * t], c[2u * t + 1u]);
                        const __nv_bfloat162 b1 =
                            __floats2bfloat162_rn(c[8u + 2u * t],
                                                  c[9u + 2u * t]);
                        b[cg][0] = reinterpret_cast<const uint32_t&>(b0);
                        b[cg][1] = reinterpret_cast<const uint32_t&>(b1);
                    }
                }
                #pragma unroll
                for (uint32_t rg = 0; rg < RG; ++rg)
                    #pragma unroll
                    for (uint32_t cg = 0; cg < CG; ++cg)
                        pd_bf16m_mma(acc_[rg][cg], a[rg], b[cg]);
            }
        };

        __syncthreads();
        if constexpr (BONCE && !X16)
            if (nks > 0u) b_conv(k_lo * KT, 0u);
        #pragma unroll
        for (uint32_t s = 0; s + 1u < ST; ++s) {
            if (s < nks) stage((k_lo + s) * KT, s);
            else pd_bf16m_cpa_commit();
        }

        uint32_t p = 0;
        for (uint32_t ks = 0; ks < nks; ++ks) {
            pd_bf16m_cpa_waitN<(int)ST - 2>();
            __syncthreads();
            const uint32_t pre = ks + ST - 1u;
            if (pre < nks) stage((k_lo + pre) * KT, (p + ST - 1u) % ST);
            else pd_bf16m_cpa_commit();
            // PF: the tile's (tile, stage) block PF stages past the ring
            // into L2 - fire-and-forget keeps the DRAM queue fed across ring
            // turns (the f4tn lesson). A tiled / fragment block is one
            // contiguous run of codes (BM * KT / 2 B) and one of scales.
            if constexpr (PF > 0u) {
                const uint32_t pk = pre + PF;
                if (pk < nks) {
                    const size_t pb = (size_t)(row_base / BM) * nk + k_lo + pk;
                    constexpr uint32_t DL = BM * (KT >> 1) / 128u;
                    constexpr uint32_t SL = BM * (KT >> 4) / 128u;
                    if (tid < DL)
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(
                            data + pb * (BM * (KT >> 1)) + tid * 128u));
                    else if (tid < DL + SL)
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(
                            scale + pb * (BM * (KT >> 4)) + (tid - DL) * 128u));
                }
            }
            // next step's B conversion rides under this step's mma work; the
            // slot it writes was last READ two steps ago, ordered by the
            // syncthreads above
            if constexpr (BONCE && !X16)
                if (ks + 1u < nks) b_conv((k_lo + ks + 1u) * KT, (ks + 1u) & 1u);
            compute(p, ks);
            p = (p + 1u) % ST;
        }

        #pragma unroll
        for (uint32_t rg = 0; rg < RG; ++rg) {
            const uint32_t r0 = row_base + wr + rg * 16u + g;
            const uint32_t r8 = r0 + 8u;
            const float b0 = (hb && r0 < M) ? bias[r0] : 0.0f;
            const float b8 = (hb && r8 < M) ? bias[r8] : 0.0f;
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg) {
                const uint32_t c0 = col_base + wc + cg * 8u + 2u * t;
                const uint32_t c1 = c0 + 1u;
                #pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) {
                    const uint32_t r = (e < 2u) ? r0 : r8;
                    const uint32_t c = (e & 1u) ? c1 : c0;
                    if (r < M && c < N) {
                        if constexpr (SPLIT) {
                            Y[(size_t)blockIdx.y * N * M + (size_t)c * M + r] =
                                acc_[rg][cg][e];
                        } else {
                            float v = acc_[rg][cg][e] * scale2;
                            if (hb) v += (e < 2u) ? b0 : b8;
                            Y[(size_t)c * M + r] = v;
                        }
                    }
                }
            }
        }
    }
#else
    (void)data; (void)scale; (void)bias; (void)X; (void)Y; (void)scale2;
    (void)K; (void)M; (void)N;
#endif
}

// REPK=true reads a TILE-MAJOR weight layout - [row_tile][k_stage][row][...]
// with weights and scale records each contiguous per (tile, stage) block -
// so every stage's cp.async is one sequential 10.25 KB pull per CTA instead
// of 128 rows x 64 B at 1344 B stride. Requires M % BM == 0 and K % KT == 0
// (the repack pads to that). Same bytes, same decode, same bits.
template <uint32_t BM, uint32_t BN, uint32_t NWARP, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG, bool BREG = false, uint32_t MINB = 1u,
          bool REPK = false, bool SPLIT = false, uint32_t PF = 0u>
__global__ void __launch_bounds__(NWARP * 32, MINB) pd_nvf4_gemm_tcp_kernel(
        const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
        const float* __restrict__ bias, const float* __restrict__ X,
        float* __restrict__ Y, float scale2, uint32_t K, uint32_t M,
        uint32_t N) {
#if PD_BF16MMA_OK
    constexpr uint32_t NTH = NWARP * 32u;
    constexpr uint32_t WM = RG * 16u, WN = CG * 8u;
    constexpr uint32_t WR = BM / WM, WC = BN / WN;
    constexpr uint32_t NSUBK = KT / 16u;
    // raw shared strides. A rows pad to 16 B (cp.async chunk alignment) AND
    // an odd word count (20 words at KT=128) so the 8 rows a fragment phase
    // touches land on 8 distinct banks; B pads +4 f32 for the same reason.
    constexpr uint32_t ARS = KT / 2u + 16u;
    constexpr uint32_t SRS = KT / 16u;
    constexpr uint32_t BRS = KT + 4u;
    // BREG=true swaps the B ring from cp.async'd raw f32 to the tc kernel's
    // register-staged decoded-bf16 tile (KPAD stride, ldmatrix consumption).
    // That costs B its async copy (a short wait - X is L2-hot, ~350 KB for
    // the whole plane) but shrinks the stage by 8.2 KB, which at ST=2 puts
    // the CTA at ~39 KB and buys the SECOND resident CTA per SM - the
    // verdict on the ST=3 raw arm was occupancy-bound (16.6%, issue slots
    // idle 55%), not bandwidth- or compute-bound. MINB=2 pins the 128-reg
    // compile that residency needs.
    constexpr uint32_t BKP = KT + 8u;  // bf16 B stride (tc's KPAD)
    constexpr uint32_t ABYT = BM * ARS;
    constexpr uint32_t SBYT = BM * SRS;
    constexpr uint32_t ACH = BM * (KT / 32u);  // 16 B A chunks per stage
    constexpr uint32_t BCH = BN * (KT / 4u);   // 16 B B chunks per stage
    constexpr uint32_t BIT = (BN * (KT / 8u) + NTH - 1u) / NTH;  // BREG 8-groups/thread
    static_assert(WR * WC == NWARP, "warp grid");
    static_assert(WM * WR == BM && WN * WC == BN, "tile cover");
    static_assert(ST >= 2u && ST <= 4u, "ring depth");
    static_assert(BM <= NTH, "one scale record per thread");

    extern __shared__ __align__(16) uint8_t pd_nv4tcp_dyn[];
    uint8_t* const sa = pd_nv4tcp_dyn;
    uint8_t* const ss = sa + (size_t)ST * ABYT;
    float* const sb = reinterpret_cast<float*>(ss + (size_t)ST * SBYT);
    __nv_bfloat16* const sbh =
        reinterpret_cast<__nv_bfloat16*>(ss + (size_t)ST * SBYT);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t l7 = lane & 7u;
    const uint32_t b_kof = (lane & 8u) ? 8u : 0u;
    const uint32_t wr = (warp % WR) * WM;
    const uint32_t wc = (warp / WR) * WN;
    const uint32_t nk = K / KT;  // launcher gates K % KT == 0
    // SPLIT (the decode-starved grids: `down` at batch<=32 is 40 tiles on 148
    // SMs, so the persistent loop leaves 108 SMs idle). grid.y slices the
    // K-chunk walk; each slice accumulates only its share and writes RAW
    // partials (no scale2, no bias) at slice stride N*M, which
    // pd_nvf4_sk_reduce_kernel folds in fixed slice order - deterministic,
    // and the same numeric class as the unsplit kernel (f32 accumulate, the
    // only change is where the adds are grouped). Same design as
    // pd_mxfp4_gemm_nv4b_kernel's SPLIT.
    uint32_t k_lo = 0, nks = nk;
    if constexpr (SPLIT) {
        const uint32_t ck = (nk + gridDim.y - 1u) / gridDim.y;
        k_lo = blockIdx.y * ck;
        const uint32_t k_hi = (k_lo + ck) < nk ? (k_lo + ck) : nk;
        nks = k_hi > k_lo ? k_hi - k_lo : 0u;
    }
    const uint32_t mtiles = (M + BM - 1u) / BM;
    const uint32_t ntiles = (N + BN - 1u) / BN;
    const bool hb = bias != nullptr;

    for (uint32_t tile = blockIdx.x; tile < mtiles * ntiles;
         tile += gridDim.x) {
        const uint32_t row_base = (tile % mtiles) * BM;
        const uint32_t col_base = (tile / mtiles) * BN;

        // one stage = one commit group: A nibbles + scale records + B f32.
        // OOB rows/cols ride the size-0 zero-fill, so a dead row decodes as
        // 0 * (scale byte 0 -> 0.0f) = 0 - the tc a_ok=false path exactly.
        auto stage = [&](uint32_t k0, uint32_t buf) {
            #pragma unroll
            for (uint32_t it = 0; it < (ACH + NTH - 1u) / NTH; ++it) {
                const uint32_t i = tid + it * NTH;
                if (i < ACH) {
                    const uint32_t row = i / (KT / 32u), ch = i % (KT / 32u);
                    if constexpr (REPK) {
                        const size_t blk =
                            (size_t)(row_base / BM) * nk + k0 / KT;
                        pd_bf16m_cpa16(sa + buf * ABYT + row * ARS + ch * 16u,
                                       data + (blk * BM + row) * (KT >> 1)
                                           + ch * 16u,
                                       true);
                    } else {
                        const uint32_t gr = row_base + row;
                        pd_bf16m_cpa16(
                            sa + buf * ABYT + row * ARS + ch * 16u,
                            data + (size_t)gr * (K >> 1) + (k0 >> 1)
                                + ch * 16u,
                            gr < M);
                    }
                }
            }
            if (tid < BM) {
                if constexpr (REPK) {
                    const size_t blk = (size_t)(row_base / BM) * nk + k0 / KT;
                    pd_nv4_cpa8(ss + buf * SBYT + tid * SRS,
                                scale + (blk * BM + tid) * (KT >> 4), true);
                } else {
                    pd_nv4_cpa8(
                        ss + buf * SBYT + tid * SRS,
                        scale
                            + (size_t)(row_base + tid) * (K >> 4) + (k0 >> 4),
                        row_base + tid < M);
                }
            }
            if constexpr (!BREG) {
                #pragma unroll
                for (uint32_t it = 0; it < (BCH + NTH - 1u) / NTH; ++it) {
                    const uint32_t i = tid + it * NTH;
                    if (i < BCH) {
                        const uint32_t col = i / (KT / 4u), ch = i % (KT / 4u);
                        const uint32_t gc = col_base + col;
                        pd_bf16m_cpa16(sb + (size_t)buf * BN * BRS + col * BRS
                                           + ch * 4u,
                                       X + (size_t)gc * K + k0 + ch * 4u,
                                       gc < N);
                    }
                }
            }
            pd_bf16m_cpa_commit();
        };

        // BREG B path: the tc kernel's register-staged decoded-bf16 tile,
        // verbatim (same __float2bfloat16 per element, ldmatrix consumption
        // -> same fragment bits as the inline f32 pack). Dead code when
        // !BREG - the arrays fold away with the uncalled lambdas.
        float4 b_v0[BIT], b_v1[BIT];
        bool b_ok[BIT];
        auto b_load = [&](uint32_t k0) {
            #pragma unroll
            for (uint32_t it = 0; it < BIT; ++it) {
                const uint32_t i = tid + it * NTH;
                const uint32_t col = i / (KT / 8u), h8 = (i % (KT / 8u)) * 8u;
                const bool ok = i < BN * (KT / 8u) && (col_base + col) < N;
                b_ok[it] = ok;
                if (ok) {
                    const float* src =
                        X + (size_t)(col_base + col) * K + k0 + h8;
                    b_v0[it] = *reinterpret_cast<const float4*>(src);
                    b_v1[it] = *reinterpret_cast<const float4*>(src + 4);
                }
            }
        };
        auto b_store = [&](uint32_t buf) {
            #pragma unroll
            for (uint32_t it = 0; it < BIT; ++it) {
                const uint32_t i = tid + it * NTH;
                if (i >= BN * (KT / 8u)) continue;
                const uint32_t col = i / (KT / 8u), h8 = (i % (KT / 8u)) * 8u;
                __nv_bfloat16* dst =
                    &sbh[(size_t)buf * BN * BKP + col * BKP + h8];
                if (b_ok[it]) {
                    const float4 v0 = b_v0[it], v1 = b_v1[it];
                    __nv_bfloat16 tmpb[8] = {
                        __float2bfloat16(v0.x), __float2bfloat16(v0.y),
                        __float2bfloat16(v0.z), __float2bfloat16(v0.w),
                        __float2bfloat16(v1.x), __float2bfloat16(v1.y),
                        __float2bfloat16(v1.z), __float2bfloat16(v1.w)};
                    *reinterpret_cast<int4*>(dst) =
                        *reinterpret_cast<const int4*>(tmpb);
                } else {
                    #pragma unroll
                    for (uint32_t e = 0; e < 8u; ++e)
                        dst[e] = __float2bfloat16(0.0f);
                }
            }
        };

        auto compute = [&](uint32_t buf, float acc[RG][CG][4]) {
            const uint8_t* const Ar = sa + buf * ABYT;
            const uint8_t* const Sr = ss + buf * SBYT;
            const float* const Br = sb + (size_t)buf * BN * BRS;
            // scale records load once per stage per fragment row pair (u64),
            // one byte peeled per k16 below - the per-sk byte-load form put
            // 6 narrow LDS ops on every fragment and pinned the kernel on
            // L1/TEX slots (70.8% L1 vs 50% DRAM, 4.12 cyc/inst).
            uint2 sv0[RG], sv8[RG];
            #pragma unroll
            for (uint32_t rg = 0; rg < RG; ++rg) {
                const uint32_t r0 = wr + rg * 16u + g;
                sv0[rg] = *reinterpret_cast<const uint2*>(Sr + r0 * SRS);
                sv8[rg] =
                    *reinterpret_cast<const uint2*>(Sr + (r0 + 8u) * SRS);
            }
            #pragma unroll
            for (uint32_t sk = 0; sk < NSUBK; ++sk) {
                const uint32_t ko = sk * 16u;
                uint32_t a[RG][4];
                #pragma unroll
                for (uint32_t rg = 0; rg < RG; ++rg) {
                    const uint32_t r0 = wr + rg * 16u + g, r8 = r0 + 8u;
                    const uint32_t se0 =
                        __byte_perm(sv0[rg].x, sv0[rg].y, sk) & 0xFFu;
                    const uint32_t se8 =
                        __byte_perm(sv8[rg].x, sv8[rg].y, sk) & 0xFFu;
                    const float s0 = (float)reinterpret_cast<
                        const __nv_fp8_e4m3&>(se0);
                    const float s8 = (float)reinterpret_cast<
                        const __nv_fp8_e4m3&>(se8);
                    // one u64 per row covers the k16 group; both fragment
                    // bytes (t and t+4) peel with a single dynamic prmt
                    const uint2 av0 = *reinterpret_cast<const uint2*>(
                        Ar + r0 * ARS + 8u * sk);
                    const uint2 av8 = *reinterpret_cast<const uint2*>(
                        Ar + r8 * ARS + 8u * sk);
                    const uint32_t psel = 0x40u + t * 0x11u;
                    const uint32_t p0 = __byte_perm(av0.x, av0.y, psel);
                    const uint32_t p8 = __byte_perm(av8.x, av8.y, psel);
                    a[rg][0] = pd_nv4tcp_dec2(p0 & 0xFFu, s0);
                    a[rg][1] = pd_nv4tcp_dec2(p8 & 0xFFu, s8);
                    a[rg][2] = pd_nv4tcp_dec2((p0 >> 8) & 0xFFu, s0);
                    a[rg][3] = pd_nv4tcp_dec2((p8 >> 8) & 0xFFu, s8);
                }
                uint32_t b[CG][2];
                if constexpr (BREG) {
                    const __nv_bfloat16* const Bh =
                        sbh + (size_t)buf * BN * BKP;
                    #pragma unroll
                    for (uint32_t cg = 0; cg < CG; ++cg)
                        pd_bf16m_ldm_x2(
                            &Bh[(wc + cg * 8u + l7) * BKP + ko + b_kof],
                            b[cg][0], b[cg][1]);
                } else {
                    #pragma unroll
                    for (uint32_t cg = 0; cg < CG; ++cg) {
                        const float* c = Br + (wc + cg * 8u + g) * BRS + ko;
                        const __nv_bfloat162 b0 =
                            __floats2bfloat162_rn(c[2u * t], c[2u * t + 1u]);
                        const __nv_bfloat162 b1 =
                            __floats2bfloat162_rn(c[8u + 2u * t],
                                                  c[9u + 2u * t]);
                        b[cg][0] = reinterpret_cast<const uint32_t&>(b0);
                        b[cg][1] = reinterpret_cast<const uint32_t&>(b1);
                    }
                }
                #pragma unroll
                for (uint32_t rg = 0; rg < RG; ++rg)
                    #pragma unroll
                    for (uint32_t cg = 0; cg < CG; ++cg)
                        pd_bf16m_mma(acc[rg][cg], a[rg], b[cg]);
            }
        };

        float acc[RG][CG][4] = {};

        // tile-top barrier: every warp is out of the previous tile's compute
        // before the prologue restages those buffers (the step-level barrier
        // below only orders within a tile).
        __syncthreads();
        #pragma unroll
        for (uint32_t s = 0; s + 1u < ST; ++s) {
            if (s < nks) {
                stage((k_lo + s) * KT, s);
                if constexpr (BREG) {
                    b_load((k_lo + s) * KT);
                    b_store(s);
                }
            } else pd_bf16m_cpa_commit();  // empty group keeps counting uniform
        }

        // per step: wait until stage ks arrived (ST-2 newer groups may still
        // fly), barrier, issue stage ks+ST-1 into the buffer computed at step
        // ks-1 (the barrier just ordered that WAR), then compute. Tail steps
        // issue empty commit groups so wait_group<ST-2> keeps meaning "stage
        // ks is home" all the way to ks = nk-1 - without them the last ST-2
        // steps would compute a stage the wait no longer covers.
        uint32_t p = 0;
        for (uint32_t ks = 0; ks < nks; ++ks) {
            pd_bf16m_cpa_waitN<(int)ST - 2>();
            __syncthreads();
            const uint32_t pre = ks + ST - 1u;
            if (pre < nks) {
                stage((k_lo + pre) * KT, (p + ST - 1u) % ST);
                if constexpr (BREG) b_load((k_lo + pre) * KT);
            } else pd_bf16m_cpa_commit();
            // PF: pull this tile's weight rows and scale records PF stages
            // past the ring into L2 - fire-and-forget, so the DRAM queue
            // stays fed across ring turns (the f4tn lesson).
            if constexpr (PF > 0u && !REPK) {
                const uint32_t pk = pre + PF;
                if (pk < nks && tid < BM && row_base + tid < M) {
                    const size_t r = row_base + tid;
                    const uint32_t k0 = (k_lo + pk) * KT;
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(
                        data + r * (K >> 1) + (k0 >> 1)));
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(
                        scale + r * (K >> 4) + (k0 >> 4)));
                }
            }
            compute(p, acc);
            // BREG: land the B regs after compute so the loads fly under the
            // mma work - tc's stage_store placement, B slice only
            if constexpr (BREG)
                if (pre < nks) b_store((p + ST - 1u) % ST);
            p = (p + 1u) % ST;
        }

        // epilogue: the tc kernel's VERBATIM order (acc*scale2, then bias
        // only when one exists - the lattice bit-exactness contract).
        // SPLIT writes the RAW slice partial instead; pd_nvf4_sk_reduce_kernel
        // owns scale2+bias once, in the same order, after the fold.
        #pragma unroll
        for (uint32_t rg = 0; rg < RG; ++rg) {
            const uint32_t r0 = row_base + wr + rg * 16u + g;
            const uint32_t r8 = r0 + 8u;
            const float b0 = (hb && r0 < M) ? bias[r0] : 0.0f;
            const float b8 = (hb && r8 < M) ? bias[r8] : 0.0f;
            #pragma unroll
            for (uint32_t cg = 0; cg < CG; ++cg) {
                const uint32_t c0 = col_base + wc + cg * 8u + 2u * t;
                const uint32_t c1 = c0 + 1u;
                #pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) {
                    const uint32_t r = (e < 2u) ? r0 : r8;
                    const uint32_t c = (e & 1u) ? c1 : c0;
                    if (r < M && c < N) {
                        if constexpr (SPLIT) {
                            Y[(size_t)blockIdx.y * N * M + (size_t)c * M + r] =
                                acc[rg][cg][e];
                        } else {
                            float v = acc[rg][cg][e] * scale2;
                            if (hb) v += (e < 2u) ? b0 : b8;
                            Y[(size_t)c * M + r] = v;
                        }
                    }
                }
            }
        }
    }
#else
    (void)data; (void)scale; (void)bias; (void)X; (void)Y; (void)scale2;
    (void)K; (void)M; (void)N;
#endif
}

#ifdef PD_BS_HOST
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG, bool BREG = false, uint32_t MINB = 1u,
          bool REPK = false, uint32_t PF = 0u>
static int pd_nvf4_tcp_cfg(const uint8_t* data, const uint8_t* scale,
                           const float* bias, const float* x, float* y,
                           float scale2, uint32_t in_dim, uint32_t out_dim,
                           uint32_t batch, cudaStream_t st) {
    constexpr uint32_t smem =
        ST * (BM * (KT / 2u + 16u) + BM * (KT / 16u)
              + (BREG ? BN * (KT + 8u) * 2u : BN * (KT + 4u) * 4u));
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(
            pd_nvf4_gemm_tcp_kernel<BM, BN, NW, ST, KT, RG, CG, BREG, MINB,
                                    REPK, false, PF>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 128;
    }
    const uint32_t total =
        ((out_dim + BM - 1u) / BM) * ((batch + BN - 1u) / BN);
    const uint32_t cap = (uint32_t)nsm * MINB;
    const uint32_t grid = total < cap ? total : cap;
    pd_nvf4_gemm_tcp_kernel<BM, BN, NW, ST, KT, RG, CG, BREG, MINB, REPK, false,
                            PF>
        <<<grid, NW * 32u, smem, st>>>(data, scale, bias, x, y, scale2,
                                       in_dim, out_dim, batch);
    return pd_launch_status();
}

// Pack-owned partial-sum scratch for the split-K arm, keyed by STREAM so two
// concurrent lanes can never fold into each other's partials.
//
// Two hard constraints, both learned the expensive way (qwen3.8
// c32 fell 700 -> 17.9 tok/s on the first cut of this):
//  1. The decode tick is CUDA-GRAPH CAPTURED. cudaMalloc inside a capture is
//     illegal and takes the whole capture down with it, so the buffer is
//     never allocated while `st` is capturing - the caller falls back to the
//     unsplit arm for that pass instead.
//  2. qwen35/batch.rs:563 - "the captured decode graphs bake scratch
//     ADDRESSES". So the buffer is allocated once at a size that covers the
//     whole decode band and is never freed or grown: freeing it after a
//     graph baked the pointer is a use-after-free on replay. A request that
//     exceeds what we already hold returns null (unsplit arm), it does not
//     reallocate.
// The buffer is small (sk 8 x 64 rows x out_dim f32; 35.7 MB at the widest
// FFN plane) and the pack outlives every consumer.
static float* pd_nvf4_sk_scratch(size_t nfloats, size_t reserve,
                                 cudaStream_t st) {
    struct Slot { cudaStream_t st; float* p; size_t n; };
    PD_DEV_STATIC_ARR(Slot, slots, 8);
    PD_DEV_STATIC(int, used, 0);
    for (int i = 0; i < used; ++i) {
        if (slots[i].st != st) continue;
        return slots[i].n >= nfloats ? slots[i].p : nullptr;  // never regrow
    }
    if (used >= 8) return nullptr;
    // allocation is only ever legal outside a capture
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess ||
        cs != cudaStreamCaptureStatusNone)
        return nullptr;
    // the reserve covers every plane the split arm can elect (fewer than 64
    // tiles: out_dim < 8192 rows at batch <= 32), whichever asks first - a
    // first caller's narrow plane must not size the buffer the wider planes
    // of the same tick then cannot use
    const size_t floor = (size_t)8u * 64u * 8192u;
    const size_t res = reserve > floor ? reserve : floor;
    const size_t want = res > nfloats ? res : nfloats;
    float* p = nullptr;
    if (cudaMalloc(&p, want * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    slots[used] = Slot{st, p, want};
    ++used;
    return p;
}

// Split-K twin: grid.y slices the K walk into `sk` ranges writing raw
// partials into `part` (>= sk * batch * out_dim floats), then one
// elementwise reduce folds them with the epilogue (scale2 + bias), in fixed
// slice order. For the decode-band FFN grids the unsplit persistent loop
// starves the machine - `down` (out 5120 => 40 tiles) leaves 108 of 148 SMs
// idle while each CTA walks all K=17408.
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG, bool BREG = false, uint32_t MINB = 1u,
          bool REPK = false, uint32_t PF = 0u>
static int pd_nvf4_tcp_sk_cfg(const uint8_t* data, const uint8_t* scale,
                              const float* bias, const float* x, float* part,
                              float* y, float scale2, uint32_t in_dim,
                              uint32_t out_dim, uint32_t batch, uint32_t sk,
                              cudaStream_t st) {
    constexpr uint32_t smem =
        ST * (BM * (KT / 2u + 16u) + BM * (KT / 16u)
              + (BREG ? BN * (KT + 8u) * 2u : BN * (KT + 4u) * 4u));
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(
            pd_nvf4_gemm_tcp_kernel<BM, BN, NW, ST, KT, RG, CG, BREG, MINB,
                                    REPK, true, PF>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 128;
    }
    if (sk < 2u || in_dim / KT < sk) return cudaErrorInvalidValue;
    const uint32_t total =
        ((out_dim + BM - 1u) / BM) * ((batch + BN - 1u) / BN);
    // the per-slice cap is the whole-die cap divided by the slice count:
    // grid.x * sk CTAs are resident at once
    const uint32_t cap = (uint32_t)nsm * MINB;
    const uint32_t gx = total < cap ? total : cap;
    dim3 grid(gx, sk);
    pd_nvf4_gemm_tcp_kernel<BM, BN, NW, ST, KT, RG, CG, BREG, MINB, REPK, true, PF>
        <<<grid, NW * 32u, smem, st>>>(data, scale, bias, x, part, scale2,
                                       in_dim, out_dim, batch);
    const int rc = pd_launch_status();
    if (rc != 0) return rc;
    const uint32_t n = batch * out_dim;
    pd_nvf4_sk_reduce_kernel<<<(n + 255u) / 256u, 256u, 0, st>>>(
        part, bias, y, scale2, n, out_dim, sk);
    return pd_launch_status();
}
#endif

// Tensor-core NVFP4 GEMM entry (the batched lm_head class). The Rust route
// elects this over the scalar lane for wide planes at batch >= 2 - the
// probe has tc at 253-291 us vs mr's 577 (b8) / 1155 (b32) at the vocab
// shape, while batch 1 keeps the per-row exact-f32 gemv (138 us at 91% of
// roof; this kernel's barrier-paced ring only reaches ~50% at b1). K%16 is
// a hard gate (the u64 nibble loads and B float4 loads both need it; every
// served NVFP4 plane has K%32==0).
PD_EXPORT
int pd_nvf4_gemm_tc(const void* data, const void* scale, const void* bias,
                    const void* x, void* y, float scale2, uint32_t in_dim,
                    uint32_t out_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 15u) != 0) return cudaErrorInvalidValue;
    // Persistent raw-ring arm first (the lm_head rung): K % 128
    // is its full-stage contract (every served NVFP4 plane satisfies it -
    // the lm_head K = 2688 = 21*128). Kill: PADDOCK_NO_NVF4_TCP.
    static const bool tcp_off = pd_env("PADDOCK_NO_NVF4_TCP") != nullptr;
    if (!tcp_off && (in_dim & 127u) == 0u) {
        // Wide batches (a speculative verify round at width: 8 slots x 16
        // rows): the 32-column tile decodes every weight panel once per 32
        // batch columns, so at 128 rows the walk is dequant-bound at ~10
        // TFLOPS. The 64-column tile halves the decodes; same warp layout
        // stacked on the weight rows and the same K walk per output, so the
        // sums are the 32-column tile's bit for bit. ST=2 keeps the f32 B
        // ring inside the shared-memory cap. Only where the wider tile still
        // fills the die (GB10, 64 rows: the 202048-row lm_head 9.75 -> 4.88
        // ms; a 4096- or 6656-row plane loses its CTAs instead - o 143 ->
        // 160 us). From 33 rows: one 64-column pass where the 32-column
        // tile makes two (a draft round's head over 3-4 blocks). Kill:
        // PADDOCK_NO_NVF4_TCP64.
        static const bool w64_off = pd_env("PADDOCK_NO_NVF4_TCP64") != nullptr;
        if (!w64_off && batch > 32u && out_dim >= 16384u)
            return pd_nvf4_tcp_cfg<128u, 64u, 8u, 2u, 128u, 1u, 8u>(
                (const uint8_t*)data, (const uint8_t*)scale,
                (const float*)bias, (const float*)x, (float*)y, scale2,
                in_dim, out_dim, batch, (cudaStream_t)stream);
        // Split-K for the machine-starved grids. This kernel was
        // tuned at the lm_head shape (out 131072 => 1024 row-tiles, K 2688);
        // the qwen3.8 FFN `down` plane is its inverse - out 5120 => 40 tiles
        // on 148 SMs with K 17408, so the persistent loop leaves 108 SMs idle
        // for the whole walk. Measured at the live shapes, b32:
        //   down   239.5 us -> sk8  90.0 us  (2.66x)      [40 tiles]
        //   gate   73.8 us  -> sk8  71.8 us  (flat)       [136 tiles]
        // so the split is elected only on the starved grids, where it is a
        // pure parallelism fix. Above ~64 tiles the die is already full and
        // the extra partial-plane write/read is a wash-to-loss.
        // Numerics: the split REGROUPS the f32 accumulate (fixed slice order,
        // deterministic run to run, but not bit-identical to the unsplit
        // walk - probe max rel 1.3e-3 on adversarial random planes). It is
        // therefore off the lm_head/nemotron lattice-gate path and on by
        // default only for the FFN decode grids.
        //
        // (Muse Glimmer 1.5's DFlash lane elects it at attach: its verify
        // rounds' attention planes are starved grids at 16-64 rows; the
        // reserve below no longer depends on which plane asks first.)
        // OPT-IN (PADDOCK_NVF4_TCPSK=1), not default-on, and deliberately so:
        // the partial buffer has to be alive and at a STABLE address before
        // the decode graph captures (qwen35/batch.rs:563 bakes scratch
        // addresses), which a pack-owned lazy allocation cannot guarantee on
        // the capture stream - it can only allocate on a pass that runs
        // eagerly. Banking this arm by default needs the buffer plumbed from
        // the caller the way `part` already is for pd_nvf4_gemm_f4s. Until
        // then the knob exists for measurement, and the shipped path is the
        // unsplit walk. Measured worth: `down` 239.5 -> 90.0 us at b32
        // (2.66x), ~1.36x on the whole tick.
        static const bool sk_off = pd_env("PADDOCK_NVF4_TCPSK") == nullptr;
        const uint32_t tiles = ((out_dim + 127u) / 128u) * ((batch + 31u) / 32u);
        const uint32_t sk = 8u;
        float* part = nullptr;
        if (!sk_off && tiles < 64u && in_dim / 128u >= sk)
            part = pd_nvf4_sk_scratch((size_t)sk * batch * out_dim,
                                      (size_t)sk * 64u * out_dim,
                                      (cudaStream_t)stream);
        // PF: verify widths (<= 32 rows) prefetch the weight stream two
        // stages past the ring. Kill: PADDOCK_NO_NVF4_TCP_PF.
        static const bool pf_off = pd_env("PADDOCK_NO_NVF4_TCP_PF") != nullptr;
        const bool pf = !pf_off && batch <= 32u;
        if (part && pf)
            return pd_nvf4_tcp_sk_cfg<128u, 32u, 8u, 3u, 128u, 1u, 4u, false, 1u,
                                      false, 2u>(
                (const uint8_t*)data, (const uint8_t*)scale,
                (const float*)bias, (const float*)x, part, (float*)y, scale2,
                in_dim, out_dim, batch, sk, (cudaStream_t)stream);
        if (part)
            return pd_nvf4_tcp_sk_cfg<128u, 32u, 8u, 3u, 128u, 1u, 4u>(
                (const uint8_t*)data, (const uint8_t*)scale,
                (const float*)bias, (const float*)x, part, (float*)y, scale2,
                in_dim, out_dim, batch, sk, (cudaStream_t)stream);
        if (pf)
            return pd_nvf4_tcp_cfg<128u, 32u, 8u, 3u, 128u, 1u, 4u, false, 1u,
                                   false, 2u>(
                (const uint8_t*)data, (const uint8_t*)scale,
                (const float*)bias, (const float*)x, (float*)y, scale2,
                in_dim, out_dim, batch, (cudaStream_t)stream);
        return pd_nvf4_tcp_cfg<128u, 32u, 8u, 3u, 128u, 1u, 4u>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
            (const float*)x, (float*)y, scale2, in_dim, out_dim, batch,
            (cudaStream_t)stream);
    }
    // election measured at the lm_head shape (131072 x
    // 2688 b32): tcC = ST=2/KT=128 299.5 us vs tcA (ST=2/KT=64, 2 CTA/SM)
    // 395.6, tcB (ST=3/KT=64) 413.2, tcD (BM=64, 3 CTA/SM) 405.9 - the
    // barrier count (21 vs 42) beats the extra CTA residency; the scalar
    // b2 arm above does 1155 on the same plane.
    return pd_nvf4_tc_cfg<128u, 32u, 8u, 2u, 128u, 2u, 2u>(
        (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
        (const float*)x, (float*)y, scale2, in_dim, out_dim, batch,
        (cudaStream_t)stream);
#endif
}

// ---- tile-major (TM) plane twins (lm_head repack rung) --------
// The loader repacks a plane to [row_tile 128][k_stage KT=128][row] with
// weights (64 B/row/stage) and e4m3 scale records (8 B/row/stage) each
// contiguous per (tile, stage) block, out_dim padded to 128 rows and
// zero-filled (a pad row decodes 0 * scale-byte-0 = 0, and every consumer
// guards its stores at out_dim). That turns the tcp stage's 128 x 64 B
// strided pulls into one sequential 10.25 KB block per (tile, stage) -
// probe: tcpC 225 -> tcpR 205 us b32 / 180 us b8, +9-12%. These entries are
// the same kernels reading that layout; each is bit-exact vs its row-major
// twin (shared dot walk / mma chain - only the weight+scale addressing
// moves). in_dim % 128 == 0 is the layout's contract, checked here so a
// mis-elected upload fails loudly instead of walking garbage.

PD_EXPORT
int pd_nvf4_gemv_batch_tm(const void* data, const void* scale,
                          const void* bias, const void* x, void* y,
                          float scale2, uint32_t in_dim, uint32_t out_dim,
                          uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 127u) != 0) return cudaErrorInvalidValue;
    const uint32_t rows_per_cta = 8u;
    dim3 grid((out_dim + rows_per_cta - 1u) / rows_per_cta, batch);
    pd_nvf4_gemv_batch_kernel<true><<<grid, rows_per_cta * 32u, 0,
                                      (cudaStream_t)stream>>>(
        (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
        (const float*)x, (float*)y, scale2, in_dim, out_dim);
    return pd_launch_status();
#endif
}

PD_EXPORT
int pd_nvf4_gemm_mr_tm(const void* data, const void* scale, const void* bias,
                       const void* x, void* y, float scale2, uint32_t in_dim,
                       uint32_t out_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 127u) != 0) return cudaErrorInvalidValue;
    // same election as pd_nvf4_gemm_mr - the arms differ only in layout
    return pd_nvf4_mr_launch<true, false>(data, scale, bias, x, y, scale2,
                                          in_dim, out_dim, batch,
                                          (cudaStream_t)stream);
#endif
}

#ifdef PD_BS_HOST
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG, bool BONCE, uint32_t MINB,
          bool FRAG = false, uint32_t PF = 0u, bool X16 = false>
static int pd_nvf4_tcv_cfg(const uint8_t* data, const uint8_t* scale,
                           const float* bias, const float* x, float* y,
                           float scale2, uint32_t in_dim, uint32_t out_dim,
                           uint32_t batch, cudaStream_t st) {
    constexpr uint32_t smem =
        ST * ((FRAG ? BM * (KT / 2u) : BM * (KT / 2u + 16u))
              + BM * (KT / 16u))
        + (BONCE ? (X16 ? ST : 2u) * BN * (KT + 8u) * 2u
                 : ST * BN * (KT + 4u) * 4u);
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(
            pd_nvf4_gemm_tcv_kernel<BM, BN, NW, ST, KT, RG, CG, BONCE, MINB,
                                    FRAG, false, PF, X16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 128;
    }
    const uint32_t total =
        ((out_dim + BM - 1u) / BM) * ((batch + BN - 1u) / BN);
    const uint32_t cap = (uint32_t)nsm * MINB;
    const uint32_t grid = total < cap ? total : cap;
    pd_nvf4_gemm_tcv_kernel<BM, BN, NW, ST, KT, RG, CG, BONCE, MINB, FRAG,
                            false, PF, X16>
        <<<grid, NW * 32u, smem, st>>>(data, scale, bias, x, y, scale2,
                                       in_dim, out_dim, batch);
    return pd_launch_status();
}

// The fragment-plane tcv arm split over K for the starved grids (a verify
// round's narrow planes: Muse Glimmer 1.5's k / v are 2 tiles, q 32 on 48
// SMs): `sk` slices on grid.y writing raw partials into `part`, then the
// tcp split's reduce folds them in fixed order.
template <uint32_t BN, uint32_t CG, uint32_t MINB, uint32_t PF, bool X16 = false>
static int pd_nvf4_tcvf_sk_cfg(const uint8_t* data, const uint8_t* scale,
                               const float* bias, const float* x, float* part,
                               float* y, float scale2, uint32_t in_dim,
                               uint32_t out_dim, uint32_t batch, uint32_t sk,
                               cudaStream_t st) {
    constexpr uint32_t BM = 128u, NW = 8u, ST = 2u, KT = 128u;
    constexpr uint32_t smem =
        ST * (BM * (KT / 2u) + BM * (KT / 16u)) + (X16 ? ST : 2u) * BN * (KT + 8u) * 2u;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(
            pd_nvf4_gemm_tcv_kernel<BM, BN, NW, ST, KT, 1u, CG, true, MINB,
                                    true, true, PF, X16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 128;
    }
    const uint32_t total = ((out_dim + BM - 1u) / BM) * ((batch + BN - 1u) / BN);
    const uint32_t cap = (uint32_t)nsm * MINB;
    dim3 grid(total < cap ? total : cap, sk);
    pd_nvf4_gemm_tcv_kernel<BM, BN, NW, ST, KT, 1u, CG, true, MINB, true, true,
                            PF, X16>
        <<<grid, NW * 32u, smem, st>>>(data, scale, bias, x, part, scale2,
                                       in_dim, out_dim, batch);
    const int rc = pd_launch_status();
    if (rc != 0) return rc;
    const uint32_t n = batch * out_dim;
    pd_nvf4_sk_reduce_kernel<<<(n + 255u) / 256u, 256u, 0, st>>>(
        part, bias, y, scale2, n, out_dim, sk);
    return pd_launch_status();
}

// The fragment-plane W4A16 tile at every width: the tcv arm (v2 bf16-table
// decode, B converted to bf16 once per stage) prefetching two stages past
// the ring, split over K wherever the grid would leave SMs idle. The unsplit sums are the tc
// family's bit for bit (one K walk per output); the split is the tcp
// split's class. Kill for the split: PADDOCK_NO_NVF4_TCVF_SK. X16: `x` is
// the caller's bf16 copy of the activations (slot 1107), every arm the same.
// the weights-as-B tile over bf16 activations (moe/nvf4_tcw.cuh): -1 = not taken
// (o16: land bf16 - slot 1115)
static int pd_nvf4_tcw(const uint8_t*, const uint8_t*, const float*, const void*, float*, float,
                       uint32_t, uint32_t, uint32_t, cudaStream_t, uint32_t o16 = 0u);

template <bool X16>
static int pd_nvf4_tcvf(const uint8_t* data, const uint8_t* scale,
                        const float* bias, const float* x, float* y,
                        float scale2, uint32_t in_dim, uint32_t out_dim,
                        uint32_t batch, cudaStream_t st) {
    if constexpr (X16) {
        const int rc = pd_nvf4_tcw(data, scale, bias, x, y, scale2, in_dim, out_dim, batch, st);
        if (rc >= 0) return rc;
    }
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (nsm <= 0) nsm = 128;
    }
    static const bool sk_off = pd_env("PADDOCK_NO_NVF4_TCVF_SK") != nullptr;
    const uint32_t mt = (out_dim + 127u) / 128u, nkc = in_dim / 128u;
    // slices that fill `slots` CTA seats, at least 2 stages a slice
    auto split = [&](uint32_t tiles, uint32_t slots) -> uint32_t {
        if (sk_off || tiles >= slots) return 0u;
        uint32_t sk = slots / (tiles ? tiles : 1u);
        sk = sk > 16u ? 16u : sk;
        if (sk > nkc / 2u) sk = nkc / 2u;
        return sk >= 2u ? sk : 0u;
    };
    auto part_for = [&](uint32_t sk) {
        return pd_nvf4_sk_scratch((size_t)sk * batch * out_dim,
                                  (size_t)8u * 64u * out_dim, st);
    };
    // Wider tiles (one decode per 64 / 128 batch columns, 1 CTA a SM) only
    // where the plane has tiles to spare - the 202048-row head; a 4096- or
    // 6656-row plane at one CTA a SM starves (GB10, q at 64 rows 113 ->
    // 136 us). Everything else rides 32 columns at 2 CTAs a SM, split over
    // K until both seats are full.
    if (batch > 32u && mt >= 2u * (uint32_t)nsm) {
        if (batch <= 64u)
            return pd_nvf4_tcv_cfg<128u, 64u, 8u, 2u, 128u, 1u, 8u, true, 1u,
                                   true, 2u, X16>(data, scale, bias, x, y, scale2,
                                                  in_dim, out_dim, batch, st);
        return pd_nvf4_tcv_cfg<128u, 128u, 8u, 2u, 128u, 1u, 16u, true, 1u, true,
                               2u, X16>(data, scale, bias, x, y, scale2, in_dim,
                                        out_dim, batch, st);
    }
    // bf16 activations past 32 rows: the 64 / 128-column arms on the
    // narrower planes too, split over K to one CTA a SM - one weight decode
    // per 64 / 128 columns (GB10, Muse's q 4096 x 6656, cold: 64 rows 101.6
    // -> 80.6 us on 64 columns, 128 rows 149.9 -> 136.4 on 128; o neutral).
    // Kill: PADDOCK_NO_NVF4_TCVF_WIDE.
    if constexpr (X16) {
        static const bool wide = pd_env("PADDOCK_NO_NVF4_TCVF_WIDE") == nullptr;
        if (batch > 32u && wide) {
            if (batch <= 64u) {
                const uint32_t s6 = split(mt * ((batch + 63u) / 64u), (uint32_t)nsm);
                if (s6)
                    if (float* part = part_for(s6))
                        return pd_nvf4_tcvf_sk_cfg<64u, 8u, 1u, 2u, X16>(
                            data, scale, bias, x, part, y, scale2, in_dim, out_dim, batch, s6, st);
                return pd_nvf4_tcv_cfg<128u, 64u, 8u, 2u, 128u, 1u, 8u, true, 1u, true, 2u, X16>(
                    data, scale, bias, x, y, scale2, in_dim, out_dim, batch, st);
            }
            const uint32_t s12 = split(mt * ((batch + 127u) / 128u), (uint32_t)nsm);
            if (s12)
                if (float* part = part_for(s12))
                    return pd_nvf4_tcvf_sk_cfg<128u, 16u, 1u, 2u, X16>(
                        data, scale, bias, x, part, y, scale2, in_dim, out_dim, batch, s12, st);
            return pd_nvf4_tcv_cfg<128u, 128u, 8u, 2u, 128u, 1u, 16u, true, 1u, true, 2u, X16>(
                data, scale, bias, x, y, scale2, in_dim, out_dim, batch, st);
        }
    }
    const uint32_t sk = split(mt * ((batch + 31u) / 32u), 2u * (uint32_t)nsm);
    if (sk)
        if (float* part = part_for(sk))
            return pd_nvf4_tcvf_sk_cfg<32u, 4u, 2u, 2u, X16>(data, scale, bias, x,
                                                            part, y, scale2, in_dim,
                                                            out_dim, batch, sk, st);
    return pd_nvf4_tcv_cfg<128u, 32u, 8u, 2u, 128u, 1u, 4u, true, 2u, true, 2u, X16>(
        data, scale, bias, x, y, scale2, in_dim, out_dim, batch, st);
}
#endif

// The tc entry's TM twin. Election (the fragment-order rung):
// the tcv arm - v2 bf16-table decode (pd_nv4tcv_dec2, bit-identical
// fragments) + B converted once per stage into a shared bf16 tile read via
// ldmatrix (kills the 8x per-warp B re-read that owned 73% of tcp's L1
// wavefronts) - at ST=2 the stage shrinks to 39.9 KB and two CTAs fit per
// SM: probe 205.3 (tcp-REPK) -> 167.0 us b32 / 151.3 b8, bit-exact vs the
// whole tc family. Kill PADDOCK_NO_NVF4_TCV pins the tcp REPK arm for an
// A/B leg on the same plane layout. There is no row-major fallback here
// (the TM lane's own switch is the Rust-side PADDOCK_NO_NVF4_TM, which
// keeps the plane row-major so every row-major election stays reachable).
PD_EXPORT
int pd_nvf4_gemm_tc_tm(const void* data, const void* scale, const void* bias,
                       const void* x, void* y, float scale2, uint32_t in_dim,
                       uint32_t out_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 127u) != 0) return cudaErrorInvalidValue;
    static const bool tcv_off = pd_env("PADDOCK_NO_NVF4_TCV") != nullptr;
    if (!tcv_off)
        return pd_nvf4_tcv_cfg<128u, 32u, 8u, 2u, 128u, 1u, 4u, true, 2u>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
            (const float*)x, (float*)y, scale2, in_dim, out_dim, batch,
            (cudaStream_t)stream);
    return pd_nvf4_tcp_cfg<128u, 32u, 8u, 3u, 128u, 1u, 4u, false, 1u, true>(
        (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
        (const float*)x, (float*)y, scale2, in_dim, out_dim, batch,
        (cudaStream_t)stream);
#endif
}

// ---- FRAGMENT-layout (TF) plane twins (fragment rung) ----------
// The loader permutes each tile-major 8 KB (tile, stage) block to
// [w:8][k16:8][g:8][u32 t0..t3] - u32 (w,sk,g,t) holds lane (g,t)'s a0..a3
// mma fragment bytes - while scales keep the tile-major [row][8B] order.
// The tc arm reads one conflict-free LDS.32 per (sk, rg) with flat 8 KB
// stages (probe: tcvC 167.0 -> tcvF 159.2 us b32, tcvF8 144.2 b8 = marlin
// parity on the kernel); the gemv/mr twins re-address the same bytes and
// stay bit-exact per class.

PD_EXPORT
int pd_nvf4_gemm_mr_tf(const void* data, const void* scale, const void* bias,
                       const void* x, void* y, float scale2, uint32_t in_dim,
                       uint32_t out_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 127u) != 0) return cudaErrorInvalidValue;
    // same election as pd_nvf4_gemm_mr - the arms differ only in layout
    return pd_nvf4_mr_launch<false, true>(data, scale, bias, x, y, scale2,
                                          in_dim, out_dim, batch,
                                          (cudaStream_t)stream);
#endif
}

// The tc entry over a fragment plane: the tcv arm's FRAG instantiation at
// the probe-elected <ST=2, 2 CTA/SM, BONCE> config. No sub-switch here -
// the TF lane's A/B switch is the Rust-side PADDOCK_NO_NVF4_TF, which
// falls back to the tiled upload and its whole election tree.
PD_EXPORT
int pd_nvf4_gemm_tc_tf(const void* data, const void* scale, const void* bias,
                       const void* x, void* y, float scale2, uint32_t in_dim,
                       uint32_t out_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 127u) != 0) return cudaErrorInvalidValue;
    // pd_nvf4_tcvf: the widths and splits a verify round needs (2026-12-21,
    // Muse Glimmer 1.5's fragment planes); PADDOCK_NO_NVF4_TCVF pins the
    // single 32-column arm the Nemotron rung elected.
    static const bool tcvf_off = pd_env("PADDOCK_NO_NVF4_TCVF") != nullptr;
    if (!tcvf_off)
        return pd_nvf4_tcvf<false>((const uint8_t*)data, (const uint8_t*)scale,
                            (const float*)bias, (const float*)x, (float*)y,
                            scale2, in_dim, out_dim, batch,
                            (cudaStream_t)stream);
    return pd_nvf4_tcv_cfg<128u, 32u, 8u, 2u, 128u, 1u, 4u, true, 2u, true>(
        (const uint8_t*)data, (const uint8_t*)scale, (const float*)bias,
        (const float*)x, (float*)y, scale2, in_dim, out_dim, batch,
        (cudaStream_t)stream);
#endif
}

// Slot 1107: pd_nvf4_gemm_tc_tf over activations the caller already holds
// in bf16 ([batch, in_dim], the same __float2bfloat16 the f32 entry applies
// in its stage) - the tile streams them by cp.async in its ring instead of
// converting f32 out of L2 every K-stage. Bit-identical to slot pd_nvf4_
// gemm_tc_tf on the f32 rows they came from; the lane stages the copy once
// per input and every plane reading it shares it (q / k / v / gate).
PD_EXPORT
int pd_nvf4_gemm_tc_tf16(const void* data, const void* scale, const void* bias,
                         const void* x16, void* y, float scale2, uint32_t in_dim,
                         uint32_t out_dim, uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)bias; (void)x16; (void)y; (void)scale2;
    (void)in_dim; (void)out_dim; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (out_dim == 0 || batch == 0) return 0;
    if ((in_dim & 127u) != 0) return cudaErrorInvalidValue;
    return pd_nvf4_tcvf<true>((const uint8_t*)data, (const uint8_t*)scale,
                              (const float*)bias, (const float*)x16, (float*)y,
                              scale2, in_dim, out_dim, batch, (cudaStream_t)stream);
#endif
}

// Token-batched expert up GEMV + fused squared-relu (nemotron experts carry
// no gate matrix - the activation is relu(up(x))^2, applied on the scaled
// value so the epilogue order matches the reference: scale2 first, then
// relu, then square). One warp per output row, 8 rows/CTA, one slot
// (= token x pick) per blockIdx.y. Serves the shared expert too: k=1 with
// idx pointing at a constant 0 over the 1-expert shared plane.
__global__ void pd_nvf4_moe_up_relu2_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ idx,
    const float* __restrict__ x, float* __restrict__ y, uint32_t in_dim,
    uint32_t ff, uint32_t k) {
#if PD_NV4_OK
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= ff) return;
    const uint32_t slot = blockIdx.y;
    const uint32_t e = idx[slot];
    const float* xrow = x + (size_t)(slot / k) * in_dim;
    const uint8_t* row = data + ((size_t)e * ff + r) * (in_dim >> 1);
    const uint8_t* srow = scale + ((size_t)e * ff + r) * (in_dim >> 4);
    float acc = 0.0f;
    // tail hoisted out of the walk (the pd_nvf4_gemv_kernel fix: an in-loop
    // per-lane break blocks load pipelining, -24% on the DRAM-cold sweep)
    const uint32_t full = in_dim & ~127u;
    #pragma unroll 4
    for (uint32_t k0 = 0; k0 < full; k0 += 128u)
        acc += pd_nvf4_dot4(row, srow, xrow, k0 + lane * 4u);
    if (full < in_dim) {
        const uint32_t el = full + lane * 4u;
        if (el < in_dim) acc += pd_nvf4_dot4(row, srow, xrow, el);
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) {
        const float v = fmaxf(acc * scale2[e], 0.0f);
        y[(size_t)slot * ff + r] = v * v;
    }
#else
    (void)data; (void)scale; (void)scale2; (void)idx; (void)x; (void)y;
    (void)in_dim; (void)ff; (void)k;
#endif
}

PD_EXPORT
int pd_nvf4_moe_up_relu2(const void* data, const void* scale,
                         const void* scale2, const void* idx, const void* x,
                         void* y, uint32_t in_dim, uint32_t ff, uint32_t k,
                         uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)idx; (void)x; (void)y;
    (void)in_dim; (void)ff; (void)k; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (ff == 0 || batch == 0 || k == 0) return 0;
    if ((in_dim & 31u) != 0) return cudaErrorInvalidValue;
    const uint32_t rows_per_cta = 8u;
    dim3 grid((ff + rows_per_cta - 1u) / rows_per_cta, batch * k);
    pd_nvf4_moe_up_relu2_kernel<<<grid, rows_per_cta * 32u, 0,
                                  (cudaStream_t)stream>>>(
        (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
        (const uint32_t*)idx, (const float*)x, (float*)y, in_dim, ff, k);
    return pd_launch_status();
#endif
}

// Token-batched expert GATE+up GEMV with a fused swiglu - the qwen4_exp
// (Qwen3.8-Flash-Next) MoE shape. Every existing NVFP4 expert consumer here is
// nemotron's `relu(up(x))^2`, which has no gate matrix; this family has both a
// gate and an up plane and needs `silu(gate(x)) * up(x)`.
//
// One warp per output row computes both dots so the token's x row is read once
// for the pair (it stays in L1 across the two weight streams). Same walk, same
// hoisted tail, same scale2-then-activation epilogue order as the relu2 twin -
// so a row of this kernel is the relu2 kernel's row arithmetic twice, and any
// numeric question about one answers the other.
// e2m1 value table. The nibble encoding is [sign][exp:2][mantissa:1] and every
// one of its 16 values is exactly representable in f32, so a lookup is
// BIT-IDENTICAL to the __byte_perm reconstruction below - same floats, same
// order, same FMAs. What it removes is the ~8 integer ops and 4 fp8->f32
// converts per 4 weights, which is what ncu says this kernel is spending its
// time on: 81% SM throughput against 2.33% DRAM.
__device__ __constant__ float pd_e2m1_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// LUT twin of pd_nvf4_dot4: `wb` holds four nibbles in its low 16 bits, nibble
// i weighting x[e+i] - the same mapping the byte_perm path builds.
__device__ __forceinline__ float pd_nvf4_dot4w_lut(uint32_t wb, uint32_t sb,
                                                   const float* __restrict__ x,
                                                   uint32_t e,
                                                   const float* __restrict__ lut) {
#if PD_NV4_OK
    const float s = (float)reinterpret_cast<const __nv_fp8_e4m3&>(sb);
    const float4 xv = *reinterpret_cast<const float4*>(x + e);
    return s * (lut[wb & 0xFu] * xv.x + lut[(wb >> 4) & 0xFu] * xv.y
              + lut[(wb >> 8) & 0xFu] * xv.z + lut[(wb >> 12) & 0xFu] * xv.w);
#else
    (void)wb; (void)sb; (void)x; (void)e; (void)lut;
    return 0.0f;
#endif
}

__device__ __forceinline__ float pd_nvf4_dot4_lut(const uint8_t* __restrict__ row,
                                                  const uint8_t* __restrict__ srow,
                                                  const float* __restrict__ x,
                                                  uint32_t e,
                                                  const float* __restrict__ lut) {
#if PD_NV4_OK
    const uint32_t wb = (uint32_t)*reinterpret_cast<const uint16_t*>(row + (e >> 1));
    return pd_nvf4_dot4w_lut(wb, (uint32_t)srow[e >> 4], x, e, lut);
#else
    (void)row; (void)srow; (void)x; (void)e; (void)lut;
    return 0.0f;
#endif
}

__global__ void pd_q4x_moe_gu_swiglu_lut_kernel(
    const uint8_t* __restrict__ gdata, const uint8_t* __restrict__ gscale,
    const float* __restrict__ gscale2, const uint8_t* __restrict__ udata,
    const uint8_t* __restrict__ uscale, const float* __restrict__ uscale2,
    const uint32_t* __restrict__ idx, const float* __restrict__ x,
    float* __restrict__ y, uint32_t in_dim, uint32_t ff, uint32_t k);

__global__ void pd_q4x_moe_gu_swiglu_kernel(
    const uint8_t* __restrict__ gdata, const uint8_t* __restrict__ gscale,
    const float* __restrict__ gscale2, const uint8_t* __restrict__ udata,
    const uint8_t* __restrict__ uscale, const float* __restrict__ uscale2,
    const uint32_t* __restrict__ idx, const float* __restrict__ x,
    float* __restrict__ y, uint32_t in_dim, uint32_t ff, uint32_t k) {
    PD_PDL_ARM();  // consumer-safe for early PDL launches (2026-08-31)
#if PD_NV4_OK
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= ff) return;
    const uint32_t slot = blockIdx.y;
    const uint32_t e = idx[slot];
    const float* xrow = x + (size_t)(slot / k) * in_dim;
    const size_t wo = ((size_t)e * ff + r) * (in_dim >> 1);
    const size_t so = ((size_t)e * ff + r) * (in_dim >> 4);
    const uint8_t* grow = gdata + wo;
    const uint8_t* gsrow = gscale + so;
    const uint8_t* urow = udata + wo;
    const uint8_t* usrow = uscale + so;
    float ga = 0.0f, ua = 0.0f;
    // dot16 walk (2026-08-31): the dot4 form issued a 16-bit weight load per
    // call and measured this kernel 10x off its bandwidth floor (23.7us for
    // 18.4MB at k=10/ff=640). dot16 loads a uint2 per 16 elements and shares
    // one scale byte - the _shx down variant's walk, applied to the hot pair.
    // f32 order moves to the per-16 class; battery-judged.
    #pragma unroll
    for (uint32_t k0 = 0; k0 < in_dim; k0 += 512u) {
        const uint32_t el = k0 + lane * 16u;
        if (el + 16u <= in_dim) {
            ga += pd_nvf4_dot16(grow, gsrow, xrow, el);
            ua += pd_nvf4_dot16(urow, usrow, xrow, el);
        }
    }
    for (uint32_t s = 16; s > 0; s >>= 1) {
        ga += __shfl_down_sync(0xffffffffu, ga, s);
        ua += __shfl_down_sync(0xffffffffu, ua, s);
    }
    if (lane == 0) {
        const float g = ga * gscale2[e];
        const float u = ua * uscale2[e];
        y[(size_t)slot * ff + r] = g * (1.0f / (1.0f + expf(-g))) * u;
    }
#else
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)idx; (void)x; (void)y; (void)in_dim; (void)ff; (void)k;
#endif
}

__global__ void pd_q4x_moe_gu_swiglu_lut_kernel(
    const uint8_t* __restrict__ gdata, const uint8_t* __restrict__ gscale,
    const float* __restrict__ gscale2, const uint8_t* __restrict__ udata,
    const uint8_t* __restrict__ uscale, const float* __restrict__ uscale2,
    const uint32_t* __restrict__ idx, const float* __restrict__ x,
    float* __restrict__ y, uint32_t in_dim, uint32_t ff, uint32_t k) {
#if PD_NV4_OK
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + warp;
    const uint32_t slot = blockIdx.y;
    const uint32_t e = idx[slot];
    const float* xrow = x + (size_t)(slot / k) * in_dim;
    const size_t wo = ((size_t)e * ff + r) * (in_dim >> 1);
    const size_t so = ((size_t)e * ff + r) * (in_dim >> 4);
    const uint8_t* grow = gdata + wo;
    const uint8_t* gsrow = gscale + so;
    const uint8_t* urow = udata + wo;
    const uint8_t* usrow = uscale + so;
    __shared__ float lut[16];
    if (threadIdx.x < 16u) lut[threadIdx.x] = pd_e2m1_lut[threadIdx.x];
    __syncthreads();
    if (r >= ff) return;
    float ga = 0.0f, ua = 0.0f;
    const uint32_t full = in_dim & ~127u;
    #pragma unroll 4
    for (uint32_t k0 = 0; k0 < full; k0 += 128u) {
        const uint32_t el = k0 + lane * 4u;
        ga += pd_nvf4_dot4_lut(grow, gsrow, xrow, el, lut);
        ua += pd_nvf4_dot4_lut(urow, usrow, xrow, el, lut);
    }
    if (full < in_dim) {
        const uint32_t el = full + lane * 4u;
        if (el < in_dim) {
            ga += pd_nvf4_dot4_lut(grow, gsrow, xrow, el, lut);
            ua += pd_nvf4_dot4_lut(urow, usrow, xrow, el, lut);
        }
    }
    for (uint32_t s = 16; s > 0; s >>= 1) {
        ga += __shfl_down_sync(0xffffffffu, ga, s);
        ua += __shfl_down_sync(0xffffffffu, ua, s);
    }
    if (lane == 0) {
        const float g = ga * gscale2[e];
        const float u = ua * uscale2[e];
        y[(size_t)slot * ff + r] = g * (1.0f / (1.0f + expf(-g))) * u;
    }
#else
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)idx; (void)x; (void)y; (void)in_dim; (void)ff; (void)k;
#endif
}

// One warp's row of the staged gate|up pair: pd_nvf4_dot16's partition on
// the staged row (codes + scales out of smem, x out of the lane-interleaved
// panel) and the warp reduce, which leaves the row's two sums in lane 0. Both
// staged kernels below run their rows through this one expression. It holds
// the walk alone: with the epilogue in it, and the staging of x shared too, the
// pair kernel compiled to other code, up to 3 % slower on GB10 and 10 % where
// every slot picks one expert.
template <uint32_t ST>
__device__ __forceinline__ void pd_q4x_gu_staged_row(const uint8_t* sg, const uint8_t* su,
                                                     const uint8_t* ssg, const uint8_t* ssu,
                                                     const float4* xs, uint32_t warp,
                                                     uint32_t lane, float& ga, float& ua) {
    ga = 0.0f;
    ua = 0.0f;
#if PD_NV4_OK
    constexpr uint32_t NIN = ST * 512u, CB = NIN / 2u, SB = NIN / 16u;
    const uint8_t* grow = sg + warp * CB;
    const uint8_t* urow = su + warp * CB;
    const uint8_t* gsrow = ssg + warp * SB;
    const uint8_t* usrow = ssu + warp * SB;
    #pragma unroll
    for (uint32_t s = 0; s < ST; ++s) {
        float xb[16];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float4 v = xs[(s * 4u + j) * 32u + lane];
            xb[4 * j] = v.x; xb[4 * j + 1] = v.y; xb[4 * j + 2] = v.z; xb[4 * j + 3] = v.w;
        }
        const uint32_t el = s * 512u + lane * 16u;
        // pd_nvf4_dot16 on the staged row, x out of the panel
        const uint2 gw = *reinterpret_cast<const uint2*>(grow + (el >> 1));
        const uint2 uw = *reinterpret_cast<const uint2*>(urow + (el >> 1));
        const uint32_t gsb = gsrow[el >> 4], usb = usrow[el >> 4];
        float a = pd_nvf4_dot4w(gw.x & 0xFFFFu, gsb, xb, 0u);
        a += pd_nvf4_dot4w(gw.x >> 16, gsb, xb, 4u);
        a += pd_nvf4_dot4w(gw.y & 0xFFFFu, gsb, xb, 8u);
        a += pd_nvf4_dot4w(gw.y >> 16, gsb, xb, 12u);
        ga += a;
        float b = pd_nvf4_dot4w(uw.x & 0xFFFFu, usb, xb, 0u);
        b += pd_nvf4_dot4w(uw.x >> 16, usb, xb, 4u);
        b += pd_nvf4_dot4w(uw.y & 0xFFFFu, usb, xb, 8u);
        b += pd_nvf4_dot4w(uw.y >> 16, usb, xb, 12u);
        ua += b;
    }
    for (uint32_t sh = 16; sh > 0; sh >>= 1) {
        ga += __shfl_down_sync(0xffffffffu, ga, sh);
        ua += __shfl_down_sync(0xffffffffu, ua, sh);
    }
#else
    (void)sg; (void)su; (void)ssg; (void)ssu; (void)xs; (void)warp; (void)lane;
#endif
}

// Staged twin of pd_q4x_moe_gu_swiglu_kernel (in_dim = ST * 512): the CTA's
// 8 rows of both planes (codes + scales, contiguous) stream into smem 16 B a
// thread with cp.async, and x lands beside them lane-interleaved per 512-step
// (xs[step][j][lane] = x[step*512 + lane*16 + 4j ..], so a warp's float4 reads
// are one conflict-free wavefront). Each warp then runs the GEMV's walk on its
// row out of smem: the same dot16 partition, the same dot4w order, the same
// reduce and epilogue - bit-identical. What it buys is the access shape: the
// GEMV's 8 B-a-lane row loads (plus 32 B scale visits) left the routed
// gate|up at ~200 GB/s on a serving-sized weight spread, where a contiguous
// 16 B stream runs ~230 (GB10, Flint's 4-row decode: 140 -> 129 us).
template <uint32_t ST>
__global__ void __launch_bounds__(256) pd_q4x_moe_gu_swiglu_st_kernel(
    const uint8_t* __restrict__ gdata, const uint8_t* __restrict__ gscale,
    const float* __restrict__ gscale2, const uint8_t* __restrict__ udata,
    const uint8_t* __restrict__ uscale, const float* __restrict__ uscale2,
    const uint32_t* __restrict__ idx, const float* __restrict__ x,
    float* __restrict__ y, uint32_t ff, uint32_t k) {
    PD_PDL_ARM_GB10();  // on GB10 a programmatic dependent, on the split arm (abi.cuh)
#if PD_NV4_OK
    constexpr uint32_t NIN = ST * 512u, CB = NIN / 2u, SB = NIN / 16u, R = 8u;
    extern __shared__ __align__(16) unsigned char pd_q4x_sm[];
    uint8_t* sg = pd_q4x_sm;
    uint8_t* su = sg + R * CB;
    uint8_t* ssg = su + R * CB;
    uint8_t* ssu = ssg + R * SB;
    float4* xs = reinterpret_cast<float4*>(ssu + R * SB);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t slot = blockIdx.y;
    // the routing and the rows are the predecessors' planes: where the
    // kernel is a dependent, read them only through laundered pointers
    const uint32_t e = PD_PDL_AFTER_GB10(idx)[slot];
    const uint32_t rb = blockIdx.x * R;
    const size_t wo = ((size_t)e * ff + rb) * CB, so = ((size_t)e * ff + rb) * SB;
    for (uint32_t i = threadIdx.x; i < R * CB / 16u; i += 256u) {
        pd_cp_async16(sg + i * 16u, gdata + wo + i * 16u, true);
        pd_cp_async16(su + i * 16u, udata + wo + i * 16u, true);
    }
    for (uint32_t i = threadIdx.x; i < R * SB / 16u; i += 256u) {
        pd_cp_async16(ssg + i * 16u, gscale + so + i * 16u, true);
        pd_cp_async16(ssu + i * 16u, uscale + so + i * 16u, true);
    }
    const float* xrow = PD_PDL_AFTER_GB10(x) + (size_t)(slot / k) * NIN;
    for (uint32_t i = threadIdx.x; i < NIN / 4u; i += 256u) {
        const uint32_t el = 4u * i, st = el / 512u, ln = (el % 512u) / 16u, j = (el % 16u) / 4u;
        xs[(st * 4u + j) * 32u + ln] = *reinterpret_cast<const float4*>(xrow + el);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    PD_PDL_RELEASE_GB10();  // late release: the experts' rows and x are staged
    float ga, ua;
    pd_q4x_gu_staged_row<ST>(sg, su, ssg, ssu, xs, warp, lane, ga, ua);
    if (lane == 0) {
        const float g = ga * gscale2[e];
        const float u = ua * uscale2[e];
        y[(size_t)slot * ff + rb + warp] = g * (1.0f / (1.0f + expf(-g))) * u;
    }
#else
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)idx; (void)x; (void)y; (void)ff; (void)k;
#endif
}

// A routing's slots as columns of one expert each, for the grouped gate|up
// below: slot s leads a column when its rank among the slots that picked
// its expert is a multiple of CAP, and the column holds it and the next
// CAP - 1 of them in ascending slot order. cols[0] = (columns, 0); column c
// at cols[1 + c] = (expert | slots << 24, the slots a byte each, first in
// the low byte), columns numbered in their leaders' slot order. One CTA, a
// thread a slot (nk <= 256); the routing is the router's device plane, so
// nothing waits on the host and the launch is fixed under graph capture.
//
// The body below runs on the slots staged in `se` (se[t] = slot t's expert,
// all ones past nk; every thread of the 256-thread block has stored its own
// and passed a barrier): the kernel stages the router's plane, the routing
// front (slot 1210) the picks its own blocks wrote.
template <uint32_t CAP>
__device__ __forceinline__ void pd_moe_slot_columns_staged(const uint32_t* se, uint32_t nk,
                                                           uint2* __restrict__ cols,
                                                           uint32_t* leads) {
    static_assert(CAP >= 1u && CAP <= 4u, "a column's slots are four bytes");
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t e = se[t];
    uint32_t rank = 0;
    for (uint32_t s = 0; s < t; ++s) rank += se[s] == e ? 1u : 0u;
    const bool lead = t < nk && rank % CAP == 0u;
    const uint32_t b = __ballot_sync(0xffffffffu, lead);
    if (lane == 0) leads[warp] = __popc(b);
    __syncthreads();
    uint32_t c = __popc(b & ((1u << lane) - 1u));
    for (uint32_t i = 0; i < warp; ++i) c += leads[i];
    if (lead) {
        uint32_t slots = t, n = 1;
        for (uint32_t s = t + 1; s < nk && n < CAP; ++s)
            if (se[s] == e) slots |= s << (8u * n++);
        cols[1 + c] = make_uint2(e | (n << 24), slots);
    }
    if (t == 0) {
        uint32_t nd = 0;
        for (uint32_t i = 0; i < 8u; ++i) nd += leads[i];
        cols[0] = make_uint2(nd, 0u);
    }
}

template <uint32_t CAP>
__global__ void __launch_bounds__(256) pd_moe_slot_columns_kernel(
    const uint32_t* __restrict__ idx_in, uint32_t nk, uint2* __restrict__ cols) {
    PD_PDL_ARM();
    __shared__ uint32_t se[256];
    __shared__ uint32_t leads[8];
    const uint32_t t = threadIdx.x;
    const uint32_t* idx = pd_pdl_after(idx_in);
    se[t] = t < nk ? idx[t] : 0xFFFFFFFFu;
    __syncthreads();
    pd_moe_slot_columns_staged<CAP>(se, nk, cols, leads);
}

// Expert-grouped twin of the staged kernel, for a verify walk's rows. The
// staged kernel gives every (token, pick) slot its own CTA column, so an
// expert that several slots pick streams its gate|up rows once per slot:
// out of the L2 when the picks sit close in the grid, from DRAM when they do
// not. Here a column of pd_moe_slot_columns_kernel's is one expert's: its
// CTA stages the 8 rows of both planes once and runs the staged kernel's
// walk for each of the column's slots off them, restaging only x - the same
// smem layout, the same pd_q4x_gu_staged_row and epilogue, so every (slot,
// row) is the staged kernel's bits. The grid is the staged kernel's (a column
// a slot at most); columns past the routing's count exit at once.
template <uint32_t ST>
__global__ void __launch_bounds__(256) pd_q4x_moe_gu_swiglu_grp_kernel(
    const uint8_t* __restrict__ gdata, const uint8_t* __restrict__ gscale,
    const float* __restrict__ gscale2, const uint8_t* __restrict__ udata,
    const uint8_t* __restrict__ uscale, const float* __restrict__ uscale2,
    const uint2* __restrict__ cols_in, const float* __restrict__ x_in,
    float* __restrict__ y, uint32_t ff, uint32_t k) {
    PD_PDL_ARM();
#if PD_NV4_OK
    constexpr uint32_t NIN = ST * 512u, CB = NIN / 2u, SB = NIN / 16u, R = 8u;
    extern __shared__ __align__(16) unsigned char pd_q4x_sm[];
    uint8_t* sg = pd_q4x_sm;
    uint8_t* su = sg + R * CB;
    uint8_t* ssg = su + R * CB;
    uint8_t* ssu = ssg + R * SB;
    float4* xs = reinterpret_cast<float4*>(ssu + R * SB);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    // the columns and the rows are the predecessors' planes (pd_pdl_after)
    const uint2* cols = pd_pdl_after(cols_in);
    const float* x = pd_pdl_after(x_in);
    const uint2 head = cols[0], col = cols[1 + blockIdx.y];
    if (blockIdx.y >= head.x) return;
    const uint32_t e = col.x & 0xFFFFFFu, n = col.x >> 24;
    const uint32_t rb = blockIdx.x * R;
    const size_t wo = ((size_t)e * ff + rb) * CB, so = ((size_t)e * ff + rb) * SB;
    for (uint32_t i = threadIdx.x; i < R * CB / 16u; i += 256u) {
        pd_cp_async16(sg + i * 16u, gdata + wo + i * 16u, true);
        pd_cp_async16(su + i * 16u, udata + wo + i * 16u, true);
    }
    for (uint32_t i = threadIdx.x; i < R * SB / 16u; i += 256u) {
        pd_cp_async16(ssg + i * 16u, gscale + so + i * 16u, true);
        pd_cp_async16(ssu + i * 16u, uscale + so + i * 16u, true);
    }
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t slot = (col.y >> (8u * c)) & 0xFFu;
        if (c != 0u) __syncthreads();  // the last slot's walk is done with xs
        const float* xrow = x + (size_t)(slot / k) * NIN;
        for (uint32_t i = threadIdx.x; i < NIN / 4u; i += 256u) {
            const uint32_t el = 4u * i, st = el / 512u, ln = (el % 512u) / 16u, j = (el % 16u) / 4u;
            xs[(st * 4u + j) * 32u + ln] = *reinterpret_cast<const float4*>(xrow + el);
        }
        if (c == 0u) asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        float ga, ua;
        pd_q4x_gu_staged_row<ST>(sg, su, ssg, ssu, xs, warp, lane, ga, ua);
        if (lane == 0) {
            const float g = ga * gscale2[e];
            const float u = ua * uscale2[e];
            y[(size_t)slot * ff + rb + warp] = g * (1.0f / (1.0f + expf(-g))) * u;
        }
    }
#else
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)cols_in; (void)x_in; (void)y; (void)ff; (void)k;
#endif
}

#ifdef PD_BS_HOST
// The staged twins' election, both launchers': the walk has no tail and a
// CTA's 8 rows tile ff (smem 2 x 8 rows + x: 26 KB at in_dim 2048, 39 KB at
// 3072), and neither kill is set (PADDOCK_NO_Q4X_STAGE, or the LUT walk
// PADDOCK_Q4X_MOE_LUT). The step count ST, or 0 where they do not serve.
static inline uint32_t pd_q4x_gu_staged_st(uint32_t in_dim, uint32_t ff) {
    static const bool killed = [] {
        const char* le = pd_env("PADDOCK_Q4X_MOE_LUT");
        return pd_env("PADDOCK_NO_Q4X_STAGE") != nullptr || (le && *le && le[0] != '0');
    }();
    const uint32_t st = in_dim / 512u;
    return !killed && in_dim % 512u == 0u && ff % 8u == 0u && st >= 4u && st <= 6u ? st : 0u;
}

static inline uint32_t pd_q4x_gu_staged_smem(uint32_t in_dim) {
    return 2u * 8u * (in_dim / 2u + in_dim / 16u) + in_dim * 4u;
}
#endif

PD_EXPORT
int pd_q4x_moe_gu_swiglu(const void* gdata, const void* gscale,
                         const void* gscale2, const void* udata,
                         const void* uscale, const void* uscale2,
                         const void* idx, const void* x, void* y,
                         uint32_t in_dim, uint32_t ff, uint32_t k,
                         uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)idx; (void)x; (void)y; (void)in_dim; (void)ff;
    (void)k; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (ff == 0 || batch == 0 || k == 0) return 0;
    if ((in_dim & 31u) != 0) return cudaErrorInvalidValue;
    const uint32_t rows_per_cta = 8u;
    dim3 grid((ff + rows_per_cta - 1u) / rows_per_cta, batch * k);
    PD_DEV_STATIC(int, lut_env, -1);
    if (lut_env < 0) {
        const char* le = getenv("PADDOCK_Q4X_MOE_LUT");
        lut_env = (le && *le && le[0] != '0') ? 1 : 0;
    }
    // the staged twin wherever it serves (pd_q4x_gu_staged_st)
    if (const uint32_t st = pd_q4x_gu_staged_st(in_dim, ff)) {
        const uint32_t sm = pd_q4x_gu_staged_smem(in_dim);
        auto kfn = st == 4u ? pd_q4x_moe_gu_swiglu_st_kernel<4u>
                 : st == 5u ? pd_q4x_moe_gu_swiglu_st_kernel<5u>
                            : pd_q4x_moe_gu_swiglu_st_kernel<6u>;
        // on GB10 a programmatic dependent of its stream predecessor (its
        // arm waits for it): plainly launched, the die idled ~2 us before
        // every MoE layer's experts there. Other dies launch it plainly.
        pd_pdl_go_gb10(kfn, dim3(ff / 8u, batch * k), dim3(256), sm,
                       (cudaStream_t)stream, (const uint8_t*)gdata, (const uint8_t*)gscale,
                       (const float*)gscale2, (const uint8_t*)udata, (const uint8_t*)uscale,
                       (const float*)uscale2, (const uint32_t*)idx, (const float*)x, (float*)y,
                       ff, k);
        return pd_launch_status();
    }
    if (lut_env) {
        pd_q4x_moe_gu_swiglu_lut_kernel<<<grid, rows_per_cta * 32u, 0,
                                          (cudaStream_t)stream>>>(
            (const uint8_t*)gdata, (const uint8_t*)gscale, (const float*)gscale2,
            (const uint8_t*)udata, (const uint8_t*)uscale, (const float*)uscale2,
            (const uint32_t*)idx, (const float*)x, (float*)y, in_dim, ff, k);
        return pd_launch_status();
    }
    pd_q4x_moe_gu_swiglu_kernel<<<grid, rows_per_cta * 32u, 0,
                                  (cudaStream_t)stream>>>(
        (const uint8_t*)gdata, (const uint8_t*)gscale, (const float*)gscale2,
        (const uint8_t*)udata, (const uint8_t*)uscale, (const float*)uscale2,
        (const uint32_t*)idx, (const float*)x, (float*)y, in_dim, ff, k);
    return pd_launch_status();
#endif
}

// The expert-grouped gate|up: the routing's columns (pd_moe_slot_columns_
// kernel, into `cols`, 1 + batch * k uint2) and then the grouped walk over
// them, as programmatic dependents - the pair launcher's arguments and output,
// each (slot, row) its staged twin's bits. GB10, both arms alone over 16 rows
// of 8 picks, the weights not in L2 (the lower of two runs' medians): 519 us ->
// 430 where pairs of rows share half their experts (79 distinct), 642 -> 424
// over 80 distinct experts spread through the grid, 657 -> 632 when no pick
// repeats; the column launch is in each. cudaErrorNotSupported (801) where the
// staged twin does not serve or the routing outgrows one CTA (batch * k > 256):
// the caller runs the pair launcher there.
PD_EXPORT
int pd_q4x_moe_gu_swiglu_grp(const void* gdata, const void* gscale,
                             const void* gscale2, const void* udata,
                             const void* uscale, const void* uscale2,
                             const void* idx, const void* x, void* y, void* cols,
                             uint32_t in_dim, uint32_t ff, uint32_t k,
                             uint32_t batch, void* stream) {
#ifndef PD_BS_HOST
    (void)gdata; (void)gscale; (void)gscale2; (void)udata; (void)uscale;
    (void)uscale2; (void)idx; (void)x; (void)y; (void)cols; (void)in_dim; (void)ff;
    (void)k; (void)batch; (void)stream;
    return cudaErrorNotSupported;
#else
    if (ff == 0 || batch == 0 || k == 0) return 0;
    const uint32_t st = pd_q4x_gu_staged_st(in_dim, ff);
    if (st == 0u || k > 256u || batch > 256u / k) return cudaErrorNotSupported;
    const uint32_t nk = batch * k;
    // CAP 4: a hot expert's column walks 4 slots and not every row's. One
    // expert under all 128 slots of 16 rows would be one CTA's serial walk
    // of 128 at every row block; 4 slots a column already share the read.
    // idx == nullptr: `cols` already holds them (the routing front, slot 1210)
    if (idx != nullptr) {
        pd_pdl_go(pd_moe_slot_columns_kernel<4u>, dim3(1), dim3(256), 0u, (cudaStream_t)stream,
                  (const uint32_t*)idx, nk, (uint2*)cols);
        if (const int rc = pd_launch_status()) return rc;
    }
    auto kfn = st == 4u ? pd_q4x_moe_gu_swiglu_grp_kernel<4u>
             : st == 5u ? pd_q4x_moe_gu_swiglu_grp_kernel<5u>
                        : pd_q4x_moe_gu_swiglu_grp_kernel<6u>;
    pd_pdl_go(kfn, dim3(ff / 8u, nk), dim3(256), pd_q4x_gu_staged_smem(in_dim),
              (cudaStream_t)stream, (const uint8_t*)gdata, (const uint8_t*)gscale,
              (const float*)gscale2, (const uint8_t*)udata, (const uint8_t*)uscale,
              (const float*)uscale2, (const uint2*)cols, (const float*)x, (float*)y, ff, k);
    return pd_launch_status();
#endif
}

// Slot 1210: a verify walk's MoE routing front in one launch - what were three
// ahead of the grouped gate|up (slot 1177): the router matvec (slot 1176's
// walk, pd_rows_x_body: every logit its bits), the top-k (pd_moe_topk_batch's
// shared-memory kernel: the same selection routine over the same staged
// values, so the same picks and weights) and the slot columns
// (pd_moe_slot_columns_staged, CAP 4). Each boundary was a drain and a
// dependent's start on the critical branch of every MoE layer: on GB10, in the
// rounds of a recorded agent request at 4 streams (nsys), the three take 1.13
// ms a round and this one 0.94.
//
// Two tickets hand the work on, PD_LAST_BLOCK_FOLD's reader discipline at each
// (release fence, ticket, acquire fence, the other blocks' stores read through
// L2): the last block of a token group out selects the group's rows, a warp a
// row, off the logits staged in shared memory; the last group out lays out
// every row's picks as columns. Each resets its ticket, so the next launch
// finds them zero. The tickets are one stream's (its launches never overlap), 1
// + ceil(batch / 4) u32 zeroed once at allocation.
template <typename W, uint32_t WR, uint32_t BT, uint32_t U>
__global__ __launch_bounds__(256) void pd_q4x_route_front_kernel(
    const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ logits,
    const float* __restrict__ bias, uint32_t in_dim, uint32_t n_expert, uint32_t k,
    uint32_t batch, uint32_t* __restrict__ out_idx, float* __restrict__ out_w,
    uint2* __restrict__ cols, uint32_t* __restrict__ tickets) {
    PD_PDL_ARM();
    const uint32_t o0 = blockIdx.x * WR, t0 = blockIdx.y * BT;
    const uint32_t nb = batch - t0 < BT ? batch - t0 : BT;
    pd_rows_x_body<W, WR, BT, U>(w, pd_pdl_after(x) + (size_t)t0 * in_dim, logits, in_dim,
                                 n_expert, o0, t0, nb);
    __shared__ uint32_t s_last;
    // the group's last block out: its rows' top-k
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u)
        s_last = atomicAdd(&tickets[1u + blockIdx.y], 1u) == gridDim.x - 1u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    extern __shared__ float sel[];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    float* row = sel + (size_t)warp * n_expert;
    for (uint32_t t = t0 + warp; t < t0 + nb; t += blockDim.x >> 5) {
        // pd_moe_topk_batch_shm_kernel_t's staging: the bias folded here, none
        // in the walk
        for (uint32_t i = lane; i < n_expert; i += 32u)
            row[i] = __ldcg(logits + (size_t)t * n_expert + i) + (bias ? bias[i] : 0.0f);
        __syncwarp();
        pd_moe_topk_warp_t<8u>(row, nullptr, n_expert, k, out_idx + (size_t)t * k,
                               out_w + (size_t)t * k);
        __syncwarp();
    }
    if (threadIdx.x == 0u) tickets[1u + blockIdx.y] = 0u;
    if (cols == nullptr) return;
    // the last group out: every row's picks as the grouped gate|up's columns
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) s_last = atomicAdd(&tickets[0], 1u) == gridDim.y - 1u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    __shared__ uint32_t se[256];
    __shared__ uint32_t leads[8];
    const uint32_t nk = batch * k;
    se[threadIdx.x] = threadIdx.x < nk ? __ldcg(out_idx + threadIdx.x) : 0xFFFFFFFFu;
    __syncthreads();
    pd_moe_slot_columns_staged<4u>(se, nk, cols, leads);
    if (threadIdx.x == 0u) tickets[0] = 0u;
}

// Slot 1210's launcher. w_bf16 != 0: `w` is the bf16 plane the f32 one widens
// (pd_rows_x_body). cols == nullptr: no columns (a walk that runs the pair
// launcher). 801 past its laws - more than 256 experts (the 8-register
// selection), k > 16, batch > PD_ROUTE_FRONT_ROWS, or batch * k > 256 with
// columns - where the caller runs the three launches. The engine has the
// row bound too (ROUTE_FRONT_ROWS, which sizes a stream's tickets):
// tests/gpu_qwen4exp_ops.rs holds the two together at 64 and 65 rows.
#define PD_ROUTE_FRONT_ROWS 64u
PD_EXPORT
int pd_q4x_route_front(const void* w, int w_bf16, const void* x, void* logits, const void* bias,
                       uint32_t in_dim, uint32_t n_expert, uint32_t k, uint32_t batch,
                       void* out_idx, void* out_w, void* cols, void* tickets, void* stream) {
    if (batch == 0) return 0;
    if (n_expert == 0 || n_expert > 256u || k == 0 || k > 16u || k > n_expert ||
        batch > PD_ROUTE_FRONT_ROWS || (cols != nullptr && batch * k > 256u) ||
        tickets == nullptr)
        return cudaErrorNotSupported;
    // The walk's shape (every shape the same bits). To 12 rows two experts a
    // block over 4-row groups with all of a thread's loads in flight at once
    // (WR 2, BT 4, U 8); past them four over 8-row groups (WR 4, BT 8, U 2).
    // GB10, the bf16 router [2048 -> 256] over cold planes, us a launch at 1 /
    // 4 / 8 / 12 / 16 / 32 rows: 9.9 / 14.3 / 16.4 / 19.8 / 20.5 / 32.5. In a
    // decode round (nsys) at 9 to 12 / 16 / 32 rows: 22.5 / 26.2 / 36.0, where
    // the matvec over an f32 router, the top-k and the columns took 27.3 /
    // 31.5 / 41.2 together. One 16-row group reads the plane once, and was the
    // slower when it was tried: a second group's read of a 1 MB plane is L2's,
    // and 64 accumulators a thread cost more. Each group's tickets are 1 +
    // ceil(batch / 4) at most, as allocated.
    const uint32_t smem = 8u * n_expert * (uint32_t)sizeof(float);
    const cudaStream_t st = (cudaStream_t)stream;
#define PD_FRONT_GO(T, WR, BT, U)                                                              \
    pd_pdl_go(pd_q4x_route_front_kernel<T, WR, BT, U>,                                        \
              dim3((n_expert + WR - 1u) / WR, (batch + BT - 1u) / BT), dim3(256), smem, st,    \
              (const T*)w, (const float*)x, (float*)logits, (const float*)bias, in_dim,        \
              n_expert, k, batch, (uint32_t*)out_idx, (float*)out_w, (uint2*)cols,             \
              (uint32_t*)tickets)
    const bool narrow = batch <= 12u;
    if (w_bf16) {
        if (narrow) PD_FRONT_GO(__nv_bfloat16, 2u, 4u, 8u);
        else PD_FRONT_GO(__nv_bfloat16, 4u, 8u, 2u);
    } else {
        if (narrow) PD_FRONT_GO(float, 2u, 4u, 8u);
        else PD_FRONT_GO(float, 4u, 8u, 2u);
    }
#undef PD_FRONT_GO
    return pd_launch_status();
}

// Token-batched expert down GEMV + weighted combine. One warp per (token,
// out row); the k picks walk in fixed ascending slot order inside the lane
// accumulator (each partial scaled by topk_w[slot]*scale2[e] before the
// warp reduce - linear, so one reduction covers all k, deterministic).
// accumulate=1 adds onto y (the shared-expert pass: topk_w=1, k=1, same
// kernel); accumulate=0 overwrites (the routed pass goes first).
// RPW > 1: each warp walks RPW consecutive output rows for its pair - the
// routing / weight loads and the x reads (L1 hits after the first row) are
// paid once per pair instead of once per row, and RPW weight rows ride in
// flight. Every row's arithmetic is the RPW = 1 kernel's verbatim (same
// dot16 calls, same pair order, same reduce), so outputs are bit-identical.
template <uint32_t RPW = 1u>
__global__ void pd_nvf4_moe_down_acc_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ idx_in,
    const float* __restrict__ topk_w_in, const float* __restrict__ xr_in,
    float* __restrict__ y, float* __restrict__ part, uint32_t ff,
    uint32_t embd, uint32_t k, uint32_t accumulate) {
    PD_PDL_ARM_GB10();  // on GB10 a programmatic dependent, on the split arm (abi.cuh)
#if PD_NV4_OK
    // the routing, its weights and the rows are the predecessors' planes:
    // where the kernel is a dependent, read them only through laundered
    // pointers (the `_in` names keep the raw ones out of the body)
    const uint32_t* idx = PD_PDL_AFTER_GB10(idx_in);
    const float* topk_w = PD_PDL_AFTER_GB10(topk_w_in);
    const float* xr = PD_PDL_AFTER_GB10(xr_in);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RPW;
    if (r0 >= embd) return;
    const uint32_t t = blockIdx.y;
    // z-split (2026-08-31, ncu-guided): warp-per-row supplies only ~17
    // warps/SM (2560 rows / 148 SMs) vs the 40 cap - 26%% achieved
    // occupancy, 221 GB/s. With `part` set, gridDim.z covers expert
    // PAIRS: 5x the CTAs, partials folded by pd_moe_slot_combine_init
    // in ascending z - the serial walk's exact order (bit-identical).
    const uint32_t zj0 = part ? blockIdx.z * 2u : 0u;
    const uint32_t zj1 = part ? (zj0 + 2u < k ? zj0 + 2u : k) : k;
    float acc[RPW];
#pragma unroll
    for (uint32_t i = 0; i < RPW; ++i) acc[i] = 0.0f;
    // k x2 INTERLEAVE (2026-08-31): the serial per-expert chain was the wall
    // (probe: 24.6us vs a 1.15us floor, unmoved by dot16 - dependent-latency,
    // not load width). Expert dots are independent; pairing them doubles the
    // loads in flight. k=10 -> 5 clean pairs; odd k keeps a tail iteration.
    uint32_t j = zj0;
    for (; j + 2u <= zj1; j += 2u) {
        const uint32_t s0 = t * k + j, s1 = s0 + 1u;
        const uint32_t e0 = idx[s0], e1 = idx[s1];
        const float w0 = topk_w[s0] * scale2[e0];
        const float w1 = topk_w[s1] * scale2[e1];
        const float* x0 = xr + (size_t)s0 * ff;
        const float* x1 = xr + (size_t)s1 * ff;
#pragma unroll
        for (uint32_t i = 0; i < RPW; ++i) {
            const uint32_t r = r0 + i;
            if (r >= embd) break;
            const uint8_t* row0 = data + ((size_t)e0 * embd + r) * (ff >> 1);
            const uint8_t* srow0 = scale + ((size_t)e0 * embd + r) * (ff >> 4);
            const uint8_t* row1 = data + ((size_t)e1 * embd + r) * (ff >> 1);
            const uint8_t* srow1 = scale + ((size_t)e1 * embd + r) * (ff >> 4);
            float p0 = 0.0f, p1 = 0.0f;
            for (uint32_t k0 = 0; k0 < ff; k0 += 512u) {
                const uint32_t el = k0 + lane * 16u;
                if (el + 16u <= ff) {
                    p0 += pd_nvf4_dot16(row0, srow0, x0, el);
                    p1 += pd_nvf4_dot16(row1, srow1, x1, el);
                }
            }
            acc[i] += w0 * p0 + w1 * p1;
        }
    }
    for (; j < zj1; ++j) {
        const uint32_t slot = t * k + j;
        const uint32_t e = idx[slot];
        const float w = topk_w[slot] * scale2[e];
        const float* xrow = xr + (size_t)slot * ff;
#pragma unroll
        for (uint32_t i = 0; i < RPW; ++i) {
            const uint32_t r = r0 + i;
            if (r >= embd) break;
            const uint8_t* row = data + ((size_t)e * embd + r) * (ff >> 1);
            const uint8_t* srow = scale + ((size_t)e * embd + r) * (ff >> 4);
            float pp = 0.0f;
            for (uint32_t k0 = 0; k0 < ff; k0 += 512u) {
                const uint32_t el = k0 + lane * 16u;
                if (el + 16u <= ff) pp += pd_nvf4_dot16(row, srow, xrow, el);
            }
            acc[i] += w * pp;
        }
    }
    // late release: this warp's rows are summed (what it still reads is its own
    // output, where it accumulates)
    PD_PDL_RELEASE_GB10();
#pragma unroll
    for (uint32_t i = 0; i < RPW; ++i) {
        const uint32_t r = r0 + i;
        float a = acc[i];
        for (uint32_t s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
        if (lane == 0 && r < embd) {
            if (part) {
                part[((size_t)t * gridDim.z + blockIdx.z) * embd + r] = a;
            } else {
                float* out = y + (size_t)t * embd + r;
                *out = (accumulate ? *out : 0.0f) + a;
            }
        }
    }
#else
    (void)data; (void)scale; (void)scale2; (void)idx_in; (void)topk_w_in; (void)xr_in;
    (void)y; (void)ff; (void)embd; (void)k; (void)accumulate;
#endif
}

// Shared-x twin of the down kernel. The weight side of this projection is only
// 9.2 MB/token, but every warp re-reads the whole `xrow` for every expert it
// touches: 2560 rows x 10 experts x 640 floats = ~65 MB of load traffic, seven
// times the weight bytes. Here the block stages one expert's activation row
// into shared memory and all its warps dot against that.
//
// The walk, the lane partition and `pd_nvf4_dot4` are UNCHANGED, so the
// summation order and every product are identical - only where `x` is read
// from changes. Bit-identical output.
__global__ void pd_nvf4_moe_down_acc_shx_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ idx,
    const float* __restrict__ topk_w, const float* __restrict__ xr,
    float* __restrict__ y, uint32_t ff, uint32_t embd, uint32_t k,
    uint32_t accumulate) {
#if PD_NV4_OK
    extern __shared__ float sx[];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + warp;
    // Not an early return: every thread must reach the staging barriers below
    const bool active = (r < embd);
    const uint32_t t = blockIdx.y;
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t slot = t * k + j;
        const float* xrow = xr + (size_t)slot * ff;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < ff; i += blockDim.x) sx[i] = xrow[i];
        __syncthreads();
        if (!active) continue;
        const uint32_t e = idx[slot];
        const float w = topk_w[slot] * scale2[e];
        const uint8_t* row = data + ((size_t)e * embd + r) * (ff >> 1);
        const uint8_t* srow = scale + ((size_t)e * embd + r) * (ff >> 4);
        float part = 0.0f;
        const uint32_t full = ff & ~127u;
        #pragma unroll 4
        for (uint32_t k0 = 0; k0 < full; k0 += 128u)
            part += pd_nvf4_dot4(row, srow, sx, k0 + lane * 4u);
        if (full < ff) {
            const uint32_t el = full + lane * 4u;
            if (el < ff) part += pd_nvf4_dot4(row, srow, sx, el);
        }
        acc += w * part;
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (active && lane == 0) {
        float* out = y + (size_t)t * embd + r;
        *out = (accumulate ? *out : 0.0f) + acc;
    }
#else
    (void)data; (void)scale; (void)scale2; (void)idx; (void)topk_w; (void)xr;
    (void)y; (void)ff; (void)embd; (void)k; (void)accumulate;
#endif
}

// Wide-walk twin of the down kernel: 16 elements per lane per step instead of
// 4, so the warp's access is 256 B rather than 64 B. Requires ff % 16 == 0.
__global__ void pd_nvf4_moe_down_acc16_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ idx,
    const float* __restrict__ topk_w, const float* __restrict__ xr,
    float* __restrict__ y, uint32_t ff, uint32_t embd, uint32_t k,
    uint32_t accumulate) {
#if PD_NV4_OK
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= embd) return;
    const uint32_t t = blockIdx.y;
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t slot = t * k + j;
        const uint32_t e = idx[slot];
        const float w = topk_w[slot] * scale2[e];
        const uint8_t* row = data + ((size_t)e * embd + r) * (ff >> 1);
        const uint8_t* srow = scale + ((size_t)e * embd + r) * (ff >> 4);
        const float* xrow = xr + (size_t)slot * ff;
        float part = 0.0f;
        for (uint32_t k0 = 0; k0 < ff; k0 += 512u) {
            const uint32_t el = k0 + lane * 16u;
            if (el + 16u <= ff) part += pd_nvf4_dot16(row, srow, xrow, el);
        }
        acc += w * part;
    }
    for (uint32_t s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) {
        float* out = y + (size_t)t * embd + r;
        *out = (accumulate ? *out : 0.0f) + acc;
    }
#else
    (void)data; (void)scale; (void)scale2; (void)idx; (void)topk_w; (void)xr;
    (void)y; (void)ff; (void)embd; (void)k; (void)accumulate;
#endif
}

// Staged twin of pd_nvf4_moe_down_acc_kernel<4> in its z-split partials
// mode (ff = FS * 512): the CTA's 32 output rows of each of its <= 2 experts
// (codes + scales, contiguous) stream into smem with cp.async, the pair's x
// rows land lane-interleaved per 512-step (see the gate|up twin), and each
// warp runs the kernel's walk on its 4 rows out of smem - the same dot16
// partition, the same pair expression, the same reduce: bit-identical.
template <uint32_t FS>
__global__ void __launch_bounds__(256) pd_nvf4_moe_down_acc_st_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scale,
    const float* __restrict__ scale2, const uint32_t* __restrict__ idx_in,
    const float* __restrict__ topk_w_in, const float* __restrict__ xr_in,
    float* __restrict__ part, uint32_t embd, uint32_t k) {
    PD_PDL_ARM_GB10();  // on GB10 a programmatic dependent, on the split arm (abi.cuh)
#if PD_NV4_OK
    // the routing, its weights and the rows are the predecessors' planes:
    // where the kernel is a dependent, read them only through laundered
    // pointers (the `_in` names keep the raw ones out of the body)
    const uint32_t* idx = PD_PDL_AFTER_GB10(idx_in);
    const float* topk_w = PD_PDL_AFTER_GB10(topk_w_in);
    const float* xr = PD_PDL_AFTER_GB10(xr_in);
    constexpr uint32_t FF = FS * 512u, CB = FF / 2u, SB = FF / 16u, RC = 32u, RPW = 4u;
    extern __shared__ __align__(16) unsigned char pd_nvdn_sm[];
    // [expert 2][rows 32][CB] codes | [2][32][SB] scales | [2][FF] x panel
    uint8_t* sc = pd_nvdn_sm;
    uint8_t* ss = sc + 2u * RC * CB;
    float4* xs = reinterpret_cast<float4*>(ss + 2u * RC * SB);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t t = blockIdx.y;
    const uint32_t zj0 = blockIdx.z * 2u, zj1 = zj0 + 2u < k ? zj0 + 2u : k;
    const uint32_t ne = zj1 - zj0, rb = blockIdx.x * RC;
    for (uint32_t q = 0; q < ne; ++q) {
        const uint32_t slot = t * k + zj0 + q, e = idx[slot];
        const size_t wo = ((size_t)e * embd + rb) * CB, so = ((size_t)e * embd + rb) * SB;
        for (uint32_t i = threadIdx.x; i < RC * CB / 16u; i += 256u)
            pd_cp_async16(sc + q * RC * CB + i * 16u, data + wo + i * 16u, true);
        for (uint32_t i = threadIdx.x; i < RC * SB / 16u; i += 256u)
            pd_cp_async16(ss + q * RC * SB + i * 16u, scale + so + i * 16u, true);
        const float* xrow = xr + (size_t)slot * FF;
        for (uint32_t i = threadIdx.x; i < FF / 4u; i += 256u) {
            const uint32_t el = 4u * i, st = el / 512u, ln = (el % 512u) / 16u, j = (el % 16u) / 4u;
            xs[q * (FF / 4u) + (st * 4u + j) * 32u + ln] = *reinterpret_cast<const float4*>(xrow + el);
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    // late release: both experts' rows and x are staged (the routing words it
    // still reads were finished before the wait let it start)
    PD_PDL_RELEASE_GB10();
    // pd_nvf4_dot16 on staged row `lr` of expert q at step s
    auto dot = [&](uint32_t q, uint32_t lr, uint32_t s) {
        float xb[16];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float4 v = xs[q * (FF / 4u) + (s * 4u + j) * 32u + lane];
            xb[4 * j] = v.x; xb[4 * j + 1] = v.y; xb[4 * j + 2] = v.z; xb[4 * j + 3] = v.w;
        }
        const uint32_t el = s * 512u + lane * 16u;
        const uint2 wv = *reinterpret_cast<const uint2*>(sc + (q * RC + lr) * CB + (el >> 1));
        const uint32_t sb = ss[(q * RC + lr) * SB + (el >> 4)];
        float a = pd_nvf4_dot4w(wv.x & 0xFFFFu, sb, xb, 0u);
        a += pd_nvf4_dot4w(wv.x >> 16, sb, xb, 4u);
        a += pd_nvf4_dot4w(wv.y & 0xFFFFu, sb, xb, 8u);
        a += pd_nvf4_dot4w(wv.y >> 16, sb, xb, 12u);
        return a;
    };
    float acc[RPW];
    #pragma unroll
    for (uint32_t i = 0; i < RPW; ++i) acc[i] = 0.0f;
    if (ne == 2u) {
        const uint32_t s0 = t * k + zj0, s1 = s0 + 1u;
        const uint32_t e0 = idx[s0], e1 = idx[s1];
        const float w0 = topk_w[s0] * scale2[e0];
        const float w1 = topk_w[s1] * scale2[e1];
        #pragma unroll
        for (uint32_t i = 0; i < RPW; ++i) {
            const uint32_t lr = warp * RPW + i;
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (uint32_t s = 0; s < FS; ++s) {
                p0 += dot(0u, lr, s);
                p1 += dot(1u, lr, s);
            }
            acc[i] += w0 * p0 + w1 * p1;
        }
    } else {
        const uint32_t slot = t * k + zj0;
        const uint32_t e = idx[slot];
        const float w = topk_w[slot] * scale2[e];
        #pragma unroll
        for (uint32_t i = 0; i < RPW; ++i) {
            const uint32_t lr = warp * RPW + i;
            float pp = 0.0f;
            #pragma unroll
            for (uint32_t s = 0; s < FS; ++s) pp += dot(0u, lr, s);
            acc[i] += w * pp;
        }
    }
    #pragma unroll
    for (uint32_t i = 0; i < RPW; ++i) {
        float a = acc[i];
        for (uint32_t sh = 16; sh > 0; sh >>= 1) a += __shfl_down_sync(0xffffffffu, a, sh);
        if (lane == 0)
            part[((size_t)t * gridDim.z + blockIdx.z) * embd + rb + warp * RPW + i] = a;
    }
#else
    (void)data; (void)scale; (void)scale2; (void)idx_in; (void)topk_w_in; (void)xr_in;
    (void)part; (void)embd; (void)k;
#endif
}

PD_EXPORT
int pd_nvf4_moe_down_acc(const void* data, const void* scale,
                         const void* scale2, const void* idx,
                         const void* topk_w, const void* xr, void* y,
                         void* part, uint32_t ff, uint32_t embd, uint32_t k,
                         uint32_t batch, uint32_t accumulate, void* stream) {
#ifndef PD_BS_HOST
    (void)data; (void)scale; (void)scale2; (void)idx; (void)topk_w; (void)xr;
    (void)y; (void)ff; (void)embd; (void)k; (void)batch; (void)accumulate;
    (void)stream;
    return cudaErrorNotSupported;
#else
    if (embd == 0 || batch == 0 || k == 0) return 0;
    if ((ff & 31u) != 0) return cudaErrorInvalidValue;
    // One warp per output row, `rows_per_cta` rows per block, so the grid is
    // embd/rows_per_cta: at 8 an embd=2560 model gets 320 blocks, ~2 per SM on
    // a 148-SM die, and the kernel sits at ~360 GB/s. Tunable so the shape can
    // be swept per model rather than fixed at a value chosen for a wider embd.
    PD_DEV_STATIC(int, rpc_env, -1);
    if (rpc_env < 0) {
        const char* e = getenv("PADDOCK_NVF4_DOWN_RPC");
        rpc_env = (e && *e) ? atoi(e) : 0;
    }
    uint32_t rows_per_cta = 8u;
    if (rpc_env == 1 || rpc_env == 2 || rpc_env == 4 || rpc_env == 8)
        rows_per_cta = (uint32_t)rpc_env;
    dim3 grid((embd + rows_per_cta - 1u) / rows_per_cta, batch);
    if (part) grid.z = (k + 1u) / 2u;
    PD_DEV_STATIC(int, wide_env, -1);
    if (wide_env < 0) {
        const char* e = getenv("PADDOCK_NVF4_DOWN16");
        wide_env = (e && *e && e[0] != '0') ? 1 : 0;
    }
    PD_DEV_STATIC(int, shx_env, -1);
    if (shx_env < 0) {
        const char* e = getenv("PADDOCK_NVF4_DOWN_SHX");
        shx_env = (e && *e && e[0] != '0') ? 1 : 0;
    }
    if (shx_env) {
        pd_nvf4_moe_down_acc_shx_kernel<<<grid, rows_per_cta * 32u,
                                          (size_t)ff * sizeof(float),
                                          (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)idx, (const float*)topk_w, (const float*)xr,
            (float*)y, ff, embd, k, accumulate);
        return pd_launch_status();
    }
    if (wide_env && (ff & 15u) == 0u) {
        pd_nvf4_moe_down_acc16_kernel<<<grid, rows_per_cta * 32u, 0,
                                        (cudaStream_t)stream>>>(
            (const uint8_t*)data, (const uint8_t*)scale, (const float*)scale2,
            (const uint32_t*)idx, (const float*)topk_w, (const float*)xr,
            (float*)y, ff, embd, k, accumulate);
        return pd_launch_status();
    }
    // Rows a warp walks (the RPW template): 4 where a row is one 512-element
    // step (ff <= 512), so a pair's routing loads and x reads stop being
    // paid per 256-byte row - GB10, Kolibri's 384-expert down (ff 512): the
    // 4-row decode tick 37.36 -> 36.62 ms, 8 rows 64.07 -> 62.22, 1 row
    // neutral; RPW 8 no better. Longer rows (nemotron, qwen4exp) already
    // walk several steps a warp and keep 1. Bit-identical at any RPW.
    // PADDOCK_NVF4_DOWN_RPW=1|2|4|8 pins it.
    PD_DEV_STATIC(int, rpw_env, -1);
    if (rpw_env < 0) {
        const char* e = pd_env("PADDOCK_NVF4_DOWN_RPW");
        rpw_env = (e && *e) ? atoi(e) : 0;
    }
    const int rpw = rpw_env > 0 ? rpw_env : (ff <= 512u ? 4 : 1);
    // the staged twin of the 4-row walk in partials mode (smem: 32 rows of
    // two experts + their x rows, 22 KB at ff 512), from 3 tokens: below
    // that the grid leaves too little overlap between one CTA's copy and
    // another's compute (GB10, Flint, a 47-layer weight spread: 1 token
    // 23.5 -> 25.0 us, 2 tokens a wash, 3 tokens 57.7 -> 54.3, 4 tokens 74.8
    // -> 69.0, 8 tokens 140.5 -> 129.6). Same bits either way. Kill:
    // PADDOCK_NO_NVDN_STAGE.
    static const bool no_stage = pd_env("PADDOCK_NO_NVDN_STAGE") != nullptr;
    if (part && !no_stage && batch >= 3u && rpw == 4 && rows_per_cta == 8u && ff == 512u
        && embd % 32u == 0u) {
        const size_t sm = 2u * 32u * (ff / 2u + ff / 16u) + 2u * (size_t)ff * 4u;
        grid.x = embd / 32u;
        // on GB10 programmatic dependents of their stream predecessor (their
        // arms wait for it), as the warp-per-row form below: plainly
        // launched, the die idled ~2 us before each there. Other dies launch
        // them plainly, as before.
        pd_pdl_go_gb10(pd_nvf4_moe_down_acc_st_kernel<1u>, grid, dim3(256), (uint32_t)sm,
                       (cudaStream_t)stream, (const uint8_t*)data, (const uint8_t*)scale,
                       (const float*)scale2, (const uint32_t*)idx, (const float*)topk_w,
                       (const float*)xr, (float*)part, embd, k);
        return pd_launch_status();
    }
#define PD_NVDN_GO(RPW)                                                              \
    do {                                                                             \
        grid.x = (embd + rows_per_cta * (RPW) - 1u) / (rows_per_cta * (RPW));        \
        pd_pdl_go_gb10(pd_nvf4_moe_down_acc_kernel<RPW>, grid,                       \
                       dim3(rows_per_cta * 32u), 0u, (cudaStream_t)stream,           \
                       (const uint8_t*)data, (const uint8_t*)scale,                  \
                       (const float*)scale2, (const uint32_t*)idx,                   \
                       (const float*)topk_w, (const float*)xr, (float*)y,            \
                       (float*)part, ff, embd, k, accumulate);                       \
    } while (0)
    if (rpw == 8) PD_NVDN_GO(8u);
    else if (rpw == 4) PD_NVDN_GO(4u);
    else if (rpw == 2) PD_NVDN_GO(2u);
    else PD_NVDN_GO(1u);
#undef PD_NVDN_GO
    return pd_launch_status();
#endif
}


// ---- grouped-MoE combine (slot 527) --------------------------------------
// Fold the grouped down GEMM's bf16 output into the residual, weighted by the
// router's top-k weights, in FIXED pick order so the sum is deterministic.
//
// Why this is not pd_moe_slot_combine: that one reads partials already laid
// out per (token, pick), because the per-pair walk produces them that way.
// The grouped GEMM produces rows in EXPERT-SORTED order instead, so the fold
// has to indirect through `pmap` (pd_moe_pair_map) - which is also what lets
// it skip the 128-row padding entirely.
__global__ void pd_nv4cut_moe_combine_kernel(
    const uint2* __restrict__ d, const unsigned int* __restrict__ pmap,
    const float* __restrict__ topw, float4* __restrict__ out,
    uint32_t embd4, uint32_t n_active, uint32_t rows) {
    PD_PDL_ARM();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * embd4) return;
    const size_t t = i / embd4, r = i % embd4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (uint32_t p = 0; p < n_active; ++p) {
        const unsigned int s = pmap[t * n_active + p];
        if (s == PD_MOE_PAD) continue;
        const float w = topw[t * n_active + p];
        const uint2 v = d[(size_t)s * embd4 + r];
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        acc.x += w * __bfloat162float(lo.x);
        acc.y += w * __bfloat162float(lo.y);
        acc.z += w * __bfloat162float(hi.x);
        acc.w += w * __bfloat162float(hi.y);
    }
    out[i] = acc;
}

PD_EXPORT
int pd_nv4cut_moe_combine(const void* d, const void* pmap, const void* topw,
                          void* out, uint32_t embd, uint32_t n_active,
                          uint32_t rows, void* stream) {
    if (rows == 0 || embd == 0) return 0;
    if (embd & 3u) return cudaErrorInvalidValue;
    const size_t total = (size_t)rows * (embd >> 2);
    const uint32_t blocks = (uint32_t)((total + 255u) / 256u);
    pd_pdl_go(pd_nv4cut_moe_combine_kernel, blocks, 256, 0, (cudaStream_t)stream, 
        (const uint2*)d, (const unsigned int*)pmap, (const float*)topw,
        (float4*)out, embd >> 2, n_active, rows);
    return pd_launch_status();
}

// ---- grouped-MoE block descriptors (slot 528) -----------------------------
// Turn pd_moe_align_bm(bm=128)'s CSR into the (expert, rows, row_off) triple
// the grouped NVFP4 GEMM wants, one GROUP per 128-ROW BLOCK.
//
// Per block rather than per expert, because then `row_off` is just b*128 and
// is 128-aligned by construction - which is exactly the grouped GEMM's
// contract (the scale-factor atom tiles 128 rows, so only a 128-row boundary
// starts a slice that is a valid layout on its own).
//
// The cost of per-block is that an expert holding more than 128 rows splits
// into several groups and has its weights read once per group. At every
// DECODE width that never happens - c32 tops out at 3 rows per expert - and
// at prefill widths it costs one extra read per 128 rows. Compacting to one
// group per expert would need another scan; revisit only if a prefill profile
// shows it.
//
// `rows` is the count of live entries in the block: align_bm PAD-fills the
// tail of an expert's last block. Unused blocks get expert 0 / rows 0, not
// PD_MOE_PAD, so the descriptor kernel's `scale2 + e` and `wq + e*stride`
// stay in range on a group that does no work.
__global__ void pd_nv4cut_moe_blocks_kernel(
    unsigned int* __restrict__ sorted_row,
    const unsigned int* __restrict__ block_expert,
    int* __restrict__ out_expert, int* __restrict__ out_rows,
    int* __restrict__ out_off, uint32_t max_blocks,
    const unsigned int* __restrict__ sorted_slot,
    unsigned int* __restrict__ map, uint32_t n_active) {
    PD_PDL_ARM();
    const uint32_t b = blockIdx.x;
    if (b >= max_blocks) return;
    const unsigned int e = block_expert[b];
    // align_bm PAD-fills sorted_row only over the used entry region - past it
    // the array still holds the previous tick's token ids, which pd_moe_pair_map
    // would read as live and scatter into the map. It early-outs on PAD and
    // nothing else, so the sanitising has to happen here, before it runs.
    if (e == PD_MOE_PAD) {
        if (threadIdx.x < 128u) sorted_row[(size_t)b * 128u + threadIdx.x] = PD_MOE_PAD;
    }
    const unsigned int live = (threadIdx.x < 128u && e != PD_MOE_PAD &&
                               sorted_row[(size_t)b * 128u + threadIdx.x] != PD_MOE_PAD)
                                  ? 1u : 0u;
    unsigned int n = live;
    #pragma unroll
    for (uint32_t s = 16; s > 0; s >>= 1) n += __shfl_down_sync(0xffffffffu, n, s);
    __shared__ unsigned int wsum[4];
    if ((threadIdx.x & 31u) == 0u) wsum[threadIdx.x >> 5] = n;
    __syncthreads();
    if (threadIdx.x == 0u) {
        const unsigned int tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const bool used = (e != PD_MOE_PAD);
        out_expert[b] = used ? (int)e : 0;
        out_rows[b] = used ? (int)tot : 0;
        out_off[b] = (int)(b * 128u);
    }
    // FUSED pair map (was a separate pd_moe_pair_map launch). It walks the
    // same blocks*128 entries this CTA just reduced, and it could not run
    // before the PAD-fill above -- which is why it was a second launch at all.
    // Same CTA, same reads, one launch instead of two. The MoE glue runs TEN
    // kernels per layer against the rival routing path's three, and at c8
    // each is 2-7.5 us of microscopic work (80 pairs), i.e. latency-bound --
    // so launch count is the lever, not the arithmetic.
    if (map) {
        const uint32_t i = b * 128u + threadIdx.x;
        if (threadIdx.x < 128u) {
            const unsigned int t = sorted_row[i];
            if (t != PD_MOE_PAD) map[(size_t)t * n_active + sorted_slot[i]] = i;
        }
    }
}

PD_EXPORT
int pd_nv4cut_moe_blocks(void* sorted_row, const void* block_expert,
                         void* out_expert, void* out_rows, void* out_off,
                         uint32_t max_blocks, void* stream) {
    if (max_blocks == 0) return 0;
    pd_pdl_go(pd_nv4cut_moe_blocks_kernel, max_blocks, 128, 0, (cudaStream_t)stream, 
        (unsigned int*)sorted_row, (const unsigned int*)block_expert,
        (int*)out_expert, (int*)out_rows, (int*)out_off, max_blocks,
        nullptr, nullptr, 0u);
    return pd_launch_status();
}

// Same descriptor pass with the pair map folded in (slot 538). Callers that
// would follow this with pd_moe_pair_map over the same blocks*128 entries
// take this instead and save the launch. `map` null falls back to the plain
// form above, so existing callers are byte-identical.
PD_EXPORT
int pd_nv4cut_moe_blocks_map(void* sorted_row, const void* block_expert,
                             void* out_expert, void* out_rows, void* out_off,
                             uint32_t max_blocks, const void* sorted_slot,
                             void* map, uint32_t n_active, void* stream) {
    if (max_blocks == 0) return 0;
    pd_nv4cut_moe_blocks_kernel<<<max_blocks, 128, 0, (cudaStream_t)stream>>>(
        (unsigned int*)sorted_row, (const unsigned int*)block_expert,
        (int*)out_expert, (int*)out_rows, (int*)out_off, max_blocks,
        (const unsigned int*)sorted_slot, (unsigned int*)map, n_active);
    return pd_launch_status();
}
