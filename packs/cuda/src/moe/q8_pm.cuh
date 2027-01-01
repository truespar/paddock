// moe/q8_pm.cuh - the sorted Q8_0 MoE pair at prefill widths on the dense
// mmq_pipe tile (slots 1053-1054). Textually-included segment of the pack TU,
// after gemm/mmq.cuh (the pipe's staging helpers and layouts) and moe/q8_pf.cuh.
//
// The prefill bodies of moe/q8_pf.cuh run a 64 x 64 (weight rows x routed
// rows) tile: 8 warps of 32 x 16, four MMAs a k32 step, every fragment and
// scale a scalar shared load - ncu at 4096 tokens: the tensor pipe 20% busy,
// ~25 instructions an MMA. gemm/mmq.cuh's pipe tile is 128 x 128 with
// 32 x 64 warp tiles (16 MMAs a k32 step, A fragments hoisted per 128-K
// chunk) and runs the dense Q8_0 planes at ~0.4 of the int8 peak. Here it
// runs the routed pair:
// - gate|up: a CTA is one moe_align block of 128 routed rows (one expert)
//   x 64 gate rows over the SAME 64 up rows (mmq_gu's tile), the rows'
//   activations gathered per 128-K chunk from the trunk's mmq-layout
//   quantization (one 144 B record a row a chunk, PAD rows zero-filled), the
//   SwiGLU / GEGLU landing quantized per 32 ff-rows straight into the down's
//   input - mmq layout, the block's rows contiguous;
// - down: mmq_pipe's body over the expert's [embd x ff] plane and the
//   block's 128 rows, landing routed-weight partials exactly where the other
//   bodies do (pd_moe_slot_combine folds them).
// The per-element arithmetic is the other bodies': the same int8 values and
// scales (pd_quantize_q8_mmq's math is pd_quantize_q8's), the k32 blocks
// folded in ascending order through `acc += dA * dB * (float)d`, the
// activation formulas and the per-32 quantize of q8_pf's gate|up - so the
// partials are q8_pf's bit for bit (bench/qwen4_moe_pm_gb10_bench.cu).
//
// An expert's routed rows fill its blocks in order, so only its last block
// carries padding, all of it at the end. Both kernels stop at the block's
// first all-padding 16-column group: an expert averages one 128-row block of
// rows at a 4096-row walk (8 of 256 picks), so about half of them spill a
// second block of a few rows, and before this every padding column took the
// whole MMA and scale fold - about a third of the pair's work. A padding
// column's output is never stored, and each kept column's arithmetic is
// unchanged, so the partials are the same bits.
#pragma once

#define PD_Q8PM_BM 128u   // routed rows a block (moe_align_bm's bm)
// output tiles a down CTA walks (pd_q8pm_down_kernel's MPER): GB10 at Qwen4's
// shape (2048 x 512 experts) 4096 tokens 3154 -> 2951 us, level from 512 to
// 2048 tokens, the same bits (bench/qwen4_moe_pm_gb10_bench.cu)
#ifndef PD_Q8PM_DN_MPER
#define PD_Q8PM_DN_MPER 4u
#endif

// one 128-K chunk of the block's routed rows into a y-buffer: row c's 144 B
// mmq record of token tok[c] (pd_quantize_q8_mmq's layout over tok_pad rows)
__device__ __forceinline__ void pd_q8pm_issue_y(int* __restrict__ ybuf,
                                                const uint8_t* __restrict__ yq,
                                                const unsigned int* __restrict__ tok,
                                                uint32_t tok_pad, uint32_t kc, uint32_t tid) {
#if PD_MMA_OK
    #pragma unroll
    for (uint32_t it = 0; it < 5u; ++it) {   // 128 rows x 9 segments of 16 B
        const uint32_t i = it * 256u + tid;
        if (i < 1152u) {
            const uint32_t c = i / 9u, s = i - c * 9u;
            const unsigned int r = tok[c];
            const bool ok = r != PD_MOE_PAD;
            pd_cpa16p(ybuf + c * PD_MMQ_YK + s * 4u,
                      yq + ((size_t)kc * tok_pad + (ok ? r : 0u)) * 144u + s * 16u, ok);
        }
    }
#endif
}

// gate|up, grid (ff / 64, blocks). ACT: PD_ACT_SILU (q8_pf's SwiGLU) or
// PD_ACT_GELU (its tanh GEGLU) - the formulas verbatim, __expf included.
template <int ACT>
__global__ void __launch_bounds__(256, 1) pd_q8pm_gate_up_kernel(
        const int8_t* __restrict__ gd, const __half* __restrict__ gs,
        const int8_t* __restrict__ ud, const __half* __restrict__ us,
        const unsigned int* __restrict__ sorted_row, const unsigned int* __restrict__ block_expert,
        const uint8_t* __restrict__ yq, uint8_t* __restrict__ yo,
        uint32_t in_dim, uint32_t ff, uint32_t tok_pad, uint32_t rows_pad) {
#if PD_MMA_OK
    const uint32_t blk = blockIdx.y;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    extern __shared__ int pd_q8pm_sh[];
    int* wbuf0 = pd_q8pm_sh;
    int* wbuf1 = wbuf0 + 128 * PD_MMQ_PIPE_WK;
    int* ybuf0 = wbuf1 + 128 * PD_MMQ_PIPE_WK;
    int* ybuf1 = ybuf0 + 128 * PD_MMQ_YK;
    __shared__ unsigned int tok[PD_Q8PM_BM];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t n_k32 = in_dim >> 2;
    const uint32_t n_blocks = in_dim >> 5;
    const uint32_t n_chunks = in_dim >> 7;
    const uint32_t f0 = blockIdx.x * 64u;
    // the expert's planes: rows e * ff .. (e + 1) * ff of each
    const size_t eoff = (size_t)e * ff;
    const int8_t* gde = gd + eoff * in_dim;
    const int8_t* ude = ud + eoff * in_dim;
    const __half* gse = gs + eoff * n_blocks;
    const __half* use = us + eoff * n_blocks;

    for (uint32_t i = tid; i < PD_Q8PM_BM; i += 256u) tok[i] = sorted_row[(size_t)blk * PD_Q8PM_BM + i];
    __syncthreads();
    // the block's routed rows (a prefix), rounded to the 16-column groups
    const uint32_t nv = __syncthreads_count(tid < PD_Q8PM_BM && tok[tid] != PD_MOE_PAD);

    float acc[16][4] = {};
    pd_mmqgu_issue_w(wbuf0, gde, gse, ude, use, f0, ff, n_k32, n_blocks, in_dim, 0u, tid);
    pd_q8pm_issue_y(ybuf0, yq, tok, tok_pad, 0u, tid);
    asm volatile("cp.async.commit_group;");

    for (uint32_t kc = 0; kc < n_chunks; ++kc) {
        int* tw = (kc & 1u) ? wbuf1 : wbuf0;
        int* ty = (kc & 1u) ? ybuf1 : ybuf0;
        if (kc + 1u < n_chunks) {
            pd_mmqgu_issue_w((kc & 1u) ? wbuf0 : wbuf1, gde, gse, ude, use, f0, ff, n_k32,
                             n_blocks, in_dim, kc + 1u, tid);
            pd_q8pm_issue_y((kc & 1u) ? ybuf0 : ybuf1, yq, tok, tok_pad, kc + 1u, tid);
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        int A[2][4][4];
        float dA[2][2][4];
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t r0 = (i0 + n * 16u + g) * PD_MMQ_PIPE_WK;
            const uint32_t r8 = (i0 + n * 16u + 8u + g) * PD_MMQ_PIPE_WK;
            #pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
                const uint32_t ko = kk * 8u;
                A[n][kk][0] = tw[r0 + ko + t];
                A[n][kk][1] = tw[r8 + ko + t];
                A[n][kk][2] = tw[r0 + ko + 4u + t];
                A[n][kk][3] = tw[r8 + ko + 4u + t];
                dA[n][0][kk] = __half2float(((const __half*)(tw + r0 + 32u))[kk]);
                dA[n][1][kk] = __half2float(((const __half*)(tw + r8 + 32u))[kk]);
            }
        }
        #pragma unroll
        for (uint32_t j0 = 0; j0 < 128u; j0 += 16u) {
            if (j0 >= nv) break;   // padding columns from here on
            const uint32_t jc = j0 + joff;
            #pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
                const uint32_t ko = kk * 8u;
                const int b0 = ty[(jc + g) * PD_MMQ_YK + 4u + ko + t];
                const int b1 = ty[(jc + g) * PD_MMQ_YK + 4u + ko + 4u + t];
                const float dB0 = ((const float*)ty)[(jc + 2u * t) * PD_MMQ_YK + kk];
                const float dB1 = ((const float*)ty)[(jc + 2u * t + 1u) * PD_MMQ_YK + kk];
                #pragma unroll
                for (uint32_t n = 0; n < 2u; ++n) {
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                        : "r"(A[n][kk][0]), "r"(A[n][kk][1]), "r"(A[n][kk][2]),
                          "r"(A[n][kk][3]), "r"(b0), "r"(b1));
                    acc[(j0 >> 3) + n][0] += dA[n][0][kk] * dB0 * (float)d0;
                    acc[(j0 >> 3) + n][1] += dA[n][0][kk] * dB1 * (float)d1;
                    acc[(j0 >> 3) + n][2] += dA[n][1][kk] * dB0 * (float)d2;
                    acc[(j0 >> 3) + n][3] += dA[n][1][kk] * dB1 * (float)d3;
                }
            }
        }
        __syncthreads();
    }

    // the up warps' accumulators to the gate warps (mmq_gu's exchange)
    float* xch = reinterpret_cast<float*>(pd_q8pm_sh);
    if (warp >= 4u) {
        #pragma unroll
        for (uint32_t q = 0; q < 16u; ++q)
            #pragma unroll
            for (uint32_t c = 0; c < 4u; ++c)
                xch[(((warp - 4u) * 16u + q) * 4u + c) * 32u + lane] = acc[q][c];
    }
    __syncthreads();
    if (warp >= 4u) return;
    #pragma unroll
    for (uint32_t q = 0; q < 16u; ++q)
        #pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            const float gv = acc[q][c];
            const float uv = xch[((warp * 16u + q) * 4u + c) * 32u + lane];
            acc[q][c] = ACT == PD_ACT_SILU
                ? (gv / (1.0f + __expf(-gv))) * uv
                : 0.5f * gv
                      * (1.0f + tanhf(0.79788456080286535587989211986876f * gv
                                      * (1.0f + 0.044715f * gv * gv)))
                      * uv;
        }
    // a warp's 32 rows are one quantize block of the down's input
    const uint32_t fblk = f0 + i0;
    const uint32_t kco = fblk >> 7, bi = (fblk & 127u) >> 5;
    #pragma unroll
    for (uint32_t j0 = 0; j0 < 128u; j0 += 16u) {
        if (j0 >= nv) break;   // the down reads no padding group past the last kept one
        #pragma unroll
        for (uint32_t c = 0; c < 2u; ++c) {
            const float v0 = acc[(j0 >> 3)][c], v1 = acc[(j0 >> 3)][2u + c];
            const float v2 = acc[(j0 >> 3) + 1u][c], v3 = acc[(j0 >> 3) + 1u][2u + c];
            float a = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (uint32_t s = 4; s < 32u; s <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, s));
            const float scl = a * (1.0f / 127.0f);
            const float inv = scl > 0.0f ? 1.0f / scl : 0.0f;
            auto q8 = [&](float v) -> char {
                const int qi = __float2int_rn(v * inv);
                return (char)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            };
            const uint32_t col = j0 + joff + 2u * t + c;
            uint8_t* rec = yo + ((size_t)kco * rows_pad + (size_t)blk * PD_Q8PM_BM + col) * 144u;
            char* dq = reinterpret_cast<char*>(rec + 16u + bi * 32u);
            dq[g] = q8(v0);
            dq[8u + g] = q8(v1);
            dq[16u + g] = q8(v2);
            dq[24u + g] = q8(v3);
            if (g == 0u) reinterpret_cast<float*>(rec)[bi] = scl;
        }
    }
#else
    (void)gd; (void)gs; (void)ud; (void)us; (void)sorted_row; (void)block_expert;
    (void)yq; (void)yo; (void)in_dim; (void)ff; (void)tok_pad; (void)rows_pad;
#endif
}

// down, grid (ceil(ceil(embd / 128) / MPER), blocks): mmq_pipe over the
// expert's plane and the block's contiguous rows, routed-weight partials out.
// PT: the partials' storage - f32, or f16 (slot 1073: half the bytes the down
// writes and the fold reads back, the same value rounded at the store and
// saturated at +-65504, as the hc state's f16 stores).
// MPER: 128-row output tiles a CTA walks on ONE continuous chunk ring. The
// down's K is the expert's ff (512 at Qwen4: four 128-K chunks), so a CTA
// that paid its own prologue (the block's token / slot / weight gathers) and
// first-chunk latency for one tile spent most of its time waiting
// (long-scoreboard + barrier stalls 7.8 of 11.9 cycles an issue, one CTA an
// SM). Each tile's K walk is unchanged - the same bits.
template <typename PT, uint32_t MPER = 1u>
__global__ void __launch_bounds__(256, 1) pd_q8pm_down_kernel(
        const int8_t* __restrict__ dd, const __half* __restrict__ ds,
        const unsigned int* __restrict__ sorted_row, const unsigned int* __restrict__ sorted_slot,
        const unsigned int* __restrict__ block_expert, const float* __restrict__ topk_w,
        const uint8_t* __restrict__ yo, PT* __restrict__ part,
        uint32_t ff, uint32_t embd, uint32_t n_active, uint32_t rows_pad) {
#if PD_MMA_OK
    const uint32_t blk = blockIdx.y;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    extern __shared__ int pd_q8pm_sh[];
    int* wbuf0 = pd_q8pm_sh;
    int* wbuf1 = wbuf0 + 128 * PD_MMQ_PIPE_WK;
    int* ybuf0 = wbuf1 + 128 * PD_MMQ_PIPE_WK;
    int* ybuf1 = ybuf0 + 128 * PD_MMQ_YK;
    __shared__ unsigned int tok[PD_Q8PM_BM], slt[PD_Q8PM_BM];
    __shared__ float wk[PD_Q8PM_BM];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t i0 = (warp >> 1) * 32u;
    const uint32_t joff = (warp & 1u) * 8u;
    const uint32_t n_k32 = ff >> 2;
    const uint32_t n_blocks = ff >> 5;
    const uint32_t n_chunks = ff >> 7;
    const uint32_t rt0 = blockIdx.x * MPER;
    const uint32_t n_rt = (embd + 127u) / 128u;
    const uint32_t mt = n_rt - rt0 < MPER ? n_rt - rt0 : MPER;
    const uint32_t n_steps = mt * n_chunks;
    const int8_t* dde = dd + (size_t)e * embd * ff;
    const __half* dse = ds + (size_t)e * embd * n_blocks;
    const uint8_t* yb = yo + (size_t)blk * PD_Q8PM_BM * 144u;

    for (uint32_t i = tid; i < PD_Q8PM_BM; i += 256u) {
        const size_t si = (size_t)blk * PD_Q8PM_BM + i;
        tok[i] = sorted_row[si];
        slt[i] = sorted_slot[si];
        wk[i] = tok[i] != PD_MOE_PAD ? topk_w[(size_t)tok[i] * n_active + slt[i]] : 0.f;
    }
    __syncthreads();
    const uint32_t nv = __syncthreads_count(tid < PD_Q8PM_BM && tok[tid] != PD_MOE_PAD);
    // 9 segments of 16 B a row, for the 16-column groups the MMAs read
    const uint32_t nseg = ((nv + 15u) & ~15u) * 9u;

    auto issue_y = [&](int* ybuf, uint32_t kc) {
        const uint8_t* src = yb + (size_t)kc * rows_pad * 144u;
        #pragma unroll
        for (uint32_t it = 0; it < 5u; ++it)
            if (it * 256u + tid < nseg)
                pd_cpa16p(ybuf + (it * 256u + tid) * 4u, src + (size_t)(it * 256u + tid) * 16u, true);
    };
    float acc[16][4] = {};
    // step st: chunk st % n_chunks of output tile rt0 + st / n_chunks
    pd_mmqp_issue_w(wbuf0, dde, dse, rt0 * 128u, embd, n_k32, n_blocks, ff, 0u, tid);
    issue_y(ybuf0, 0u);
    asm volatile("cp.async.commit_group;");

    for (uint32_t st = 0; st < n_steps; ++st) {
        const uint32_t kc = st % n_chunks;
        int* tw = (st & 1u) ? wbuf1 : wbuf0;
        int* ty = (st & 1u) ? ybuf1 : ybuf0;
        if (st + 1u < n_steps) {
            const uint32_t nx = st + 1u;
            pd_mmqp_issue_w((st & 1u) ? wbuf0 : wbuf1, dde, dse, (rt0 + nx / n_chunks) * 128u, embd,
                            n_k32, n_blocks, ff, nx % n_chunks, tid);
            issue_y((st & 1u) ? ybuf0 : ybuf1, nx % n_chunks);
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        int A[2][4][4];
        float dA[2][2][4];
        #pragma unroll
        for (uint32_t n = 0; n < 2u; ++n) {
            const uint32_t r0 = (i0 + n * 16u + g) * PD_MMQ_PIPE_WK;
            const uint32_t r8 = (i0 + n * 16u + 8u + g) * PD_MMQ_PIPE_WK;
            #pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
                const uint32_t ko = kk * 8u;
                A[n][kk][0] = tw[r0 + ko + t];
                A[n][kk][1] = tw[r8 + ko + t];
                A[n][kk][2] = tw[r0 + ko + 4u + t];
                A[n][kk][3] = tw[r8 + ko + 4u + t];
                dA[n][0][kk] = __half2float(((const __half*)(tw + r0 + 32u))[kk]);
                dA[n][1][kk] = __half2float(((const __half*)(tw + r8 + 32u))[kk]);
            }
        }
        #pragma unroll
        for (uint32_t j0 = 0; j0 < 128u; j0 += 16u) {
            if (j0 >= nv) break;   // padding columns from here on
            const uint32_t jc = j0 + joff;
            #pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
                const uint32_t ko = kk * 8u;
                const int b0 = ty[(jc + g) * PD_MMQ_YK + 4u + ko + t];
                const int b1 = ty[(jc + g) * PD_MMQ_YK + 4u + ko + 4u + t];
                const float dB0 = ((const float*)ty)[(jc + 2u * t) * PD_MMQ_YK + kk];
                const float dB1 = ((const float*)ty)[(jc + 2u * t + 1u) * PD_MMQ_YK + kk];
                #pragma unroll
                for (uint32_t n = 0; n < 2u; ++n) {
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                        : "r"(A[n][kk][0]), "r"(A[n][kk][1]), "r"(A[n][kk][2]),
                          "r"(A[n][kk][3]), "r"(b0), "r"(b1));
                    acc[(j0 >> 3) + n][0] += dA[n][0][kk] * dB0 * (float)d0;
                    acc[(j0 >> 3) + n][1] += dA[n][0][kk] * dB1 * (float)d1;
                    acc[(j0 >> 3) + n][2] += dA[n][1][kk] * dB0 * (float)d2;
                    acc[(j0 >> 3) + n][3] += dA[n][1][kk] * dB1 * (float)d3;
                }
            }
        }
        __syncthreads();
        if (kc + 1u < n_chunks) continue;
        // the tile's last chunk: its partials out (the next tile's first
        // chunk is already in flight), the accumulators cleared for it
        const uint32_t row_base = (rt0 + st / n_chunks) * 128u;
        #pragma unroll
        for (uint32_t j0 = 0; j0 < 128u; j0 += 16u) {
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    const uint32_t r = row_base + i0 + n * 16u + g + ((q & 2u) ? 8u : 0u);
                    const uint32_t c = j0 + joff + 2u * t + (q & 1u);
                    const unsigned int token = tok[c];
                    if (r < embd && token != PD_MOE_PAD)
                        PdH<PT>::st(part, ((size_t)token * n_active + slt[c]) * embd + r,
                                    wk[c] * acc[(j0 >> 3) + n][q]);
                    acc[(j0 >> 3) + n][q] = 0.0f;
                }
            }
        }
    }
#else
    (void)dd; (void)ds; (void)sorted_row; (void)sorted_slot; (void)block_expert; (void)topk_w;
    (void)yo; (void)part; (void)ff; (void)embd; (void)n_active; (void)rows_pad;
#endif
}

// gate|up over moe_align_bm's 128-row blocks: yq = pd_quantize_q8_mmq of the
// walk's rows (tok_pad = its 128-padded row count), yo = the down's input in
// the mmq layout over ff ([ff / 128][n_blocks * 128][144 B]). act as
// pd_q8_0_gemm_mmq_gu's; in_dim and ff multiples of 128.
PD_EXPORT
int pd_q8_0_moe_gate_up_pm(const void* gate_data, const void* gate_scale, const void* up_data,
                           const void* up_scale, const void* sorted_row, const void* block_expert,
                           const void* yq, void* yo, uint32_t in_dim, uint32_t ff, uint32_t tok_pad,
                           uint32_t n_blocks, uint32_t act, void* stream) {
    if (n_blocks == 0 || ff == 0) return 0;
    if (act != PD_ACT_GELU && act != PD_ACT_SILU) return cudaErrorNotSupported;
    if ((in_dim & 127u) || (ff & 127u) || (tok_pad & 127u)) return cudaErrorInvalidValue;
    PD_DEV_ONCE(cudaError_t, attr, [] {
        cudaError_t e = cudaFuncSetAttribute((const void*)pd_q8pm_gate_up_kernel<PD_ACT_GELU>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int)PD_MMQ_PIPE_SMEM);
        if (e != cudaSuccess) return e;
        return cudaFuncSetAttribute((const void*)pd_q8pm_gate_up_kernel<PD_ACT_SILU>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)PD_MMQ_PIPE_SMEM);
    }());
    if (attr != cudaSuccess) return attr;
    const dim3 grid(ff / 64u, n_blocks);
    const uint32_t rows_pad = n_blocks * PD_Q8PM_BM;
    if (act == PD_ACT_SILU)
        pd_q8pm_gate_up_kernel<PD_ACT_SILU><<<grid, 256, PD_MMQ_PIPE_SMEM, (cudaStream_t)stream>>>(
            (const int8_t*)gate_data, (const __half*)gate_scale, (const int8_t*)up_data,
            (const __half*)up_scale, (const unsigned int*)sorted_row,
            (const unsigned int*)block_expert, (const uint8_t*)yq, (uint8_t*)yo, in_dim, ff,
            tok_pad, rows_pad);
    else
        pd_q8pm_gate_up_kernel<PD_ACT_GELU><<<grid, 256, PD_MMQ_PIPE_SMEM, (cudaStream_t)stream>>>(
            (const int8_t*)gate_data, (const __half*)gate_scale, (const int8_t*)up_data,
            (const __half*)up_scale, (const unsigned int*)sorted_row,
            (const unsigned int*)block_expert, (const uint8_t*)yq, (uint8_t*)yo, in_dim, ff,
            tok_pad, rows_pad);
    return pd_launch_status();
}

template <typename PT, uint32_t MPER = 1u>
static int pd_q8_0_moe_down_pm_go(const void* down_data, const void* down_scale,
                                  const void* sorted_row, const void* sorted_slot,
                                  const void* block_expert, const void* topk_w, const void* yo,
                                  void* part, uint32_t ff, uint32_t embd, uint32_t n_active,
                                  uint32_t n_blocks, void* stream) {
    if (n_blocks == 0 || embd == 0) return 0;
    if (ff & 127u) return cudaErrorInvalidValue;
    PD_DEV_ONCE(cudaError_t, attr, cudaFuncSetAttribute(
        (const void*)pd_q8pm_down_kernel<PT, MPER>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)PD_MMQ_PIPE_SMEM));
    if (attr != cudaSuccess) return attr;
    const dim3 grid(((embd + 127u) / 128u + MPER - 1u) / MPER, n_blocks);
    pd_q8pm_down_kernel<PT, MPER><<<grid, 256, PD_MMQ_PIPE_SMEM, (cudaStream_t)stream>>>(
        (const int8_t*)down_data, (const __half*)down_scale, (const unsigned int*)sorted_row,
        (const unsigned int*)sorted_slot, (const unsigned int*)block_expert, (const float*)topk_w,
        (const uint8_t*)yo, (PT*)part, ff, embd, n_active, n_blocks * PD_Q8PM_BM);
    return pd_launch_status();
}

// down over the same blocks: yo from pd_q8_0_moe_gate_up_pm, part as
// pd_q8_0_moe_down_mma's (fold with pd_moe_slot_combine). ff a multiple of 128.
PD_EXPORT
int pd_q8_0_moe_down_pm(const void* down_data, const void* down_scale, const void* sorted_row,
                        const void* sorted_slot, const void* block_expert, const void* topk_w,
                        const void* yo, void* part, uint32_t ff, uint32_t embd, uint32_t n_active,
                        uint32_t n_blocks, void* stream) {
    return pd_q8_0_moe_down_pm_go<float, PD_Q8PM_DN_MPER>(
        down_data, down_scale, sorted_row, sorted_slot, block_expert, topk_w, yo, part, ff, embd,
        n_active, n_blocks, stream);
}

// slot 1073: the same down, f16 partials (fold with pd_moe_slot_combine_gated_h16)
PD_EXPORT
int pd_q8_0_moe_down_pm_h16(const void* down_data, const void* down_scale,
                            const void* sorted_row, const void* sorted_slot,
                            const void* block_expert, const void* topk_w, const void* yo,
                            void* part, uint32_t ff, uint32_t embd, uint32_t n_active,
                            uint32_t n_blocks, void* stream) {
    return pd_q8_0_moe_down_pm_go<__half, PD_Q8PM_DN_MPER>(
        down_data, down_scale, sorted_row, sorted_slot, block_expert, topk_w, yo, part, ff, embd,
        n_active, n_blocks, stream);
}

// slot 1074: the MoE layer's whole tail in one pass over f16 partials -
// out[t] = (sum of t's n_active partials, f32, fixed slot order) + x[t] *
// sigmoid(s[t * srs]): pd_moe_slot_combine_init over the widened partials,
// then pd_q4x_add_gated_row's shared-expert add, bit for bit (the same
// expressions), without the f32 partials, the combined row's store and its
// re-read. embd % 4 == 0.
__global__ void pd_moe_slot_combine_gated_h16_kernel(
    const uint2* __restrict__ part, const float4* __restrict__ x, const float* __restrict__ s,
    uint32_t srs, float4* __restrict__ out, uint32_t embd4, uint32_t n_active, uint32_t rows) {
    PD_PDL_ARM();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * embd4) return;
    const size_t t = i / embd4, r = i % embd4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (uint32_t k = 0; k < n_active; ++k) {
        const uint2 pk = part[((size_t)t * n_active + k) * embd4 + r];
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
        acc.x += lo.x; acc.y += lo.y; acc.z += hi.x; acc.w += hi.y;
    }
    const float sg = pd_q4x_sig(s[t * srs]);
    const float4 xv = x[i];
    acc.x += xv.x * sg; acc.y += xv.y * sg; acc.z += xv.z * sg; acc.w += xv.w * sg;
    out[i] = acc;
}

PD_EXPORT
int pd_moe_slot_combine_gated_h16(const void* part, const void* x, const void* s, uint32_t srs,
                                  void* out, uint32_t embd, uint32_t n_active, uint32_t rows,
                                  void* stream) {
    if (rows == 0 || embd == 0) return 0;
    if (embd & 3u) return cudaErrorInvalidValue;
    const size_t total = (size_t)rows * (embd >> 2);
    const uint32_t blocks = (uint32_t)((total + 255u) / 256u);
    pd_moe_slot_combine_gated_h16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const uint2*)part, (const float4*)x, (const float*)s, srs, (float4*)out, embd >> 2,
        n_active, rows);
    return pd_launch_status();
}
