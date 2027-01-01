// moe/q8_pf.cuh - the sorted Q8_0 MoE pair's prefill bodies and its exported
// launchers (pd_q8_0_moe_gate_up_mma, the GEGLU twin, pd_q8_0_moe_down_mma),
// which route wide walks to them. Textually-included segment of the pack TU,
// after moe/q8.cuh (its tile constants, compute and launch helpers).
//
// Measured at the qwen3.6-35B-A3B / Qwen4-35B-A3B expert shape (embd 2048,
// ff 512, 256 experts, top-8), 4096 tokens on GB10, us a layer
// (bench/qwen4_moe_pf_gb10_bench.cu): gate|up 5484 -> 4031, down 6106 -> 3397.
// Every output bit-identical to the shipped kernels (same per-element
// arithmetic; only the data engine changes):
//   - the shipped pair staged its activations and both scale planes with
//     SYNCHRONOUS loads: ncu put 65% of the down's stall samples on the shared
//     stores waiting for them (long scoreboard), memory at 22% of peak. Here
//     every byte is a 16-byte cp.async, the next chunk in flight behind this
//     one's MMA;
//   - the down's K is ff = 512, two chunks: per (block, 64-row tile) CTA the
//     index loads, prologue and epilogue outweighed the MMA. Its body keeps
//     the block's activations for the whole K resident and walks 8 row tiles
//     through a 3-deep weight ring, the top-k weights in shared memory.
// Election: K a multiple of 256 (a 16-byte copy never crosses a row end) and
// a walk wide enough that 1 CTA/SM fills the die; the shipped (BM, DB)
// kernels keep everything else (decode widths, ragged K).
#pragma once

// Async staging of one K chunk (8 blocks of 32) into a stage: the weight rows
// (pd_qmma_issue_w) and their f16 scales, the activation rows and their f32
// scales - every byte a 16-byte cp.async, so no warp waits on a global load
// before its shared store (the stall that owned the synchronous staging).
template <uint32_t BM>
__device__ __forceinline__ void pd_q8pf_stage(int* __restrict__ tw, int* __restrict__ ty,
    const int8_t* __restrict__ wd, const __half* __restrict__ ws, size_t wrow0,
    uint32_t row_base, uint32_t out_dim, uint32_t in_dim,
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const unsigned int* __restrict__ rows, uint32_t kt, uint32_t tid) {
    const uint32_t n_blocks = in_dim >> 5;
    pd_qmma_issue_w(tw, wd, wrow0, row_base, out_dim, in_dim, kt, tid);
    if (tid < PD_QMMA_ROWS) {
        const uint32_t row = tid;
        const bool ok = row_base + row < out_dim;
        pd_cp_async16(tw + row * PD_QMMA_WK + 64u,
                      ws + (wrow0 + (ok ? row : 0u)) * n_blocks + kt * 8u, ok);
    }
    #pragma unroll
    for (uint32_t it = 0; it < (BM * 16u + 255u) / 256u; ++it) {
        const uint32_t i = it * 256u + tid;
        if (i < BM * 16u) {
            const uint32_t c = i >> 4, j = i & 15u;
            const unsigned int r = rows[c];
            const bool ok = r != PD_MOE_PAD;
            pd_cp_async16(ty + c * PD_MMQ_XK + j * 4u,
                          xq + (size_t)(ok ? r : 0u) * in_dim + kt * 256u + j * 16u, ok);
        }
    }
    if (tid < BM * 2u) {
        const uint32_t c = tid >> 1, h = tid & 1u;
        const unsigned int r = rows[c];
        const bool ok = r != PD_MOE_PAD;
        pd_cp_async16(ty + c * PD_MMQ_XK + 64u + h * 4u,
                      xs + (size_t)(ok ? r : 0u) * n_blocks + kt * 8u + h * 4u, ok);
    }
}

// gate|up: the shipped (BM, DB) kernel's tile, MMA walk and in-register
// quantize epilogue verbatim, over a two-stage ring of pd_q8pf_stage chunks
// (gate's K walk, then up's) - 1 CTA/SM, nothing synchronous in the K loop.
template <uint32_t BM, bool GELU = false>
__global__ void __launch_bounds__(256, 1) pd_q8pf_gate_up_kernel(
    const int8_t* __restrict__ gate_data, const __half* __restrict__ gate_scale,
    const int8_t* __restrict__ up_data, const __half* __restrict__ up_scale,
    const unsigned int* __restrict__ sorted_row, const unsigned int* __restrict__ block_expert,
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    int8_t* __restrict__ fq, float* __restrict__ fs, uint32_t in_dim, uint32_t ff) {
#if PD_MMA_OK
    constexpr bool RELU2 = false;
    const uint32_t blk = blockIdx.x;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t row_base = blockIdx.y * PD_QMMA_ROWS;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t i0 = (warp >> 2) * 32u;
    const uint32_t joff = (warp & 3u) * 8u;
    const uint32_t nk = (in_dim + 255u) >> 8;
    constexpr uint32_t NH = BM / 32u;
    constexpr uint32_t STAGE = PD_QMMA_W_INT32 + BM * PD_MMQ_XK;
    extern __shared__ int pd_qmma_sh[];
    __shared__ unsigned int tok[BM];
    for (uint32_t i = tid; i < BM; i += 256u) tok[i] = sorted_row[(size_t)blk * BM + i];
    __syncthreads();
    float acc_g[NH][2][4] = {}, acc_u[NH][2][4] = {};
    const size_t wrow0 = (size_t)e * ff + row_base;
    const uint32_t T = 2u * nk;   // gate's K walk, then up's
    auto issue = [&](uint32_t tk) {
        int* st = pd_qmma_sh + (tk & 1u) * STAGE;
        const bool up = tk >= nk;
        pd_q8pf_stage<BM>(st, st + PD_QMMA_W_INT32, up ? up_data : gate_data,
                      up ? up_scale : gate_scale, wrow0, row_base, ff, in_dim, xq, xs,
                      tok, up ? tk - nk : tk, tid);
        asm volatile("cp.async.commit_group;");
    };
    issue(0);
    for (uint32_t tk = 0; tk < T; ++tk) {
        if (tk + 1u < T) { issue(tk + 1u); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        const uint32_t mat = tk >= nk ? 1u : 0u;
        int* tw = pd_qmma_sh + (tk & 1u) * STAGE;
        int* tile_y = tw + PD_QMMA_W_INT32;
            #pragma unroll
            for (uint32_t th = 0; th < NH; ++th) {
                const uint32_t jb = th * 32u + joff;       // this half's token base
                float (*acc)[4] = mat ? acc_u[th] : acc_g[th];
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint32_t k00 = h * 32u;
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 4u; ++kk) {
                        const uint32_t bb = (k00 >> 3) + kk;
                        const uint32_t ko = k00 + kk * 8u;
                        const int b0 = tile_y[(jb + g) * PD_MMQ_XK + ko + t];
                        const int b1 = tile_y[(jb + g) * PD_MMQ_XK + ko + 4u + t];
                        const float dB0 =
                            ((const float*)tile_y)[(jb + 2u * t) * PD_MMQ_XK + 64u + bb];
                        const float dB1 =
                            ((const float*)tile_y)[(jb + 2u * t + 1u) * PD_MMQ_XK + 64u + bb];
                        #pragma unroll
                        for (uint32_t n = 0; n < 2u; ++n) {
                            const uint32_t r0 = (i0 + n * 16u + g) * PD_QMMA_WK;
                            const uint32_t r8 = (i0 + n * 16u + 8u + g) * PD_QMMA_WK;
                            // PTX m16n8k32.s8 A layout: k-half0 = elems {4t..4t+3}
                            // (word t of the 8-word block), k-half1 = {16+4t..}
                            // (word 4+t) - the same halves the B fragment uses.
                            const int A0 = tw[r0 + bb * 8u + t];
                            const int A2 = tw[r0 + bb * 8u + 4u + t];
                            const int A1 = tw[r8 + bb * 8u + t];
                            const int A3 = tw[r8 + bb * 8u + 4u + t];
                            const float dA0 = __half2float(((const __half*)(tw + r0 + 64u))[bb]);
                            const float dA1 = __half2float(((const __half*)(tw + r8 + 64u))[bb]);
                            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(b0), "r"(b1));
                            acc[n][0] += dA0 * dB0 * (float)d0;
                            acc[n][1] += dA0 * dB1 * (float)d1;
                            acc[n][2] += dA1 * dB0 * (float)d2;
                            acc[n][3] += dA1 * dB1 * (float)d3;
                        }
                    }
                }
            }
            __syncthreads();   // this stage is rewritten two ticks on
    }
    // plain silu(g)*u (qwen: no bias, no clamp), quantized per-32 output block
    // in REGISTERS -- fq/fs are the down GEMM's direct input, the f32
    // activation never lands in memory. Same in-register amax/shfl scheme as
    // the mxfp4 epilogue; PAD rows write exact zeros (data and scale).
    const uint32_t n_sb = ff >> 5;
    #pragma unroll
    for (uint32_t th = 0; th < NH; ++th) {
        const uint32_t jb = th * 32u + joff;
        #pragma unroll
        for (uint32_t qc = 0; qc < 2u; ++qc) {
            const uint32_t c = jb + 2u * t + qc;
            const bool pad = tok[c] == PD_MOE_PAD;
            const uint32_t rb = row_base + i0;
            float sw[4];
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                #pragma unroll
                for (uint32_t hq = 0; hq < 2u; ++hq) {
                    const uint32_t q = qc + 2u * hq;
                    const uint32_t r = rb + n * 16u + hq * 8u + g;
                    float out = 0.f;
                    if (!pad && r < ff && RELU2) {
                        // the dp4a sorted kernel's exact expression
                        const float v = fmaxf(acc_u[th][n][q], 0.0f);
                        out = v * v;
                    } else if (!pad && r < ff) {
                        const float gv = acc_g[th][n][q];
                        const float uv = acc_u[th][n][q];
                        out = GELU
                            ? 0.5f * gv
                                  * (1.0f
                                     + tanhf(0.79788456080286535587989211986876f * gv
                                             * (1.0f + 0.044715f * gv * gv)))
                                  * uv
                            : (gv / (1.0f + __expf(-gv))) * uv;
                    }
                    sw[n * 2u + hq] = out;
                }
            }
            float a = fmaxf(fmaxf(fabsf(sw[0]), fabsf(sw[1])), fmaxf(fabsf(sw[2]), fabsf(sw[3])));
            #pragma unroll
            for (uint32_t o = 4; o <= 16u; o <<= 1)
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const float scl = a * (1.0f / 127.0f);
            const float invs = scl > 0.f ? 1.0f / scl : 0.f;
            const size_t row = (size_t)blk * BM + c;
            if (rb < ff) {
                #pragma unroll
                for (uint32_t v = 0; v < 4u; ++v) {
                    const uint32_t r = rb + (v >> 1) * 16u + (v & 1u) * 8u + g;
                    int qi = __float2int_rn(sw[v] * invs);
                    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
                    fq[row * ff + r] = (int8_t)qi;
                }
                if (g == 0) fs[row * n_sb + (rb >> 5)] = scl;
            }
        }
    }
#else
    (void)gate_data; (void)gate_scale; (void)up_data; (void)up_scale; (void)sorted_row;
    (void)block_expert; (void)xq; (void)xs; (void)fq; (void)fs; (void)in_dim; (void)ff;
#endif
}


// Down v3: a CTA keeps its token block's activations for the whole K (=ff)
// resident and walks RT weight-row tiles of 64 through an S-deep cp.async
// ring - the K = 512 down is two chunks, so the per-CTA fixed costs (index
// loads, prologue, epilogue) are paid once per RT tiles instead of per tile,
// and the activation tile is staged once instead of RT times. Same per-element
// arithmetic as the shipped kernel (bitwise).
template <uint32_t BM, uint32_t RT, uint32_t S>
__global__ void __launch_bounds__(256, 1) pd_q8pf_down_kernel(
    const int8_t* __restrict__ down_data, const __half* __restrict__ down_scale,
    const unsigned int* __restrict__ sorted_row, const unsigned int* __restrict__ sorted_slot,
    const unsigned int* __restrict__ block_expert, const float* __restrict__ topk_w,
    const int8_t* __restrict__ fq, const float* __restrict__ fs,
    float* __restrict__ part, uint32_t ff, uint32_t embd, uint32_t n_active) {
#if PD_MMA_OK
    const uint32_t blk = blockIdx.x;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t i0 = (warp >> 2) * 32u;
    const uint32_t joff = (warp & 3u) * 8u;
    const uint32_t nk = (ff + 255u) >> 8;          // K chunks (2 at ff 512)
    const uint32_t n_blocks = ff >> 5;
    constexpr uint32_t NH = BM / 32u;
    extern __shared__ int pd_qmma_sh[];
    int* ybase = pd_qmma_sh;                        // [nk][BM][PD_MMQ_XK]
    int* ring = pd_qmma_sh + nk * BM * PD_MMQ_XK;   // [S][PD_QMMA_W_INT32]
    __shared__ unsigned int tok[BM], slt[BM], idn[BM];
    __shared__ float wk[BM];
    for (uint32_t i = tid; i < BM; i += 256u) {
        tok[i] = sorted_row[(size_t)blk * BM + i];
        slt[i] = sorted_slot[(size_t)blk * BM + i];
        idn[i] = blk * BM + i;
        wk[i] = tok[i] != PD_MOE_PAD ? topk_w[(size_t)tok[i] * n_active + slt[i]] : 0.f;
    }
    __syncthreads();
    // the activations: every K chunk, once (with the first weight stage)
    for (uint32_t kt = 0; kt < nk; ++kt) {
        int* ty = ybase + kt * BM * PD_MMQ_XK;
        #pragma unroll
        for (uint32_t it = 0; it < (BM * 16u + 255u) / 256u; ++it) {
            const uint32_t q = it * 256u + tid;
            if (q < BM * 16u) {
                const uint32_t c = q >> 4, j = q & 15u;
                pd_cp_async16(ty + c * PD_MMQ_XK + j * 4u, fq + (size_t)idn[c] * ff + kt * 256u + j * 16u, true);
            }
        }
        if (tid < BM * 2u) {
            const uint32_t c = tid >> 1, h = tid & 1u;
            pd_cp_async16(ty + c * PD_MMQ_XK + 64u + h * 4u, fs + (size_t)idn[c] * n_blocks + kt * 8u + h * 4u, true);
        }
    }
    const uint32_t rt0 = blockIdx.y * RT;
    const uint32_t T = RT * nk;
    auto issue = [&](uint32_t tk) {
        if (tk < T) {
            const uint32_t rt = rt0 + tk / nk, kt = tk % nk;
            const uint32_t row_base = rt * PD_QMMA_ROWS;
            int* tw = ring + (tk % S) * PD_QMMA_W_INT32;
            const size_t wrow0 = (size_t)e * embd + row_base;
            pd_qmma_issue_w(tw, down_data, wrow0, row_base, embd, ff, kt, tid);
            if (tid < PD_QMMA_ROWS) {
                const bool ok = row_base + tid < embd;
                pd_cp_async16(tw + tid * PD_QMMA_WK + 64u,
                              down_scale + (wrow0 + (ok ? tid : 0u)) * n_blocks + kt * 8u, ok);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    #pragma unroll
    for (uint32_t s = 0; s < S - 1u; ++s) issue(s);
    float acc[NH][2][4];
    for (uint32_t tk = 0; tk < T; ++tk) {
        issue(tk + S - 1u);
        asm volatile("cp.async.wait_group %0;" ::"n"(S - 1u));
        __syncthreads();
        const uint32_t kt = tk % nk;
        if (kt == 0u) {
            #pragma unroll
            for (uint32_t a = 0; a < NH; ++a)
                #pragma unroll
                for (uint32_t b = 0; b < 2u; ++b)
                    #pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) acc[a][b][q] = 0.f;
        }
        int* tw = ring + (tk % S) * PD_QMMA_W_INT32;
        int* tile_y = ybase + kt * BM * PD_MMQ_XK;
            #pragma unroll
            for (uint32_t th = 0; th < NH; ++th) {
                const uint32_t jb = th * 32u + joff;
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint32_t k00 = h * 32u;
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 4u; ++kk) {
                        const uint32_t bb = (k00 >> 3) + kk;
                        const uint32_t ko = k00 + kk * 8u;
                        const int b0 = tile_y[(jb + g) * PD_MMQ_XK + ko + t];
                        const int b1 = tile_y[(jb + g) * PD_MMQ_XK + ko + 4u + t];
                        const float dB0 =
                            ((const float*)tile_y)[(jb + 2u * t) * PD_MMQ_XK + 64u + bb];
                        const float dB1 =
                            ((const float*)tile_y)[(jb + 2u * t + 1u) * PD_MMQ_XK + 64u + bb];
                        #pragma unroll
                        for (uint32_t n = 0; n < 2u; ++n) {
                            const uint32_t r0 = (i0 + n * 16u + g) * PD_QMMA_WK;
                            const uint32_t r8 = (i0 + n * 16u + 8u + g) * PD_QMMA_WK;
                            // PTX A layout: k-halves at words t and 4+t (see gate_up)
                            const int A0 = tw[r0 + bb * 8u + t];
                            const int A2 = tw[r0 + bb * 8u + 4u + t];
                            const int A1 = tw[r8 + bb * 8u + t];
                            const int A3 = tw[r8 + bb * 8u + 4u + t];
                            const float dA0 = __half2float(((const __half*)(tw + r0 + 64u))[bb]);
                            const float dA1 = __half2float(((const __half*)(tw + r8 + 64u))[bb]);
                            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(b0), "r"(b1));
                            acc[th][n][0] += dA0 * dB0 * (float)d0;
                            acc[th][n][1] += dA0 * dB1 * (float)d1;
                            acc[th][n][2] += dA1 * dB0 * (float)d2;
                            acc[th][n][3] += dA1 * dB1 * (float)d3;
                        }
                    }
                }
            }
        if (kt + 1u == nk) {
            const uint32_t row_base = (rt0 + tk / nk) * PD_QMMA_ROWS;
        #pragma unroll
        for (uint32_t th = 0; th < NH; ++th) {
            const uint32_t c0 = th * 32u + joff + 2u * t;
            #pragma unroll
            for (uint32_t n = 0; n < 2u; ++n) {
                const uint32_t r0 = row_base + i0 + n * 16u + g;
                const uint32_t r8 = r0 + 8u;
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    const uint32_t r = (q & 2u) ? r8 : r0;
                    const uint32_t c = c0 + (q & 1u);
                    const unsigned int token = tok[c];
                    if (r >= embd || token == PD_MOE_PAD) continue;
                    const float w = wk[c];
                    part[((size_t)token * n_active + slt[c]) * embd + r] = w * acc[th][n][q];
                }
            }
        }
        }
        __syncthreads();   // the ring slot is reissued S - 1 ticks on
    }
#else
    (void)down_data; (void)down_scale; (void)sorted_row; (void)sorted_slot;
    (void)block_expert; (void)topk_w; (void)fq; (void)fs; (void)part;
    (void)ff; (void)embd; (void)n_active;
#endif
}

// prefill election floors: sorted blocks a walk needs before the 1-CTA/SM
// bodies above take it (bench/qwen4_moe_xover_gb10_bench.cu, us a call at
// tokens 256 / 1024 / 4096): gate|up ties the shipped bodies at every width
// and wins from ~2K tokens (5933 -> 4289 at BM 32); the down ties below ~1K
// tokens and wins from there (2217 -> 2003, 6665 -> 3282)
#define PD_Q8PF_GU_MIN_BLOCKS 256u
#define PD_Q8PF_DN_MIN_BLOCKS 500u
#define PD_Q8PF_SMEM_MAX 100352u   // GB10 / sm_12x opt-in shared memory a block, less
                                    // 1 KB for the bodies' static index arrays

// PADDOCK_NO_Q8PF=1 pins the shipped bodies at every width (the A/B leg and
// the end-to-end bit check - both bodies must give the same bytes)
static bool pd_q8pf_on() {
    static const bool off = pd_env("PADDOCK_NO_Q8PF") != nullptr;
    return !off;
}

template <uint32_t BM, bool GELU>
static int pd_q8pf_launch_gu(const int8_t* gd, const __half* gs, const int8_t* ud,
                             const __half* us, const unsigned int* sr, const unsigned int* be,
                             const int8_t* xq, const float* xs, int8_t* fq, float* fs,
                             uint32_t in_dim, uint32_t ff, uint32_t max_blocks,
                             cudaStream_t stream) {
    constexpr uint32_t smem = 2u * (PD_QMMA_W_INT32 + BM * PD_MMQ_XK) * 4u;
    PD_DEV_STATIC(bool, attr, false);
    if (!attr) {
        cudaFuncSetAttribute((const void*)pd_q8pf_gate_up_kernel<BM, GELU>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    dim3 grid(max_blocks, (ff + PD_QMMA_ROWS - 1u) / PD_QMMA_ROWS);
    pd_q8pf_gate_up_kernel<BM, GELU><<<grid, 256, smem, stream>>>(gd, gs, ud, us, sr, be, xq,
                                                                  xs, fq, fs, in_dim, ff);
    return pd_launch_status();
}

template <uint32_t BM>
static int pd_q8pf_launch_dn(const int8_t* dd, const __half* ds, const unsigned int* sr,
                             const unsigned int* sl, const unsigned int* be, const float* tw,
                             const int8_t* fq, const float* fs, float* part, uint32_t ff,
                             uint32_t embd, uint32_t n_active, uint32_t max_blocks,
                             cudaStream_t stream) {
    const uint32_t smem = ((ff >> 8) * BM * PD_MMQ_XK + 3u * PD_QMMA_W_INT32) * 4u;
    // raised to what this K needs (the opt-in ceiling also counts the static
    // index arrays, so asking for the whole ceiling fails)
    PD_DEV_STATIC(uint32_t, attr, 0);
    if (smem > attr) {
        cudaFuncSetAttribute((const void*)pd_q8pf_down_kernel<BM, 8u, 3u>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr = smem;
    }
    dim3 grid(max_blocks, ((embd + PD_QMMA_ROWS - 1u) / PD_QMMA_ROWS + 7u) / 8u);
    pd_q8pf_down_kernel<BM, 8u, 3u><<<grid, 256, smem, stream>>>(dd, ds, sr, sl, be, tw, fq,
                                                                 fs, part, ff, embd, n_active);
    return pd_launch_status();
}

// bm selects the block tile: 64 -> wider prefill block (single-buffered weights),
// else the 32-token serving/decode default (double-buffered). The sorted layout
// (moe_align bm) and fq/fs sizing at the call site must match bm.
PD_EXPORT
int pd_q8_0_moe_gate_up_mma(const void* gate_data, const void* gate_scale,
                            const void* up_data, const void* up_scale,
                            const void* sorted_row, const void* block_expert,
                            const void* xq, const void* xs, void* fq, void* fs,
                            uint32_t in_dim, uint32_t ff, uint32_t max_blocks,
                            uint32_t bm, void* stream) {
    if (ff == 0 || max_blocks == 0) return 0;
    if ((in_dim & 255u) != 0 || (ff & 31u) != 0) return cudaErrorInvalidValue;
    const int8_t* gd = (const int8_t*)gate_data; const __half* gs = (const __half*)gate_scale;
    const int8_t* ud = (const int8_t*)up_data; const __half* us = (const __half*)up_scale;
    const unsigned int* sr = (const unsigned int*)sorted_row;
    const unsigned int* be = (const unsigned int*)block_expert;
    const int8_t* xqp = (const int8_t*)xq; const float* xsp = (const float*)xs;
    int8_t* fqp = (int8_t*)fq; float* fsp = (float*)fs;
    cudaStream_t st = (cudaStream_t)stream;
    if (max_blocks >= PD_Q8PF_GU_MIN_BLOCKS && pd_q8pf_on())
        return bm >= 64u ? pd_q8pf_launch_gu<64u, false>(gd, gs, ud, us, sr, be, xqp, xsp, fqp,
                                                         fsp, in_dim, ff, max_blocks, st)
                         : pd_q8pf_launch_gu<32u, false>(gd, gs, ud, us, sr, be, xqp, xsp, fqp,
                                                         fsp, in_dim, ff, max_blocks, st);
    if (bm >= 64u)
        return pd_launch_qmma_gu<64u, false>(gd, gs, ud, us, sr, be, xqp, xsp, fqp, fsp,
                                             in_dim, ff, max_blocks, st);
    return pd_launch_qmma_gu<32u, true>(gd, gs, ud, us, sr, be, xqp, xsp, fqp, fsp,
                                        in_dim, ff, max_blocks, st);
}

// GEGLU twin of the mma launcher above (gemma4-A4B routed experts): same
// sorted layout/fq handshake, gelu_tanh epilogue instantiations.
PD_EXPORT
int pd_q8_0_moe_gate_up_mma_geglu(const void* gate_data, const void* gate_scale,
                                  const void* up_data, const void* up_scale,
                                  const void* sorted_row, const void* block_expert,
                                  const void* xq, const void* xs, void* fq, void* fs,
                                  uint32_t in_dim, uint32_t ff, uint32_t max_blocks,
                                  uint32_t bm, void* stream) {
    if (ff == 0 || max_blocks == 0) return 0;
    if ((in_dim & 255u) != 0 || (ff & 31u) != 0) return cudaErrorInvalidValue;
    const int8_t* gd = (const int8_t*)gate_data; const __half* gs = (const __half*)gate_scale;
    const int8_t* ud = (const int8_t*)up_data; const __half* us = (const __half*)up_scale;
    const unsigned int* sr = (const unsigned int*)sorted_row;
    const unsigned int* be = (const unsigned int*)block_expert;
    const int8_t* xqp = (const int8_t*)xq; const float* xsp = (const float*)xs;
    int8_t* fqp = (int8_t*)fq; float* fsp = (float*)fs;
    cudaStream_t st = (cudaStream_t)stream;
    if (max_blocks >= PD_Q8PF_GU_MIN_BLOCKS && pd_q8pf_on())
        return bm >= 64u ? pd_q8pf_launch_gu<64u, true>(gd, gs, ud, us, sr, be, xqp, xsp, fqp,
                                                        fsp, in_dim, ff, max_blocks, st)
                         : pd_q8pf_launch_gu<32u, true>(gd, gs, ud, us, sr, be, xqp, xsp, fqp,
                                                        fsp, in_dim, ff, max_blocks, st);
    if (bm >= 64u)
        return pd_launch_qmma_gu<64u, false, true>(gd, gs, ud, us, sr, be, xqp, xsp, fqp,
                                                   fsp, in_dim, ff, max_blocks, st);
    return pd_launch_qmma_gu<32u, true, true>(gd, gs, ud, us, sr, be, xqp, xsp, fqp, fsp,
                                              in_dim, ff, max_blocks, st);
}

template <uint32_t BM, bool DB>
static int pd_launch_qmma_dn(const int8_t* dd, const __half* ds, const unsigned int* sr,
                             const unsigned int* sl, const unsigned int* be,
                             const float* tw, const int8_t* fq, const float* fs,
                             float* part, uint32_t ff, uint32_t embd, uint32_t n_active,
                             uint32_t max_blocks, cudaStream_t stream) {
    constexpr uint32_t smem = pd_qmma_smem<BM, DB>();
    PD_DEV_STATIC(bool, attr, false);
    if (!attr) {
        cudaFuncSetAttribute((const void*)pd_q8_0_moe_down_mma_kernel<BM, DB>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    dim3 grid(max_blocks, (embd + PD_QMMA_ROWS - 1u) / PD_QMMA_ROWS);
    pd_q8_0_moe_down_mma_kernel<BM, DB><<<grid, 256, smem, stream>>>(
        dd, ds, sr, sl, be, tw, fq, fs, part, ff, embd, n_active);
    return pd_launch_status();
}

PD_EXPORT
int pd_q8_0_moe_down_mma(const void* down_data, const void* down_scale,
                         const void* sorted_row, const void* sorted_slot,
                         const void* block_expert, const void* topk_w, const void* fq,
                         const void* fs, void* part, uint32_t ff, uint32_t embd,
                         uint32_t n_active, uint32_t max_blocks, uint32_t bm, void* stream) {
    if (embd == 0 || max_blocks == 0) return 0;
    // K = ff only needs Q8-block granularity: the K walk is fully guarded
    // (issue_w `gb < n_blocks` -> zfill cp.async, stage_y zero-fills data AND
    // scales past n_blocks; zero x anything accumulates exactly 0). The old
    // 256-multiple check was conservative - the gemma4-A4B's ff_exp=704 is
    // the first ragged-K consumer (validated vs the token-batched pair).
    if ((ff & 31u) != 0 || (embd & 31u) != 0) return cudaErrorInvalidValue;
    const int8_t* dd = (const int8_t*)down_data; const __half* ds = (const __half*)down_scale;
    const unsigned int* sr = (const unsigned int*)sorted_row;
    const unsigned int* sl = (const unsigned int*)sorted_slot;
    const unsigned int* be = (const unsigned int*)block_expert;
    const float* tw = (const float*)topk_w; const int8_t* fqp = (const int8_t*)fq;
    const float* fsp = (const float*)fs; float* pp = (float*)part;
    cudaStream_t st = (cudaStream_t)stream;
    const uint32_t bmx = bm >= 64u ? 64u : 32u;
    if ((ff & 255u) == 0 && max_blocks >= PD_Q8PF_DN_MIN_BLOCKS && pd_q8pf_on() &&
        ((ff >> 8) * bmx * PD_MMQ_XK + 3u * PD_QMMA_W_INT32) * 4u <= PD_Q8PF_SMEM_MAX)
        return bmx == 64u ? pd_q8pf_launch_dn<64u>(dd, ds, sr, sl, be, tw, fqp, fsp, pp, ff,
                                                   embd, n_active, max_blocks, st)
                          : pd_q8pf_launch_dn<32u>(dd, ds, sr, sl, be, tw, fqp, fsp, pp, ff,
                                                   embd, n_active, max_blocks, st);
    if (bm >= 64u)
        return pd_launch_qmma_dn<64u, false>(dd, ds, sr, sl, be, tw, fqp, fsp, pp, ff, embd,
                                             n_active, max_blocks, st);
    return pd_launch_qmma_dn<32u, true>(dd, ds, sr, sl, be, tw, fqp, fsp, pp, ff, embd,
                                        n_active, max_blocks, st);
}

