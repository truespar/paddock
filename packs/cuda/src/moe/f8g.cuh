// moe/f8g.cuh - routed experts of a 128x128 block-scaled FP8 checkpoint, W8A8
// with per-token 128-wide activation groups (slots 1056-1058). Textually-
// included segment of the pack TU, after gemm/mmq.cuh (pd_cpa16p) and the
// decode segment (PD_MOE_PAD).
//
// The format: each expert plane is [out, in] e4m3 with an f32 scale per
// 128x128 block (dequant = e4m3 * scale), and the checkpoint's activation
// scheme is dynamic - every token's activations quantized to e4m3 per 128
// values along K with an f32 scale (amax / 448). That is the class the
// rival engines serve this checkpoint in, and the math is
//     y[o] = sum_g (sum_{k in g} qx[k] * qw[o][k]) * sx[g] * sw[o/128][g].
//
// One tile family runs it at every width - the speculative verify, the
// decode tick and the prefill walk differ only in how many tokens an expert
// block carries (BM 8..64, moe_align_bm's blocks):
//   - weights are the MMA's A side (mma.sync m16n8k32 e4m3 x e4m3 -> f32),
//     tokens its B side, both staged raw through cp.async in 128-K chunks;
//   - a chunk's four k32 steps accumulate into a fresh f32 partial, folded
//     once: acc = fmaf(partial * sx, sw, acc), ascending over chunks;
//   - a tensor-core output element depends on its own row and column only,
//     so a token's values do not move with the block it rides in or the
//     tokens beside it: a verify row is the decode tick's, and a prefill
//     row is too.
// (Where the engine elects slot 1220, moe/band.cuh, the ticks and the verify
// walks take that launch, which reads their rows in f16: these tiles are the
// prompt walks' there.)
// The fold is once per 128 K (a Q8_0 tile folds per 32 and converts every
// int32 partial), so the tile runs at the e4m3 MMA's class.
//
// Records (the tile's B side): per 128-K chunk a token is one 144 B record,
// f32 scale | 12 pad | 128 e4m3 - [n_chunks][rows][144], the stride the Q8_0
// mmq pipe stages, so its bank-conflict-free fragment walk carries over.

// Every body here issues e4m3 converts or e4m3 x e4m3 mma.sync - sm_89+, so
// they gate on PD_F8W8_OK (moe/block_scale_quant.cuh) and compile empty below
// it; paddock_pack_kernels_v1 NULLs slots 1056-1058 on those dies.
#define PD_F8G_WK 36u       // staged row stride, int32 (128 B data + 16 pad)
#define PD_F8G_EPS 1e-10f   // amax floor: an all-zero group gets a finite scale

// four f32 -> four e4m3 (RN, satfinite), byte i = v_i
static __device__ __forceinline__ uint32_t pd_f8g_pack4(float v0, float v1, float v2, float v3) {
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// ---------------------------------------------------------------- quantize
// rows x K f32 -> [K/128][rows][144] records. One warp a (row, group): lane l
// holds values 4l..4l+3. s = max(amax, eps) / 448, q = e4m3(x / s).
__global__ void __launch_bounds__(256) pd_f8g_quant_kernel(const float* __restrict__ x,
                                                           uint8_t* __restrict__ out,
                                                           uint32_t rows, uint32_t K) {
#if PD_F8W8_OK
    const uint32_t gw = blockIdx.x * 8u + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    const uint32_t ng = K >> 7;
    if (gw >= rows * ng) return;
    const uint32_t r = gw / ng, gi = gw - r * ng;
    const float4 v = *reinterpret_cast<const float4*>(x + (size_t)r * K + gi * 128u + lane * 4u);
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (uint32_t o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float s = fmaxf(a, PD_F8G_EPS) / 448.0f;
    uint8_t* rec = out + ((size_t)gi * rows + r) * 144u;
    *reinterpret_cast<uint32_t*>(rec + 16u + lane * 4u) =
        pd_f8g_pack4(v.x / s, v.y / s, v.z / s, v.w / s);
    if (lane == 0) {
        *reinterpret_cast<float*>(rec) = s;
        *reinterpret_cast<uint32_t*>(rec + 4u) = 0u;
        *reinterpret_cast<uint2*>(rec + 8u) = make_uint2(0u, 0u);
    }
#else
    (void)x; (void)out; (void)rows; (void)K;
#endif
}

// ---------------------------------------------------------------- the tile
// CTA: W warps, each 32 weight rows (two m16 tiles) x BM tokens (BM/8 n8
// tiles): 32W weight rows. Weight rows come from `wrow(r)` (a plane row,
// nullptr = zero-filled), tokens from `yrec(kc, c)` (a record, nullptr =
// PAD). NST raw stages in the ring (2: the next chunk's copies behind this
// chunk's math; 1: that overlap left to other resident CTAs). After the walk
// acc[m][n][q] is row wr0 + 16m + g + 8*(q>>1), token 8n + 2t + (q&1).
// Per element the arithmetic is fixed - chunks ascending, a chunk's k32
// steps ascending into a zeroed partial, one fmaf fold - so no template
// argument moves a value.
template <uint32_t BM>
struct PdF8gTile {
    static constexpr uint32_t NT = BM / 8u;   // n8 tiles a warp
    float acc[2][NT][4];
};

template <uint32_t BM, uint32_t W, uint32_t NST>
static constexpr size_t pd_f8g_smem() {
    return (size_t)NST * (32u * W + BM) * PD_F8G_WK * 4u;
}

// `gfall`: any valid global address - a zero-filled copy (src-size 0) still
// names one
template <uint32_t BM, uint32_t W, uint32_t NST, typename WRow, typename WScale, typename YRec>
static __device__ __forceinline__ void pd_f8g_walk(PdF8gTile<BM>& T, int* sh, uint32_t in_dim,
                                                   const void* gfall, WRow wrow, WScale wscale,
                                                   YRec yrec) {
#if PD_F8W8_OK
    constexpr uint32_t NT = BM / 8u, WR = 32u * W, NTH = 32u * W;
    constexpr uint32_t SW = WR * PD_F8G_WK, SY = BM * PD_F8G_WK;   // int32 a stage
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t wr0 = warp * 32u;
    const uint32_t n_chunks = in_dim >> 7;
#pragma unroll
    for (uint32_t m = 0; m < 2u; ++m)
#pragma unroll
        for (uint32_t n = 0; n < NT; ++n)
#pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) T.acc[m][n][q] = 0.0f;

    auto wbuf = [&](uint32_t b) { return sh + b * (SW + SY); };
    auto ybuf = [&](uint32_t b) { return sh + b * (SW + SY) + SW; };
    auto issue = [&](uint32_t b, uint32_t kc) {
        int* wb = wbuf(b);
        int* yb = ybuf(b);
        // weights: WR rows x 8 segments of 16 B
#pragma unroll
        for (uint32_t it = 0; it < WR * 8u / NTH; ++it) {
            const uint32_t i = it * NTH + tid, row = i >> 3, seg = i & 7u;
            const int8_t* src = wrow(row);
            pd_cpa16p(wb + row * PD_F8G_WK + seg * 4u,
                      src ? (const char*)src + (size_t)kc * 128u + seg * 16u : (const char*)gfall,
                      src != nullptr);
        }
        // tokens: BM records of 9 segments (scale word + pad + 8 data)
        for (uint32_t i = tid; i < BM * 9u; i += NTH) {
            const uint32_t c = i / 9u, s = i - c * 9u;
            const uint8_t* rec = yrec(kc, c);
            pd_cpa16p(yb + c * PD_F8G_WK + s * 4u, rec ? rec + s * 16u : (const uint8_t*)gfall,
                      rec != nullptr);
        }
        asm volatile("cp.async.commit_group;");
    };

    issue(0u, 0u);
    for (uint32_t kc = 0; kc < n_chunks; ++kc) {
        const uint32_t b = NST == 2u ? (kc & 1u) : 0u;
        if (NST == 2u && kc + 1u < n_chunks) {
            issue(b ^ 1u, kc + 1u);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        const int* tw = wbuf(b);
        const int* ty = ybuf(b);
        int A[2][4][4];
#pragma unroll
        for (uint32_t m = 0; m < 2u; ++m) {
            const uint32_t r0 = (wr0 + m * 16u + g) * PD_F8G_WK;
            const uint32_t r8 = (wr0 + m * 16u + 8u + g) * PD_F8G_WK;
#pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
                const uint32_t ko = kk * 8u;
                A[m][kk][0] = tw[r0 + ko + t];
                A[m][kk][1] = tw[r8 + ko + t];
                A[m][kk][2] = tw[r0 + ko + 4u + t];
                A[m][kk][3] = tw[r8 + ko + 4u + t];
            }
        }
        const float sw0 = wscale(wr0, kc), sw1 = wscale(wr0 + 16u, kc);
#pragma unroll
        for (uint32_t n = 0; n < NT; ++n) {
            const uint32_t c0 = n * 8u;
            float p[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
                const uint32_t ko = kk * 8u;
                const int b0 = ty[(c0 + g) * PD_F8G_WK + 4u + ko + t];
                const int b1 = ty[(c0 + g) * PD_F8G_WK + 4u + ko + 4u + t];
#pragma unroll
                for (uint32_t m = 0; m < 2u; ++m)
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(p[m][0]), "+f"(p[m][1]), "+f"(p[m][2]), "+f"(p[m][3])
                        : "r"(A[m][kk][0]), "r"(A[m][kk][1]), "r"(A[m][kk][2]), "r"(A[m][kk][3]),
                          "r"(b0), "r"(b1));
            }
            // the chunk's fold: the token scales of columns 2t, 2t+1
            const float sx0 = ((const float*)ty)[(c0 + 2u * t) * PD_F8G_WK];
            const float sx1 = ((const float*)ty)[(c0 + 2u * t + 1u) * PD_F8G_WK];
#pragma unroll
            for (uint32_t m = 0; m < 2u; ++m) {
                const float sw = m ? sw1 : sw0;
                T.acc[m][n][0] = fmaf(p[m][0] * sx0, sw, T.acc[m][n][0]);
                T.acc[m][n][1] = fmaf(p[m][1] * sx1, sw, T.acc[m][n][1]);
                T.acc[m][n][2] = fmaf(p[m][2] * sx0, sw, T.acc[m][n][2]);
                T.acc[m][n][3] = fmaf(p[m][3] * sx1, sw, T.acc[m][n][3]);
            }
        }
        __syncthreads();   // the next issue writes the buffer read here
        if (NST == 1u && kc + 1u < n_chunks) issue(0u, kc + 1u);
    }
#else
    (void)T; (void)sh; (void)in_dim; (void)gfall; (void)wrow; (void)wscale; (void)yrec;
#endif
}

// ---------------------------------------------------------------- gate|up
// grid (ff / (16W), blocks). Gate rows f0..f0+16W-1 are warps [0, W/2), the
// same up rows warps [W/2, W); the up warps hand their accumulators over and
// the gate warps land silu(g) * u (pd_q8pm's SwiGLU). W = 8 covers a whole
// 128-wide ff group per token, so the CTA quantizes it straight into the
// down's records yo[(f0/128)][blk*BM + c][144]; a narrower CTA writes the
// f32 values to act[blk*BM + c][ff] for slot 1056 to quantize - the same
// values, the same formula, the same records.
template <uint32_t BM, uint32_t W, uint32_t NST>
__global__ void __launch_bounds__(32u * W) pd_f8g_gate_up_kernel(
    const uint8_t* __restrict__ gd, const float* __restrict__ gs, const uint8_t* __restrict__ ud,
    const float* __restrict__ us, const unsigned int* __restrict__ sorted_row,
    const unsigned int* __restrict__ block_expert, const uint8_t* __restrict__ yq,
    uint8_t* __restrict__ yo, float* __restrict__ act_out, uint32_t in_dim, uint32_t ff,
    uint32_t tok_rows, uint32_t rows_pad) {
#if PD_F8W8_OK
    constexpr bool FUSEQ = W == 8u;
    constexpr uint32_t HALF = 16u * W;   // ff rows this CTA lands
    const uint32_t blk = blockIdx.y;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    extern __shared__ int pd_f8g_sh[];
    __shared__ unsigned int tok[BM];
    __shared__ float amax[4][BM];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t f0 = blockIdx.x * HALF;
    const uint32_t kb = in_dim >> 7;   // scale blocks along K
    for (uint32_t i = tid; i < BM; i += 32u * W) tok[i] = sorted_row[(size_t)blk * BM + i];
    __syncthreads();
    const uint8_t* gde = gd + (size_t)e * ff * in_dim;
    const uint8_t* ude = ud + (size_t)e * ff * in_dim;
    // the 128-row scale block of rows f0.. (HALF divides 128)
    const float* gse = gs + ((size_t)e * (ff >> 7) + (f0 >> 7)) * kb;
    const float* use = us + ((size_t)e * (ff >> 7) + (f0 >> 7)) * kb;
    PdF8gTile<BM> T;
    pd_f8g_walk<BM, W, NST>(
        T, pd_f8g_sh, in_dim, gde,
        [&](uint32_t r) -> const int8_t* {
            return (const int8_t*)((r < HALF ? gde : ude) + (size_t)(f0 + (r % HALF)) * in_dim);
        },
        [&](uint32_t r, uint32_t kc) { return (r < HALF ? gse : use)[kc]; },
        [&](uint32_t kc, uint32_t c) -> const uint8_t* {
            const unsigned int tk = tok[c];
            return tk == PD_MOE_PAD ? nullptr : yq + ((size_t)kc * tok_rows + tk) * 144u;
        });

    // up warps hand their accumulators to the gate warps
    constexpr uint32_t NT = BM / 8u, GW = W / 2u;
    float* xch = reinterpret_cast<float*>(pd_f8g_sh);
    if (warp >= GW) {
#pragma unroll
        for (uint32_t m = 0; m < 2u; ++m)
#pragma unroll
            for (uint32_t n = 0; n < NT; ++n)
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q)
                    xch[((((warp - GW) * 2u + m) * NT + n) * 4u + q) * 32u + lane] = T.acc[m][n][q];
    }
    __syncthreads();
    float act[2][NT][4];
    if (warp < GW) {
#pragma unroll
        for (uint32_t m = 0; m < 2u; ++m)
#pragma unroll
            for (uint32_t n = 0; n < NT; ++n)
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    const float gv = T.acc[m][n][q];
                    const float uv = xch[(((warp * 2u + m) * NT + n) * 4u + q) * 32u + lane];
                    act[m][n][q] = (gv / (1.0f + __expf(-gv))) * uv;
                }
    }
    if constexpr (!FUSEQ) {
        if (warp < GW) {
#pragma unroll
            for (uint32_t m = 0; m < 2u; ++m)
#pragma unroll
                for (uint32_t n = 0; n < NT; ++n)
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        const uint32_t f = f0 + warp * 32u + m * 16u + g + ((q & 2u) ? 8u : 0u);
                        const uint32_t c = n * 8u + 2u * t + (q & 1u);
                        act_out[((size_t)blk * BM + c) * ff + f] = act[m][n][q];
                    }
        }
        return;
    }
    if (warp < GW) {
        // each token's amax over this warp's 32 ff rows: q / 2 -> column
#pragma unroll
        for (uint32_t n = 0; n < NT; ++n)
#pragma unroll
            for (uint32_t cc = 0; cc < 2u; ++cc) {
                float a = 0.0f;
#pragma unroll
                for (uint32_t m = 0; m < 2u; ++m)
                    a = fmaxf(a, fmaxf(fabsf(act[m][n][cc]), fabsf(act[m][n][2u + cc])));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
                if (g == 0u) amax[warp][n * 8u + 2u * t + cc] = a;
            }
    }
    __syncthreads();
    if (warp < GW) {
        uint8_t* yob = yo + ((size_t)(f0 >> 7) * rows_pad + (size_t)blk * BM) * 144u;
#pragma unroll
        for (uint32_t n = 0; n < NT; ++n)
#pragma unroll
            for (uint32_t cc = 0; cc < 2u; ++cc) {
                const uint32_t c = n * 8u + 2u * t + cc;
                const float a = fmaxf(fmaxf(amax[0][c], amax[1][c]), fmaxf(amax[2][c], amax[3][c]));
                const float s = fmaxf(a, PD_F8G_EPS) / 448.0f;
                uint8_t* rec = yob + (size_t)c * 144u;
                if (warp == 0u && g == 0u) {
                    *reinterpret_cast<float*>(rec) = s;
                    *reinterpret_cast<uint32_t*>(rec + 4u) = 0u;
                    *reinterpret_cast<uint2*>(rec + 8u) = make_uint2(0u, 0u);
                }
#pragma unroll
                for (uint32_t m = 0; m < 2u; ++m) {
                    // ff rows warp*32 + 16m + g and + 8 of this token
                    const uint32_t r = warp * 32u + m * 16u + g;
                    unsigned short v2;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                        : "=h"(v2)
                        : "f"(act[m][n][2u + cc] / s), "f"(act[m][n][cc] / s));
                    rec[16u + r] = (uint8_t)(v2 & 0xffu);
                    rec[16u + r + 8u] = (uint8_t)(v2 >> 8);
                }
            }
    }
#else
    (void)gd; (void)gs; (void)ud; (void)us; (void)sorted_row; (void)block_expert; (void)yq;
    (void)yo; (void)act_out; (void)in_dim; (void)ff; (void)tok_rows; (void)rows_pad;
#endif
}

// ---------------------------------------------------------------- down
// grid (ceil(embd / 32W), blocks): the expert's [embd x ff] plane over the
// block's records, routed-weight partials out exactly where the Q8_0 pairs
// land theirs (fold with pd_moe_slot_combine).
template <uint32_t BM, uint32_t W, uint32_t NST>
__global__ void __launch_bounds__(32u * W) pd_f8g_down_kernel(
    const uint8_t* __restrict__ dd, const float* __restrict__ ds,
    const unsigned int* __restrict__ sorted_row, const unsigned int* __restrict__ sorted_slot,
    const unsigned int* __restrict__ block_expert, const float* __restrict__ topk_w,
    const uint8_t* __restrict__ yo, float* __restrict__ part, uint32_t ff, uint32_t embd,
    uint32_t n_active, uint32_t rows_pad) {
#if PD_F8W8_OK
    constexpr uint32_t WR = 32u * W;
    const uint32_t blk = blockIdx.y;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    extern __shared__ int pd_f8g_sh[];
    __shared__ unsigned int tok[BM], slt[BM];
    __shared__ float wk[BM];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t r0 = blockIdx.x * WR;
    const uint32_t kb = ff >> 7;
    for (uint32_t i = tid; i < BM; i += WR) {
        const size_t si = (size_t)blk * BM + i;
        tok[i] = sorted_row[si];
        slt[i] = sorted_slot[si];
        wk[i] = tok[i] != PD_MOE_PAD ? topk_w[(size_t)tok[i] * n_active + slt[i]] : 0.f;
    }
    __syncthreads();
    const uint8_t* dde = dd + (size_t)e * embd * ff;
    const float* dse = ds + (size_t)e * ((embd + 127u) >> 7) * kb;
    const uint8_t* yb = yo + (size_t)blk * BM * 144u;
    PdF8gTile<BM> T;
    pd_f8g_walk<BM, W, NST>(
        T, pd_f8g_sh, ff, dde,
        [&](uint32_t r) -> const int8_t* {
            return r0 + r < embd ? (const int8_t*)(dde + (size_t)(r0 + r) * ff) : nullptr;
        },
        [&](uint32_t r, uint32_t kc) {
            const uint32_t rr = min(r0 + r, embd - 1u);
            return dse[(size_t)(rr >> 7) * kb + kc];
        },
        [&](uint32_t kc, uint32_t c) -> const uint8_t* {
            return tok[c] == PD_MOE_PAD ? nullptr : yb + ((size_t)kc * rows_pad + c) * 144u;
        });
    constexpr uint32_t NT = BM / 8u;
#pragma unroll
    for (uint32_t m = 0; m < 2u; ++m)
#pragma unroll
        for (uint32_t n = 0; n < NT; ++n)
#pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint32_t r = r0 + warp * 32u + m * 16u + g + ((q & 2u) ? 8u : 0u);
                const uint32_t c = n * 8u + 2u * t + (q & 1u);
                const unsigned int token = tok[c];
                if (r >= embd || token == PD_MOE_PAD) continue;
                part[((size_t)token * n_active + slt[c]) * embd + r] = wk[c] * T.acc[m][n][q];
            }
#else
    (void)dd; (void)ds; (void)sorted_row; (void)sorted_slot; (void)block_expert; (void)topk_w;
    (void)yo; (void)part; (void)ff; (void)embd; (void)n_active; (void)rows_pad;
#endif
}

// ---------------------------------------------------------------- decode streamers
// Blocks of 8 tokens (the decode tick, a verify round) are weight-stream
// bound, and a GB10 row-strided stream is paced by what one load instruction
// covers of each row: the CTA tile's padded 128 B chunks sit near half the
// read rate. These two kernels stream like the Q8_0 decode band's
// (gemm/q8_sb.cuh): one WARP owns one 16-row MMA tile for all of K and pulls
// it through a warp-private two-stage ring - 16 rows x 256 B a stage, each
// cp.async instruction 2 rows x 256 B, rows unpadded with the 16-byte units
// XOR-swizzled by row - ordered by __syncwarp alone. The 8 tokens' records
// are a few KB, read straight from L1 into the B fragments.
//
// Per element the arithmetic is the tile's: the canonical fragment layout,
// a chunk's four k32 steps into a zeroed f32 partial, fmaf(p * sx, sw, acc)
// ascending over chunks, the same SwiGLU - so a token's values are the
// tile's, and a prefill row's.
#define PD_F8GS_RB 256u                     // bytes a row a stage (2 chunks)
#define PD_F8GS_WPC 4u                      // warps a CTA
#define PD_F8GS_STAGE (16u * PD_F8GS_RB)    // one stage of a warp's ring

__device__ __forceinline__ uint32_t pd_f8gs_at(uint32_t r, uint32_t b) {
    return r * PD_F8GS_RB + ((((b >> 4) ^ (r & 7u)) << 4) | (b & 15u));
}

// One warp's 16 x 8 tile over K: rows from `rowp(i)` (i = 0..15, never
// null), the row-block scales `sw_lo(kc)` (rows 0-7) / `sw_hi(kc)` (8-15),
// tokens from `rec(kc, c)` (nullptr = PAD). acc[q]: row g + 8*(q>>1), token
// 2t + (q&1).
template <typename RowP, typename SwLo, typename SwHi, typename Rec>
static __device__ __forceinline__ void pd_f8gs_walk(float acc[4], uint8_t* ring, uint32_t in_dim,
                                                    RowP rowp, SwLo sw_lo, SwHi sw_hi, Rec rec) {
#if PD_F8W8_OK
    const uint32_t lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t cr = lane >> 4, cu = lane & 15u;   // copy: row 2i + cr, unit cu
    const uint32_t n_chunks = in_dim >> 7, nst = (n_chunks + 1u) >> 1;
    const int8_t* cpa[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) cpa[i] = rowp(2u * i + cr) + cu * 16u;
    auto issue = [&](uint32_t st, uint32_t slot) {
        uint8_t* stg = ring + slot * PD_F8GS_STAGE;
        // a half stage past the last chunk zero-fills (in_dim / 128 odd)
        const bool live = st * 2u + (cu >> 3) < n_chunks;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i)
            pd_cpa16p(stg + pd_f8gs_at(2u * i + cr, cu * 16u),
                      live ? cpa[i] + (size_t)st * PD_F8GS_RB : cpa[i], live);
        asm volatile("cp.async.commit_group;");
    };
    // the B side and every scale a stage needs, loaded one stage ahead into
    // registers: the records are a few KB and L1-resident, but a load in
    // front of each chunk's MMA chain serialized the whole walk on latency
    struct Ahead {
        uint32_t b[2][4][2];
        float sx[2][2], sw[2][2];
    };
    auto load = [&](uint32_t st, Ahead& o) {
#pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t kc = st * 2u + h;
            const bool in = kc < n_chunks;
            const uint8_t* rg = in ? rec(kc, g) : nullptr;
            const uint8_t* r0 = in ? rec(kc, 2u * t) : nullptr;
            const uint8_t* r1 = in ? rec(kc, 2u * t + 1u) : nullptr;
            o.sx[h][0] = r0 ? *reinterpret_cast<const float*>(r0) : 0.0f;
            o.sx[h][1] = r1 ? *reinterpret_cast<const float*>(r1) : 0.0f;
            o.sw[h][0] = in ? sw_lo(kc) : 0.0f;
            o.sw[h][1] = in ? sw_hi(kc) : 0.0f;
#pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
                o.b[h][kk][0] = rg ? *reinterpret_cast<const uint32_t*>(rg + 16u + kk * 32u + 4u * t) : 0u;
                o.b[h][kk][1] = rg ? *reinterpret_cast<const uint32_t*>(rg + 32u + kk * 32u + 4u * t) : 0u;
            }
        }
    };
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    Ahead cur, nxt;
    issue(0u, 0u);
    load(0u, cur);
    for (uint32_t st = 0; st < nst; ++st) {
        if (st + 1u < nst) {
            issue(st + 1u, (st + 1u) & 1u);
            load(st + 1u, nxt);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncwarp();
        const uint8_t* stg = ring + (st & 1u) * PD_F8GS_STAGE;
#pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t kc = st * 2u + h;
            if (kc >= n_chunks) break;
            float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
                const uint32_t kb = h * 128u + kk * 32u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(stg + pd_f8gs_at(g, kb + 4u * t));
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(stg + pd_f8gs_at(g + 8u, kb + 4u * t));
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(stg + pd_f8gs_at(g, kb + 16u + 4u * t));
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(stg + pd_f8gs_at(g + 8u, kb + 16u + 4u * t));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(p[0]), "+f"(p[1]), "+f"(p[2]), "+f"(p[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(cur.b[h][kk][0]),
                      "r"(cur.b[h][kk][1]));
            }
            acc[0] = fmaf(p[0] * cur.sx[h][0], cur.sw[h][0], acc[0]);
            acc[1] = fmaf(p[1] * cur.sx[h][1], cur.sw[h][0], acc[1]);
            acc[2] = fmaf(p[2] * cur.sx[h][0], cur.sw[h][1], acc[2]);
            acc[3] = fmaf(p[3] * cur.sx[h][1], cur.sw[h][1], acc[3]);
        }
        __syncwarp();   // the next issue writes the slot read here
        cur = nxt;
    }
#else
    (void)acc; (void)ring; (void)in_dim; (void)rowp; (void)sw_lo; (void)sw_hi; (void)rec;
#endif
}

// gate|up, grid (ff / 32, blocks): warp w of CTA x takes ff rows f..f+7 (f =
// 8 * (4x + w)): tile rows 0-7 the gate's, 8-15 the up's - a lane then holds
// both halves of its SwiGLU pairs. f32 SwiGLU out to act[blk*8 + c][ff].
__global__ void __launch_bounds__(PD_F8GS_WPC * 32u) pd_f8gs_gate_up_kernel(
    const uint8_t* __restrict__ gd, const float* __restrict__ gs, const uint8_t* __restrict__ ud,
    const float* __restrict__ us, const unsigned int* __restrict__ sorted_row,
    const unsigned int* __restrict__ block_expert, const uint8_t* __restrict__ yq,
    float* __restrict__ act, uint32_t in_dim, uint32_t ff, uint32_t tok_rows) {
#if PD_F8W8_OK
    const uint32_t blk = blockIdx.y;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    extern __shared__ __align__(16) uint8_t pd_f8gs_sm[];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t f = (blockIdx.x * PD_F8GS_WPC + warp) * 8u;
    const uint32_t kb = in_dim >> 7;
    __shared__ unsigned int tok[8];
    if (threadIdx.x < 8u) tok[threadIdx.x] = sorted_row[(size_t)blk * 8u + threadIdx.x];
    __syncthreads();
    const uint8_t* gde = gd + ((size_t)e * ff + f) * in_dim;
    const uint8_t* ude = ud + ((size_t)e * ff + f) * in_dim;
    const float* gse = gs + ((size_t)e * (ff >> 7) + (f >> 7)) * kb;
    const float* use = us + ((size_t)e * (ff >> 7) + (f >> 7)) * kb;
    float acc[4];
    pd_f8gs_walk(
        acc, pd_f8gs_sm + warp * 2u * PD_F8GS_STAGE, in_dim,
        [&](uint32_t i) -> const int8_t* {
            return (const int8_t*)((i < 8u ? gde : ude) + (size_t)(i & 7u) * in_dim);
        },
        [&](uint32_t kc) { return gse[kc]; }, [&](uint32_t kc) { return use[kc]; },
        [&](uint32_t kc, uint32_t c) -> const uint8_t* {
            const unsigned int tk = tok[c];
            return tk == PD_MOE_PAD ? nullptr : yq + ((size_t)kc * tok_rows + tk) * 144u;
        });
    // acc[0] / acc[2]: gate / up of ff row f + g, token 2t; acc[1] / acc[3]: token 2t + 1
#pragma unroll
    for (uint32_t cc = 0; cc < 2u; ++cc) {
        const float gv = acc[cc], uv = acc[2u + cc];
        act[((size_t)blk * 8u + 2u * t + cc) * ff + f + g] = (gv / (1.0f + __expf(-gv))) * uv;
    }
#else
    (void)gd; (void)gs; (void)ud; (void)us; (void)sorted_row; (void)block_expert; (void)yq;
    (void)act; (void)in_dim; (void)ff; (void)tok_rows;
#endif
}

// down, grid (ceil(embd / 64), blocks): warp w of CTA x takes rows r..r+15
// (r = 16 * (4x + w)) of the expert's [embd x ff] plane over the block's
// SwiGLU records; routed-weight partials out (fold with pd_moe_slot_combine).
__global__ void __launch_bounds__(PD_F8GS_WPC * 32u) pd_f8gs_down_kernel(
    const uint8_t* __restrict__ dd, const float* __restrict__ ds,
    const unsigned int* __restrict__ sorted_row, const unsigned int* __restrict__ sorted_slot,
    const unsigned int* __restrict__ block_expert, const float* __restrict__ topk_w,
    const uint8_t* __restrict__ yo, float* __restrict__ part, uint32_t ff, uint32_t embd,
    uint32_t n_active, uint32_t rows_pad) {
#if PD_F8W8_OK
    const uint32_t blk = blockIdx.y;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    extern __shared__ __align__(16) uint8_t pd_f8gs_sm[];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    __shared__ unsigned int tok[8], slt[8];
    __shared__ float wk[8];
    if (threadIdx.x < 8u) {
        const size_t si = (size_t)blk * 8u + threadIdx.x;
        tok[threadIdx.x] = sorted_row[si];
        slt[threadIdx.x] = sorted_slot[si];
        wk[threadIdx.x] = tok[threadIdx.x] != PD_MOE_PAD
                              ? topk_w[(size_t)tok[threadIdx.x] * n_active + slt[threadIdx.x]]
                              : 0.f;
    }
    __syncthreads();
    const uint32_t r = (blockIdx.x * PD_F8GS_WPC + warp) * 16u;
    if (r >= embd) return;   // warp-uniform, after the CTA barrier
    const uint32_t kb = ff >> 7;
    const uint8_t* dde = dd + ((size_t)e * embd + r) * ff;
    const float* dse = ds + ((size_t)e * ((embd + 127u) >> 7) + (r >> 7)) * kb;
    const uint8_t* yb = yo + (size_t)blk * 8u * 144u;
    float acc[4];
    pd_f8gs_walk(
        acc, pd_f8gs_sm + warp * 2u * PD_F8GS_STAGE, ff,
        [&](uint32_t i) -> const int8_t* {
            return (const int8_t*)(dde + (size_t)(r + i < embd ? i : 0u) * ff);
        },
        [&](uint32_t kc) { return dse[kc]; }, [&](uint32_t kc) { return dse[kc]; },
        [&](uint32_t kc, uint32_t c) -> const uint8_t* {
            return tok[c] == PD_MOE_PAD ? nullptr : yb + ((size_t)kc * rows_pad + c) * 144u;
        });
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        const uint32_t row = r + g + ((q & 2u) ? 8u : 0u);
        const uint32_t c = 2u * t + (q & 1u);
        const unsigned int token = tok[c];
        if (row >= embd || token == PD_MOE_PAD) continue;
        part[((size_t)token * n_active + slt[c]) * embd + row] = wk[c] * acc[q];
    }
#else
    (void)dd; (void)ds; (void)sorted_row; (void)sorted_slot; (void)block_expert; (void)topk_w;
    (void)yo; (void)part; (void)ff; (void)embd; (void)n_active; (void)rows_pad;
#endif
}

// ---------------------------------------------------------------- exports
// slot 1056: x [rows, K] f32 -> records [K/128][rows][144] (K a multiple of
// 128).
PD_EXPORT
int pd_f8g_quant(const void* x, void* out, uint32_t rows, uint32_t K, void* stream) {
    if (rows == 0) return 0;
    if (K == 0 || (K & 127u) || !pd_dev_cc89()) return -1;
    const uint32_t warps = rows * (K >> 7);
    pd_f8g_quant_kernel<<<(warps + 7u) / 8u, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (uint8_t*)out, rows, K);
    return pd_launch_status();
}

// The prefill ring depth (wide CTAs): see pd_f8g_walk.
#ifndef PD_F8G_NST
#define PD_F8G_NST 2u
#endif

template <uint32_t BM, uint32_t W, uint32_t NST>
static int pd_f8g_gate_up_go(const void* gd, const void* gs, const void* ud, const void* us,
                             const void* srow, const void* bexp, const void* yq, void* yo,
                             void* act, uint32_t in_dim, uint32_t ff, uint32_t tok_rows,
                             uint32_t n_blocks, cudaStream_t st) {
    constexpr size_t smem = pd_f8g_smem<BM, W, NST>();
    auto kern = pd_f8g_gate_up_kernel<BM, W, NST>;
    PD_DEV_ONCE(cudaError_t, attr, cudaFuncSetAttribute(
        (const void*)kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    if (attr != cudaSuccess) return attr;
    kern<<<dim3(ff / (16u * W), n_blocks), 32u * W, smem, st>>>(
        (const uint8_t*)gd, (const float*)gs, (const uint8_t*)ud, (const float*)us,
        (const unsigned int*)srow, (const unsigned int*)bexp, (const uint8_t*)yq, (uint8_t*)yo,
        (float*)act, in_dim, ff, tok_rows, n_blocks * BM);
    return pd_launch_status();
}

// slot 1057: gate|up + SwiGLU over moe_align_bm's blocks of bm (8 / 16 / 32
// / 64) tokens. yq = pd_f8g_quant of the walk's tok_rows rows, yo = the
// down's records [ff/128][n_blocks * bm][144]; act an f32 [n_blocks * bm]
// [ff] plane the bm-8 arm stages its SwiGLU in (its CTAs are narrower than
// a 128-wide group - the decode band wants the grid wide). Scales f32
// [n_expert][ff/128][in_dim/128]. in_dim, ff multiples of 128.
PD_EXPORT
int pd_f8g_moe_gate_up(const void* gate_data, const void* gate_scale, const void* up_data,
                       const void* up_scale, const void* sorted_row, const void* block_expert,
                       const void* yq, void* yo, void* act, uint32_t in_dim, uint32_t ff,
                       uint32_t tok_rows, uint32_t bm, uint32_t n_blocks, void* stream) {
    if (n_blocks == 0) return 0;
    if ((in_dim & 127u) || (ff & 127u) || ff == 0 || !pd_dev_cc89()) return -1;
    const cudaStream_t st = (cudaStream_t)stream;
#define PD_F8G_GU(B, WW, N) pd_f8g_gate_up_go<B, WW, N>(gate_data, gate_scale, up_data, up_scale, \
                                                 sorted_row, block_expert, yq, yo, act, in_dim, ff, \
                                                 tok_rows, n_blocks, st)
    switch (bm) {
        case 8u: {
            // the decode streamer, its f32 SwiGLU quantized by slot 1056
            if (act == nullptr || (ff & 31u)) return -1;
            constexpr size_t smem = PD_F8GS_WPC * 2u * PD_F8GS_STAGE;
            pd_f8gs_gate_up_kernel<<<dim3(ff / 32u, n_blocks), PD_F8GS_WPC * 32u, smem, st>>>(
                (const uint8_t*)gate_data, (const float*)gate_scale, (const uint8_t*)up_data,
                (const float*)up_scale, (const unsigned int*)sorted_row,
                (const unsigned int*)block_expert, (const uint8_t*)yq, (float*)act, in_dim, ff,
                tok_rows);
            const int rc = pd_launch_status();
            if (rc != 0) return rc;
            return pd_f8g_quant(act, yo, n_blocks * 8u, ff, stream);
        }
        case 16u: return PD_F8G_GU(16u, 8u, PD_F8G_NST);
        case 32u: return PD_F8G_GU(32u, 8u, PD_F8G_NST);
        case 64u: return PD_F8G_GU(64u, 8u, PD_F8G_NST);
        default: return -1;
    }
#undef PD_F8G_GU
}

template <uint32_t BM, uint32_t W, uint32_t NST>
static int pd_f8g_down_go(const void* dd, const void* ds, const void* srow, const void* sslot,
                          const void* bexp, const void* topk_w, const void* yo, void* part,
                          uint32_t ff, uint32_t embd, uint32_t n_active, uint32_t n_blocks,
                          cudaStream_t st) {
    constexpr size_t smem = pd_f8g_smem<BM, W, NST>();
    auto kern = pd_f8g_down_kernel<BM, W, NST>;
    PD_DEV_ONCE(cudaError_t, attr, cudaFuncSetAttribute(
        (const void*)kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    if (attr != cudaSuccess) return attr;
    kern<<<dim3((embd + 32u * W - 1u) / (32u * W), n_blocks), 32u * W, smem, st>>>(
        (const uint8_t*)dd, (const float*)ds, (const unsigned int*)srow,
        (const unsigned int*)sslot, (const unsigned int*)bexp, (const float*)topk_w,
        (const uint8_t*)yo, (float*)part, ff, embd, n_active, n_blocks * BM);
    return pd_launch_status();
}

// slot 1058: the down over the same blocks: yo from slot 1057, part
// [n_tokens * n_active][embd] as the Q8_0 pairs' (pd_moe_slot_combine folds
// it). Scales f32 [n_expert][ceil(embd/128)][ff/128]. ff a multiple of 128.
PD_EXPORT
int pd_f8g_moe_down(const void* down_data, const void* down_scale, const void* sorted_row,
                    const void* sorted_slot, const void* block_expert, const void* topk_w,
                    const void* yo, void* part, uint32_t ff, uint32_t embd, uint32_t n_active,
                    uint32_t bm, uint32_t n_blocks, void* stream) {
    if (n_blocks == 0 || embd == 0) return 0;
    if ((ff & 127u) || ff == 0 || !pd_dev_cc89()) return -1;
    const cudaStream_t st = (cudaStream_t)stream;
#define PD_F8G_DN(B, WW, N) pd_f8g_down_go<B, WW, N>(down_data, down_scale, sorted_row, \
                                              sorted_slot, block_expert, topk_w, yo, part, ff, \
                                              embd, n_active, n_blocks, st)
    switch (bm) {
        case 8u: {
            constexpr size_t smem = PD_F8GS_WPC * 2u * PD_F8GS_STAGE;
            pd_f8gs_down_kernel<<<dim3((embd + 63u) / 64u, n_blocks), PD_F8GS_WPC * 32u, smem, st>>>(
                (const uint8_t*)down_data, (const float*)down_scale,
                (const unsigned int*)sorted_row, (const unsigned int*)sorted_slot,
                (const unsigned int*)block_expert, (const float*)topk_w, (const uint8_t*)yo,
                (float*)part, ff, embd, n_active, n_blocks * 8u);
            return pd_launch_status();
        }
        case 16u: return PD_F8G_DN(16u, 8u, PD_F8G_NST);
        case 32u: return PD_F8G_DN(32u, 8u, PD_F8G_NST);
        case 64u: return PD_F8G_DN(64u, 8u, PD_F8G_NST);
        default: return -1;
    }
#undef PD_F8G_DN
}
