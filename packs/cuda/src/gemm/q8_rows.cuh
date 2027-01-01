// Row-exact multi-row twins of the batch-1 Q8_0 GEMVs (slot 598), and the
// K-split Q8_0 GEMV (slot 588) with its multi-token sibling.
//
// Why the twins exist: a speculative verify row must land exactly where a
// decode tick lands on that token, bit for bit - a near-tie greedy token does
// not survive a last-ulp difference, and the batched Q8_0 GEMMs (mt tiles,
// mmq) reduce in their own order. The qwen4_exp planes the decode tick runs
// through pd_q8_0_gemv_repacked (the hyper-connection up plane [320 -> 10240]
// and the shared-expert down plane) had no batch form, so the verify walked
// them one row per launch.
//
// Each twin reads a weight row ONCE and dots it against up to NB tokens, and
// per token runs the batch-1 kernel it mirrors verbatim - the same scale
// reads, the same 16-element chunks, the same shuffle tree and fold - so each
// token's output is the batch-1 call's bit for bit. Two bodies, as the
// batch-1 launcher has two: the warp-per-row form for rows of at most 64
// chunks (deltanet/core.cuh's pd_q8_0_gemv_repacked_warp_kernel) and the
// row-per-block form above that. The first twin was the block body per
// (row, token), one weight read per token: in a 4-row Flash-Next verify the
// hc up plane took 89 us against the decode tick's 17.5.

// token-block width for a batch: the kernels hold NB accumulators a lane, so
// NB is the batch itself up to 8 (a wider NB's idle slots cost registers -
// 5 tokens in an 8-wide block took 42 us against 27 for 4 in a 4-wide one)
__host__ static inline uint32_t pd_q8_nb(uint32_t batch) {
    return batch < 2u ? 2u : batch > 8u ? 8u : batch;
}
// dispatch a launch macro M(NB) over the NB pd_q8_nb elects
#define PD_Q8_NB_SWITCH(nb, M)          \
    switch (nb) {                       \
        case 2u: M(2u); break;          \
        case 3u: M(3u); break;          \
        case 4u: M(4u); break;          \
        case 5u: M(5u); break;          \
        case 6u: M(6u); break;          \
        case 7u: M(7u); break;          \
        default: M(8u); break;          \
    }

// the row-per-block body over NB tokens (grid (out_dim, ceil(batch / NB)))
template <uint32_t NB>
__global__ void pd_q8_0_gemv_rows_block_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    const uint32_t o = blockIdx.x, t0 = blockIdx.y * NB;
    if (o >= out_dim) return;
    const uint32_t nt = batch - t0 < NB ? batch - t0 : NB;
    uint32_t tid = threadIdx.x, nth = blockDim.x;
    uint32_t n_blocks = in_dim >> 5;
    extern __shared__ float ssc[];
    const __half* srow = scale + (size_t)o * n_blocks;
    for (uint32_t bl = tid; bl < n_blocks; bl += nth) ssc[bl] = __half2float(srow[bl]);
    PD_PDL_ARM();
    __shared__ float wsum[NB][32];
    __syncthreads();
    const int8_t* row = data + (size_t)o * in_dim;
    float acc[NB];
    #pragma unroll
    for (uint32_t t = 0; t < NB; ++t) acc[t] = 0.0f;
    for (uint32_t base = tid * 16u; base < in_dim; base += nth * 16u) {
        int4 wv = *reinterpret_cast<const int4*>(row + base);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        #pragma unroll
        for (uint32_t t = 0; t < NB; ++t) {
            if (t < nt) {
                const float* xr = x + (size_t)(t0 + t) * in_dim;
                float4 x0 = *reinterpret_cast<const float4*>(xr + base);
                float4 x1 = *reinterpret_cast<const float4*>(xr + base + 4);
                float4 x2 = *reinterpret_cast<const float4*>(xr + base + 8);
                float4 x3 = *reinterpret_cast<const float4*>(xr + base + 12);
                float s = (float)wb[0] * x0.x + (float)wb[1] * x0.y + (float)wb[2] * x0.z + (float)wb[3] * x0.w
                        + (float)wb[4] * x1.x + (float)wb[5] * x1.y + (float)wb[6] * x1.z + (float)wb[7] * x1.w
                        + (float)wb[8] * x2.x + (float)wb[9] * x2.y + (float)wb[10] * x2.z + (float)wb[11] * x2.w
                        + (float)wb[12] * x3.x + (float)wb[13] * x3.y + (float)wb[14] * x3.z + (float)wb[15] * x3.w;
                acc[t] += ssc[base >> 5] * s;
            }
        }
    }
    uint32_t warp = tid >> 5, lane = tid & 31u;
    #pragma unroll
    for (uint32_t t = 0; t < NB; ++t) {
        float a = acc[t];
        for (uint32_t s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
        if (lane == 0) wsum[t][warp] = a;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t nwarps = (nth + 31u) >> 5;
        for (uint32_t t = 0; t < nt; ++t) {
            float v = 0.0f;
            for (uint32_t w = 0; w < nwarps; ++w) v += wsum[t][w];
            if (bias) v += bias[o];
            y[(size_t)(t0 + t) * out_dim + o] = v;
        }
    }
}

// the warp-per-row body over NB tokens (grid (ceil(out_dim / 4), ceil(batch /
// NB)), 128 threads): warp w owns row 4*blockIdx.x + w for every token
template <uint32_t NB>
__global__ void pd_q8_0_gemv_rows_warp_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t o = blockIdx.x * 4u + warp, t0 = blockIdx.y * NB;
    const uint32_t nt = batch - t0 < NB ? batch - t0 : NB;
    const uint32_t nchunks = in_dim >> 4;
    const bool live = o < out_dim;
    const int8_t* row = data + (size_t)(live ? o : 0u) * in_dim;
    const __half* srow = scale + (size_t)(live ? o : 0u) * (in_dim >> 5);
    float sc[4];
    #pragma unroll
    for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t c = g * 32u + lane;
        sc[g] = live && c < nchunks ? __half2float(srow[(c * 16u) >> 5]) : 0.0f;
    }
    PD_PDL_ARM();
    if (!live) return;   // warp-uniform
    float v[NB];
    #pragma unroll
    for (uint32_t t = 0; t < NB; ++t) v[t] = 0.0f;
    #pragma unroll
    for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t c = g * 32u + lane;
        float acc[NB];
        #pragma unroll
        for (uint32_t t = 0; t < NB; ++t) acc[t] = 0.0f;
        if (c < nchunks) {
            const uint32_t base = c * 16u;
            int4 wv = *reinterpret_cast<const int4*>(row + base);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
            #pragma unroll
            for (uint32_t t = 0; t < NB; ++t) {
                if (t < nt) {
                    const float* xr = x + (size_t)(t0 + t) * in_dim;
                    float4 x0 = *reinterpret_cast<const float4*>(xr + base);
                    float4 x1 = *reinterpret_cast<const float4*>(xr + base + 4);
                    float4 x2 = *reinterpret_cast<const float4*>(xr + base + 8);
                    float4 x3 = *reinterpret_cast<const float4*>(xr + base + 12);
                    float s = (float)wb[0] * x0.x + (float)wb[1] * x0.y + (float)wb[2] * x0.z + (float)wb[3] * x0.w
                            + (float)wb[4] * x1.x + (float)wb[5] * x1.y + (float)wb[6] * x1.z + (float)wb[7] * x1.w
                            + (float)wb[8] * x2.x + (float)wb[9] * x2.y + (float)wb[10] * x2.z + (float)wb[11] * x2.w
                            + (float)wb[12] * x3.x + (float)wb[13] * x3.y + (float)wb[14] * x3.z + (float)wb[15] * x3.w;
                    acc[t] += sc[g] * s;
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0; t < NB; ++t) {
            float a = acc[t];
            for (uint32_t s2 = 16; s2 > 0; s2 >>= 1) a += __shfl_down_sync(0xffffffffu, a, s2);
            v[t] += a;   // lane 0's is the group's fold
        }
    }
    if (lane == 0) {
        for (uint32_t t = 0; t < nt; ++t) {
            float r = v[t];
            if (bias) r += bias[o];
            y[(size_t)(t0 + t) * out_dim + o] = r;
        }
    }
}

// Planes of at least PD_Q8_XS_MIN_OUT rows, 1..256 chunks a row - the
// lm_head class [2048 -> 248320], the q / GDN / hyper-connection / shared-
// expert planes of a verify walk. The row-per-block and warp-per-row bodies
// above re-read every token's activation row once per OUTPUT row from L2
// (248K x NB x 8 KB for the lm_head; ~4x the batch-1 time at 16 tokens).
// Here a block stages its NB tokens' activations in shared memory once and
// its 8 warps walk `rpw` row pairs each, the next pair's weights loaded into
// registers while this one computes.
//
// The float sequence is the batch-1 launcher's: rows of at most 64 chunks run
// the warp-per-row body there, longer ones the 128-thread block body, and
// both reduce the same way - group g is lanes 32g..32g+31 (the block body's
// warp g), lane c of it accumulates chunk 32g + c and, past 128 chunks, chunk
// 32g + c + 128 (`acc += sc * s`, from 0.0f), the group's 32 partials go
// through the shuffle-down tree (16, 8, 4, 2, 1), and the groups fold
// ascending from 0.0f. What changed is only how that runs:
// - the 4 x NB trees of a row go through one butterfly transpose-reduce:
//   each stage a lane keeps half its partials and adds its xor partner's
//   copy of them, so after five stages it holds whole trees. Every add is a
//   pair the shuffle-down tree adds (lanes L and L ^ 16, then L ^ 8, ...;
//   which of the pair is "first" does not matter - an IEEE add commutes),
//   so each tree is the shuffle tree's value bit for bit, in ~4 x 31 SEL /
//   SHFL / FADD instead of 4 x NB x 10;
// - the int8 -> f32 conversion of a lane's 16 weights is done once a row, not
//   once a token (exact either way), which needs the registers 256 threads
//   leave - at 512 the 128-register cap spilled and the compiler re-converted
//   every weight for every token;
// - two rows a warp share every activation load;
// - the activation quads are rotated in shared memory (pd_x16_quad) so the
//   float4 reads are conflict-free;
// - the token group is grid x, the fastest-launched index: the blocks that
//   read the same rows for different tokens run side by side, so every pass
//   past the first finds the rows in L2 (16 tokens: lm_head 5000 -> 3260 us,
//   q 198 -> 152; row groups first, the second pass came from DRAM).
// GB10, 16 tokens, cold L2: q [2048 -> 8192] 279 -> 159 us, z [-> 4096]
// 206 -> 119, hc up [256 -> 8192] 80 -> 51, lm_head 6009 -> 4961 us, ssm out
// [4096 -> 2048] 177 -> 147 (byte floors 131 / 65 / 16 / 3959 / 65). Every
// token lands on the batch-1 bits (gate: tests/gpu_q8_gemv_order.rs).
//
// The K-split twin (pd_q8_0_gemv_sk below) is this body over one split's span
// of K: grid y is the split, each block's rows produce that span's partial,
// and the row's last block folds the partials in ascending split order -
// pd_q8_0_gemv_sk_kernel's arithmetic, whose 128 threads walk the span the
// way the block body walks a row. `split` 1 is the plain twin.
#define PD_Q8_XS_THREADS 256u
template <uint32_t NB, uint32_t R, uint32_t CPL, bool SK>
__global__ void __launch_bounds__(PD_Q8_XS_THREADS, 1) pd_q8_0_gemv_rows_xs_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x, float* __restrict__ y,
    float* __restrict__ partials, unsigned int* __restrict__ counters, uint32_t in_dim,
    uint32_t out_dim, uint32_t split, uint32_t batch, uint32_t rpw) {
    static_assert(NB == 4u || NB == 8u, "4 x NB trees: 16 or 32");
    constexpr uint32_t NV = 4u * NB;   // a row's trees, [g * NB + t]
    constexpr uint32_t LS = 32u / NV;  // lanes holding one finished tree
    extern __shared__ __align__(16) float pd_q8xs_sm[];   // [NB][span], quads rotated
    constexpr uint32_t W = PD_Q8_XS_THREADS / 32u;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t sp = SK ? blockIdx.z : 0u, t0 = blockIdx.x * NB;
    const uint32_t nt = batch - t0 < NB ? batch - t0 : NB;
    // this split's span of K, as pd_q8_0_gemv_sk_kernel cuts it (32-aligned);
    // the whole row without SK
    const uint32_t cs = SK ? (((in_dim >> 5) + split - 1u) / split) * 32u : in_dim;
    const uint32_t k0 = sp * cs;
    const uint32_t k1 = SK ? min(k0 + cs, in_dim) : in_dim;
    const uint32_t nchunks = (k1 - k0) >> 4;
    // R rows' weights in registers: lane c of group g holds the span's chunk
    // 32g + c (and 32g + c + 128 at CPL 2)
    auto load = [&](uint32_t o, int4 (&w)[R][4][CPL], float (&sc)[R][4][CPL]) {
        #pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            const int8_t* row = data + (size_t)(o + r) * in_dim + k0;
            const __half* srow = scale + (size_t)(o + r) * (in_dim >> 5) + (k0 >> 5);
            #pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                #pragma unroll
                for (uint32_t k = 0; k < CPL; ++k) {
                    const uint32_t c = g * 32u + lane + 128u * k;
                    if (c < nchunks && o + r < out_dim) {
                        w[r][g][k] = *reinterpret_cast<const int4*>(row + c * 16u);
                        sc[r][g][k] = __half2float(srow[(c * 16u) >> 5]);
                    }
                }
            }
        }
    };
    uint32_t o = blockIdx.y * (W * rpw * R) + warp * R;
    int4 wn[R][4][CPL];
    float sn[R][4][CPL];
    load(o, wn, sn);   // weights, not chain data: ahead of the PDL wait
    PD_PDL_ARM();   // the activations are chain data
    if (SK) {
        const uint32_t n4 = (k1 - k0) >> 2;
        for (uint32_t i = threadIdx.x; i < nt * n4; i += PD_Q8_XS_THREADS) {
            const uint32_t t = i / n4, f = t * cs + (i - t * n4) * 4u;
            *reinterpret_cast<float4*>(pd_q8xs_sm + (f & ~15u) + pd_x16_quad(f >> 4, (f >> 2) & 3u)) =
                *reinterpret_cast<const float4*>(x + (size_t)(t0 + t) * in_dim + k0 + (f - t * cs));
        }
    } else {   // the tokens' rows are contiguous: one linear sweep
        for (uint32_t i = threadIdx.x * 4u; i < nt * in_dim; i += PD_Q8_XS_THREADS * 4u)
            *reinterpret_cast<float4*>(pd_q8xs_sm + (i & ~15u) + pd_x16_quad(i >> 4, (i >> 2) & 3u)) =
                *reinterpret_cast<const float4*>(x + (size_t)t0 * in_dim + i);
    }
    __syncthreads();
    for (uint32_t rr = 0; rr < rpw; ++rr) {
        if (o >= out_dim) break;   // warp-uniform
        int4 wc[R][4][CPL];
        float scr[R][4][CPL];
        #pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            #pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                #pragma unroll
                for (uint32_t k = 0; k < CPL; ++k) {
                    wc[r][g][k] = wn[r][g][k];
                    scr[r][g][k] = sn[r][g][k];
                }
            }
        }
        const uint32_t on = o + W * R;
        if (rr + 1u < rpw) load(on, wn, sn);   // the next pair in flight
        float a[R][NV];
        #pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            #pragma unroll
            for (uint32_t j = 0; j < NV; ++j) a[r][j] = 0.0f;
        }
        #pragma unroll
        for (uint32_t g = 0; g < 4u; ++g) {
            #pragma unroll
            for (uint32_t k = 0; k < CPL; ++k) {
                const uint32_t c = g * 32u + lane + 128u * k;
                if (c < nchunks) {
                    const uint32_t base = c * 16u;
                    float wf[R][16];
                    #pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
                        const int8_t* wb = reinterpret_cast<const int8_t*>(&wc[r][g][k]);
                        #pragma unroll
                        for (uint32_t i = 0; i < 16u; ++i) wf[r][i] = (float)wb[i];
                    }
                    #pragma unroll
                    for (uint32_t t = 0; t < NB; ++t) {
                        if (t < nt) {
                            const uint32_t f = t * cs + base;   // this chunk's first float
                            const float* xr = pd_q8xs_sm + f;
                            const uint32_t ch = f >> 4;
                            float4 x0 = *reinterpret_cast<const float4*>(xr + pd_x16_quad(ch, 0u));
                            float4 x1 = *reinterpret_cast<const float4*>(xr + pd_x16_quad(ch, 1u));
                            float4 x2 = *reinterpret_cast<const float4*>(xr + pd_x16_quad(ch, 2u));
                            float4 x3 = *reinterpret_cast<const float4*>(xr + pd_x16_quad(ch, 3u));
                            #pragma unroll
                            for (uint32_t r = 0; r < R; ++r) {
                                const float* wb = wf[r];
                                float s = wb[0] * x0.x + wb[1] * x0.y + wb[2] * x0.z + wb[3] * x0.w
                                        + wb[4] * x1.x + wb[5] * x1.y + wb[6] * x1.z + wb[7] * x1.w
                                        + wb[8] * x2.x + wb[9] * x2.y + wb[10] * x2.z + wb[11] * x2.w
                                        + wb[12] * x3.x + wb[13] * x3.y + wb[14] * x3.z + wb[15] * x3.w;
                                a[r][g * NB + t] += scr[r][g][k] * s;
                            }
                        }
                    }
                }
            }
        }
        // the butterfly: entering stage st a lane holds NV >> st partials and
        // keeps the half whose index bit matches its lane bit `off`; once one
        // is left, the stages are plain pair sums both lanes of a pair hold
        #pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            #pragma unroll
            for (uint32_t st = 0; st < 5u; ++st) {
                const uint32_t off = 16u >> st;
                const uint32_t nv = NV >> st;
                if (nv >= 2u) {
                    const bool hi = (lane & off) != 0u;
                    #pragma unroll
                    for (uint32_t i = 0; i < nv / 2u; ++i) {
                        const float lo_v = a[r][i], hi_v = a[r][i + nv / 2u];
                        const float keep = hi ? hi_v : lo_v, send = hi ? lo_v : hi_v;
                        a[r][i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
                    }
                } else {
                    a[r][0] = a[r][0] + __shfl_xor_sync(0xffffffffu, a[r][0], off);
                }
            }
        }
        // lanes LS * j hold tree j = g * NB + t: token t's groups sit NB * LS
        // lanes apart, folded ascending from 0.0f as the batch-1 bodies do
        #pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            const float tv = a[r][0];
            const float g1 = __shfl_down_sync(0xffffffffu, tv, NB * LS);
            const float g2 = __shfl_down_sync(0xffffffffu, tv, 2u * NB * LS);
            const float g3 = __shfl_down_sync(0xffffffffu, tv, 3u * NB * LS);
            float v = 0.0f;
            v += tv;
            v += g1;
            v += g2;
            v += g3;
            const uint32_t t = lane / LS;
            if (lane % LS == 0u && t < nt && o + r < out_dim) {
                const size_t oi = (size_t)(t0 + t) * out_dim + o + r;
                if (!SK) {
                    if (bias) v += bias[o + r];
                    y[oi] = v;
                } else {
                    partials[oi * split + sp] = v;
                    __threadfence();
                    const unsigned int prev = atomicAdd(&counters[oi], 1u);
                    if (prev == split - 1u) {
                        __threadfence();   // acquire (PD_LAST_BLOCK_FOLD)
                        float sum = 0.0f;
                        for (uint32_t q = 0; q < split; ++q) sum += __ldcg(&partials[oi * split + q]);
                        if (bias) sum += bias[o + r];
                        y[oi] = sum;
                        counters[oi] = 0u;   // graph-replay safe: back to the initial state
                    }
                }
            }
        }
        o = on;
    }
}
// planes at least this wide take the staged-activation body: below it the
// grid would not fill the die and the per-row bodies' re-reads stay cheap
#define PD_Q8_XS_MIN_OUT 512u

// one launch of the staged body (smem opt-in once per instance, to the
// 96 KB every arm stays under)
template <uint32_t NB, uint32_t R, uint32_t CPL, bool SK>
static void pd_q8_rows_xs_go(dim3 grid, uint32_t smem, cudaStream_t st, const void* data,
                             const void* scale, const void* bias, const void* x, void* y,
                             void* partials, void* counters, uint32_t in_dim, uint32_t out_dim,
                             uint32_t split, uint32_t batch, uint32_t rpw) {
    PD_DEV_STATIC(bool, attr, false);
    if (!attr) {
        cudaFuncSetAttribute((const void*)pd_q8_0_gemv_rows_xs_kernel<NB, R, CPL, SK>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        attr = true;
    }
    pd_pdl_go(pd_q8_0_gemv_rows_xs_kernel<NB, R, CPL, SK>, grid, PD_Q8_XS_THREADS, smem, st,
              (const int8_t*)data, (const __half*)scale, (const float*)bias, (const float*)x,
              (float*)y, (float*)partials, (unsigned int*)counters, in_dim, out_dim, split,
              batch, rpw);
}

PD_EXPORT
int pd_q8_0_gemv_repacked_rows(const void* data, const void* scale, const void* bias,
                               const void* x, void* y, uint32_t in_dim, uint32_t out_dim,
                               uint32_t batch, void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    // the batch-1 launcher's own geometry and election (128 threads; the
    // warp-per-row body for rows of at most 64 chunks unless
    // PADDOCK_Q8_NO_WARPROW) - a different thread count would regroup the fold
    const uint32_t threads = 128;
    const uint32_t nb = pd_q8_nb(batch);
    const uint32_t ny = (batch + nb - 1u) / nb;
    static const bool no_warp = pd_env("PADDOCK_Q8_NO_WARPROW") != nullptr;
    cudaStream_t st = (cudaStream_t)stream;
    // planes of 1..256 chunks a row: the staged-activation body - the warp
    // and block bodies' one float sequence (see its note), so it stands in
    // for whichever the batch-1 launcher elected. From 5 tokens (4 on the
    // lm_head class): at 2-4 the per-row bodies below are as fast (GB10,
    // cold L2, 4 tokens: q [2048 -> 8192] 128 vs 149 us, z 83 vs 86, but the
    // lm_head 2761 vs 2479), at 16 this body is ~1.2-2x faster everywhere.
    const uint32_t nch = in_dim >> 4;
    if ((batch >= 5u || (batch == 4u && out_dim >= 65536u)) && out_dim >= PD_Q8_XS_MIN_OUT &&
        nch >= 1u && nch <= 256u &&
        (in_dim & 15u) == 0u) {
        PD_DEV_STATIC(int, sms, 0);   // the device the pack serves (single-device, as elsewhere)
        if (sms == 0) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            if (sms <= 0) sms = 48;
        }
        constexpr uint32_t W = PD_Q8_XS_THREADS / 32u;
        // two passes over the weights per ~2 blocks an SM, at most 32 row
        // groups a warp; 8 tokens a pass while 8 rows of activations fit in
        // 64 KB (2048 wide), 4 past that
        const uint32_t cpl = nch > 128u ? 2u : 1u;
        const uint32_t r = cpl == 2u ? 1u : 2u;
        const uint32_t nbx = (batch <= 4u || cpl == 2u) ? 4u : 8u;
        const uint32_t nyx = (batch + nbx - 1u) / nbx;
        uint32_t rpw = out_dim / (W * r * 2u * (uint32_t)sms);
        rpw = rpw < 1u ? 1u : rpw > 32u ? 32u : rpw;
        const uint32_t gx = (out_dim + W * r * rpw - 1u) / (W * r * rpw);
        const uint32_t smem = nbx * in_dim * (uint32_t)sizeof(float);
#define PD_Q8_ROWS_XS(NB, R, CPL)                                                           \
        pd_q8_rows_xs_go<NB, R, CPL, false>(dim3(nyx, gx, 1u), smem, st, data, scale, bias, x, y, \
                                     nullptr, nullptr, in_dim, out_dim, 1u, batch, rpw);
        if (cpl == 2u) {
            PD_Q8_ROWS_XS(4u, 1u, 2u)
        } else if (nbx == 4u) {
            PD_Q8_ROWS_XS(4u, 2u, 1u)
        } else {
            PD_Q8_ROWS_XS(8u, 2u, 1u)
        }
#undef PD_Q8_ROWS_XS
        return pd_launch_status();
    }
    if (!no_warp && (in_dim >> 4) <= 64u) {
#define PD_Q8_ROWS_W(NB)                                                                    \
        pd_pdl_go(pd_q8_0_gemv_rows_warp_kernel<NB>, dim3((out_dim + 3u) / 4u, ny), threads, \
                  0u, st, (const int8_t*)data, (const __half*)scale, (const float*)bias,     \
                  (const float*)x, (float*)y, in_dim, out_dim, batch)
        PD_Q8_NB_SWITCH(nb, PD_Q8_ROWS_W)
#undef PD_Q8_ROWS_W
        return pd_launch_status();
    }
    const uint32_t shmem = (in_dim >> 5) * sizeof(float);
#define PD_Q8_ROWS_B(NB)                                                                    \
    pd_pdl_go(pd_q8_0_gemv_rows_block_kernel<NB>, dim3(out_dim, ny), threads, shmem, st,    \
              (const int8_t*)data, (const __half*)scale, (const float*)bias,                \
              (const float*)x, (float*)y, in_dim, out_dim, batch)
    PD_Q8_NB_SWITCH(nb, PD_Q8_ROWS_B)
#undef PD_Q8_ROWS_B
    return pd_launch_status();
}

// ---- K-SPLIT Q8_0 GEMV/GEMM for NARROW-OUT planes (slot 588) --------------
// One block per output row is the right shape until the row count stops
// filling the die: the hyper-connection down plane is [in 10240, out 320], so
// the plain GEMV launches 320 blocks on a 148-SM machine (2 per SM against
// the 12 it can hold) and the batched mt kernel is worse - its 16-row tile
// makes TWENTY blocks. The plane is 3.5 MB and the walk runs 96 of these a
// tick, which is how a bandwidth-shaped kernel ended up at ~175 GB/s.
//
// Here the row's dot is split over `split` blocks of K, each accumulating its
// own chunk; the last block to finish a row folds the partials in ASCENDING
// split order and writes. Deterministic (fixed fold order, counters reset to
// zero so a captured graph replays identically), and the per-chunk math is
// the plain kernel's - only the outer sum is regrouped, the same class the
// f32 split-K matvec already carries.
__global__ void pd_q8_0_gemv_sk_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x,
    float* __restrict__ y, float* __restrict__ partials,
    unsigned int* __restrict__ counters, uint32_t in_dim, uint32_t out_dim,
    uint32_t split) {
    const uint32_t o = blockIdx.x, sp = blockIdx.y, b = blockIdx.z;
    if (o >= out_dim) return;
    const uint32_t tid = threadIdx.x, nth = blockDim.x;
    const uint32_t n_blocks = in_dim >> 5;
    // 32-aligned chunks: a 16-element thread chunk then lies wholly inside one
    // Q8_0 block, exactly as in the plain kernel, so the scale lookup is the
    // same single shared read.
    const uint32_t cblocks = (n_blocks + split - 1u) / split;
    const uint32_t k0 = sp * cblocks * 32u;
    const uint32_t k1 = min(k0 + cblocks * 32u, in_dim);
    extern __shared__ float ssc[];
    const __half* srow = scale + (size_t)o * n_blocks;
    for (uint32_t i = tid; k0 + i * 32u < k1; i += nth)
        ssc[i] = __half2float(srow[(k0 >> 5) + i]);
    PD_PDL_ARM();
    __shared__ float wsum[32];
    __syncthreads();
    const int8_t* row = data + (size_t)o * in_dim;
    const float* xr = x + (size_t)b * in_dim;
    float acc = 0.0f;
    for (uint32_t base = k0 + tid * 16u; base < k1; base += nth * 16u) {
        int4 wv = *reinterpret_cast<const int4*>(row + base);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float4 x0 = *reinterpret_cast<const float4*>(xr + base);
        float4 x1 = *reinterpret_cast<const float4*>(xr + base + 4);
        float4 x2 = *reinterpret_cast<const float4*>(xr + base + 8);
        float4 x3 = *reinterpret_cast<const float4*>(xr + base + 12);
        float s = (float)wb[0] * x0.x + (float)wb[1] * x0.y + (float)wb[2] * x0.z + (float)wb[3] * x0.w
                + (float)wb[4] * x1.x + (float)wb[5] * x1.y + (float)wb[6] * x1.z + (float)wb[7] * x1.w
                + (float)wb[8] * x2.x + (float)wb[9] * x2.y + (float)wb[10] * x2.z + (float)wb[11] * x2.w
                + (float)wb[12] * x3.x + (float)wb[13] * x3.y + (float)wb[14] * x3.z + (float)wb[15] * x3.w;
        acc += ssc[(base - k0) >> 5] * s;
    }
    for (uint32_t s2 = 16; s2 > 0; s2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s2);
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
        const uint32_t nwarps = (nth + 31u) >> 5;
        for (uint32_t w = 0; w < nwarps; ++w) v += wsum[w];
        const size_t oi = (size_t)b * out_dim + o;
        partials[oi * split + sp] = v;
        __threadfence();
        const unsigned int prev = atomicAdd(&counters[oi], 1u);
        if (prev == split - 1u) {
            // acquire, then the other blocks' partials from L2 (abi.cuh,
            // PD_LAST_BLOCK_FOLD)
            __threadfence();
            float sum = 0.0f;
            for (uint32_t t = 0; t < split; ++t) sum += __ldcg(&partials[oi * split + t]);
            if (bias) sum += bias[o];
            y[oi] = sum;
            counters[oi] = 0u;   // graph-replay safe: back to the initial state
        }
    }
}

// Multi-token sibling of pd_q8_0_gemv_sk_kernel (batch >= 2: a speculative
// verify's rows, a small prefill chunk). The (row, K chunk) block reads its
// weight span ONCE and dots it against up to NB tokens; the batch-1 grid's
// token axis re-read the span per token, which in a 4-row verify put the hc
// down plane at 36 us against its 19 at batch 1. Per token every operation
// is the batch-1 block's - the chunk walk, the scale lookup, the shuffle
// tree, the serial warp fold, the ascending partial fold by the row's last
// block - so each token lands bit for bit where its own launch lands.
template <uint32_t NB>
__global__ void pd_q8_0_gemv_sk_nb_kernel(
    const int8_t* __restrict__ data, const __half* __restrict__ scale,
    const float* __restrict__ bias, const float* __restrict__ x,
    float* __restrict__ y, float* __restrict__ partials,
    unsigned int* __restrict__ counters, uint32_t in_dim, uint32_t out_dim,
    uint32_t split, uint32_t batch) {
    const uint32_t o = blockIdx.x, sp = blockIdx.y, t0 = blockIdx.z * NB;
    if (o >= out_dim) return;
    const uint32_t nt = batch - t0 < NB ? batch - t0 : NB;
    const uint32_t tid = threadIdx.x, nth = blockDim.x;
    const uint32_t n_blocks = in_dim >> 5;
    const uint32_t cblocks = (n_blocks + split - 1u) / split;
    const uint32_t k0 = sp * cblocks * 32u;
    const uint32_t k1 = min(k0 + cblocks * 32u, in_dim);
    extern __shared__ float ssc[];
    const __half* srow = scale + (size_t)o * n_blocks;
    for (uint32_t i = tid; k0 + i * 32u < k1; i += nth)
        ssc[i] = __half2float(srow[(k0 >> 5) + i]);
    PD_PDL_ARM();
    __shared__ float wsum[NB][32];
    __syncthreads();
    const int8_t* row = data + (size_t)o * in_dim;
    float acc[NB];
    #pragma unroll
    for (uint32_t t = 0; t < NB; ++t) acc[t] = 0.0f;
    for (uint32_t base = k0 + tid * 16u; base < k1; base += nth * 16u) {
        int4 wv = *reinterpret_cast<const int4*>(row + base);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        #pragma unroll
        for (uint32_t t = 0; t < NB; ++t) {
            if (t < nt) {
                const float* xr = x + (size_t)(t0 + t) * in_dim;
                float4 x0 = *reinterpret_cast<const float4*>(xr + base);
                float4 x1 = *reinterpret_cast<const float4*>(xr + base + 4);
                float4 x2 = *reinterpret_cast<const float4*>(xr + base + 8);
                float4 x3 = *reinterpret_cast<const float4*>(xr + base + 12);
                float s = (float)wb[0] * x0.x + (float)wb[1] * x0.y + (float)wb[2] * x0.z + (float)wb[3] * x0.w
                        + (float)wb[4] * x1.x + (float)wb[5] * x1.y + (float)wb[6] * x1.z + (float)wb[7] * x1.w
                        + (float)wb[8] * x2.x + (float)wb[9] * x2.y + (float)wb[10] * x2.z + (float)wb[11] * x2.w
                        + (float)wb[12] * x3.x + (float)wb[13] * x3.y + (float)wb[14] * x3.z + (float)wb[15] * x3.w;
                acc[t] += ssc[(base - k0) >> 5] * s;
            }
        }
    }
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    #pragma unroll
    for (uint32_t t = 0; t < NB; ++t) {
        float a = acc[t];
        for (uint32_t s2 = 16; s2 > 0; s2 >>= 1) a += __shfl_down_sync(0xffffffffu, a, s2);
        if (lane == 0) wsum[t][warp] = a;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t nwarps = (nth + 31u) >> 5;
        for (uint32_t t = 0; t < nt; ++t) {
            float v = 0.0f;
            for (uint32_t w = 0; w < nwarps; ++w) v += wsum[t][w];
            partials[((size_t)(t0 + t) * out_dim + o) * split + sp] = v;
        }
        __threadfence();
        for (uint32_t t = 0; t < nt; ++t) {
            const size_t oi = (size_t)(t0 + t) * out_dim + o;
            const unsigned int prev = atomicAdd(&counters[oi], 1u);
            if (prev == split - 1u) {
                __threadfence();   // acquire (PD_LAST_BLOCK_FOLD)
                float sum = 0.0f;
                for (uint32_t q = 0; q < split; ++q) sum += __ldcg(&partials[oi * split + q]);
                if (bias) sum += bias[o];
                y[oi] = sum;
                counters[oi] = 0u;   // graph-replay safe: back to the initial state
            }
        }
    }
}

PD_EXPORT
int pd_q8_0_gemv_sk(const void* data, const void* scale, const void* bias,
                    const void* x, void* y, void* partials, void* counters,
                    uint32_t in_dim, uint32_t out_dim, uint32_t batch,
                    uint32_t split, void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    if (split < 2u || split > 32u) return cudaErrorInvalidValue;
    if (in_dim & 31u) return cudaErrorInvalidValue;
    const uint32_t n_blocks = in_dim >> 5;
    if (split > n_blocks) return cudaErrorInvalidValue;
    const uint32_t threads = 128;
    const uint32_t cblocks = (n_blocks + split - 1u) / split;
    const uint32_t shmem = cblocks * (uint32_t)sizeof(float);
    if (batch == 1u) {
        pd_pdl_go(pd_q8_0_gemv_sk_kernel, dim3(out_dim, split, 1u), threads, shmem,
            (cudaStream_t)stream, (const int8_t*)data, (const __half*)scale,
            (const float*)bias, (const float*)x, (float*)y, (float*)partials,
            (unsigned int*)counters, in_dim, out_dim, split);
        return pd_launch_status();
    }
    // five or more tokens, spans of up to 4096 values: the staged body over
    // each split's span (see its note) - the per-row sibling below re-reads
    // every token's span from L2 once per output row, ~130 MB a call for the
    // 2 MB hc down plane at 16 tokens. GB10, cold L2, 16 tokens: [8192 ->
    // 256] split 3 90 -> 58 us, [2048 -> 512] split 2 67 -> 35. Few rows, so
    // a block walks several a warp to amortize its staged span.
    // (8 tokens a pass only: at 4 the [10240 -> 320] plane's 3424-value spans
    // ran 57 -> 67 us at 5 tokens)
    if (batch >= 5u && 8u * cblocks * 32u * (uint32_t)sizeof(float) <= 98304u) {
        const uint32_t cs = cblocks * 32u;
        const uint32_t cpl = (cs >> 4) > 128u ? 2u : 1u;
        const uint32_t nbx = 8u;
        const uint32_t rpw = cpl == 2u ? 4u : 2u;
        const uint32_t rows = (PD_Q8_XS_THREADS / 32u) * rpw;   // R = 1
        const dim3 grid((batch + nbx - 1u) / nbx, (out_dim + rows - 1u) / rows, split);
        const uint32_t smem = nbx * cs * (uint32_t)sizeof(float);
        cudaStream_t st = (cudaStream_t)stream;
        if (cpl == 2u) {
            pd_q8_rows_xs_go<8u, 1u, 2u, true>(grid, smem, st, data, scale, bias, x, y, partials,
                                               counters, in_dim, out_dim, split, batch, rpw);
        } else {
            pd_q8_rows_xs_go<8u, 1u, 1u, true>(grid, smem, st, data, scale, bias, x, y, partials,
                                               counters, in_dim, out_dim, split, batch, rpw);
        }
        return pd_launch_status();
    }
    // two or more tokens: the multi-token sibling, one weight read per span
    const uint32_t nb = pd_q8_nb(batch);
    const dim3 grid(out_dim, split, (batch + nb - 1u) / nb);
#define PD_Q8_SK_NB(NB)                                                                  \
    pd_pdl_go(pd_q8_0_gemv_sk_nb_kernel<NB>, grid, threads, shmem, (cudaStream_t)stream,  \
        (const int8_t*)data, (const __half*)scale, (const float*)bias, (const float*)x,  \
        (float*)y, (float*)partials, (unsigned int*)counters, in_dim, out_dim, split, batch)
    PD_Q8_NB_SWITCH(nb, PD_Q8_SK_NB)
#undef PD_Q8_SK_NB
    return pd_launch_status();
}

#undef PD_Q8_NB_SWITCH
