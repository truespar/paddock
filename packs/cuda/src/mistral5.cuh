// mistral5.cuh - Mistral 5 Nano (NemoChonk) glue: the 3-stream wide residual,
// the embedding, the tanh-clamped squared ReLU, the sigmoid router, the
// load-time MXFP8 fold, LayerNorm, the GDP conv / prep / gated norm.
// Textually-included segment of the single pack translation unit (needs
// f32_qkv's pd_launch_status). Slots 1123-1133.
//
// Class. The reference (Mistral's vLLM model) runs every activation bf16 and
// computes every norm, gate and conv in f32: these kernels read f32 planes
// (what the engine's GEMMs land) and round each value to bf16 where the
// reference's tensor is bf16, so the stored f32 holds exactly the reference's
// bf16 number. Streams are bf16 [rows][3][width] (stream s at s * width).

__device__ __forceinline__ float pd_m5_bf(float v) { return __bfloat162float(__float2bfloat16(v)); }

__device__ __forceinline__ float pd_m5_sigmoid(float x) { return __fdiv_rn(1.0f, 1.0f + expf(-x)); }

// block-wide f32 sum (blockDim a multiple of 32, <= 1024); every thread gets it
__device__ __forceinline__ float pd_m5_block_sum(float v, float* red) {
    for (uint32_t o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const uint32_t w = threadIdx.x >> 5, l = threadIdx.x & 31u;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
    const uint32_t nw = blockDim.x >> 5;
    for (uint32_t i = 0; i < nw; ++i) s += red[i];
    return s;
}

// ---- slot 1123: embedding rows -> the three streams ----------------------------
__global__ void pd_m5_embed_kernel(const __nv_bfloat16* __restrict__ table,
                                   const uint32_t* __restrict__ ids,
                                   __nv_bfloat16* __restrict__ streams, uint32_t width) {
    const uint32_t r = blockIdx.x;
    const uint4* src = (const uint4*)(table + (size_t)ids[r] * width);
    uint4* dst = (uint4*)(streams + (size_t)r * 3u * width);
    const uint32_t n8 = width / 8u;
    for (uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint4 v = src[i];
        dst[i] = v;
        dst[n8 + i] = v;
        dst[2u * n8 + i] = v;
    }
}

PD_EXPORT int pd_m5_embed(const void* table, const void* ids, void* streams, uint32_t rows,
                          uint32_t width, void* stream) {
    if (rows == 0) return 0;
    if (width % 8u) return -2;
    pd_m5_embed_kernel<<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)table, (const uint32_t*)ids, (__nv_bfloat16*)streams, width);
    return pd_launch_status();
}

// ---- slot 1124: wide read(s) + RMSNorm ---------------------------------------
// out = bf16(rmsnorm(bf16(sum_s bf16(sigmoid(logit_s)) * x_s)) * w), f32 math,
// one row a block; a second read (b) from the same streams when lb != null.
// Factors are computed in f32 from the bf16 logits, rounded to bf16 (the
// stream dtype) before the fma - the reference's order.
__global__ void __launch_bounds__(256) pd_m5_wide_read_kernel(
    const __nv_bfloat16* __restrict__ streams, const void* __restrict__ la,
    const __nv_bfloat16* __restrict__ wa, float* __restrict__ oa, const void* __restrict__ lb,
    const __nv_bfloat16* __restrict__ wb, float* __restrict__ ob, uint32_t width, float eps,
    uint32_t values) {
    __shared__ float red[32];
    const uint32_t r = blockIdx.x;
    const __nv_bfloat16* row = streams + (size_t)r * 3u * width;
    float fa[3], fb[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        if (values) {
            // a GGUF export's gates: the converter applied the sigmoid
            fa[s] = ((const float*)la)[s];
            fb[s] = lb ? ((const float*)lb)[s] : 0.0f;
        } else {
            fa[s] = pd_m5_bf(pd_m5_sigmoid(__bfloat162float(((const __nv_bfloat16*)la)[s])));
            fb[s] = lb ? pd_m5_bf(pd_m5_sigmoid(__bfloat162float(((const __nv_bfloat16*)lb)[s])))
                       : 0.0f;
        }
    }
    // width <= 256 * 16: each thread keeps its mixes in registers
    constexpr uint32_t PER = 16;
    float ma[PER], mb[PER];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < PER; ++j) {
        const uint32_t i = threadIdx.x + j * 256u;
        ma[j] = 0.0f;
        mb[j] = 0.0f;
        if (i < width) {
            float acc = 0.0f, accb = 0.0f;
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                const float x = __bfloat162float(row[s * width + i]);
                acc = fmaf(fa[s], x, acc);
                accb = fmaf(fb[s], x, accb);
            }
            ma[j] = pd_m5_bf(acc);
            mb[j] = pd_m5_bf(accb);
            sa += ma[j] * ma[j];
            sb += mb[j] * mb[j];
        }
    }
    const float ta = pd_m5_block_sum(sa, red);
    const float ra = rsqrtf(__fdiv_rn(ta, (float)width) + eps);
    float rb = 0.0f;
    if (lb) {
        const float tb = pd_m5_block_sum(sb, red);
        rb = rsqrtf(__fdiv_rn(tb, (float)width) + eps);
    }
#pragma unroll
    for (uint32_t j = 0; j < PER; ++j) {
        const uint32_t i = threadIdx.x + j * 256u;
        if (i < width) {
            oa[(size_t)r * width + i] = pd_m5_bf(ma[j] * ra * __bfloat162float(wa[i]));
            if (lb) ob[(size_t)r * width + i] = pd_m5_bf(mb[j] * rb * __bfloat162float(wb[i]));
        }
    }
}

PD_EXPORT int pd_m5_wide_read(const void* streams, const void* la, const void* wa, void* oa,
                              const void* lb, const void* wb, void* ob, uint32_t rows,
                              uint32_t width, float eps, uint32_t values, void* stream) {
    if (rows == 0) return 0;
    if (width > 256u * 16u) return -2;
    pd_m5_wide_read_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)streams, la, (const __nv_bfloat16*)wa, (float*)oa, lb,
        (const __nv_bfloat16*)wb, (float*)ob, width, eps, values);
    return pd_launch_status();
}

// ---- slot 1125: wide write ---------------------------------------------------------
// x_s = bf16(fma(u, 2 sigmoid(wl_s), x_s * (1 - mf * sigmoid(-rl_s)))), u =
// bf16(a) [+ bf16(b)] in f32 (two bf16 updates summed in f32, the reference's
// extra-update order). `values`: wl / rl are a GGUF export's f32 write gates and
// retention diagonal, the converter's forms of the same two expressions.
__global__ void pd_m5_wide_write_kernel(__nv_bfloat16* __restrict__ streams,
                                        const float* __restrict__ ua, const float* __restrict__ ub,
                                        const void* __restrict__ wl, const void* __restrict__ rl,
                                        uint32_t width, float mf, uint32_t values) {
    const uint32_t r = blockIdx.x;
    float w[3], ret[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        if (values) {
            w[s] = ((const float*)wl)[s];
            ret[s] = ((const float*)rl)[s];
        } else {
            w[s] = pd_m5_sigmoid(__bfloat162float(((const __nv_bfloat16*)wl)[s])) * 2.0f;
            ret[s] = fmaf(pd_m5_sigmoid(-__bfloat162float(((const __nv_bfloat16*)rl)[s])), -mf,
                          1.0f);
        }
    }
    __nv_bfloat16* row = streams + (size_t)r * 3u * width;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        float u = pd_m5_bf(ua[(size_t)r * width + i]);
        if (ub) u += pd_m5_bf(ub[(size_t)r * width + i]);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const float x = __bfloat162float(row[s * width + i]);
            row[s * width + i] = __float2bfloat16(fmaf(u, w[s], x * ret[s]));
        }
    }
}

PD_EXPORT int pd_m5_wide_write(void* streams, const void* ua, const void* ub, const void* wl,
                               const void* rl, uint32_t rows, uint32_t width, float max_forget,
                               uint32_t values, void* stream) {
    if (rows == 0) return 0;
    pd_m5_wide_write_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)streams, (const float*)ua, (const float*)ub, wl, rl, width, max_forget,
        values);
    return pd_launch_status();
}

// ---- slot 1126: the clamped squared ReLU over f32 planes -------------------------
// y = bf16(relu(c tanh(bf16(x) / c))^2); with round_clamp the clamped value is
// rounded to bf16 first (the routed experts' rounding point).
__global__ void pd_m5_act_kernel(const float* __restrict__ x, float* __restrict__ y, uint64_t n,
                                 float clamp, int round_clamp) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float c = clamp * tanhf(pd_m5_bf(x[i]) * (1.0f / clamp));
    if (round_clamp) c = pd_m5_bf(c);
    const float r = fmaxf(c, 0.0f);
    y[i] = pd_m5_bf(r * r);
}

PD_EXPORT int pd_m5_act(const void* x, void* y, uint64_t n, float clamp, int round_clamp,
                        void* stream) {
    if (n == 0) return 0;
    pd_m5_act_kernel<<<(uint32_t)((n + 255u) / 256u), 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (float*)y, n, clamp, round_clamp);
    return pd_launch_status();
}

// ---- slot 1127: sigmoid + score-space bias top-k router -----------------------------
// One warp a row over E <= 1024 experts: keys = sigmoid(l) + bias (NaN -> +inf),
// the top k by key (ties to the lower id), weights = sigmoid(l) of the chosen,
// renormalized, times `scale`. Ids in descending key order.
template <uint32_t PER>  // experts a lane: E <= 32 PER
__global__ void pd_m5_route_kernel(const float* __restrict__ logits,
                                   const float* __restrict__ bias, uint32_t* __restrict__ ids,
                                   float* __restrict__ wts, uint32_t rows, uint32_t n_exp,
                                   uint32_t k, float scale, uint32_t stride) {
    const uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp >= rows) return;
    const float* l = logits + (size_t)warp * stride;
    float key[PER];
#pragma unroll
    for (uint32_t j = 0; j < PER; ++j) {
        const uint32_t e = lane + 32u * j;
        float v = -INFINITY;
        if (e < n_exp) {
            v = pd_m5_sigmoid(l[e]) + bias[e];
            if (v != v) v = INFINITY;
        }
        key[j] = v;
    }
    float sum = 0.0f;
    float picked_w[16];
    uint32_t picked[16];
    for (uint32_t t = 0; t < k; ++t) {
        // local best: highest key, then lowest id
        float bk = -INFINITY;
        uint32_t bid = 0xffffffffu;
#pragma unroll
        for (uint32_t j = 0; j < PER; ++j) {
            const uint32_t e = lane + 32u * j;
            if (e < n_exp && (key[j] > bk || (key[j] == bk && e < bid))) {
                bk = key[j];
                bid = e;
            }
        }
        for (uint32_t o = 16; o > 0; o >>= 1) {
            const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bid, o);
            if (ok > bk || (ok == bk && oi < bid)) {
                bk = ok;
                bid = oi;
            }
        }
        // consumed: below every real key (selects, not a dynamic index - a
        // runtime-indexed register array spills to local memory)
#pragma unroll
        for (uint32_t j = 0; j < PER; ++j)
            if (lane + 32u * j == bid) key[j] = -INFINITY;
        const float w = pd_m5_sigmoid(l[bid]);
        picked[t] = bid;
        picked_w[t] = w;
        sum += w;
    }
    if (lane == 0) {
        for (uint32_t t = 0; t < k; ++t) {
            ids[(size_t)warp * k + t] = picked[t];
            wts[(size_t)warp * k + t] = picked_w[t] / sum * scale;
        }
    }
}

// The same picks and weights for a tick's few rows, a block each: a thread an
// expert ranks its own key - among its warp's, then against the other warps'
// best k, which lie sorted - where the warp above walks its keys once a pick.
// RTX PRO 6000 (cc 12.0), 512 experts, 16 picks, 1 to 32 rows: 18.7 us there,
// 5.6 here.
template <uint32_t NT>
__global__ void __launch_bounds__(NT) pd_m5_route_tick_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, uint32_t* __restrict__ ids,
    float* __restrict__ wts, uint32_t n_exp, uint32_t k, float scale, uint32_t stride) {
    __shared__ uint64_t best[NT / 32u][16];
    __shared__ uint32_t pick[16];
    __shared__ float pw[16];
    const uint32_t e = threadIdx.x, lane = e & 31u, warp = e >> 5;
    const float* l = logits + (size_t)blockIdx.x * stride;
    // greater = picked earlier: the key's order as an integer's, then the lower
    // id. A thread past the experts has a key below every real one, and its own.
    uint64_t key = 0xffffffffu - e;
    if (e < n_exp) {
        float v = pd_m5_sigmoid(l[e]) + bias[e];
        if (v != v) v = INFINITY;
        const uint32_t b = __float_as_uint(v + 0.0f);
        key = (uint64_t)((b >> 31) ? ~b : (b | 0x80000000u)) << 32 | (0xffffffffu - e);
    }
    uint32_t rank = 0u;
#pragma unroll
    for (uint32_t o = 1; o < 32u; ++o)
        rank += __shfl_sync(0xffffffffu, key, (lane + o) & 31u) > key ? 1u : 0u;
    // (a warp has 32 keys and k is at most 16: every place is written)
    if (rank < k) best[warp][rank] = key;
    __syncthreads();
    if (rank < k) {
#pragma unroll 1
        for (uint32_t w = 0; w < NT / 32u && rank < k; ++w) {
            if (w == warp) continue;
            uint32_t above = 0u;  // of warp w's k, how many beat this one
#pragma unroll
            for (uint32_t s = 16u; s > 0u; s >>= 1)
                if (above + s <= k && best[w][above + s - 1u] > key) above += s;
            rank += above;
        }
        if (rank < k) pick[rank] = e;
    }
    __syncthreads();
    if (e >= k) {
        __syncthreads();
        return;
    }
    const float w = pd_m5_sigmoid(l[pick[e]]);
    pw[e] = w;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll 1
    for (uint32_t t = 0; t < k; ++t) sum += pw[t];
    ids[(size_t)blockIdx.x * k + e] = pick[e];
    wts[(size_t)blockIdx.x * k + e] = w / sum * scale;
}

static int pd_m5_route_go(const float* logits, const void* bias, void* ids, void* wts, uint32_t rows,
                          uint32_t n_exp, uint32_t k, float scale, uint32_t stride, void* stream) {
    const cudaStream_t st = (cudaStream_t)stream;
    if (rows <= 128u && n_exp <= 512u && n_exp >= k) {
        const uint32_t nt = n_exp <= 256u ? 256u : 512u;
        auto f = nt == 256u ? pd_m5_route_tick_kernel<256u> : pd_m5_route_tick_kernel<512u>;
        f<<<rows, nt, 0, st>>>(logits, (const float*)bias, (uint32_t*)ids, (float*)wts, n_exp, k, scale, stride);
    } else {
        auto f = n_exp <= 256u ? pd_m5_route_kernel<8u> : n_exp <= 512u ? pd_m5_route_kernel<16u> : pd_m5_route_kernel<32u>;
        f<<<(rows + 3u) / 4u, 128u, 0, st>>>(logits, (const float*)bias, (uint32_t*)ids, (float*)wts, rows, n_exp, k,
                                             scale, stride);
    }
    return pd_launch_status();
}

PD_EXPORT int pd_m5_route(const void* logits, const void* bias, void* ids, void* wts,
                          uint32_t rows, uint32_t n_exp, uint32_t k, float scale, void* stream) {
    if (rows == 0) return 0;
    if (n_exp > 1024u || k > 16u || k == 0) return -2;
    return pd_m5_route_go((const float*)logits, bias, ids, wts, rows, n_exp, k, scale, n_exp, stream);
}

// ---- slot 1199: 1127 over columns [off, off + n_exp) of a wider plane -----------------
PD_EXPORT int pd_moe_route_at(const void* logits, uint32_t stride, uint32_t off, const void* bias,
                              void* ids, void* wts, uint32_t rows, uint32_t n_exp, uint32_t k,
                              float scale, void* stream) {
    if (rows == 0) return 0;
    if (n_exp > 1024u || k > 16u || k == 0 || off + n_exp > stride) return -2;
    return pd_m5_route_go((const float*)logits + off, bias, ids, wts, rows, n_exp, k, scale, stride, stream);
}

// ---- slot 1128: load-time MXFP8 fold -------------------------------------------------
// bf16 weights [n][k] + their f32 power-of-two qscale [n][k/32] -> e4m3 codes
// (clamp to +-448, round-to-nearest-even) + the scales' exponent bytes (E8M0):
// the reference's `quantize_weight_to_mxfp8`. A scale that is not a positive
// normal power of two sets *bad.
__global__ void pd_m5_mxf8_fold_kernel(const __nv_bfloat16* __restrict__ w,
                                       const float* __restrict__ qs, uint8_t* __restrict__ data,
                                       uint8_t* __restrict__ scale, uint64_t n_blocks,
                                       uint32_t* __restrict__ bad) {
    const uint64_t blk = (uint64_t)blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (blk >= n_blocks) return;
    const float s = qs[blk];
    const uint32_t bits = __float_as_uint(s);
    const uint32_t e = (bits >> 23) & 0xffu;
    if (lane == 0) {
        scale[blk] = (uint8_t)e;
        if ((bits & 0x807fffffu) != 0u || e == 0u || e == 255u) atomicOr(bad, 1u);
    }
    const float v = __bfloat162float(w[blk * 32u + lane]) / s;
    data[blk * 32u + lane] = __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f)).__x;
}

PD_EXPORT int pd_m5_mxf8_fold(const void* w, const void* qs, void* data, void* scale,
                              uint64_t n_blocks, void* bad, void* stream) {
    if (n_blocks == 0) return 0;
    const uint32_t per = 8;  // blocks (warps) a CTA
    pd_m5_mxf8_fold_kernel<<<(uint32_t)((n_blocks + per - 1) / per), per * 32u, 0,
                             (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)w, (const float*)qs, (uint8_t*)data, (uint8_t*)scale, n_blocks,
        (uint32_t*)bad);
    return pd_launch_status();
}

// ---- slot 1129: LayerNorm (weight + bias) over f32 rows, bf16 out --------------
// y = bf16((bf16(x) - mean) / sqrt(var + eps) * w + b), f32 math (torch's
// layer_norm over a bf16 tensor). One row a block.
__global__ void __launch_bounds__(256) pd_m5_layernorm_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b, float* __restrict__ y, uint32_t width, float eps) {
    __shared__ float red[32];
    const uint32_t r = blockIdx.x;
    const float* xr = x + (size_t)r * width;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) s += pd_m5_bf(xr[i]);
    const float mean = pd_m5_block_sum(s, red) / (float)width;
    float v = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        const float d = pd_m5_bf(xr[i]) - mean;
        v += d * d;
    }
    const float var = pd_m5_block_sum(v, red) / (float)width;
    const float rs = rsqrtf(var + eps);
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x)
        y[(size_t)r * width + i] = pd_m5_bf(
            (pd_m5_bf(xr[i]) - mean) * rs * __bfloat162float(w[i]) + __bfloat162float(b[i]));
}

PD_EXPORT int pd_m5_layernorm(const void* x, const void* w, const void* b, void* y,
                              uint32_t rows, uint32_t width, float eps, void* stream) {
    if (rows == 0) return 0;
    pd_m5_layernorm_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b, (float*)y, width, eps);
    return pd_launch_status();
}

// ---- slot 1130: the GDP causal conv + SiLU ---------------------------------------
// Per row r: c in [0, ch): conv[c] = sum_j w[c][j] x(t - 3 + j)[c] over the
// row's run - x(t - d) is row r - d of the same run while t - d >= 0, else
// the slot's carried inputs (state[slot][3 - (d - t)], oldest first); out =
// bf16(silu(conv)). `x` rows are the projection's f32 landing (stride
// x_stride, the first `ch` columns), read as bf16. `run_of[r]` = (t << 16 |
// run), runs[run] = slot. Carried state is bf16 [slot][3][ch].
__global__ void pd_m5_gdp_conv_kernel(const float* __restrict__ x, uint32_t x_stride,
                                      const __nv_bfloat16* __restrict__ w,
                                      const __nv_bfloat16* __restrict__ state,
                                      const uint32_t* __restrict__ run_of,
                                      const uint32_t* __restrict__ run_slot,
                                      float* __restrict__ out, uint32_t ch) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const uint32_t ro = run_of[r];
    const uint32_t t = ro >> 16, run = ro & 0xffffu;
    const uint32_t slot = run_slot[run];
    float acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t d = 3u - j;  // lag of tap j
        float v;
        if (t >= d) {
            v = pd_m5_bf(x[(size_t)(r - d) * x_stride + c]);
        } else {
            v = __bfloat162float(state[((size_t)slot * 3u + (3u - (d - t))) * ch + c]);
        }
        acc = fmaf(__bfloat162float(w[(size_t)c * 4u + j]), v, acc);
    }
    const float s = acc / (1.0f + expf(-acc));
    out[(size_t)r * ch + c] = pd_m5_bf(s);
}

// After a run: the slot's carried inputs = the last three inputs of the
// sequence (the run's last rows, shifted in behind the old state when the
// run is shorter than 3). One thread a channel, one block row a run.
// A run with a stash base (run_stash[run] != ~0, a speculative verify run)
// also lands the carried inputs after EVERY row t - the window ending at t -
// in stash[base + t], so a rejected tail rolls back by one copy.
__global__ void pd_m5_gdp_conv_carry_kernel(const float* __restrict__ x, uint32_t x_stride,
                                            __nv_bfloat16* __restrict__ state,
                                            const uint32_t* __restrict__ run_first,
                                            const uint32_t* __restrict__ run_len,
                                            const uint32_t* __restrict__ run_slot, uint32_t ch,
                                            __nv_bfloat16* __restrict__ stash,
                                            const uint32_t* __restrict__ run_stash,
                                            __nv_bfloat16* __restrict__ cap,
                                            const uint32_t* __restrict__ run_cap) {
    const uint32_t run = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const uint32_t first = run_first[run], len = run_len[run], slot = run_slot[run];
    __nv_bfloat16* st = state + (size_t)slot * 3u * ch;
    __nv_bfloat16 old[3] = {st[c], st[ch + c], st[2u * ch + c]};
    // a prefix checkpoint: the window ending at row `cap row` into checkpoint
    // `idx` (run_cap = row << 12 | idx)
    const uint32_t rc = (cap != nullptr && run_cap != nullptr) ? run_cap[run] : 0xffffffffu;
    if (rc != 0xffffffffu) {
        const uint32_t t = rc >> 12;
        __nv_bfloat16* w = cap + (size_t)(rc & 0xfffu) * 3u * ch;
#pragma unroll
        for (uint32_t i = 0; i < 3; ++i) {
            const int q = (int)t - 2 + (int)i;
            w[i * ch + c] = q >= 0 ? __float2bfloat16(x[(size_t)(first + (uint32_t)q) * x_stride + c])
                                   : old[3 + q];
        }
    }
    const uint32_t sb = (stash != nullptr && run_stash != nullptr) ? run_stash[run] : 0xffffffffu;
    if (sb != 0xffffffffu) {
        // the run's last row needs no stash: its window is the slot's own
        for (uint32_t t = 0; t + 1u < len; ++t) {
            __nv_bfloat16* w = stash + (size_t)(sb + t) * 3u * ch;
#pragma unroll
            for (uint32_t i = 0; i < 3; ++i) {
                const int q = (int)t - 2 + (int)i;
                w[i * ch + c] = q >= 0 ? __float2bfloat16(x[(size_t)(first + (uint32_t)q) * x_stride + c])
                                       : old[3 + q];
            }
        }
    }
    __nv_bfloat16 nw[3];
#pragma unroll
    for (uint32_t i = 0; i < 3; ++i) {
        // sequence index len - 3 + i relative to the run (negative -> old state)
        const int q = (int)len - 3 + (int)i;
        nw[i] = q >= 0 ? __float2bfloat16(x[(size_t)(first + (uint32_t)q) * x_stride + c])
                       : old[3 + q];
    }
    st[c] = nw[0];
    st[ch + c] = nw[1];
    st[2u * ch + c] = nw[2];
}

PD_EXPORT int pd_m5_gdp_conv(const void* x, uint32_t x_stride, const void* w, void* state,
                             const void* run_of, const void* run_first, const void* run_len,
                             const void* run_slot, void* out, uint32_t rows, uint32_t runs,
                             uint32_t ch, void* stash, const void* run_stash, void* cap,
                             const void* run_cap, void* stream) {
    if (rows == 0) return 0;
    const dim3 g((ch + 255u) / 256u, rows);
    pd_m5_gdp_conv_kernel<<<g, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, x_stride, (const __nv_bfloat16*)w, (const __nv_bfloat16*)state,
        (const uint32_t*)run_of, (const uint32_t*)run_slot, (float*)out, ch);
    int st = pd_launch_status();
    if (st) return st;
    const dim3 g2((ch + 255u) / 256u, runs);
    pd_m5_gdp_conv_carry_kernel<<<g2, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, x_stride, (__nv_bfloat16*)state, (const uint32_t*)run_first,
        (const uint32_t*)run_len, (const uint32_t*)run_slot, ch, (__nv_bfloat16*)stash,
        (const uint32_t*)run_stash, (__nv_bfloat16*)cap, (const uint32_t*)run_cap);
    return pd_launch_status();
}

// ---- slot 1131: the GDP prep ---------------------------------------------------------
// In place over the conv output [rows][q 24x128 | k 24x3x128 | v 24x3x64]:
// q, k L2-normalized per 128 (FLA's in-kernel l2norm: x / sqrt(sum x^2 + 1e-6),
// landed bf16) - q also times 128^-0.5; v untouched. From the projection's f32
// landing (`pr` rows, stride pr_stride, beta logits at col boff [24][3] then
// decay at doff [24]): beta = sigmoid, g = -exp(A_log) softplus(decay + dt_bias)
// (torch softplus, threshold 20); `a_direct`: a holds A = -exp(A_log) itself (a
// GGUF export's ssm_a). One block a row, one warp a 128-head.
__global__ void __launch_bounds__(256) pd_m5_gdp_prep_kernel(
    float* __restrict__ qkv, const float* __restrict__ pr, uint32_t pr_stride, uint32_t boff,
    uint32_t doff, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ beta, float* __restrict__ g, uint32_t ch, uint32_t a_direct) {
    const uint32_t r = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    float* row = qkv + (size_t)r * ch;
    // 24 q heads + 72 k heads = 96 vectors of 128
    for (uint32_t h = warp; h < 96u; h += blockDim.x >> 5) {
        float* v = row + h * 128u;
        float x[4];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            x[j] = v[lane + 32u * j];
            ss += x[j] * x[j];
        }
        for (uint32_t o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = 1.0f / sqrtf(ss + 1e-6f);
        const float extra = h < 24u ? 0.08838834764831845f : 1.0f;  // 128^-0.5 on q
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) v[lane + 32u * j] = pd_m5_bf(x[j] * rs) * extra;
    }
    const float* p = pr + (size_t)r * pr_stride;
    for (uint32_t i = threadIdx.x; i < 72u; i += blockDim.x) beta[(size_t)r * 72u + i] = pd_m5_sigmoid(p[boff + i]);
    for (uint32_t i = threadIdx.x; i < 24u; i += blockDim.x) {
        const float z = p[doff + i] + dt_bias[i];
        const float sp = z > 20.0f ? z : log1pf(expf(z));
        g[(size_t)r * 24u + i] = (a_direct ? a_log[i] : -expf(a_log[i])) * sp;
    }
}

PD_EXPORT int pd_m5_gdp_prep(void* qkv, const void* pr, uint32_t pr_stride, uint32_t boff,
                             uint32_t doff, const void* a_log, const void* dt_bias, void* beta,
                             void* g, uint32_t rows, uint32_t ch, uint32_t a_direct,
                             void* stream) {
    if (rows == 0) return 0;
    pd_m5_gdp_prep_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (float*)qkv, (const float*)pr, pr_stride, boff, doff, (const float*)a_log,
        (const float*)dt_bias, (float*)beta, (float*)g, ch, a_direct);
    return pd_launch_status();
}

// ---- slot 1132: the GDP gated RMSNorm ------------------------------------------------
// y = bf16(rmsnorm_64(bf16(o) * silu(bf16(z))) * w) per 64-group (mamba2's
// RMSNormGated, norm after the gate), f32 math. o [rows][24 x 64] f32, z from
// the projection's landing (stride z_stride, col zoff). One warp a group.
__global__ void __launch_bounds__(256) pd_m5_gdp_gnorm_kernel(
    const float* __restrict__ o, const float* __restrict__ z, uint32_t z_stride, uint32_t zoff,
    const __nv_bfloat16* __restrict__ w, float* __restrict__ y, float eps) {
    const uint32_t r = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    for (uint32_t h = warp; h < 24u; h += blockDim.x >> 5) {
        float v[2];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
            const uint32_t i = h * 64u + lane + 32u * j;
            const float zz = pd_m5_bf(z[(size_t)r * z_stride + zoff + i]);
            v[j] = pd_m5_bf(o[(size_t)r * 1536u + i]) * (zz / (1.0f + expf(-zz)));
            ss += v[j] * v[j];
        }
        for (uint32_t s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
        const float rs = rsqrtf(ss / 64.0f + eps);
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
            const uint32_t i = h * 64u + lane + 32u * j;
            y[(size_t)r * 1536u + i] = pd_m5_bf(v[j] * rs * __bfloat162float(w[i]));
        }
    }
}

PD_EXPORT int pd_m5_gdp_gnorm(const void* o, const void* z, uint32_t z_stride, uint32_t zoff,
                              const void* w, void* y, uint32_t rows, float eps, void* stream) {
    if (rows == 0) return 0;
    pd_m5_gdp_gnorm_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const float*)o, (const float*)z, z_stride, zoff, (const __nv_bfloat16*)w, (float*)y, eps);
    return pd_launch_status();
}

// ---- slot 1133: bf16-rounding RMSNorm over f32 rows (the routed latent, the
// MTP's norms): y = bf16(rmsnorm(bf16(x)) * w), w bf16. One row a block.
__global__ void __launch_bounds__(256) pd_m5_rmsnorm_kernel(const float* __restrict__ x,
                                                            const __nv_bfloat16* __restrict__ w,
                                                            float* __restrict__ y,
                                                            uint32_t width, float eps) {
    __shared__ float red[32];
    const uint32_t r = blockIdx.x;
    const float* xr = x + (size_t)r * width;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        const float v = pd_m5_bf(xr[i]);
        s += v * v;
    }
    const float rs = rsqrtf(__fdiv_rn(pd_m5_block_sum(s, red), (float)width) + eps);
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x)
        y[(size_t)r * width + i] = pd_m5_bf(pd_m5_bf(xr[i]) * rs * __bfloat162float(w[i]));
}

PD_EXPORT int pd_m5_rmsnorm(const void* x, const void* w, void* y, uint32_t rows, uint32_t width,
                            float eps, void* stream) {
    if (rows == 0) return 0;
    pd_m5_rmsnorm_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const __nv_bfloat16*)w, (float*)y, width, eps);
    return pd_launch_status();
}

// ---- slot 1150: the MTP head's input rows ----------------------------------------
// out[r] = [bf16 rmsnorm(embed[ids[r]]) * norm_e | bf16 rmsnorm(bf16(h[r])) * norm_h],
// 2 x 3072 wide - the concat mtp_linear reads. One row a block.
__global__ void __launch_bounds__(256) pd_m5_mtp_in_kernel(
    const __nv_bfloat16* __restrict__ embed, const uint32_t* __restrict__ ids,
    const float* __restrict__ h, const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h, float* __restrict__ out, float eps) {
    __shared__ float red[32];
    constexpr uint32_t W = 3072u;
    const uint32_t r = blockIdx.x;
    const __nv_bfloat16* er = embed + (size_t)ids[r] * W;
    const float* hr = h + (size_t)r * W;
    float se = 0.0f, sh = 0.0f;
    for (uint32_t i = threadIdx.x; i < W; i += blockDim.x) {
        const float a = __bfloat162float(er[i]);
        const float b = pd_m5_bf(hr[i]);
        se += a * a;
        sh += b * b;
    }
    const float re = rsqrtf(__fdiv_rn(pd_m5_block_sum(se, red), (float)W) + eps);
    __syncthreads();
    const float rh = rsqrtf(__fdiv_rn(pd_m5_block_sum(sh, red), (float)W) + eps);
    float* o = out + (size_t)r * 2u * W;
    for (uint32_t i = threadIdx.x; i < W; i += blockDim.x) {
        o[i] = pd_m5_bf(__bfloat162float(er[i]) * re * __bfloat162float(norm_e[i]));
        o[W + i] = pd_m5_bf(pd_m5_bf(hr[i]) * rh * __bfloat162float(norm_h[i]));
    }
}

PD_EXPORT int pd_m5_mtp_in(const void* embed, const void* ids, const void* h, const void* norm_e,
                           const void* norm_h, void* out, uint32_t rows, float eps, void* stream) {
    if (rows == 0) return 0;
    pd_m5_mtp_in_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)embed, (const uint32_t*)ids, (const float*)h,
        (const __nv_bfloat16*)norm_e, (const __nv_bfloat16*)norm_h, (float*)out, eps);
    return pd_launch_status();
}

// ---- slot 1151: y = bf16((bf16(a) + bf16(b)) + bf16(c)) over n values (c may be
// null; b may be null = bf16(a)) - the MTP head's plain residual adds, its
// operands the bf16 tensors of the reference.
__global__ void pd_m5_add3_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  const float* __restrict__ c, float* __restrict__ y,
                                  uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = pd_m5_bf(a[i]);
    if (b != nullptr) v = v + pd_m5_bf(b[i]);
    if (c != nullptr) v = v + pd_m5_bf(c[i]);
    y[i] = pd_m5_bf(v);
}

PD_EXPORT int pd_m5_add3(const void* a, const void* b, const void* c, void* y, uint64_t n,
                         void* stream) {
    if (n == 0) return 0;
    pd_m5_add3_kernel<<<(uint32_t)((n + 255u) / 256u), 256, 0, (cudaStream_t)stream>>>(
        (const float*)a, (const float*)b, (const float*)c, (float*)y, n);
    return pd_launch_status();
}

// ---- slot 1152: a picture's patch rows, mistral_common's processor ------------------
// RGB8 [sh][sw][3] -> cv2.resize(float32, (dw, dh), INTER_AREA) -> (v / 255 -
// mean) / std -> f16 patch rows [patches][592] (c, ky, kx a row, 4 zero pad
// columns; patches row-major over the dw / 14 x dh / 14 grid), from row
// `row0` of `out`. One thread an element.
//
// OpenCV's INTER_AREA, per axis scale s = src / dst:
// - both axes s >= 1: area averaging - integer scales the fast box average,
//   otherwise the area table (a source cell's overlap with the destination
//   cell over the cell's width: computeResizeAreaTab);
// - otherwise the linear path with area-mode coefficients on BOTH axes:
//   sx = floor(dx s), f = (dx + 1) - (sx + 1) / s, f = f <= 0 ? 0 : f -
//   floor(f), clamped at the edges (sx >= src - 1 -> f = 0).
// Positions in double, weights and sums in float, as OpenCV computes them.
__device__ __forceinline__ void pd_m5_area_span(int d, int ssz, double scale, int& a, int& b,
                                                float& wa, float& wb, float& wm, double& cell) {
    const double f1 = d * scale, f2 = f1 + scale;
    cell = fmin(scale, (double)ssz - f1);
    int s1 = (int)ceil(f1), s2 = (int)floor(f2);
    s2 = min(s2, ssz - 1);
    s1 = min(s1, s2);
    a = s1;
    b = s2;
    wa = (s1 - f1 > 1e-3) ? (float)((s1 - f1) / cell) : 0.0f;          // weight of s1 - 1
    wb = (f2 - s2 > 1e-3) ? (float)(fmin(fmin(f2 - s2, 1.0), cell) / cell) : 0.0f;  // of s2
    wm = (float)(1.0 / cell);                                           // each of [s1, s2)
}

__device__ __forceinline__ void pd_m5_lin_coef(int d, int ssz, double scale, int& s0, float& f) {
    const double inv = 1.0 / scale;
    int sx = (int)floor(d * scale);
    float fx = (float)((d + 1) - (sx + 1) * inv);
    fx = fx <= 0.0f ? 0.0f : fx - floorf(fx);
    if (sx < 0) {
        fx = 0.0f;
        sx = 0;
    }
    if (sx + 1 >= ssz) {
        if (sx >= ssz - 1) {
            fx = 0.0f;
            sx = ssz - 1;
        }
    }
    s0 = sx;
    f = fx;
}

__global__ void pd_m5_img_prep_kernel(const uint8_t* __restrict__ src, int sw, int sh, int dw,
                                      int dh, float m0, float m1, float m2, float s0v, float s1v,
                                      float s2v, __half* __restrict__ out, uint32_t row0) {
    const int pw = dw / 14;
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)(dw / 14) * (dh / 14) * 592u;
    if (idx >= total) return;
    const int p = (int)(idx / 592u), k = (int)(idx % 592u);
    __half* o = out + ((uint64_t)row0 + p) * 592u + k;
    if (k >= 588) {
        *o = __float2half(0.0f);
        return;
    }
    const int c = k / 196, ky = (k % 196) / 14, kx = k % 14;
    const int y = (p / pw) * 14 + ky, x = (p % pw) * 14 + kx;
    const double scx = (double)sw / dw, scy = (double)sh / dh;
    auto px = [&](int yy, int xx) { return (float)src[((size_t)yy * sw + xx) * 3 + c]; };
    float v;
    if (scx >= 1.0 && scy >= 1.0) {
        const int isx = (int)scx, isy = (int)scy;
        if (fabs(scx - isx) < 2.2204460492503131e-16 && fabs(scy - isy) < 2.2204460492503131e-16) {
            float sum = 0.0f;
            for (int yy = 0; yy < isy; ++yy)
                for (int xx = 0; xx < isx; ++xx) sum += px(y * isy + yy, x * isx + xx);
            v = sum * (1.0f / (float)(isx * isy));
        } else {
            int xa, xb, ya, yb;
            float wxa, wxb, wxm, wya, wyb, wym;
            double cx, cy;
            pd_m5_area_span(x, sw, scx, xa, xb, wxa, wxb, wxm, cx);
            pd_m5_area_span(y, sh, scy, ya, yb, wya, wyb, wym, cy);
            auto rowsum = [&](int yy) {
                float r = 0.0f;
                if (wxa > 0.0f) r += px(yy, xa - 1) * wxa;
                for (int xx = xa; xx < xb; ++xx) r += px(yy, xx) * wxm;
                if (wxb > 0.0f) r += px(yy, xb) * wxb;
                return r;
            };
            float acc = 0.0f;
            if (wya > 0.0f) acc += rowsum(ya - 1) * wya;
            for (int yy = ya; yy < yb; ++yy) acc += rowsum(yy) * wym;
            if (wyb > 0.0f) acc += rowsum(yb) * wyb;
            v = acc;
        }
    } else {
        int sx, sy;
        float fx, fy;
        pd_m5_lin_coef(x, sw, scx, sx, fx);
        pd_m5_lin_coef(y, sh, scy, sy, fy);
        const int sx1 = min(sx + 1, sw - 1), sy1 = min(sy + 1, sh - 1);
        const float r0 = px(sy, sx) * (1.0f - fx) + px(sy, sx1) * fx;
        const float r1 = px(sy1, sx) * (1.0f - fx) + px(sy1, sx1) * fx;
        v = r0 * (1.0f - fy) + r1 * fy;
    }
    const float mean = c == 0 ? m0 : (c == 1 ? m1 : m2);
    const float stdv = c == 0 ? s0v : (c == 1 ? s1v : s2v);
    *o = __float2half((v / 255.0f - mean) / stdv);
}

PD_EXPORT int pd_m5_img_prep(const void* src, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                             const float* mean, const float* stdv, void* out, uint32_t row0,
                             void* stream) {
    if (dw % 14u || dh % 14u || dw == 0 || dh == 0 || sw == 0 || sh == 0) return -2;
    const uint64_t total = (uint64_t)(dw / 14u) * (dh / 14u) * 592u;
    pd_m5_img_prep_kernel<<<(uint32_t)((total + 255u) / 256u), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)src, (int)sw, (int)sh, (int)dw, (int)dh, mean[0], mean[1], mean[2], stdv[0],
        stdv[1], stdv[2], (__half*)out, row0);
    return pd_launch_status();
}

// ---- slot 1153: picture rows over the embedded streams ------------------------------
// streams[rows[j]][s][i] = bf16(feats[j][i]) for the 3 streams (the embedding
// writes every stream alike; a picture row replaces its placeholder's).
__global__ void pd_m5_img_rows_kernel(__nv_bfloat16* __restrict__ streams,
                                      const uint32_t* __restrict__ rows,
                                      const float* __restrict__ feats, uint32_t width) {
    const uint32_t j = blockIdx.x;
    const uint32_t r = rows[j];
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        const __nv_bfloat16 v = __float2bfloat16(feats[(size_t)j * width + i]);
#pragma unroll
        for (uint32_t s = 0; s < 3; ++s) streams[((size_t)r * 3u + s) * width + i] = v;
    }
}

PD_EXPORT int pd_m5_img_rows(void* streams, const void* rows, const void* feats, uint32_t n,
                             uint32_t width, void* stream) {
    if (n == 0) return 0;
    pd_m5_img_rows_kernel<<<n, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)streams, (const uint32_t*)rows, (const float*)feats, width);
    return pd_launch_status();
}

// ---- slot 1154: the draft picks, split over the row --------------------------------
// The greedy pick, the runner-up and their log-probabilities of a few long
// rows (the draft head's logits, up to 262144 a row): pd_argmax_top2_rows' one
// block a row spent 0.39 ms on a single row - a 1 MB read. Here PD_M5_T2_C
// blocks a row each fold a contiguous slice (the same per-thread walk, warp
// tree and block fold), land a partial {m1, i1, m2, i2, s, s2}, and one thread
// a row folds the partials in slice order: the same tie rule (lowest id at
// both ranks) as the one-block kernel. stats [rows][4] = {log p(top1), 0,
// log p(top2), H2}; alt = the runner-up (n for none).
#define PD_M5_T2_C 32u
#define PD_M5_T2_NONE 0xffffffffu
#define PD_M5_T2_BETTER(AM, AI, BM, BI) ((AM) > (BM) || ((AM) == (BM) && (AI) < (BI)))

struct PdM5Top2 {
    float m1, m2, s, s2;
    uint32_t i1, i2;
};

__device__ __forceinline__ void pd_m5_t2_merge(PdM5Top2& a, const PdM5Top2& o) {
    if (PD_M5_T2_BETTER(o.m1, o.i1, a.m1, a.i1)) {
        if (PD_M5_T2_BETTER(a.m1, a.i1, o.m2, o.i2)) {
            a.m2 = a.m1;
            a.i2 = a.i1;
        } else {
            a.m2 = o.m2;
            a.i2 = o.i2;
        }
        const float d = __expf(a.m1 - o.m1);
        a.s = a.s * d + o.s;
        a.s2 = a.s2 * d * d + o.s2;
        a.m1 = o.m1;
        a.i1 = o.i1;
    } else {
        if (PD_M5_T2_BETTER(o.m1, o.i1, a.m2, a.i2)) {
            a.m2 = o.m1;
            a.i2 = o.i1;
        }
        const float d = __expf(o.m1 - a.m1);
        a.s += o.s * d;
        a.s2 += o.s2 * d * d;
    }
}

__global__ void __launch_bounds__(256) pd_m5_top2_part_kernel(const float* __restrict__ logits,
                                                              PdM5Top2* __restrict__ part,
                                                              uint32_t n) {
    const uint32_t row = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    const float* x = logits + (size_t)row * n;
    const uint32_t per = (n + PD_M5_T2_C - 1u) / PD_M5_T2_C;
    const uint32_t lo = c * per, hi = min(n, lo + per);
    // -FLT_MAX, not -inf: the merges subtract running maxima
    PdM5Top2 a = {-3.402823466e+38f, -3.402823466e+38f, 0.f, 0.f, PD_M5_T2_NONE, PD_M5_T2_NONE};
    for (uint32_t i = lo + tid; i < hi; i += blockDim.x) {
        const float v = x[i];
        if (v > a.m1) {
            const float d = __expf(a.m1 - v);
            a.s = a.s * d + 1.f;
            a.s2 = a.s2 * d * d + 1.f;
            a.m2 = a.m1;
            a.i2 = a.i1;
            a.m1 = v;
            a.i1 = i;
        } else {
            const float e = __expf(v - a.m1);
            a.s += e;
            a.s2 += e * e;
            if (v > a.m2) {
                a.m2 = v;
                a.i2 = i;
            }
        }
    }
#pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) {
        PdM5Top2 o;
        o.m1 = __shfl_down_sync(0xffffffffu, a.m1, off);
        o.i1 = __shfl_down_sync(0xffffffffu, a.i1, off);
        o.m2 = __shfl_down_sync(0xffffffffu, a.m2, off);
        o.i2 = __shfl_down_sync(0xffffffffu, a.i2, off);
        o.s = __shfl_down_sync(0xffffffffu, a.s, off);
        o.s2 = __shfl_down_sync(0xffffffffu, a.s2, off);
        pd_m5_t2_merge(a, o);
    }
    __shared__ PdM5Top2 sw[8];
    if ((tid & 31u) == 0) sw[tid >> 5] = a;
    __syncthreads();
    if (tid != 0) return;
    for (uint32_t w = 1; w < (blockDim.x >> 5); ++w) pd_m5_t2_merge(a, sw[w]);
    part[(size_t)row * PD_M5_T2_C + c] = a;
}

__global__ void pd_m5_top2_fold_kernel(const PdM5Top2* __restrict__ part,
                                       unsigned int* __restrict__ out,
                                       unsigned int* __restrict__ alt, float* __restrict__ stats,
                                       uint32_t rows, uint32_t n) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const PdM5Top2* p = part + (size_t)row * PD_M5_T2_C;
    PdM5Top2 a = p[0];
    for (uint32_t c = 1; c < PD_M5_T2_C; ++c) pd_m5_t2_merge(a, p[c]);
    out[row] = a.i1 == PD_M5_T2_NONE ? 0u : a.i1;
    if (alt) alt[row] = a.i2 == PD_M5_T2_NONE ? n : a.i2;
    if (!stats) return;
    const float lse = a.s > 0.f ? logf(a.s) : 0.f;
    float* o = stats + (size_t)row * 4u;
    o[0] = a.s > 0.f ? -lse : 0.f;
    o[1] = 0.f;
    o[2] = (a.i2 != PD_M5_T2_NONE && a.s > 0.f) ? (a.m2 - a.m1 - lse) : 0.f;
    o[3] = a.s2 > 0.f ? (2.f * lse - logf(a.s2)) : 0.f;
}
#undef PD_M5_T2_BETTER

PD_EXPORT int pd_m5_top2(const void* logits, void* out, void* alt, void* stats, void* part,
                         uint32_t rows, uint32_t n, void* stream) {
    if (rows == 0 || n == 0) return 0;
    pd_m5_top2_part_kernel<<<dim3(rows, PD_M5_T2_C), 256, 0, (cudaStream_t)stream>>>(
        (const float*)logits, (PdM5Top2*)part, n);
    int st = pd_launch_status();
    if (st) return st;
    pd_m5_top2_fold_kernel<<<(rows + 63u) / 64u, 64, 0, (cudaStream_t)stream>>>(
        (const PdM5Top2*)part, (unsigned int*)out, (unsigned int*)alt, (float*)stats, rows, n);
    return pd_launch_status();
}
