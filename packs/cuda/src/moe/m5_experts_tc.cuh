// moe/m5_experts_tc.cuh - Mistral 5's routed experts on the block-scale
// tensor cores (slots 1146-1149). Textually-included segment of the single
// pack translation unit (needs block_scale_quant.cuh's pd_bs_mma / PD_BS_OK,
// m5_experts.cuh, mistral5.cuh's pd_m5_bf, f32_qkv's pd_launch_status).
//
// The experts' MXFP4 weights go straight into mma.sync kind::mxf8f6f4
// m16n8k32 as e2m1 (A, each code at bits 5:2 of a byte container) against
// the activations' e4m3 codes (B), with both sides' ue8m0 block scales
// applied by the hardware - so every product is the CUDA-core arms' exact
// e2m1 x e4m3 product and only the f32 accumulation order differs.
//
// Layout: the weight codes are repacked once at load (slot 1146) from the
// checkpoint's interleaved nibbles (byte j = elements 2j, 2j+1 of a 32-block)
// to the split order (byte j = elements j, j + 16), which makes one u32 of a
// row hold the A fragment's k-lo and k-hi quads (pd_bs_mma's convention).
//
// A CTA: one expert's 128 weight rows x 64 of its routed pairs (a tile of the
// expert's pair list, slot 1148), 8 warps of 32 rows x 32 pairs, K in
// 128-wide chunks through a 3-stage cp.async ring. Mode UP (w1, K 768) lands
// relu(16 tanh(x / 16))^2 in bf16 and requantizes it to MXFP8 per 32 output
// features in registers (the down GEMM's input codes + scales); mode DN (w2,
// K 4096) lands bf16 rows.

#define PD_M5T_M 128u
#define PD_M5T_N 64u
#define PD_M5T_KC 128u
#define PD_M5T_ST 3u
#define PD_M5T_WROW 80u    // 64 code bytes a chunk + 16 pad (bank spread)
#define PD_M5T_XROW 144u   // 128 code bytes a chunk + 16 pad
#define PD_M5T_STAGE (PD_M5T_M * PD_M5T_WROW + PD_M5T_N * PD_M5T_XROW + PD_M5T_M * 4u + PD_M5T_N * 4u)
#define PD_M5T_SMEM (PD_M5T_ST * PD_M5T_STAGE + PD_M5T_N * 4u)

// ---- slot 1146: interleaved -> split nibble order, in place, 16 bytes a block
__global__ void pd_m5_fp4_split_kernel(uint8_t* __restrict__ w, uint64_t n_blocks) {
    const uint64_t b = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    uint4 v = reinterpret_cast<uint4*>(w)[b];
    const uint8_t* in = reinterpret_cast<const uint8_t*>(&v);
    uint8_t nib[32];
#pragma unroll
    for (uint32_t j = 0; j < 16; ++j) {
        nib[2 * j] = in[j] & 15u;
        nib[2 * j + 1] = in[j] >> 4;
    }
    uint4 o;
    uint8_t* out = reinterpret_cast<uint8_t*>(&o);
#pragma unroll
    for (uint32_t j = 0; j < 16; ++j) out[j] = (uint8_t)(nib[j] | (nib[j + 16] << 4));
    reinterpret_cast<uint4*>(w)[b] = o;
}

PD_EXPORT int pd_m5_fp4_split(void* w, uint64_t n_blocks, void* stream) {
    if (n_blocks == 0) return 0;
    pd_m5_fp4_split_kernel<<<(uint32_t)((n_blocks + 255u) / 256u), 256, 0, (cudaStream_t)stream>>>(
        (uint8_t*)w, n_blocks);
    return pd_launch_status();
}

// ---- slot 1147: f32 rows -> MXFP8 codes + E8M0 bytes (the reference's rule) --
// codes [rows][k] e4m3, scales [rows][k / 32]; values read as bf16. One warp a
// 32-block.
__global__ void pd_m5_mxf8_quant_kernel(const float* __restrict__ x, uint8_t* __restrict__ q,
                                        uint8_t* __restrict__ s, uint64_t n_blocks) {
    const uint64_t blk = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (blk >= n_blocks) return;
    const float v = pd_m5_bf(x[blk * 32u + lane]);
    float a = fabsf(v);
    for (uint32_t o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint32_t bits = __float_as_uint(a * (1.0f / 448.0f));
    const uint32_t ex = (bits >> 23) & 0xffu, man = bits & 0x7fffffu;
    const uint32_t up = (man != 0u) && (ex != 0u || man > 0x400000u);
    const uint32_t e = min(ex + up, 254u);
    const float inv = e == 0u ? 0.0f : __uint_as_float((254u - e) << 23);
    q[blk * 32u + lane] = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)).__x;
    if (lane == 0) s[blk] = (uint8_t)e;
}

PD_EXPORT int pd_m5_mxf8_quant(const void* x, void* q, void* s, uint64_t n_blocks, void* stream) {
    if (n_blocks == 0) return 0;
    pd_m5_mxf8_quant_kernel<<<(uint32_t)((n_blocks * 32u + 255u) / 256u), 256, 0,
                              (cudaStream_t)stream>>>((const float*)x, (uint8_t*)q, (uint8_t*)s,
                                                      n_blocks);
    return pd_launch_status();
}

// ---- slot 1148: the expert tiles: 64 pairs of one expert a tile --------------
// tiles[t] = expert << 20 | first pair index into `list` (< 2^20), tile count
// in n_tiles; reads slot 1141's off / active / n_active. One block.
__global__ void pd_m5_moe_tiles_kernel(const uint32_t* __restrict__ off,
                                       const uint32_t* __restrict__ active,
                                       const uint32_t* __restrict__ n_active,
                                       uint32_t* __restrict__ tiles, uint32_t* __restrict__ n_tiles,
                                       uint32_t cap) {
    if (threadIdx.x != 0) return;
    uint32_t t = 0;
    const uint32_t na = *n_active;
    for (uint32_t i = 0; i < na; ++i) {
        const uint32_t e = active[i];
        for (uint32_t p = off[e]; p < off[e + 1] && t < cap; p += PD_M5T_N) tiles[t++] = (e << 20) | p;
    }
    *n_tiles = t;
}

PD_EXPORT int pd_m5_moe_tiles(const void* off, const void* active, const void* n_active,
                              void* tiles, void* n_tiles, uint32_t cap, void* stream) {
    pd_m5_moe_tiles_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        (const uint32_t*)off, (const uint32_t*)active, (const uint32_t*)n_active,
        (uint32_t*)tiles, (uint32_t*)n_tiles, cap);
    return pd_launch_status();
}

// ---- slot 1155: a small pass's routing plan in one block ----------------------
// Slots 1127 + 1141 + 1148 in one launch for passes of at most PD_M5P_PAIRS
// routed pairs (decode ticks, verifies, drafts): a warp a row routes as slot
// 1127 does (the same keys, picks and weights - the chosen expert's sigmoid
// rides the warp's argmax instead of being re-read), then the expert counts'
// three exclusive scans (pairs, active flags, 64-pair tiles) run across the
// block where slot 1141's thread 0 walked every expert in turn, and each
// expert lands its own offsets, active entry and tiles. The list's order
// within an expert stays unspecified, as slot 1141's. Three launches of
// ~19 + 13 + 6 us at four rows were one serial walk after another. 512
// threads, one an expert: at 1024 the 64-register budget spilled each lane's
// 32 keys and 32 sigmoids to local memory (25 us a call).
#define PD_M5P_PAIRS 1024u
#define PD_M5P_THREADS 512u
__global__ void __launch_bounds__(PD_M5P_THREADS) pd_m5_moe_plan_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, uint32_t* __restrict__ ids,
    float* __restrict__ wts, uint32_t rows, uint32_t n_exp, uint32_t k, float scale,
    uint32_t* __restrict__ off, uint32_t* __restrict__ list, uint32_t* __restrict__ active,
    uint32_t* __restrict__ n_active, uint32_t* __restrict__ tiles, uint32_t* __restrict__ n_tiles,
    uint32_t cap) {
    __shared__ uint32_t hist[1024];
    __shared__ uint32_t cur[1024];
    __shared__ uint32_t sids[PD_M5P_PAIRS];
    __shared__ uint32_t wsum[3][32];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint32_t i = tid; i < n_exp; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    // route: a warp a row (slot 1127's keys, tie rule and weights)
    for (uint32_t r = warp; r < rows; r += blockDim.x >> 5) {
        constexpr uint32_t PER = 32;  // E <= 1024
        const float* l = logits + (size_t)r * n_exp;
        float key[PER], sg[PER];
#pragma unroll
        for (uint32_t j = 0; j < PER; ++j) {
            const uint32_t e = lane + 32u * j;
            float v = -INFINITY, g = 0.0f;
            if (e < n_exp) {
                g = pd_m5_sigmoid(l[e]);
                v = g + bias[e];
                if (v != v) v = INFINITY;
            }
            key[j] = v;
            sg[j] = g;
        }
        float sum = 0.0f;
        for (uint32_t t = 0; t < k; ++t) {
            float bk = -INFINITY, bw = 0.0f;
            uint32_t bid = 0xffffffffu;
#pragma unroll
            for (uint32_t j = 0; j < PER; ++j) {
                const uint32_t e = lane + 32u * j;
                if (e < n_exp && (key[j] > bk || (key[j] == bk && e < bid))) {
                    bk = key[j];
                    bid = e;
                    bw = sg[j];
                }
            }
            for (uint32_t o = 16; o > 0; o >>= 1) {
                const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bid, o);
                const float ow = __shfl_xor_sync(0xffffffffu, bw, o);
                if (ok > bk || (ok == bk && oi < bid)) {
                    bk = ok;
                    bid = oi;
                    bw = ow;
                }
            }
#pragma unroll
            for (uint32_t j = 0; j < PER; ++j)
                if (lane + 32u * j == bid) key[j] = -INFINITY;
            sum += bw;
            if (lane == 0) {
                ids[(size_t)r * k + t] = bid;
                wts[(size_t)r * k + t] = bw;
                sids[r * k + t] = bid;
                atomicAdd(&hist[bid], 1u);
            }
        }
        // renormalize this row's weights (lane 0 wrote them, in pick order)
        __syncwarp();
        if (lane < k) wts[(size_t)r * k + lane] = wts[(size_t)r * k + lane] / sum * scale;
    }
    __syncthreads();
    // the counts' exclusive scans: pairs, active flags, tiles - one expert a thread
    const uint32_t h = tid < n_exp ? hist[tid] : 0u;
    uint32_t v[3] = {h, h ? 1u : 0u, (h + PD_M5T_N - 1u) / PD_M5T_N};
    uint32_t inc[3] = {v[0], v[1], v[2]};
#pragma unroll
    for (uint32_t o = 1; o < 32; o <<= 1) {
#pragma unroll
        for (uint32_t q = 0; q < 3; ++q) {
            const uint32_t x = __shfl_up_sync(0xffffffffu, inc[q], o);
            if (lane >= o) inc[q] += x;
        }
    }
    if (lane == 31) {
#pragma unroll
        for (uint32_t q = 0; q < 3; ++q) wsum[q][warp] = inc[q];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (uint32_t q = 0; q < 3; ++q) {
            uint32_t x = lane < (blockDim.x >> 5) ? wsum[q][lane] : 0u;
#pragma unroll
            for (uint32_t o = 1; o < 32; o <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            wsum[q][lane] = x;  // inclusive over warps
        }
    }
    __syncthreads();
    uint32_t ex[3];
#pragma unroll
    for (uint32_t q = 0; q < 3; ++q) ex[q] = inc[q] - v[q] + (warp ? wsum[q][warp - 1u] : 0u);
    if (tid < n_exp) {
        off[tid] = ex[0];
        cur[tid] = ex[0];
        if (h) active[ex[1]] = tid;
        for (uint32_t j = 0; j < v[2] && ex[2] + j < cap; ++j)
            tiles[ex[2] + j] = (tid << 20) | (ex[0] + j * PD_M5T_N);
        if (tid == n_exp - 1u) {
            off[n_exp] = ex[0] + v[0];
            *n_active = ex[1] + v[1];
            *n_tiles = min(ex[2] + v[2], cap);
        }
    }
    __syncthreads();
    const uint32_t pairs = rows * k;
    for (uint32_t p = tid; p < pairs; p += blockDim.x) {
        const uint32_t at = atomicAdd(&cur[sids[p]], 1u);
        list[at] = p;
    }
}

PD_EXPORT int pd_m5_moe_plan(const void* logits, const void* bias, void* ids, void* wts,
                             uint32_t rows, uint32_t n_exp, uint32_t k, float scale, void* off,
                             void* list, void* active, void* n_active, void* tiles, void* n_tiles,
                             uint32_t cap, void* stream) {
    if (rows == 0) return 0;
    if (n_exp == 0 || n_exp > PD_M5P_THREADS || k == 0 || k > 32u || rows * k > PD_M5P_PAIRS)
        return -2;
    pd_m5_moe_plan_kernel<<<1, PD_M5P_THREADS, 0, (cudaStream_t)stream>>>(
        (const float*)logits, (const float*)bias, (uint32_t*)ids, (float*)wts, rows, n_exp, k,
        scale, (uint32_t*)off, (uint32_t*)list, (uint32_t*)active, (uint32_t*)n_active,
        (uint32_t*)tiles, (uint32_t*)n_tiles, cap);
    return pd_launch_status();
}

#if PD_BS_OK
__device__ __forceinline__ void pd_m5_cpa16(void* smem, const void* gmem, bool ok) {
    const unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sm), "l"(gmem),
                 "r"(ok ? 16u : 0u));
}
__device__ __forceinline__ void pd_m5_cpa4(void* smem, const void* gmem, bool ok) {
    const unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sm), "l"(gmem),
                 "r"(ok ? 4u : 0u));
}
#endif

// ---- slot 1149: the grouped expert GEMM -----------------------------------------------
// MODE 0 (UP): rows 4096, K 768, X = token rows (pair / topk) of xq / xs;
//   lands MXFP8 codes hq [pair][4096] + scales hs [pair][128] of the activation.
// MODE 1 (DN): rows 768, K 4096, X = pair rows of xq / xs; lands bf16 y [pair][768].
template <int MODE>
__global__ void __launch_bounds__(256, 1) pd_m5_moe_tc_kernel(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint32_t* __restrict__ list, const uint32_t* __restrict__ off,
    const uint32_t* __restrict__ tiles, const uint32_t* __restrict__ n_tiles,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs, float* __restrict__ y, uint32_t topk,
    float clamp) {
#if PD_BS_OK
    constexpr uint32_t ROWS = MODE == 0 ? 4096u : 768u;
    constexpr uint32_t K = MODE == 0 ? 768u : 4096u;
    constexpr uint32_t NKC = K / PD_M5T_KC;
    constexpr uint32_t WB = K / 2u;   // code bytes a weight row
    constexpr uint32_t SB = K / 32u;  // scale bytes a row
    // DN walks row tiles fastest (x), UP pair tiles fastest - see the launch
    const uint32_t bt = MODE == 0 ? blockIdx.x : blockIdx.y;
    const uint32_t br = MODE == 0 ? blockIdx.y : blockIdx.x;
    if (bt >= *n_tiles) return;
    extern __shared__ __align__(16) unsigned char pd_m5t_sh[];
    uint32_t* sprow = reinterpret_cast<uint32_t*>(pd_m5t_sh + PD_M5T_ST * PD_M5T_STAGE);
    const uint32_t tile = tiles[bt];
    const uint32_t e = tile >> 20, p0 = tile & 0xfffffu;
    const uint32_t np = min(PD_M5T_N, off[e + 1] - p0);
    const uint32_t row0 = br * PD_M5T_M;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t wm = (warp & 3u) * 32u, wn = (warp >> 2) * 32u;
    // the tile's pairs and the X rows they read
    if (tid < PD_M5T_N) {
        const uint32_t pr = tid < np ? list[p0 + tid] : 0xffffffffu;
        sprow[tid] = pr;
    }
    __syncthreads();
    const uint8_t* wcode = wq + ((size_t)e * ROWS + row0) * WB;
    const uint8_t* wscale = ws + ((size_t)e * ROWS + row0) * SB;
    auto stage_ptr = [&](uint32_t s) { return pd_m5t_sh + s * PD_M5T_STAGE; };
    auto load = [&](uint32_t s, uint32_t kc) {
        unsigned char* st = stage_ptr(s);
        unsigned char* sw = st;
        unsigned char* sx = st + PD_M5T_M * PD_M5T_WROW;
        unsigned char* sws = sx + PD_M5T_N * PD_M5T_XROW;
        unsigned char* sxs = sws + PD_M5T_M * 4u;
        // weights: 128 rows x 64 bytes = 512 x 16 B
        for (uint32_t u = tid; u < PD_M5T_M * 4u; u += 256u) {
            const uint32_t r = u >> 2, c = u & 3u;
            pd_m5_cpa16(sw + r * PD_M5T_WROW + c * 16u, wcode + (size_t)r * WB + kc * 64u + c * 16u, true);
        }
        // weight scales: 4 bytes a row
        for (uint32_t u = tid; u < PD_M5T_M; u += 256u)
            pd_m5_cpa4(sws + u * 4u, wscale + (size_t)u * SB + kc * 4u, true);
        // activations: 64 pairs x 128 bytes = 512 x 16 B
        for (uint32_t u = tid; u < PD_M5T_N * 8u; u += 256u) {
            const uint32_t c = u >> 3, q = u & 7u;
            const uint32_t pr = sprow[c];
            const bool ok = pr != 0xffffffffu;
            const uint32_t xr = ok ? (MODE == 0 ? pr / topk : pr) : 0u;
            pd_m5_cpa16(sx + c * PD_M5T_XROW + q * 16u, xq + (size_t)xr * K + kc * PD_M5T_KC + q * 16u, ok);
        }
        for (uint32_t u = tid; u < PD_M5T_N; u += 256u) {
            const uint32_t pr = sprow[u];
            const bool ok = pr != 0xffffffffu;
            const uint32_t xr = ok ? (MODE == 0 ? pr / topk : pr) : 0u;
            pd_m5_cpa4(sxs + u * 4u, xs + (size_t)xr * SB + kc * 4u, ok);
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[2][4][4];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < PD_M5T_ST - 1u; ++s) {
        if (s < NKC) load(s, s);
        else asm volatile("cp.async.commit_group;");
    }
    for (uint32_t kc = 0; kc < NKC; ++kc) {
        asm volatile("cp.async.wait_group %0;" ::"n"(PD_M5T_ST - 2u));
        __syncthreads();
        // prefetch kc + ST - 1 into the buffer kc - 1 freed
        if (kc + PD_M5T_ST - 1u < NKC) load((kc + PD_M5T_ST - 1u) % PD_M5T_ST, kc + PD_M5T_ST - 1u);
        else asm volatile("cp.async.commit_group;");
        const unsigned char* st = stage_ptr(kc % PD_M5T_ST);
        const unsigned char* sw = st;
        const unsigned char* sx = st + PD_M5T_M * PD_M5T_WROW;
        const unsigned char* sws = sx + PD_M5T_N * PD_M5T_XROW;
        const unsigned char* sxs = sws + PD_M5T_M * 4u;
#pragma unroll
        for (uint32_t kb = 0; kb < PD_M5T_KC / 32u; ++kb) {
            uint32_t a[2][4], sfa[2];
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t r = wm + i * 16u + g;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(sw + r * PD_M5T_WROW + kb * 16u + 4u * tq);
                const uint32_t w8 = *reinterpret_cast<const uint32_t*>(sw + (r + 8u) * PD_M5T_WROW + kb * 16u + 4u * tq);
                a[i][0] = (w0 & 0x0F0F0F0Fu) << 2;
                a[i][1] = (w8 & 0x0F0F0F0Fu) << 2;
                a[i][2] = (w0 & 0xF0F0F0F0u) >> 2;
                a[i][3] = (w8 & 0xF0F0F0F0u) >> 2;
                const uint32_t rs = (tq & 1u) ? r + 8u : r;
                sfa[i] = sws[rs * 4u + kb];
            }
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t c = wn + j * 8u + g;
                const unsigned char* xr = sx + c * PD_M5T_XROW + kb * 32u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4u * tq);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16u + 4u * tq);
                const uint32_t sfb = sxs[c * 4u + kb];
#pragma unroll
                for (uint32_t i = 0; i < 2; ++i)
                    pd_bs_mma(acc[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b0, b1, sfa[i], sfb);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    // epilogue: C fragment (i, j): rows wm + i*16 + g (+8), cols wn + j*8 + 2tq (+1)
    if constexpr (MODE == 0) {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
#pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t c = wn + j * 8u + 2u * tq + h;
                float v[4];
                float amax = 0.0f;
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {
                    // q: (i = q >> 1, upper half = q & 1) -> rows i*16 + g + 8*(q&1)
                    const float x = acc[q >> 1][j][(q & 1u) * 2u + h];
                    float cc = pd_m5_bf(clamp * tanhf(pd_m5_bf(x) * (1.0f / clamp)));
                    cc = fmaxf(cc, 0.0f);
                    v[q] = pd_m5_bf(cc * cc);
                    amax = fmaxf(amax, fabsf(v[q]));
                }
                // the 32 rows of this warp's group live on the 8 lanes sharing tq
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                const uint32_t ex = (bits >> 23) & 0xffu, man = bits & 0x7fffffu;
                const uint32_t up = (man != 0u) && (ex != 0u || man > 0x400000u);
                const uint32_t es = min(ex + up, 254u);
                const float inv = es == 0u ? 0.0f : __uint_as_float((254u - es) << 23);
                const uint32_t pr = sprow[c];
                if (pr == 0xffffffffu) continue;
                uint8_t* dst = hq + (size_t)pr * ROWS + row0 + wm;
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {
                    const uint32_t r = (q >> 1) * 16u + g + (q & 1u) * 8u;
                    dst[r] = __nv_fp8_e4m3(fminf(fmaxf(v[q] * inv, -448.0f), 448.0f)).__x;
                }
                if (g == 0) hs[(size_t)pr * (ROWS / 32u) + (row0 + wm) / 32u] = (uint8_t)es;
            }
        }
    } else {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
#pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t c = wn + j * 8u + 2u * tq + h;
                const uint32_t pr = sprow[c];
                if (pr == 0xffffffffu) continue;
                float* dst = y + (size_t)pr * ROWS + row0 + wm;
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {
                    const uint32_t r = (q >> 1) * 16u + g + (q & 1u) * 8u;
                    dst[r] = pd_m5_bf(acc[q >> 1][j][(q & 1u) * 2u + h]);
                }
            }
        }
    }
#endif
}

PD_EXPORT int pd_m5_moe_tc(int mode, const void* wq, const void* ws, const void* xq,
                           const void* xs, const void* list, const void* off, const void* tiles,
                           const void* n_tiles, uint32_t max_tiles, void* hq, void* hs, void* y,
                           uint32_t topk, float clamp, void* stream) {
#ifndef PD_BS_HOST
    (void)mode; (void)wq; (void)ws; (void)xq; (void)xs; (void)list; (void)off; (void)tiles;
    (void)n_tiles; (void)max_tiles; (void)hq; (void)hs; (void)y; (void)topk; (void)clamp;
    (void)stream;
    return cudaErrorNotSupported;
#else
    if (max_tiles == 0) return 0;
    static bool once[2] = {false, false};
    const uint32_t mt = mode == 0 ? 4096u / PD_M5T_M : 768u / PD_M5T_M;
    // DN: row tiles fastest - a pair tile's 6 row tiles run together, so its
    // gathered 256 KB activation block streams from DRAM once and the rest hit
    // L2 (pair tiles fastest re-read it 6 times, far apart: 1.37 -> 0.88 ms at
    // 2048 rows). UP keeps pair tiles fastest: its token rows are L2-resident
    // either way and the expert's 48 KB weight slices stay hot across the
    // expert's consecutive tiles (0.81 ms there, 0.88 the other way).
    const dim3 grid = mode == 0 ? dim3(max_tiles, mt) : dim3(mt, max_tiles);
    if (mode == 0) {
        if (!once[0]) {
            cudaFuncSetAttribute(pd_m5_moe_tc_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_M5T_SMEM);
            once[0] = true;
        }
        pd_m5_moe_tc_kernel<0><<<grid, 256, PD_M5T_SMEM, (cudaStream_t)stream>>>(
            (const uint8_t*)wq, (const uint8_t*)ws, (const uint8_t*)xq, (const uint8_t*)xs,
            (const uint32_t*)list, (const uint32_t*)off, (const uint32_t*)tiles,
            (const uint32_t*)n_tiles, (uint8_t*)hq, (uint8_t*)hs, (float*)y, topk, clamp);
    } else {
        if (!once[1]) {
            cudaFuncSetAttribute(pd_m5_moe_tc_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_M5T_SMEM);
            once[1] = true;
        }
        pd_m5_moe_tc_kernel<1><<<grid, 256, PD_M5T_SMEM, (cudaStream_t)stream>>>(
            (const uint8_t*)wq, (const uint8_t*)ws, (const uint8_t*)xq, (const uint8_t*)xs,
            (const uint32_t*)list, (const uint32_t*)off, (const uint32_t*)tiles,
            (const uint32_t*)n_tiles, (uint8_t*)hq, (uint8_t*)hs, (float*)y, topk, clamp);
    }
    return pd_launch_status();
#endif
}
