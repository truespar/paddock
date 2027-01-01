// attn/mla.cuh - multi-head latent attention over paged FP8 rows: the row
// store, the per-head projections, the attention itself, and the pooled index
// that picks what a sparse layer sees (slots 1190-1194).
// Textually-included segment of the single pack translation unit (needs
// f32_qkv's pd_launch_status, attn/decode's cp.async helpers, decode_spec's
// pd_ldm_x4, m5_dsa's bf16 MMA and pd_m5_pow2_scale).
//
// A token keeps one row a layer whatever the head count: a 512-wide latent c
// and a 64-wide rotary key. Head h's key is [K_h c | rotary key] and its value
// V_h c, so nothing per head has to be cached or even built per key:
//   score  q . [K_h c | r] = [K_h^T q_plain | q_rot] . [c | r]
//   value  sum_p a_p V_h c_p = V_h (sum_p a_p c_p)
// The query folds into the latent once (slot 1191, mode 0), every head attends
// the same 576-wide rows (slot 1192), and the values expand once at the end
// (slot 1191, mode 1). The heads being the MMA's 16 rows, a query row fills
// its tile alone: no two rows ever share a block's arithmetic, so a row's bits
// do not depend on the walk it rides in.
//
// Paging: 16-token blocks; `bt[slot * stride + p / 16]` is position p's block.
// Pass rows carry (slot, pos) in `row_sp[r] = slot << 24 | pos`.
//   row [656 B]  c e4m3 [512] | f32 scale a 128 [4] | rotary key bf16 [64]
// The scales are powers of two (amax / 448 rounded up), so widening a code to
// bf16 with its scale in is exact.
//   group key [256 B]  bf16 [128], four groups of four tokens a block

#define PD_MLA_BLK 16u
#define PD_MLA_C 512u        // latent width
#define PD_MLA_R 64u         // rotary key width
#define PD_MLA_W 576u        // c | r
#define PD_MLA_NOPE 192u     // a query's plain part; its rotary part is PD_MLA_R
#define PD_MLA_ROW 656u
#define PD_MLA_GK 128u       // a group key's (and index query's) width
#define PD_MLA_RING 32u      // positions a slot's raw index keys stay for
#define PD_MLA_RINGW 132u    // floats a ring row: the key, then t / h / w

// A pair's rotary axis (0 time, 1 height, 2 width): interleaved over the first
// 30 of the 32 pairs, the rest take time.
__device__ __forceinline__ uint32_t pd_mla_axis(uint32_t j) { return j < 30u ? j % 3u : 0u; }

// neighbouring pairs (x0, x1) turned by pos * inv
__device__ __forceinline__ void pd_mla_turn(float& a, float& b, float pos, float inv) {
    float s, c;
    sincosf(pos * inv, &s, &c);
    const float x = a * c - b * s, y = b * c + a * s;
    a = x;
    b = y;
}

__device__ __forceinline__ uint32_t pd_mla_bf2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// two e4m3 codes in the low bytes of a word's halves, times two bf16 factors
// that carry 2^120 (the exponent biases apart) and the codes' scales: exact
__device__ __forceinline__ uint32_t pd_mla_widen(uint32_t x, uint32_t f) {
    const uint32_t v = ((x & 0x00800080u) << 8) | ((x & 0x007f007fu) << 4);
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v),
                                     *reinterpret_cast<const __nv_bfloat162*>(&f));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// ---- slot 1190: a pass's latent rows into the paged store ----------------------------
// y [rows, stride] f32 holds the raw latent [512] and rotary key [64] at `off`;
// c = norm_w * rms(latent). pos3 [rows, 3]: the rotary positions. 128 threads a
// row, four latent values each, a warp a scale.
__global__ void pd_mla_store_kernel(const float* __restrict__ y, uint32_t stride, uint32_t off,
                                    const __nv_bfloat16* __restrict__ norm_w, float eps,
                                    const float* __restrict__ inv, const uint32_t* __restrict__ pos3,
                                    const uint32_t* __restrict__ row_sp,
                                    const uint32_t* __restrict__ bt, uint32_t bt_stride,
                                    uint8_t* __restrict__ pool) {
    __shared__ float ws[4];
    const uint32_t r = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t sp = row_sp[r], pos = sp & 0xffffffu;
    const uint32_t blk = bt[(size_t)(sp >> 24) * bt_stride + pos / PD_MLA_BLK];
    uint8_t* row = pool + ((size_t)blk * PD_MLA_BLK + pos % PD_MLA_BLK) * PD_MLA_ROW;
    const float* src = y + (size_t)r * stride + off;
    float v[4], ss = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        v[i] = src[tid * 4u + i];
        ss += v[i] * v[i];
    }
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0u) ws[warp] = ss;
    __syncthreads();
    ss = ((ws[0] + ws[1]) + ws[2]) + ws[3];
    const float n = rsqrtf(ss / (float)PD_MLA_C + eps);
    float a = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        v[i] = v[i] * n * __bfloat162float(norm_w[tid * 4u + i]);
        a = fmaxf(a, fabsf(v[i]));
    }
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float s = pd_m5_pow2_scale(a), is = s == 0.0f ? 0.0f : 1.0f / s;
    uint8_t q[4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i)
        q[i] = __nv_fp8_e4m3(fminf(fmaxf(v[i] * is, -448.0f), 448.0f)).__x;
    reinterpret_cast<uint32_t*>(row)[tid] = *reinterpret_cast<const uint32_t*>(q);
    if (lane == 0u) reinterpret_cast<float*>(row + PD_MLA_C)[warp] = s;
    if (warp == 0u) {
        float k0 = src[PD_MLA_C + 2u * lane], k1 = src[PD_MLA_C + 2u * lane + 1u];
        pd_mla_turn(k0, k1, (float)pos3[r * 3u + pd_mla_axis(lane)], inv[lane]);
        reinterpret_cast<uint32_t*>(row + PD_MLA_C + 16u)[lane] = pd_mla_bf2(k0, k1);
    }
}

PD_EXPORT
int pd_mla_store(const void* y, uint32_t stride, uint32_t off, const void* norm_w, float eps,
                 const void* inv, const void* pos3, const void* row_sp, const void* bt,
                 uint32_t bt_stride, void* pool, uint32_t rows, void* stream) {
    if (rows == 0) return 0;
    pd_mla_store_kernel<<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const float*)y, stride, off, (const __nv_bfloat16*)norm_w, eps, (const float*)inv,
        (const uint32_t*)pos3, (const uint32_t*)row_sp, (const uint32_t*)bt, bt_stride,
        (uint8_t*)pool);
    return pd_launch_status();
}

// ---- slot 1191: a projection of its own for every head ----------------------------------
// out[r][h] = W_h in[r][h], W [heads][NOUT][NIN] bf16, tiles of 64 rows x 128
// outputs over 64-wide K stages.
//   mode 0  a query into the latent: in = x [rows, stride] f32 at off + h * 256,
//           its first 192 values (NIN = 192, NOUT = 512); out bf16 [rows][heads][576],
//           the last 64 the query's rotary part, turned
//   mode 1  a latent into the head's gated value: in bf16 [rows][heads][512]
//           (NIN = 512, NOUT = 256); out f32 [rows][heads * 256], times
//           sigmoid(gate [rows, stride] at off)
//   mode 2  mode 1 with out in bf16
// NARROW (a tick, a verify round): the 16 rows' outputs are dealt over the
// four warps instead of the 64 rows - the same arithmetic a value, so the same
// bits at every width. One stage waits in a second buffer there. A prompt's
// blocks are 8 warps on one buffer: at 27 KB three of them share an SM and one
// computes while others load, where two buffers leave an SM to a block. RTX PRO
// 6000 (cc 12.0), 2048 rows x 32 heads, us: mode 0 226 -> 124, mode 2 322 -> 197.
#define PD_MLA_HB 144u  // staged bytes a row: 64 bf16 and a pad off the bank period
#define PD_MLA_H_SMEM(NARROW) ((NARROW ? 2u : 1u) * (128u + 64u) * PD_MLA_HB)

template <uint32_t MODE, bool NARROW>
__global__ void __launch_bounds__(NARROW ? 128 : 256) pd_mla_heads_kernel(
    const void* __restrict__ in, const float* __restrict__ side, uint32_t stride, uint32_t off,
    const __nv_bfloat16* __restrict__ w, uint32_t heads, void* __restrict__ out,
    const float* __restrict__ inv, const uint32_t* __restrict__ pos3, uint32_t rows, bool out16) {
    constexpr uint32_t NIN = MODE == 0u ? PD_MLA_NOPE : PD_MLA_C;
    constexpr uint32_t NOUT = MODE == 0u ? PD_MLA_C : 256u;
    constexpr uint32_t NTH = NARROW ? 128u : 256u;
    constexpr uint32_t NT = NARROW ? 4u : 8u;  // n8 tiles a warp
    extern __shared__ __align__(16) unsigned char mla_h_sm[];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t g = lane >> 2, tq = lane & 3u;
    const uint32_t r0 = blockIdx.x * 64u, n0 = blockIdx.y * 128u, h = blockIdx.z;
    const uint32_t live = min(64u, rows - r0);
    const __nv_bfloat16* wh = w + ((size_t)h * NOUT + n0) * NIN;
    auto wbuf = [&](uint32_t b) { return mla_h_sm + b * (128u + 64u) * PD_MLA_HB; };
    auto xbuf = [&](uint32_t b) { return wbuf(b) + 128u * PD_MLA_HB; };
    auto issue = [&](uint32_t b, uint32_t k0) {
        unsigned char* wb = wbuf(b);
#pragma unroll
        for (uint32_t u = tid; u < 128u * 8u; u += NTH) {
            const uint32_t row = u >> 3, seg = u & 7u;
            pd_attn_cpa16(wb + row * PD_MLA_HB + seg * 16u, wh + (size_t)row * NIN + k0 + seg * 8u);
        }
        unsigned char* xb = xbuf(b);
        for (uint32_t u = tid; u < 64u * 8u; u += NTH) {
            const uint32_t row = u >> 3, seg = u & 7u;
            if (row >= live) continue;
            unsigned char* d = xb + row * PD_MLA_HB + seg * 16u;
            if (MODE == 0u) {
                const float4* s = reinterpret_cast<const float4*>(
                    (const float*)in + (size_t)(r0 + row) * stride + off + h * 256u + k0 + seg * 8u);
                const float4 a = s[0], c = s[1];
                *reinterpret_cast<uint4*>(d) = make_uint4(pd_mla_bf2(a.x, a.y), pd_mla_bf2(a.z, a.w),
                                                          pd_mla_bf2(c.x, c.y), pd_mla_bf2(c.z, c.w));
            } else {
                pd_attn_cpa16(d, (const __nv_bfloat16*)in +
                                     ((size_t)(r0 + row) * heads + h) * PD_MLA_C + k0 + seg * 8u);
            }
        }
        pd_attn_cpa_commit();
    };
    const uint32_t mr = NARROW ? 0u : (warp & 3u) * 16u;              // this warp's rows ...
    const uint32_t nr = NARROW ? warp * 32u : (warp >> 2) * 64u;  // ... and outputs
    const bool busy = mr < live;
    const uint32_t a_at = (mr + ((lane >> 3) & 1u) * 8u + (lane & 7u)) * PD_MLA_HB + (lane >> 4) * 16u;
    const uint32_t b_at = (nr + (lane >> 4) * 8u + (lane & 7u)) * PD_MLA_HB + ((lane >> 3) & 1u) * 16u;
    float acc[NT][4];
#pragma unroll
    for (uint32_t t = 0; t < NT; ++t)
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) acc[t][i] = 0.0f;
    issue(0u, 0u);
    for (uint32_t k0 = 0; k0 < NIN; k0 += 64u) {
        const uint32_t b = NARROW ? (k0 >> 6) & 1u : 0u;
        pd_attn_cpa_wait0();
        __syncthreads();
        // the other buffer's readers are past the barrier above
        if (NARROW && k0 + 64u < NIN) issue(b ^ 1u, k0 + 64u);
        if (busy) {
            const unsigned char *wb = wbuf(b), *xb = xbuf(b);
#pragma unroll
            for (uint32_t kc = 0; kc < 4u; ++kc) {
                uint32_t a[4];
                pd_ldm_x4(a, xb + a_at + kc * 32u);
#pragma unroll
                for (uint32_t t = 0; t < NT; t += 2u) {
                    uint32_t f[4];
                    pd_ldm_x4(f, wb + b_at + t * 8u * PD_MLA_HB + kc * 32u);
                    pd_m5_mma16816(acc[t], a, f);
                    pd_m5_mma16816(acc[t + 1u], a, f + 2);
                }
            }
        }
        if (!NARROW && k0 + 64u < NIN) {
            __syncthreads();
            issue(0u, k0 + 64u);
        }
    }
    if (MODE == 0u && n0 == 0u) {
        // the queries' rotary part beside the first tile's outputs
        for (uint32_t u = tid; u < live * 32u; u += NTH) {
            const uint32_t row = r0 + (u >> 5), j = u & 31u;
            const float* s = (const float*)in + (size_t)row * stride + off + h * 256u + PD_MLA_NOPE;
            float a = s[2u * j], c = s[2u * j + 1u];
            pd_mla_turn(a, c, (float)pos3[row * 3u + pd_mla_axis(j)], inv[j]);
            reinterpret_cast<uint32_t*>((__nv_bfloat16*)out + ((size_t)row * heads + h) * PD_MLA_W +
                                        PD_MLA_C)[j] = pd_mla_bf2(a, c);
        }
    }
    if (!busy) return;
#pragma unroll
    for (uint32_t i = 0; i < 2u; ++i) {
        const uint32_t row = mr + g + 8u * i;
        if (row >= live) continue;
#pragma unroll
        for (uint32_t t = 0; t < NT; ++t) {
            const uint32_t n = n0 + nr + t * 8u + 2u * tq;
            const float v0 = acc[t][2u * i], v1 = acc[t][2u * i + 1u];
            if (MODE == 0u) {
                *reinterpret_cast<uint32_t*>((__nv_bfloat16*)out +
                                             ((size_t)(r0 + row) * heads + h) * PD_MLA_W + n) =
                    pd_mla_bf2(v0, v1);
            } else {
                const float2 z = *reinterpret_cast<const float2*>(side + (size_t)(r0 + row) * stride +
                                                                  off + h * 256u + n);
                const float y0 = v0 / (1.0f + expf(-z.x)), y1 = v1 / (1.0f + expf(-z.y));
                const size_t at = ((size_t)(r0 + row) * heads + h) * 256u + n;
                if (out16)
                    *reinterpret_cast<uint32_t*>((__nv_bfloat16*)out + at) = pd_mla_bf2(y0, y1);
                else
                    *reinterpret_cast<float2*>((float*)out + at) = make_float2(y0, y1);
            }
        }
    }
}

PD_EXPORT
int pd_mla_heads(uint32_t mode, const void* in, const void* side, uint32_t stride, uint32_t off,
                 const void* w, uint32_t heads, void* out, const void* inv, const void* pos3,
                 uint32_t rows, void* stream) {
    if (rows == 0 || heads == 0) return 0;
    if (mode > 2u || ((stride | off) & 3u) != 0u) return -2;
    PD_DEV_ONCE(bool, attr,
                cudaFuncSetAttribute(pd_mla_heads_kernel<0u, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_MLA_H_SMEM(false)) == cudaSuccess &&
                    cudaFuncSetAttribute(pd_mla_heads_kernel<0u, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_MLA_H_SMEM(true)) == cudaSuccess &&
                    cudaFuncSetAttribute(pd_mla_heads_kernel<1u, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_MLA_H_SMEM(false)) == cudaSuccess &&
                    cudaFuncSetAttribute(pd_mla_heads_kernel<1u, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PD_MLA_H_SMEM(true)) == cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    const bool narrow = rows <= 16u;
    auto k = mode == 0u ? (narrow ? pd_mla_heads_kernel<0u, true> : pd_mla_heads_kernel<0u, false>)
                        : (narrow ? pd_mla_heads_kernel<1u, true> : pd_mla_heads_kernel<1u, false>);
    k<<<dim3((rows + 63u) / 64u, (mode == 0u ? PD_MLA_C : 256u) / 128u, heads), narrow ? 128 : 256,
        PD_MLA_H_SMEM(narrow), (cudaStream_t)stream>>>(in, (const float*)side, stride, off, (const __nv_bfloat16*)w, heads,
                                out, (const float*)inv, (const uint32_t*)pos3, rows, mode == 2u);
    return pd_launch_status();
}

// ---- slot 1192: the attention ---------------------------------------------------------------
// lat[r][h] = sum_p a_p c_p, a = softmax([q[r][h] . [c_p | r_p] / 16, sink_h]) with
// the sink's share dropped. q bf16 [rows][heads][576], lat bf16 [rows][heads][512],
// heads a multiple of 16. `list` (or null = all) names the pass rows to run.
// A row sees
//   sel null    positions max(0, pos + 1 - window) .. pos (window 0: from 0)
//   sel given   the 4-token groups sel[r * k ..][cnt[r]], ascending, then the
//               open group 4 (pos / 4) .. pos
// One block: 16 heads of RB rows over 32-key stages in NB buffers, four warps a
// row. Each of the four owns 128 latent dims and 16 rotary ones: it scores them
// (the partials meet in shared memory, summed in warp order), and once its four
// heads have been through the softmax it accumulates its dims' share of the
// output. A lane's k-slots are 4 neighbouring dims, which makes a raw u32 its
// key fragment; the 656-byte row stride puts eight rows' words on 32 banks. The
// codes go into the product as they are: a warp's dims share one scale a key,
// which multiplies their partial score and, for the output, the probability.
//
// A prompt's rows are neighbours that see all but the same keys: three of them
// (`PD_MLA_RB`) share a stage, and the stages stand at positions 32 apart, not
// at a row's first key, so a row's bits do not depend on whom it shares with.
// Rows of a block that do not follow on each other take turns.
// `splits` > 1 deals a row's keys to that many blocks, `span` keys each, whose
// partials pd_mla_fold_kernel sums in order: what a tick and a verify round
// take. The spans follow from the row's own keys, never from the batch.
//
// RTX PRO 6000 (cc 12.0), 2048 rows x 32 heads over 512 keys, us: a row a block,
// codes scaled one by one in software 794; three rows 599; scaled as above and
// widened by the hardware (cvt, sm_120a) 490.
#define PD_MLA_KT 32u
#define PD_MLA_RB 3u
#define PD_MLA_PART (16u * PD_MLA_C + 32u)  // floats of a (row, 16 heads, span)
#define PD_MLA_A_SMEM(RB, NB) ((NB) * PD_MLA_KT * PD_MLA_ROW + (RB) * 4u * 16u * PD_MLA_KT * 4u)

__device__ __forceinline__ void pd_mla_ldm_t4(uint32_t r[4], const unsigned char* p) {
    const unsigned sp = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sp));
}

// four e4m3 codes as bf16, exactly: bytes 0, 1 then 2, 3
__device__ __forceinline__ void pd_mla_codes(uint32_t (&b)[2], uint32_t x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    asm("{.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.bf16x2.e4m3x2 %0, l;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, h;\n\t}"
        : "=r"(b[0]), "=r"(b[1])
        : "r"(x));
#else
    const uint32_t f = pd_mla_bf2(0x1p120f, 0x1p120f);
    b[0] = pd_mla_widen((x & 0xffu) | ((x & 0xff00u) << 8), f);
    b[1] = pd_mla_widen(((x >> 16) & 0xffu) | ((x >> 8) & 0xff0000u), f);
#endif
}

template <uint32_t RB, uint32_t NB>
__global__ void __launch_bounds__(RB * 128) pd_mla_attn_kernel(
    const __nv_bfloat16* __restrict__ q, uint32_t heads, const float* __restrict__ sink,
    const uint32_t* __restrict__ list, uint32_t rows, const uint32_t* __restrict__ row_sp,
    const int32_t* __restrict__ sel, uint32_t sel_k, const uint32_t* __restrict__ cnt,
    uint32_t window, const uint32_t* __restrict__ bt, uint32_t bt_stride,
    const uint8_t* __restrict__ pool, __nv_bfloat16* __restrict__ lat, uint32_t span,
    float* __restrict__ part) {
    extern __shared__ __align__(16) unsigned char mla_a_sm[];
    __shared__ __align__(16) float s_prob[RB][16][PD_MLA_KT];
    __shared__ float s_corrs[RB][16], s_mls[RB][2][16];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5, me = wid >> 2, warp = wid & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    float* s_part = reinterpret_cast<float*>(mla_a_sm + NB * PD_MLA_KT * PD_MLA_ROW) +
                    me * 4u * 16u * PD_MLA_KT;  // [4][16][KT]
    auto* s_p = s_prob[me];
    float* s_corr = s_corrs[me];
    auto* s_ml = s_mls[me];
    const uint32_t hg = heads / 16u, first = blockIdx.x / hg * RB, h0 = blockIdx.x % hg * 16u;
    const uint32_t here = min(RB, rows - first);
    auto row_at = [&](uint32_t i) { return list ? list[first + i] : first + i; };
    const bool on = me < here;
    const uint32_t r = on ? row_at(me) : 0u;
    float* pp = part ? part + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * PD_MLA_PART : nullptr;

    // Q's A fragments for this warp's dims: k-slots (2t, 2t+1, 2t+8, 2t+9) of a
    // chunk hold its dims 4t .. 4t+3, on both sides of the product
    uint32_t qa[9][4];
    if (on) {
        const __nv_bfloat16* qr = q + ((size_t)r * heads + h0) * PD_MLA_W;
#pragma unroll
        for (uint32_t c = 0; c < 9u; ++c) {
            const uint32_t d = (c < 8u ? warp * 128u + c * 16u : PD_MLA_C + warp * 16u) + 4u * t;
            const uint2 a = *reinterpret_cast<const uint2*>(qr + g * PD_MLA_W + d);
            const uint2 b = *reinterpret_cast<const uint2*>(qr + (g + 8u) * PD_MLA_W + d);
            qa[c][0] = a.x;
            qa[c][1] = b.x;
            qa[c][2] = a.y;
            qa[c][3] = b.y;
        }
    }
    float o[16][4];  // 128 dims: even then odd dims of each 16
#pragma unroll
    for (uint32_t i = 0; i < 16u; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) o[i][j] = 0.0f;
    // the softmax state of head 4 warp + lane / 8, the same on its 8 lanes
    const uint32_t mh = warp * 4u + (lane >> 3);
    float m = part ? -INFINITY : sink[h0 + mh], l = part ? 0.0f : 1.0f;

    for (uint32_t i0 = 0; i0 < here;) {
        // rows i0 .. i1 run together: one slot, positions that follow on
        const uint32_t sp = row_sp[row_at(i0)], pos0 = sp & 0xffffffu;
        uint32_t i1 = i0 + 1u;
        while (i1 < here && row_sp[row_at(i1)] == sp + (i1 - i0)) ++i1;
        const bool play = me >= i0 && me < i1;
        const uint32_t* tab = bt + (size_t)(sp >> 24) * bt_stride;
        // keys by index: positions, or of a row by itself its own, from `base`.
        // The rows' are [kb, ke), mine of them [lo, hi)
        auto from = [&](uint32_t p) { return window && p + 1u > window ? p + 1u - window : 0u; };
        const bool picks = RB == 1u && sel, own = picks || (RB == 1u && part);
        const uint32_t base = own && !picks ? from(pos0) : 0u;
        const uint32_t picked = picks ? cnt[r] * 4u : 0u, open = pos0 & ~3u;
        uint32_t kb = from(pos0), ke = pos0 + (i1 - i0);
        uint32_t lo = from(pos0 + me - i0), hi = pos0 + me - i0 + 1u;
        if (own) {
            const uint32_t all = picks ? picked + (pos0 - open) + 1u : pos0 + 1u - base;
            kb = lo = part ? blockIdx.y * span : 0u;
            ke = hi = part ? min(all, kb + span) : all;
            if (part && kb >= all) {  // a span past the row's keys
                if (tid < 16u) {
                    pp[16u * PD_MLA_C + tid] = -INFINITY;
                    pp[16u * PD_MLA_C + 16u + tid] = 0.0f;
                }
                return;
            }
        }
        i0 = i1;
        const uint32_t s0 = kb / PD_MLA_KT, s1 = (ke + PD_MLA_KT - 1u) / PD_MLA_KT;

        // a stage's rows, a thread to one key (it looks up one place), 41 lines
        // of 16 bytes each; zeros where the stage has no key
        auto key_at = [&](uint32_t i) -> const uint8_t* {
            if (i < kb || i >= ke) return nullptr;
            const uint32_t p = !picks ? base + i
                                      : (i < picked ? (uint32_t)sel[(size_t)r * sel_k + (i >> 2)] * 4u + (i & 3u)
                                                  : open + (i - picked));
            return pool + ((size_t)tab[p / PD_MLA_BLK] * PD_MLA_BLK + p % PD_MLA_BLK) * PD_MLA_ROW;
        };
        auto issue = [&](uint32_t b, uint32_t st) {
            constexpr uint32_t KPT = RB * 4u;  // threads a key
            const uint32_t j = tid / KPT;
            unsigned char* to = mla_a_sm + (b * PD_MLA_KT + j) * PD_MLA_ROW;
            const uint8_t* src = key_at(st * PD_MLA_KT + j);
            if (src) {
#pragma unroll
                for (uint32_t u = 0; u < 41u; u += KPT)
                    if (u + tid % KPT < 41u) pd_attn_cpa16(to + (u + tid % KPT) * 16u, src + (u + tid % KPT) * 16u);
            } else {
                for (uint32_t u = tid % KPT; u < 41u; u += KPT)
                    *reinterpret_cast<uint4*>(to + u * 16u) = make_uint4(0u, 0u, 0u, 0u);
            }
            pd_attn_cpa_commit();
        };
        issue(0u, s0);
        for (uint32_t st = s0; st < s1; ++st) {
            pd_attn_cpa_wait0();
            __syncthreads();
            const uint32_t bf = NB == 2u ? (st - s0) & 1u : 0u;
            // the other buffer's readers are past the barrier above
            if (NB == 2u && st + 1u < s1) issue(bf ^ 1u, st + 1u);
            const unsigned char* sm = mla_a_sm + bf * PD_MLA_KT * PD_MLA_ROW;
            const uint32_t k0p = st * PD_MLA_KT;
            auto sees = [&](uint32_t k) { return k0p + k >= lo && k0p + k < hi; };
            if (play) {  // ---- scores over this warp's dims
                float s[4][4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    const unsigned char* kr = sm + (j * 8u + g) * PD_MLA_ROW;
#pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) s[j][i] = 0.0f;
#pragma unroll
                    for (uint32_t c = 0; c < 8u; ++c) {
                        uint32_t b[2];
                        pd_mla_codes(b, *reinterpret_cast<const uint32_t*>(kr + warp * 128u + c * 16u + 4u * t));
                        pd_m5_mma16816(s[j], qa[c], b);
                    }
                    const unsigned char* kc = sm + (j * 8u + 2u * t) * PD_MLA_ROW + PD_MLA_C + warp * 4u;
                    const float f0 = *reinterpret_cast<const float*>(kc);
                    const float f1 = *reinterpret_cast<const float*>(kc + PD_MLA_ROW);
                    s[j][0] *= f0;
                    s[j][1] *= f1;
                    s[j][2] *= f0;
                    s[j][3] *= f1;
                    const uint2 x = *reinterpret_cast<const uint2*>(kr + PD_MLA_C + 16u + warp * 32u + 8u * t);
                    const uint32_t b[2] = {x.x, x.y};
                    pd_m5_mma16816(s[j], qa[8], b);
                }
                float* mine = s_part + warp * 16u * PD_MLA_KT;
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t k = j * 8u + 2u * t;
                    *reinterpret_cast<float2*>(mine + g * PD_MLA_KT + k) = make_float2(s[j][0], s[j][1]);
                    *reinterpret_cast<float2*>(mine + (g + 8u) * PD_MLA_KT + k) = make_float2(s[j][2], s[j][3]);
                }
            }
            __syncthreads();
            if (play) {  // ---- softmax: head mh, keys 4 (lane % 8) ..
                const uint32_t k = (lane & 7u) * 4u;
                const float4* c = reinterpret_cast<const float4*>(s_part + mh * PD_MLA_KT + k);
                constexpr uint32_t P = 4u * PD_MLA_KT;  // float4s a warp
                const float4 c0 = c[0], c1 = c[P], c2 = c[2u * P], c3 = c[3u * P];
                float v[4] = {((c0.x + c1.x) + c2.x) + c3.x, ((c0.y + c1.y) + c2.y) + c3.y,
                              ((c0.z + c1.z) + c2.z) + c3.z, ((c0.w + c1.w) + c2.w) + c3.w};
                float mx = -INFINITY, ls = 0.0f;
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    v[i] = sees(k + i) ? v[i] * 0.0625f : -INFINITY;
                    mx = fmaxf(mx, v[i]);
                }
#pragma unroll
                for (uint32_t off = 4u; off > 0u; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                const float mn = fmaxf(m, mx), corr = m == -INFINITY ? 0.0f : expf(m - mn);
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    v[i] = sees(k + i) ? expf(v[i] - mn) : 0.0f;
                    ls += v[i];
                }
#pragma unroll
                for (uint32_t off = 4u; off > 0u; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
                l = l * corr + ls;
                m = mn;
                *reinterpret_cast<float4*>(&s_p[mh][k]) = make_float4(v[0], v[1], v[2], v[3]);
                if ((lane & 7u) == 0u) s_corr[mh] = corr;
            }
            __syncthreads();
            if (play) {  // ---- this warp's 128 dims of the output
                const float c0 = s_corr[g], c1 = s_corr[g + 8u];
                if (c0 != 1.0f || c1 != 1.0f) {
#pragma unroll
                    for (uint32_t i = 0; i < 16u; ++i) {
                        o[i][0] *= c0;
                        o[i][1] *= c0;
                        o[i][2] *= c1;
                        o[i][3] *= c1;
                    }
                }
#pragma unroll
                for (uint32_t kc = 0; kc < 2u; ++kc) {
                    // keys (k0, k0 + 1) and (k0 + 8, k0 + 9), times their scales
                    const uint32_t k0 = kc * 16u + 2u * t;
                    uint32_t a[4];
#pragma unroll
                    for (uint32_t i = 0; i < 2u; ++i) {
                        const uint32_t key = k0 + i * 8u;
                        const unsigned char* kr = sm + key * PD_MLA_ROW + PD_MLA_C + warp * 4u;
                        const float f0 = *reinterpret_cast<const float*>(kr);
                        const float f1 = *reinterpret_cast<const float*>(kr + PD_MLA_ROW);
                        const float2 p0 = *reinterpret_cast<const float2*>(&s_p[g][key]);
                        const float2 p1 = *reinterpret_cast<const float2*>(&s_p[g + 8u][key]);
                        a[2u * i] = pd_mla_bf2(p0.x * f0, p0.y * f1);
                        a[2u * i + 1u] = pd_mla_bf2(p1.x * f0, p1.y * f1);
                    }
                    const unsigned char* at = sm + (kc * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u)) * PD_MLA_ROW +
                                              warp * 128u + (lane >> 4) * 16u;
#pragma unroll
                    for (uint32_t c = 0; c < 8u; c += 2u) {
                        uint32_t x[4];  // chunk c: key tiles 0, 1; chunk c + 1: key tiles 0, 1
                        pd_mla_ldm_t4(x, at + c * 16u);
#pragma unroll
                        for (uint32_t i = 0; i < 2u; ++i) {
                            // the two keys' even dims, then their odd ones
                            uint32_t e0[2], e1[2];
                            pd_mla_codes(e0, __byte_perm(x[2u * i], 0u, 0x3120u));
                            pd_mla_codes(e1, __byte_perm(x[2u * i + 1u], 0u, 0x3120u));
                            const uint32_t even[2] = {e0[0], e1[0]}, odd[2] = {e0[1], e1[1]};
                            pd_m5_mma16816(o[(c + i) * 2u], a, even);
                            pd_m5_mma16816(o[(c + i) * 2u + 1u], a, odd);
                        }
                    }
                }
            }
            if (NB == 1u && st + 1u < s1) {
                __syncthreads();
                issue(0u, st + 1u);
            }
        }
        __syncthreads();
    }
    if ((lane & 7u) == 0u) {
        s_ml[0][mh] = m;
        s_ml[1][mh] = l;
    }
    __syncthreads();
    if (!on) return;
    if (part && tid < 16u) {
        pp[16u * PD_MLA_C + tid] = s_ml[0][tid];
        pp[16u * PD_MLA_C + 16u + tid] = s_ml[1][tid];
    }
#pragma unroll
    for (uint32_t i = 0; i < 2u; ++i) {
        const uint32_t h = g + 8u * i;
        const float inv = 1.0f / s_ml[1][h];
#pragma unroll
        for (uint32_t c = 0; c < 8u; ++c) {
            // lane t of the even tile holds dims 2 (2t), 2 (2t + 1) of the chunk,
            // of the odd tile the dims after them
            const uint32_t d = warp * 128u + c * 16u + 4u * t;
            const float v[4] = {o[2u * c][2u * i], o[2u * c + 1u][2u * i], o[2u * c][2u * i + 1u],
                                o[2u * c + 1u][2u * i + 1u]};
            if (part) {
                *reinterpret_cast<float4*>(pp + h * PD_MLA_C + d) = make_float4(v[0], v[1], v[2], v[3]);
            } else {
                *reinterpret_cast<uint2*>(lat + ((size_t)r * heads + h0 + h) * PD_MLA_C + d) =
                    make_uint2(pd_mla_bf2(v[0] * inv, v[1] * inv), pd_mla_bf2(v[2] * inv, v[3] * inv));
            }
        }
    }
}

// a row's spans, ascending, against the largest of their maxima and the sink.
// Its 16 heads' 512 dims go to PD_MLA_FD blocks: one alone reads all its spans'
// partials line after line (12 us a launch at 1 to 8 rows).
#define PD_MLA_FD 4u
__global__ void pd_mla_fold_kernel(const uint32_t* __restrict__ list, const float* __restrict__ sink,
                                   uint32_t heads, const float* __restrict__ part, uint32_t splits,
                                   __nv_bfloat16* __restrict__ lat) {
    const uint32_t hg = heads / 16u, li = blockIdx.x / hg, h0 = (blockIdx.x - li * hg) * 16u;
    const uint32_t r = list ? list[li] : li;
    const float* pp = part + (size_t)blockIdx.x * splits * PD_MLA_PART;
    // 256 threads: a head's 16 threads, ND dims each
    constexpr uint32_t ND = PD_MLA_C / (16u * PD_MLA_FD);
    const uint32_t h = threadIdx.x >> 4, d0 = (blockIdx.y * 16u + (threadIdx.x & 15u)) * ND;
    float m = sink[h0 + h];
    for (uint32_t c = 0; c < splits; ++c) m = fmaxf(m, pp[c * PD_MLA_PART + 16u * PD_MLA_C + h]);
    float l = expf(sink[h0 + h] - m), a[ND];
#pragma unroll
    for (uint32_t i = 0; i < ND; ++i) a[i] = 0.0f;
    for (uint32_t c = 0; c < splits; ++c) {
        const float* p = pp + c * PD_MLA_PART;
        const float mc = p[16u * PD_MLA_C + h];
        if (mc == -INFINITY) break;  // no keys here, nor further on
        const float f = expf(mc - m);
        l += p[16u * PD_MLA_C + 16u + h] * f;
#pragma unroll
        for (uint32_t i = 0; i < ND / 4u; ++i) {
            const float4 v = reinterpret_cast<const float4*>(p + h * PD_MLA_C + d0)[i];
            a[4u * i] += v.x * f;
            a[4u * i + 1u] += v.y * f;
            a[4u * i + 2u] += v.z * f;
            a[4u * i + 3u] += v.w * f;
        }
    }
    const float inv = 1.0f / l;
    uint32_t* out = reinterpret_cast<uint32_t*>(lat + ((size_t)r * heads + h0 + h) * PD_MLA_C + d0);
#pragma unroll
    for (uint32_t i = 0; i < ND / 2u; ++i) out[i] = pd_mla_bf2(a[2u * i] * inv, a[2u * i + 1u] * inv);
}

PD_EXPORT
int pd_mla_attn(const void* q, uint32_t heads, const void* sink, const void* list, const void* row_sp,
                const void* sel, uint32_t sel_k, const void* cnt, uint32_t window, const void* bt,
                uint32_t bt_stride, const void* pool, void* lat, uint32_t rows, uint32_t splits,
                uint32_t span, void* part, void* stream) {
    if (rows == 0) return 0;
    if (heads == 0 || (heads & 15u) != 0u || splits == 0u) return -2;
    if (splits > 1u && (!part || span == 0u || (span % PD_MLA_KT) != 0u)) return -2;
    // rows that pick keep a block each, three to an SM on one buffer; a tick's
    // few have an SM each and load ahead
    PD_DEV_ONCE(bool, attr,
                cudaFuncSetAttribute(pd_mla_attn_kernel<PD_MLA_RB, 2u>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)PD_MLA_A_SMEM(PD_MLA_RB, 2u)) == cudaSuccess &&
                    cudaFuncSetAttribute(pd_mla_attn_kernel<1u, 2u>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)PD_MLA_A_SMEM(1u, 2u)) == cudaSuccess &&
                    cudaFuncSetAttribute(pd_mla_attn_kernel<1u, 1u>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)PD_MLA_A_SMEM(1u, 1u)) == cudaSuccess);
    if (!attr) return cudaErrorInvalidConfiguration;
    const uint32_t hg = heads / 16u, nb = rows * hg;
    float* pp = splits > 1u ? (float*)part : nullptr;
#define PD_MLA_A_GO(RB, NB, GRID)                                                                          \
    pd_mla_attn_kernel<RB, NB><<<GRID, (RB) * 128, PD_MLA_A_SMEM(RB, NB), (cudaStream_t)stream>>>(         \
        (const __nv_bfloat16*)q, heads, (const float*)sink, (const uint32_t*)list, rows,                   \
        (const uint32_t*)row_sp, (const int32_t*)sel, sel_k, (const uint32_t*)cnt, window,                 \
        (const uint32_t*)bt, bt_stride, (const uint8_t*)pool, (__nv_bfloat16*)lat, span, pp)
    if (pp) PD_MLA_A_GO(1u, 2u, dim3(nb, splits));
    else if (sel) PD_MLA_A_GO(1u, 1u, dim3(nb));
    else PD_MLA_A_GO(PD_MLA_RB, 2u, dim3((rows + PD_MLA_RB - 1u) / PD_MLA_RB * hg));
#undef PD_MLA_A_GO
    if (pp) {
        const int st = pd_launch_status();
        if (st) return st;
        pd_mla_fold_kernel<<<dim3(nb, PD_MLA_FD), 256, 0, (cudaStream_t)stream>>>(
            (const uint32_t*)list, (const float*)sink, heads, pp, splits, (__nv_bfloat16*)lat);
    }
    return pd_launch_status();
}

// ---- slot 1193: a pooled index's group keys -----------------------------------------------
// A row's raw key is k = tok_w * rms(y at off) [128]. The row that completes a
// group of four (pos % 4 == 3) pools it: over the four, a channel at a time,
// softmax(gate k + ape) weighs value k; the sum, normed, its last 64 turned to
// the group's first token's position, lands in bf16 at the group's place. The
// members before the pass come from the slot's ring, which a second launch
// brings up to date (the first reads it). run_of[r] = row in its run << 16 | run.
__device__ __forceinline__ void pd_ipool_raw(const float* __restrict__ src,
                                             const __nv_bfloat16* __restrict__ w, float eps,
                                             float* sums, float* out) {
    // 128 threads, a value each
    const uint32_t tid = threadIdx.x;
    const float v = src[tid];
    float ss = v * v;
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31u) == 0u) sums[tid >> 5] = ss;
    __syncthreads();
    ss = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    out[tid] = v * rsqrtf(ss / (float)PD_MLA_GK + eps) * __bfloat162float(w[tid]);
    __syncthreads();
}

__global__ void pd_ipool_group_kernel(const float* __restrict__ y, uint32_t stride, uint32_t off,
                                      const __nv_bfloat16* __restrict__ tok_w,
                                      const float* __restrict__ value, const float* __restrict__ gate,
                                      const float* __restrict__ ape, const float* __restrict__ key_w,
                                      float eps, const float* __restrict__ inv,
                                      const uint32_t* __restrict__ pos3,
                                      const uint32_t* __restrict__ row_sp,
                                      const uint32_t* __restrict__ run_of,
                                      const uint32_t* __restrict__ bt, uint32_t bt_stride,
                                      const float* __restrict__ ring, uint8_t* __restrict__ pool) {
    __shared__ float s_k[4][PD_MLA_GK], s_sum[4];
    const uint32_t r = blockIdx.x, tid = threadIdx.x;
    const uint32_t sp = row_sp[r], slot = sp >> 24, pos = sp & 0xffffffu;
    if ((pos & 3u) != 3u) return;
    const uint32_t t = run_of[r] >> 16;  // rows of this run before r
    uint32_t p3[3];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t back = 3u - i;
        if (t >= back) {
            pd_ipool_raw(y + (size_t)(r - back) * stride + off, tok_w, eps, s_sum, s_k[i]);
        } else {
            const float* rr = ring + ((size_t)slot * PD_MLA_RING + (pos - back) % PD_MLA_RING) * PD_MLA_RINGW;
            s_k[i][tid] = rr[tid];
            __syncthreads();
        }
        if (i == 0u) {
            const uint32_t* rr = reinterpret_cast<const uint32_t*>(
                ring + ((size_t)slot * PD_MLA_RING + (pos - back) % PD_MLA_RING) * PD_MLA_RINGW + PD_MLA_GK);
#pragma unroll
            for (uint32_t a = 0; a < 3u; ++a) p3[a] = t >= back ? pos3[(r - back) * 3u + a] : rr[a];
        }
    }
    float gv[4], vv[4], mx = -INFINITY;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) gv[i] = vv[i] = 0.0f;
    for (uint32_t j = 0; j < PD_MLA_GK; j += 4u) {
        const float4 gw = *reinterpret_cast<const float4*>(gate + tid * PD_MLA_GK + j);
        const float4 vw = *reinterpret_cast<const float4*>(value + tid * PD_MLA_GK + j);
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const float4 k = *reinterpret_cast<const float4*>(&s_k[i][j]);
            gv[i] = fmaf(gw.x, k.x, fmaf(gw.y, k.y, fmaf(gw.z, k.z, fmaf(gw.w, k.w, gv[i]))));
            vv[i] = fmaf(vw.x, k.x, fmaf(vw.y, k.y, fmaf(vw.z, k.z, fmaf(vw.w, k.w, vv[i]))));
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        gv[i] += ape[i * PD_MLA_GK + tid];
        mx = fmaxf(mx, gv[i]);
    }
    float num = 0.0f, den = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const float e = expf(gv[i] - mx);
        num += e * vv[i];
        den += e;
    }
    float v = num / den, ss = v * v;
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __syncthreads();
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = ss;
    __syncthreads();
    ss = ((s_sum[0] + s_sum[1]) + s_sum[2]) + s_sum[3];
    v *= rsqrtf(ss / (float)PD_MLA_GK + eps) * key_w[tid];
    float a = v, b = __shfl_xor_sync(0xffffffffu, v, 1);
    if (tid & 1u) {
        const float x = a;
        a = b;
        b = x;
    }
    if (tid >= 64u) {
        const uint32_t j = (tid - 64u) >> 1;
        pd_mla_turn(a, b, (float)p3[pd_mla_axis(j)], inv[j]);
    }
    const uint32_t blk = bt[(size_t)slot * bt_stride + pos / PD_MLA_BLK];
    uint8_t* row = pool + ((size_t)blk * 4u + (pos % PD_MLA_BLK) / 4u) * (PD_MLA_GK * 2u);
    if ((tid & 1u) == 0u) reinterpret_cast<uint32_t*>(row)[tid >> 1] = pd_mla_bf2(a, b);
}

__global__ void pd_ipool_ring_kernel(const float* __restrict__ y, uint32_t stride, uint32_t off,
                                     const __nv_bfloat16* __restrict__ tok_w, float eps,
                                     const uint32_t* __restrict__ pos3,
                                     const uint32_t* __restrict__ row_sp,
                                     const uint32_t* __restrict__ run_of,
                                     const uint32_t* __restrict__ run_len, float* __restrict__ ring) {
    __shared__ float s_k[PD_MLA_GK], s_sum[4];
    const uint32_t r = blockIdx.x, tid = threadIdx.x;
    const uint32_t sp = row_sp[r], pos = sp & 0xffffffu, ro = run_of[r];
    if (run_len[ro & 0xffffu] - (ro >> 16) > PD_MLA_RING) return;  // a later row takes the place
    pd_ipool_raw(y + (size_t)r * stride + off, tok_w, eps, s_sum, s_k);
    float* rr = ring + ((size_t)(sp >> 24) * PD_MLA_RING + pos % PD_MLA_RING) * PD_MLA_RINGW;
    rr[tid] = s_k[tid];
    if (tid < 3u) reinterpret_cast<uint32_t*>(rr + PD_MLA_GK)[tid] = pos3[r * 3u + tid];
}

PD_EXPORT
int pd_ipool_keys(const void* y, uint32_t stride, uint32_t off, const void* tok_w, const void* value,
                  const void* gate, const void* ape, const void* key_w, float eps, const void* inv,
                  const void* pos3, const void* row_sp, const void* run_of, const void* run_len,
                  const void* bt, uint32_t bt_stride, void* ring, void* pool, uint32_t rows,
                  void* stream) {
    if (rows == 0) return 0;
    pd_ipool_group_kernel<<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const float*)y, stride, off, (const __nv_bfloat16*)tok_w, (const float*)value,
        (const float*)gate, (const float*)ape, (const float*)key_w, eps, (const float*)inv,
        (const uint32_t*)pos3, (const uint32_t*)row_sp, (const uint32_t*)run_of, (const uint32_t*)bt,
        bt_stride, (const float*)ring, (uint8_t*)pool);
    const int st = pd_launch_status();
    if (st) return st;
    pd_ipool_ring_kernel<<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const float*)y, stride, off, (const __nv_bfloat16*)tok_w, eps, (const uint32_t*)pos3,
        (const uint32_t*)row_sp, (const uint32_t*)run_of, (const uint32_t*)run_len, (float*)ring);
    return pd_launch_status();
}

// ---- slot 1194: the index's scores -------------------------------------------------------
// scores[i][n] = sum_h w_h relu(q_h . key_n) over the complete groups n < pos / 4 of
// pass row list[i], q_h its 16 queries of 128 (y at qoff, the last 64 turned),
// w_h = head weights (x at woff) / (4 sqrt 128). A block: one row against
// `span` groups, PD_IPOOL_SPAN or fewer while the launch leaves SMs idle; a
// group's score does not depend on it. A lane's k-slots are 32 neighbouring
// dims, so a key comes straight from its page as four 16-byte loads a lane.
#define PD_IPOOL_SPAN 512u

__global__ void __launch_bounds__(128) pd_ipool_scores_kernel(
    const float* __restrict__ y, uint32_t ys, uint32_t qoff, const float* __restrict__ x, uint32_t xs,
    uint32_t woff, const float* __restrict__ inv, const uint32_t* __restrict__ pos3,
    const uint32_t* __restrict__ list, const uint32_t* __restrict__ row_sp,
    const uint32_t* __restrict__ bt, uint32_t bt_stride, const uint8_t* __restrict__ pool,
    float* __restrict__ scores, uint32_t lmax, uint32_t span) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const uint32_t i = blockIdx.x, r = list[i], n0 = blockIdx.y * span;
    const uint32_t sp = row_sp[r], ng = (sp & 0xffffffu) / 4u;
    if (n0 >= ng) return;
    const uint32_t ne = min(ng, n0 + span);
    const uint32_t* tab = bt + (size_t)(sp >> 24) * bt_stride;
    // queries g and g + 8, dims 32t .. 32t + 31: slots (2t, 2t+1, 2t+8, 2t+9)
    // of chunk c hold dims 32t + 4c ..
    uint32_t qa[8][4];
    float hw[2];
#pragma unroll
    for (uint32_t b = 0; b < 2u; ++b) {
        const uint32_t h = g + 8u * b;
        const float* q = y + (size_t)r * ys + qoff + h * PD_MLA_GK + 32u * t;
#pragma unroll
        for (uint32_t c = 0; c < 8u; ++c) {
            float4 v = reinterpret_cast<const float4*>(q)[c];
            if (t >= 2u) {
                const uint32_t j = ((t - 2u) * 32u + 4u * c) >> 1;
                pd_mla_turn(v.x, v.y, (float)pos3[r * 3u + pd_mla_axis(j)], inv[j]);
                pd_mla_turn(v.z, v.w, (float)pos3[r * 3u + pd_mla_axis(j + 1u)], inv[j + 1u]);
            }
            qa[c][b] = pd_mla_bf2(v.x, v.y);
            qa[c][2u + b] = pd_mla_bf2(v.z, v.w);
        }
        hw[b] = x[(size_t)r * xs + woff + h] * 0.022097086912079608f;  // 1 / (4 sqrt 128)
    }
    for (uint32_t k0 = n0 + warp * 16u; k0 < ne; k0 += 64u) {
        uint4 kv[2][4];
#pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t n = k0 + 8u * j + g;
            if (n < ne) {
                const uint4* kr = reinterpret_cast<const uint4*>(
                    pool + ((size_t)tab[n / 4u] * 4u + n % 4u) * (PD_MLA_GK * 2u) + 64u * t);
#pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) kv[j][e] = kr[e];
            } else {
#pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) kv[j][e] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t b0[2] = {kv[j][e].x, kv[j][e].y}, b1[2] = {kv[j][e].z, kv[j][e].w};
                pd_m5_mma16816(s, qa[2u * e], b0);
                pd_m5_mma16816(s, qa[2u * e + 1u], b1);
            }
            float v0 = hw[0] * fmaxf(s[0], 0.0f) + hw[1] * fmaxf(s[2], 0.0f);
            float v1 = hw[0] * fmaxf(s[1], 0.0f) + hw[1] * fmaxf(s[3], 0.0f);
#pragma unroll
            for (uint32_t o = 4u; o < 32u; o <<= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                v1 += __shfl_xor_sync(0xffffffffu, v1, o);
            }
            const uint32_t n = k0 + 8u * j + 2u * t;
            if (g == 0u) {
                if (n < ne) scores[(size_t)i * lmax + n] = v0;
                if (n + 1u < ne) scores[(size_t)i * lmax + n + 1u] = v1;
            }
        }
    }
}

PD_EXPORT
int pd_ipool_scores(const void* y, uint32_t ys, uint32_t qoff, const void* x, uint32_t xs, uint32_t woff,
                    const void* inv, const void* pos3, const void* list, const void* row_sp,
                    const void* bt, uint32_t bt_stride, const void* pool, void* scores, uint32_t lmax,
                    uint32_t rows, void* stream) {
    if (rows == 0 || lmax == 0) return 0;
    if (((ys | qoff) & 3u) != 0u) return -2;
    uint32_t span = 64u;
    while (span < PD_IPOOL_SPAN && (uint64_t)rows * ((lmax + span - 1u) / span) > 256u) span *= 2u;
    pd_ipool_scores_kernel<<<dim3(rows, (lmax + span - 1u) / span), 128, 0, (cudaStream_t)stream>>>(
        (const float*)y, ys, qoff, (const float*)x, xs, woff, (const float*)inv, (const uint32_t*)pos3,
        (const uint32_t*)list, (const uint32_t*)row_sp, (const uint32_t*)bt, bt_stride,
        (const uint8_t*)pool, (float*)scores, lmax, span);
    return pd_launch_status();
}
