// attn/kv_nvf4.cuh - the NVFP4 KV cache class: Qwen4's trained K/V format
// (the checkpoint is quantization-aware trained against it), stored as the
// model was trained to read it, at 144 bytes a 256-wide head row instead of
// fp8's 256.
//
// Head row (the layout vLLM's and SGLang's Qwen4 stores write): 128 bytes of
// e2m1 codes - element 2i in the low nibble of byte i, element 2i+1 in the
// high one, sign in bit 3 - then 16 e4m3 scale bytes, one per 16 values. A
// token row is its kv heads' rows back to back, a pool page 16 token rows.
//
// The rounding: scale = e4m3(clamp(amax / 6, 2^-9, 448)), ties to even;
// code = e2m1(x / scale), ties to even, decided by comparing |x| against the
// grid midpoints times the scale - every such product is exact in f32 (the
// scale has 4 significant bits, a midpoint 3), so the tie decisions are exact
// where a division would round first. A block holding Inf / NaN stores scale
// byte 0x7F (NaN) and takes its codes against the clamped scale, as the
// reference store does.
//
// Reading back: e2m1 (2 significant bits) x e4m3 (4) has at most 6, and the
// products span 2^-10 .. 2688 - every value is exact in f16, so a reader
// widens to f16 and its attention sees exactly the trained values.
#pragma once

#define PD_KV4_HD 256u
#define PD_KV4_CODES (PD_KV4_HD / 2u)                    // 128 code bytes a head row
#define PD_KV4_ROW (PD_KV4_CODES + PD_KV4_HD / 16u)      // 144 bytes a head row
// the in-pack dtype code the shared QSA launcher takes for this class - never
// part of an exported kv_dtype contract (the old entry points refuse it)
#define PD_KV4_TAG 2u

// The pool element type the attention templates take for this class: a byte
// tag, addressed by head row rather than by element.
struct pd_kv4_t {
    unsigned char b;
};
template <typename T>
struct pd_is_kv4 {
    static constexpr bool v = false;
};
template <>
struct pd_is_kv4<pd_kv4_t> {
    static constexpr bool v = true;
};

// The scale byte of a 16-value block whose largest magnitude is `amax` (NaN
// counted as Inf), and the scale itself in `*s`.
__device__ __forceinline__ uint32_t pd_kv4_scale(float amax, float* s) {
    const float t = fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f);
    const __nv_fp8_e4m3 e(t);
    *s = float(e);
    return amax < INFINITY ? (uint32_t)e.__x : 0x7Fu;
}

// The e2m1 code of x against scale s (sign in bit 3; -0 keeps its sign bit).
__device__ __forceinline__ uint32_t pd_kv4_code(float x, float s) {
    const float a = fabsf(x);
    const uint32_t m = (uint32_t)(a > 0.25f * s) + (uint32_t)(a >= 0.75f * s) +
                       (uint32_t)(a > 1.25f * s) + (uint32_t)(a >= 1.75f * s) +
                       (uint32_t)(a > 2.5f * s) + (uint32_t)(a >= 3.5f * s) +
                       (uint32_t)(a > 5.0f * s);
    return m | ((__float_as_uint(x) >> 31) << 3);
}

// One e2m1 code as f16 bits: 0, .5 and then the normal grid (exponent
// m / 2 - 1, the low bit the one mantissa bit).
__device__ __forceinline__ uint32_t pd_kv4_nib_h(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t mag = m >= 2u ? (m << 9) + 0x3800u : (m ? 0x3800u : 0u);
    return mag | ((c & 8u) << 12);
}

// Four code bytes (eight values, in order) as four f16x2 - the low nibble in
// the low half. The die converts e2m1 itself where it can (the block-scale
// feature targets); the bit assembly gives the same bits elsewhere.
__device__ __forceinline__ void pd_kv4_x8(uint32_t w, uint32_t (&h)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
#else
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t b = (w >> (8u * i)) & 0xffu;
        h[i] = pd_kv4_nib_h(b & 15u) | (pd_kv4_nib_h(b >> 4) << 16);
    }
#endif
}

// A scale byte as an f16x2 pair (both halves), exact.
__device__ __forceinline__ __half2 pd_kv4_scale_h2(uint32_t sb) {
    const __half h = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb, __NV_E4M3));
    return __halves2half2(h, h);
}

// Widen one 16-byte code line (32 values, two scale blocks) into 16 f16x2
// words: line `codes`, the two scale bytes in the low 16 bits of `sb2`.
__device__ __forceinline__ void pd_kv4_widen32(uint4 codes, uint32_t sb2, __half2* dst) {
    const __half2 s0 = pd_kv4_scale_h2(sb2 & 0xffu), s1 = pd_kv4_scale_h2((sb2 >> 8) & 0xffu);
    const uint32_t w[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        uint32_t h[4];
        pd_kv4_x8(w[q], h);
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            dst[q * 4u + i] = __hmul2(*(const __half2*)&h[i], q < 2u ? s0 : s1);
    }
}

// One value of a head row (the SIMT readers), f32 - exact.
__device__ __forceinline__ float pd_kv4_val(const unsigned char* row, uint32_t d) {
    const uint32_t c = (row[d >> 1] >> ((d & 1u) * 4u)) & 15u;
    const __half_raw v = {(unsigned short)pd_kv4_nib_h(c)};
    return __half2float(__half(v)) *
           __half2float(__half(__nv_cvt_fp8_to_halfraw(
               (__nv_fp8_storage_t)row[PD_KV4_CODES + (d >> 4)], __NV_E4M3)));
}

// Store rows [batch, n_kv * 256] f32 (post-norm, post-RoPE K, or V) into the
// paged pool: one warp a (row, kv head), eight values a lane; lane pairs own
// a 16-value block.
__global__ void __launch_bounds__(256) pd_kv_append_nvf4_paged_kernel(
    const float* __restrict__ kv, unsigned char* __restrict__ pool,
    const unsigned int* __restrict__ positions, const unsigned int* __restrict__ slots,
    const uint32_t* __restrict__ block_tables, uint32_t blocks_per_slot, uint32_t n_kv,
    uint32_t batch) {
    PD_PDL_ARM_WAIT();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (wid >= batch * n_kv) return;
    const uint32_t b = wid / n_kv, h = wid - b * n_kv;
    const float* src = kv + ((size_t)b * n_kv + h) * PD_KV4_HD + lane * 8u;
    const float4 v0 = *(const float4*)src, v1 = *(const float4*)(src + 4);
    const float x[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) amax = fmaxf(amax, x[j] == x[j] ? fabsf(x[j]) : INFINITY);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float s;
    const uint32_t sb = pd_kv4_scale(amax, &s);
    uint32_t w = 0;
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) w |= pd_kv4_code(x[j], s) << (4u * j);
    const uint32_t slot = slots ? slots[b] : b;
    const uint32_t pos = positions[b];
    const uint32_t blk = block_tables[(size_t)slot * blocks_per_slot + (pos >> 4)];
    unsigned char* dst =
        pool + ((size_t)blk * 16u + (pos & 15u)) * n_kv * PD_KV4_ROW + (size_t)h * PD_KV4_ROW;
    *(uint32_t*)(dst + lane * 4u) = w;
    if ((lane & 1u) == 0u) dst[PD_KV4_CODES + (lane >> 1)] = (unsigned char)sb;
}

// slot 1048: K or V rows into an NVFP4 pool - kv_append_batch_paged's
// arguments with the head geometry in place of kv_dim / kv_dtype. 256-wide
// heads only.
PD_EXPORT
int pd_kv_append_nvf4_paged(const void* kv, void* pool, const void* positions, const void* slots,
                            const void* block_tables, uint32_t blocks_per_slot, uint32_t n_kv,
                            uint32_t head_dim, uint32_t batch, void* stream) {
    if (n_kv == 0 || batch == 0) return 0;
    if (head_dim != PD_KV4_HD) return cudaErrorInvalidValue;
    const uint32_t warps = batch * n_kv;
    pd_pdl_go(pd_kv_append_nvf4_paged_kernel, dim3((warps + 7u) / 8u), 256, 0u,
              (cudaStream_t)stream, (const float*)kv, (unsigned char*)pool,
              (const unsigned int*)positions, (const unsigned int*)slots,
              (const uint32_t*)block_tables, blocks_per_slot, n_kv, batch);
    return pd_launch_status();
}
