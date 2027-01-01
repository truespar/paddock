#pragma once
// gemm/b8.cuh - B8: a dense plane's weights in eight bits, an integer over a
// power of two a block of 32 along K.
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// [out][in] codes, each 128 over its integer, -127 to 127, and [out][in / 32]
// exponents e, 1 to 20: a weight is (code - 128) * 2^(e - 15) * the plane's
// scale, itself a power of two. Such a weight has seven significant bits at
// most. bf16 and f16 hold it exactly, so a plane's other readers take its
// numbers off either; what reads the codes are the launches that the bytes
// cost, those of a decode walk (nvf4_stream.cuh, nvf4_hc_chain.cuh).

struct PdB8 {
    static constexpr uint32_t BLOCK = 32u;  // weights an exponent
    // A block's step as an f16 pair, and 1664 steps below zero.
    __host__ __device__ static constexpr uint32_t step2(uint32_t e) { return e * 0x04000400u; }
    __host__ __device__ static constexpr uint32_t offset2(uint32_t step) {
        return step + 0xAA80AA80u;
    }
};

#if PD_MMA_OK
// Codes I and I + 1 of a word as an f16 pair of weights: 0x66 over a code is
// 1536 + code in f16, 1664 over its integer. The sum is exact.
template <uint32_t I>
__device__ __forceinline__ uint32_t pd_b8_pair(uint32_t w, uint32_t step, uint32_t offset) {
    const uint32_t v = __byte_perm(w, 0x66u, 0x4040u | I | (I + 1u) << 8);
    const __half2 x =
        __hfma2(*reinterpret_cast<const __half2*>(&v), *reinterpret_cast<const __half2*>(&step),
                *reinterpret_cast<const __half2*>(&offset));
    return *reinterpret_cast<const uint32_t*>(&x);
}
#endif
