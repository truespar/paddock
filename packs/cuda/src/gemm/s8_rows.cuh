// gemm/s8_rows.cuh - a prompt walk's rows, and the dense planes that read them,
// in s8 (slots 1243 - 1244): the format of gemm/pf_tile.cuh's products.
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include before gemm/pf_tile.cuh and whatever lands such rows itself.
//
// A plane's output row lies over the one scale that brings its largest weight
// to 127. A walk's row does so over a power of two for each stretch of its
// columns, 128 or 256 of them: the least that holds the stretch's largest
// value, but none further under the row's top than its sums have room for. The
// top is the largest stretch's own power, or a bound a producer knows ahead of
// its rows.

struct PdS8 {
    static constexpr uint32_t MAX_IN = 4096u;
    // the columns of a stretch: a head of what the output projections read; the
    // block input is of one size
    static __host__ __device__ constexpr uint32_t seg(uint32_t in) {
        return in == 2048u ? 256u : 128u;
    }
    // how far a stretch's unit may lie under the top, in powers of two: a sum
    // over `in` columns of 127 x 127 stays within 31 bits in any of the row's
    // units
    static __host__ __device__ constexpr int32_t room(uint32_t in) { return in <= 2048u ? 6 : 5; }
    static constexpr int32_t OWN = 1000;  // no top is known ahead: a row's largest stretch gives it
    // every unit of a row that holds a value which is no number: in 8 bits it is
    // the power of two of an infinity, so no product over the row is one either
    static constexpr int32_t NONE = 128;
    // the units of a walk: [in / seg][rows to a whole 16]
    static __host__ __device__ constexpr uint32_t stride(uint32_t rows) {
        return (rows + 15u) & ~15u;
    }
};

// The largest |half| of eight columns by its bits, two at a time, in the high
// half of a word
__device__ __forceinline__ uint32_t pd_s8_top(uint4 v) {
    const uint32_t a = max(max(v.x << 16 & 0x7fff0000u, v.x & 0x7fff0000u),
                           max(v.y << 16 & 0x7fff0000u, v.y & 0x7fff0000u));
    return max(a, max(max(v.z << 16 & 0x7fff0000u, v.z & 0x7fff0000u),
                      max(v.w << 16 & 0x7fff0000u, v.w & 0x7fff0000u)));
}
__device__ __forceinline__ float pd_s8_high(uint32_t top) {
    const unsigned short bits = (unsigned short)(top >> 16);
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}
// The least power of two over which a magnitude m is at most 127, NONE for one
// that is no number
__device__ __forceinline__ int32_t pd_s8_unit(float m) {
    const uint32_t b = __float_as_uint(m * (1.0f / 127.0f));
    const int32_t e = (int32_t)(b >> 23) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return b == 0u ? -126 : min(e, PdS8::NONE);
}
__device__ __forceinline__ float pd_s8_pow2(int32_t e) {
    return __uint_as_float((uint32_t)(127 + e) << 23);
}
__device__ __forceinline__ uint32_t pd_s8_code(float v) {
    return (uint32_t)min(max(__float2int_rn(v), -127), 127) & 0xffu;
}
__device__ __forceinline__ uint2 pd_s8_codes(uint4 v, float inv) {
    auto two = [&](uint32_t h) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
        return pd_s8_code(f.x * inv) | pd_s8_code(f.y * inv) << 8;
    };
    return make_uint2(two(v.x) | two(v.y) << 16, two(v.z) | two(v.w) << 16);
}

// A row of halves in a warp's registers, 256 columns an entry: its codes to
// `y`, its units to xe[stretch * xn]. `in`: whole 256s.
template <uint32_t SEG, uint32_t TURNS>
__device__ __forceinline__ void pd_s8_put(const uint4 (&v)[TURNS], unsigned char* y,
                                          signed char* xe, uint32_t xn, uint32_t in, int32_t top) {
    constexpr uint32_t P = SEG / 8u;
    const uint32_t lane = threadIdx.x & 31u;
    int32_t unit[TURNS], most = -126;
    #pragma unroll
    for (uint32_t j = 0; j < TURNS; ++j) {
        uint32_t t = pd_s8_top(v[j]);
        #pragma unroll
        for (uint32_t o = P / 2u; o > 0u; o >>= 1) t = max(t, __shfl_xor_sync(0xffffffffu, t, o));
        unit[j] = pd_s8_unit(pd_s8_high(t));
        most = max(most, unit[j]);
    }
    #pragma unroll
    for (uint32_t o = 16u; o >= P; o >>= 1) most = max(most, __shfl_xor_sync(0xffffffffu, most, o));
    const int32_t least = most == PdS8::NONE
                              ? most
                              : max((top == PdS8::OWN ? most : top) - PdS8::room(in), -126);
    #pragma unroll
    for (uint32_t j = 0; j < TURNS; ++j) {
        if (j * 256u >= in) break;
        const int32_t u = max(unit[j], least);
        reinterpret_cast<uint2*>(y)[j * 32u + lane] = pd_s8_codes(v[j], pd_s8_pow2(-u));
        if (lane % P == 0u) xe[(size_t)(j * (256u / SEG) + lane / P) * xn] = (signed char)u;
    }
}
// ...a row in memory, MAX columns at most.
template <uint32_t SEG, uint32_t MAX>
__device__ __forceinline__ void pd_s8_row(const __half* x, unsigned char* y, signed char* xe,
                                          uint32_t xn, uint32_t in, int32_t top) {
    constexpr uint32_t TURNS = MAX / 256u;
    uint4 v[TURNS];
    #pragma unroll
    for (uint32_t j = 0; j < TURNS; ++j)
        v[j] = j * 256u < in ? reinterpret_cast<const uint4*>(x)[j * 32u + (threadIdx.x & 31u)]
                             : make_uint4(0u, 0u, 0u, 0u);
    pd_s8_put<SEG>(v, y, xe, xn, in, top);
}

template <uint32_t SEG, uint32_t MAX>
__global__ void __launch_bounds__(128)
    pd_f16_to_s8_rows_kernel(const __half* __restrict__ x, unsigned char* __restrict__ y,
                             signed char* __restrict__ xe, uint32_t in, uint32_t rows,
                             int32_t top) {
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (r < rows)
        pd_s8_row<SEG, MAX>(x + (size_t)r * in, y + (size_t)r * in, xe + r, PdS8::stride(rows), in,
                            top);
}
// A plane's output row over the scale that brings its largest to 127, a block a
// row.
__global__ void __launch_bounds__(128)
    pd_f16_to_s8_plane_kernel(const __half* __restrict__ w, unsigned char* __restrict__ y,
                              float* __restrict__ scale, uint32_t in) {
    const uint32_t tid = threadIdx.x;
    const uint4* const from = reinterpret_cast<const uint4*>(w + (size_t)blockIdx.x * in);
    uint2* const to = reinterpret_cast<uint2*>(y + (size_t)blockIdx.x * in);
    __shared__ float most[4], s;
    uint32_t top = 0u;
    for (uint32_t i = tid; i < in / 8u; i += 128u) top = max(top, pd_s8_top(from[i]));
    #pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) top = max(top, __shfl_xor_sync(0xffffffffu, top, o));
    if ((tid & 31u) == 0u) most[tid >> 5] = pd_s8_high(top);
    __syncthreads();
    if (tid == 0u) {
        const float m = fmaxf(fmaxf(most[0], most[1]), fmaxf(most[2], most[3]));
        s = m > 0.0f ? m / 127.0f : 1.0f;
        scale[blockIdx.x] = s;
    }
    __syncthreads();
    const float inv = 1.0f / s;
    for (uint32_t i = tid; i < in / 8u; i += 128u) to[i] = pd_s8_codes(from[i], inv);
}

// 1243: rows of halves as slot 1242 reads them: x8 [rows][in] and the units xe
// [in / seg][rows to a whole 16]. top: the exponent no value of any row passes
// 127 times of, or PdS8::OWN for each row's own. What is no number stays none:
// slot 1242 lands no number for such a row (PdS8::NONE).
PD_EXPORT int pd_f16_to_s8_rows(const void* x16, void* x8, void* xe, uint32_t in_dim, uint32_t rows,
                                int32_t top, void* stream) {
    if (in_dim == 0u || rows == 0u) return 0;
    if (in_dim % 256u != 0u || in_dim > PdS8::MAX_IN) return cudaErrorInvalidValue;
    const auto go = PdS8::seg(in_dim) == 256u ? pd_f16_to_s8_rows_kernel<256u, 2048u>
                    : in_dim <= 2048u         ? pd_f16_to_s8_rows_kernel<128u, 2048u>
                                              : pd_f16_to_s8_rows_kernel<128u, PdS8::MAX_IN>;
    go<<<(rows + 3u) / 4u, 128, 0, (cudaStream_t)stream>>>((const __half*)x16, (unsigned char*)x8,
                                                           (signed char*)xe, in_dim, rows, top);
    return pd_launch_status();
}

// 1244: a plane of halves as slot 1242 reads it: w8 [out][in] and its scales
// [out].
PD_EXPORT int pd_f16_to_s8_plane(const void* w16, void* w8, void* scale, uint32_t in_dim,
                                 uint32_t out_dim, void* stream) {
    if (in_dim == 0u || out_dim == 0u) return 0;
    if (in_dim % 8u != 0u) return cudaErrorInvalidValue;
    pd_f16_to_s8_plane_kernel<<<out_dim, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)w16, (unsigned char*)w8, (float*)scale, in_dim);
    return pd_launch_status();
}
