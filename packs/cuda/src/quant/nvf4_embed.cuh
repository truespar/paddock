// nvf4_embed.cuh - slot 1096: rows of a ModelOpt NVFP4 table (a 4-bit
// embedding - Muse Glimmer 1.5's `embed_tokens` is W4A16 NVFP4) gathered and
// decoded exactly: out[r][c] = e2m1(code) * (e4m3(block scale) * global) *
// mul. The product of an e2m1 value, an e4m3 scale and the f32 global is not
// a bf16 in general, so no narrower resident table serves the gather - the
// rows decode from the plane itself (codes two to a byte, the low nibble the
// even column; one e4m3 scale a 16-column block).

__device__ __forceinline__ float pd_nve_e2m1(uint32_t c) {
    const float m[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = m[c & 7u];
    return (c & 8u) ? -v : v;
}

__device__ __forceinline__ float pd_nve_e4m3(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return (float)v;
}

__global__ void __launch_bounds__(256) pd_nvf4_embed_gather_kernel(
        const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, float global,
        const uint32_t* ids, float* __restrict__ out, uint32_t embd, float mul) {
    PD_PDL_ARM();
    const uint32_t r = blockIdx.x;
    const uint32_t id = pd_pdl_after(ids)[r];
    const uint8_t* cr = codes + (size_t)id * (embd / 2u);
    const uint8_t* sr = scales + (size_t)id * (embd / 16u);
    float* o = out + (size_t)r * embd;
    for (uint32_t c = threadIdx.x * 2u; c < embd; c += blockDim.x * 2u) {
        const uint32_t b = cr[c >> 1];
        const float s = pd_nve_e4m3(sr[c >> 4]) * global;
        o[c] = pd_nve_e2m1(b & 15u) * s * mul;
        o[c + 1u] = pd_nve_e2m1(b >> 4) * s * mul;
    }
}

PD_EXPORT
int pd_nvf4_embed_gather(const void* codes, const void* scales, float global, const void* ids,
                         void* out, uint32_t embd, uint32_t n, float mul, void* stream) {
    if (n == 0) return 0;
    if (embd % 16u) return cudaErrorInvalidValue;
    pd_pdl_go(pd_nvf4_embed_gather_kernel, n, 256, 0u, (cudaStream_t)stream,
              (const uint8_t*)codes, (const uint8_t*)scales, global, (const uint32_t*)ids,
              (float*)out, embd, mul);
    return pd_launch_status();
}
