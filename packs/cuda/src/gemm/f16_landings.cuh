// The f16 ring's fused landings as entry points: the tower FFN's seams (834,
// 835), the ring-only f32 entry (894), the 3x3 convolutions (775, 785), the
// q|k|v splits with their ropes (776, 1099) and the activation landings (671,
// 672, 826, 895). Split out of f16_dense.cuh, whose kernel and elections
// these launch - included right after it.

// ---- the tower FFN's seams in the GEMMs that feed them (834, 835) ----------
// The qwen-family and PaddleOCR-VL towers ran each FFN up as pd_f16_gemm ->
// pd_gelu_bias_f16 and each wo / down as pd_f16_gemm -> pd_add_bias_res: an
// f32 plane written by the GEMM and read straight back by an elementwise pass
// (a 1440x2048 page: 189 MB a layer for the up plane alone). Folded into the
// landing those planes never exist - the same accumulator, the same f32 ops
// in the same order, one round.
//
// Bit identity holds where the fused landing runs the tile pd_f16_gemm would
// have run, unsplit: the mma rings above. pd_f16_gemm takes other arms at
// some shapes - the GEMV band (decode rows), the K-split partials (small
// grids), the per-element wmma stage (ragged K), the tcgen05 routes (cc
// 10.0) - and there the entries below run the two passes through the
// caller's f32 scratch plane instead, so every shape lands the unfused bits.
// On B200 pd_f16_gemm runs a prefill-width tower plane (batch >= 256) on the
// tcgen05 ::2 arms - tc5p where in_dim % 64 == 0, else tc5d - and those carry
// the two landings as well (unsplit only), so the fused entries below take
// the same arm the plain GEMM would. 0 = landed; nonzero = run the unfused pair.
#if defined(PD_TC5_HOST) && (!defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900))
template <uint32_t EPI>
static int pd_f16_tower_tc5(const __half* w, const __half* x, void* y, const float* bias,
                            unsigned in_dim, unsigned out_dim, unsigned batch, cudaStream_t st) {
    if (batch < 256u || (in_dim & 7u) != 0u || pd_f16_wmma_forced() || !pd_f16_tc5_on() ||
        !pd_f16_ks_gate.load(std::memory_order_relaxed))
        return (int)cudaErrorNotSupported;
    static const bool off = std::getenv("PADDOCK_NO_F16TC5_TOWER") != nullptr;   // kill
    if (off) return (int)cudaErrorNotSupported;
    if (in_dim % 64u == 0u)
        return pd_f16_gemm_tc5p_elect<EPI>(w, x, y, 0.0f, in_dim, out_dim, batch, st, bias);
    if (EPI == PD_F16_EPI_BIAS_RES)
        return pd_f16_gemm_tc5d_launch<4u, PD_F16_EPI_BIAS_RES>(w, x, (float*)y, 0.0f, in_dim,
                                                                out_dim, batch, st, bias);
    return (int)cudaErrorNotSupported;
}
#endif

static bool pd_f16_tower_fusable(unsigned in_dim, unsigned out_dim, unsigned batch) {
    if ((in_dim & 7u) != 0u || pd_f16_wmma_forced()) return false;
#if defined(PD_TC5_HOST) && (!defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900))
    if (pd_f16_tc5_on()) return false;
#endif
    if (batch <= 8u) return false;  // the GEMV band lives here
    if (!pd_f16_mma_wide_tile(out_dim, batch)) {
        const uint32_t blocks2d = ((out_dim + 63u) / 64u) * ((batch + 63u) / 64u);
        if (pd_f16ks_nz(blocks2d, in_dim, out_dim, batch) >= 2u) return false;
    }
    return true;
}

// 834: the tower FFN up - y16 [batch][out_dim] halves = f16(gelu(W x + bias))
// in pd_gelu_bias_f16's form (GELU_TANHF). scratch is an f32 [batch][out_dim]
// plane, used only where the landing is not fusable (see above). bias [out_dim].
PD_EXPORT int pd_f16_gemm_h_gelu_tanhf(const void* w, const void* x, void* y16, const void* bias,
                                        void* scratch, unsigned int in_dim, unsigned int out_dim,
                                        unsigned int batch, void* stream) {
    if (out_dim == 0u || batch == 0u) return 0;
    if (bias == nullptr) return (int)cudaErrorInvalidValue;
#if defined(PD_TC5_HOST) && (!defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900))
    if (pd_f16_tower_tc5<PD_F16_EPI_GELU_TANHF>((const __half*)w, (const __half*)x, y16,
                                                (const float*)bias, in_dim, out_dim, batch,
                                                (cudaStream_t)stream) == 0)
        return 0;
#endif
    if (pd_f16_tower_fusable(in_dim, out_dim, batch))
        return pd_f16_gemm_h_route<PD_F16_EPI_GELU_TANHF>(w, x, y16, (const float*)bias, in_dim,
                                                          out_dim, batch, stream);
    if (scratch == nullptr) return (int)cudaErrorInvalidValue;
    const int r = pd_f16_gemm(w, x, scratch, 0.0f, in_dim, out_dim, batch, stream);
    if (r != 0) return r;
    return pd_gelu_bias_f16(scratch, bias, y16, batch, out_dim, stream);
}

// 835: a projection onto the f32 residual stream - y [batch][out_dim] f32 +=
// (W x + bias), pd_add_bias_res's order (BIAS_RES). scratch as 834's.
PD_EXPORT int pd_f16_gemm_bias_res(const void* w, const void* x, void* y, const void* bias,
                                   void* scratch, unsigned int in_dim, unsigned int out_dim,
                                   unsigned int batch, void* stream) {
    if (out_dim == 0u || batch == 0u) return 0;
    if (bias == nullptr) return (int)cudaErrorInvalidValue;
    const __half* W = (const __half*)w;
    const __half* X = (const __half*)x;
    float* Y = (float*)y;
    const float* B = (const float*)bias;
    cudaStream_t st = (cudaStream_t)stream;
#if defined(PD_TC5_HOST) && (!defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900))
    if (pd_f16_tower_tc5<PD_F16_EPI_BIAS_RES>(W, X, Y, B, in_dim, out_dim, batch, st) == 0)
        return 0;
#endif
    if (pd_f16_tower_fusable(in_dim, out_dim, batch)) {
        // pd_f16_gemm_mma_launch's election, arm for arm
        if (!pd_f16_mma_wide_tile(out_dim, batch))
            return pd_f16_mma_cfg<64u, 64u, 8u, 3u, 32u, 2u, 2u, false, PD_F16_EPI_BIAS_RES>(
                W, X, Y, 0.0f, in_dim, out_dim, batch, st, B);
        if (pd_f16_mma_blocked_elect(out_dim, batch))
            return pd_f16_mma_blocked<false, PD_F16_EPI_BIAS_RES>(W, X, Y, 0.0f, in_dim, out_dim,
                                                                  batch, st, B);
        if (pd_f16_mma_ring2_elect(out_dim, batch))
            return pd_f16_mma_cfg<128u, 128u, 8u, 2u, 32u, 4u, 4u, true, PD_F16_EPI_BIAS_RES>(
                W, X, Y, 0.0f, in_dim, out_dim, batch, st, B);
        return pd_f16_mma_cfg<128u, 128u, 8u, 3u, 32u, 4u, 4u, false, PD_F16_EPI_BIAS_RES>(
            W, X, Y, 0.0f, in_dim, out_dim, batch, st, B);
    }
    if (scratch == nullptr) return (int)cudaErrorInvalidValue;
    const int r = pd_f16_gemm(w, x, scratch, 0.0f, in_dim, out_dim, batch, stream);
    if (r != 0) return r;
    return pd_add_bias_res(y, scratch, bias, batch, out_dim, stream);
}

// 894: the f32-landing GEMM on the mma rings only - never the GEMV band and
// never the K-split - so a row's bits do not move with the row count of the
// call it rides in. Every unsplit ring walks one output's K in the same order:
// the rows-invariance probe (GB10 2026-10-22) found the 64x64,
// 128x128, ring2 and blocked rings bit-identical to each other at every row
// count from 1 to 4096, while the elected pd_f16_gemm moved rows at <= 8 (the
// GEMV band) and up to 64 (the K-split). A batch-invariant prefill (a prompt
// row's projection the same whether its chunk is 3 rows or 3000, alone or
// beside another request's rows) takes this entry; the ring election stays
// by shape, the class does not. epi 0 = y = W x, 1 = y += W x + bias
// (pd_add_bias_res's order). in_dim % 8 == 0; portable rings only (no
// tcgen05 arm), so the same bits on every die it runs on.
// BF: the same rings on bf16 operands (pd_f16_mma<true>); qv carries the
// scaled landing's factor (EPI_SCALE).
template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT, uint32_t RG,
          uint32_t CG, bool SWZ, uint32_t EPI, bool BF = false>
static int pd_f16_ring_go(const __half* w, const __half* x, float* y, unsigned in_dim,
                          unsigned out_dim, unsigned batch, cudaStream_t st, const float* bias,
                          PdF16Qkv qv = {nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u,
                                         1.0f, nullptr, nullptr, 0u, 1.0f}) {
    constexpr uint32_t KPAD = SWZ ? KT : KT + 8u;
    constexpr unsigned smem = 2u * ST * (BM + BN) * KPAD;  // bytes
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(
                pd_f16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, false, EPI, SWZ, false,
                                       false, 0u, BF>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    dim3 grid((out_dim + BM - 1u) / BM, (batch + BN - 1u) / BN);
    pd_f16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, false, EPI, SWZ, false, false, 0u,
                           BF>
            <<<grid, NW * 32u, smem, st>>>(w, x, y, 0.0f, in_dim, out_dim, batch, nullptr, 0u,
                                           0u, 0u, 1u, bias, PdF16Conv3{0u, 0u, 0u, 0u, 1u}, qv);
    return (int)cudaGetLastError();
}

template <uint32_t EPI, bool BF = false>
static int pd_f16_gemm_ring_route(const __half* w, const __half* x, float* y, const float* bias,
                                  unsigned in_dim, unsigned out_dim, unsigned batch,
                                  cudaStream_t st,
                                  PdF16Qkv qv = {nullptr, nullptr, nullptr, nullptr, nullptr, 0u,
                                                 0u, 1.0f, nullptr, nullptr, 0u, 1.0f}) {
    if (!pd_f16_mma_wide_tile(out_dim, batch))
        return pd_f16_ring_go<64u, 64u, 8u, 3u, 32u, 2u, 2u, false, EPI, BF>(
                w, x, y, in_dim, out_dim, batch, st, bias, qv);
    if (pd_f16_mma_blocked_elect(out_dim, batch))
        return pd_f16_mma_blocked<false, EPI, false, BF>(w, x, y, 0.0f, in_dim, out_dim, batch,
                                                         st, bias, PdF16Conv3{0u, 0u, 0u, 0u, 1u},
                                                         qv);
    if (pd_f16_mma_ring2_elect(out_dim, batch))
        return pd_f16_ring_go<128u, 128u, 8u, 2u, 32u, 4u, 4u, true, EPI, BF>(
                w, x, y, in_dim, out_dim, batch, st, bias, qv);
    return pd_f16_ring_go<128u, 128u, 8u, 3u, 32u, 4u, 4u, false, EPI, BF>(
            w, x, y, in_dim, out_dim, batch, st, bias, qv);
}

PD_EXPORT int pd_f16_gemm_ring(const void* w, const void* x, void* y, const void* bias,
                               unsigned int in_dim, unsigned int out_dim, unsigned int batch,
                               unsigned int epi, void* stream) {
    if (out_dim == 0u || batch == 0u) return 0;
    if ((in_dim & 7u) != 0u || epi > 1u || (epi == 1u && bias == nullptr))
        return (int)cudaErrorInvalidValue;
    const __half* W = (const __half*)w;
    const __half* X = (const __half*)x;
    float* Y = (float*)y;
    const cudaStream_t st = (cudaStream_t)stream;
    if (epi == 1u)
        return pd_f16_gemm_ring_route<PD_F16_EPI_BIAS_RES>(W, X, Y, (const float*)bias, in_dim,
                                                           out_dim, batch, st);
    return pd_f16_gemm_ring_route<PD_F16_EPI_NONE>(W, X, Y, nullptr, in_dim, out_dim, batch, st);
}

// 775: a 3x3 / stride 1 / pad 1 convolution as one GEMM with the im2row
// gathered in the stage (CONV3 above): src is [chips][src_chip_rows][C]
// halves (rows >= H*W), w is [out_dim][9 C] tap-major (pd_dp_im2row3's
// layout), y is [chips * H * W][out_dim] f32, bias [out_dim] f32 optional
// (the bias_add pass, folded). The ring is the cc 8.6 blocked election
// (three swizzled stages, one barrier a K-step) at every grid size and on
// every die - the same tile and k order as im2row + pd_f16_gemm there, so
// the landing is bit-identical on cc 8.6; the engine elects it only where it
// was measured. C % 8 == 0.
PD_EXPORT int pd_f16_conv3_gemm(const void* w, const void* src, void* y, const void* bias,
                                uint32_t chips, uint32_t H, uint32_t W, uint32_t C,
                                uint32_t out_dim, uint32_t src_chip_rows, void* stream) {
    if (chips == 0u || H == 0u || W == 0u || out_dim == 0u) return 0;
    if (C == 0u || (C & 7u) != 0u || src_chip_rows < H * W) return (int)cudaErrorInvalidValue;
    const uint64_t n = (uint64_t)chips * H * W;
    if (n > 0xffffffffull || 9ull * C > 0xffffffffull) return (int)cudaErrorInvalidValue;
    const PdF16Conv3 cv = {H, W, C, src_chip_rows, 1u};
    if (bias != nullptr)
        return pd_f16_mma_blocked<false, PD_F16_EPI_BIAS, true>(
            (const __half*)w, (const __half*)src, y, 0.0f, 9u * C, out_dim, (unsigned)n,
            (cudaStream_t)stream, (const float*)bias, cv);
    return pd_f16_mma_blocked<false, PD_F16_EPI_NONE, true>(
        (const __half*)w, (const __half*)src, y, 0.0f, 9u * C, out_dim, (unsigned)n,
        (cudaStream_t)stream, nullptr, cv);
}

// 785: slot 775 at stride 2, Conv2d(k3, s2, p1) - SAM 3's memory-encoder
// downsampler. H x W is the OUTPUT grid; src is [chips][src_chip_rows][C]
// halves of a 2H x 2W image (src_chip_rows >= 4 H W), output pixel (y, x)
// reads source (2y + ky - 1, 2x + kx - 1). w [out_dim][9 C] tap-major, y
// [chips * H * W][out_dim] f32, bias [out_dim] f32 optional. Same ring and k
// order as 775. C % 8 == 0.
PD_EXPORT int pd_f16_conv3s2_gemm(const void* w, const void* src, void* y, const void* bias,
                                  uint32_t chips, uint32_t H, uint32_t W, uint32_t C,
                                  uint32_t out_dim, uint32_t src_chip_rows, void* stream) {
    if (chips == 0u || H == 0u || W == 0u || out_dim == 0u) return 0;
    if (C == 0u || (C & 7u) != 0u || (uint64_t)src_chip_rows < 4ull * H * W)
        return (int)cudaErrorInvalidValue;
    const uint64_t n = (uint64_t)chips * H * W;
    if (n > 0xffffffffull || 9ull * C > 0xffffffffull || 2ull * W > 0x7fffffffull ||
        2ull * H > 0x7fffffffull)
        return (int)cudaErrorInvalidValue;
    const PdF16Conv3 cv = {H, W, C, src_chip_rows, 2u};
    if (bias != nullptr)
        return pd_f16_mma_blocked<false, PD_F16_EPI_BIAS, true>(
            (const __half*)w, (const __half*)src, y, 0.0f, 9u * C, out_dim, (unsigned)n,
            (cudaStream_t)stream, (const float*)bias, cv);
    return pd_f16_mma_blocked<false, PD_F16_EPI_NONE, true>(
        (const __half*)w, (const __half*)src, y, 0.0f, 9u * C, out_dim, (unsigned)n,
        (cudaStream_t)stream, nullptr, cv);
}

// 776: the q|k|v projection landed as the three planes pd_vision_attn_h eats
// (EPI_QKV above): w [3 d][in_dim] rows q | k | v, x [batch][in_dim], q / k / v
// [batch][d] halves, bias [3 d] f32 (all three), cs / sn [chip_rows][hd / 2]
// f32 rope tables (row = token % chip_rows; both null = no rope), q scaled
// by qscale after its rotation. hd 64 and d % 128 == 0 only - a warp's 64
// rows are one head. The blocked ring at every grid size, like slot 775.
PD_EXPORT int pd_f16_gemm_qkv_rope(const void* w, const void* x, void* q, void* k, void* v,
                                   const void* bias, const void* cs, const void* sn,
                                   uint32_t in_dim, uint32_t d, uint32_t hd, uint32_t batch,
                                   uint32_t chip_rows, float qscale, void* stream) {
    if (batch == 0u || d == 0u) return 0;
    if (hd != 64u || d % 128u != 0u || (in_dim & 7u) != 0u || bias == nullptr ||
        chip_rows == 0u || ((cs == nullptr) != (sn == nullptr)))
        return (int)cudaErrorInvalidValue;
    const PdF16Qkv qv = {(__half*)q, (__half*)k, (__half*)v, (const float*)cs,
                         (const float*)sn, chip_rows, d, qscale};
    return pd_f16_mma_blocked<true, PD_F16_EPI_QKV>(
        (const __half*)w, (const __half*)x, q, 0.0f, in_dim, 3u * d, batch, (cudaStream_t)stream,
        (const float*)bias, PdF16Conv3{0u, 0u, 0u, 0u, 1u}, qv);
}

// 1099: Muse Glimmer's tower q|k|v projection landed as the three planes
// pd_vision_attn_h eats (EPI_QKV2D above): w [3 d][in_dim] rows q | k | v,
// x [batch][in_dim], q / k / v [batch][d] halves, bias [3 d] f32, pos_x /
// pos_y [batch] u32 positions, the NORM-pair 2D rope at theta step ts, q
// scaled by qscale after its rotation - pd_rope2d_qkv_h's bits. d % 128 == 0
// (a 128-row tile in one plane), hd % 4 == 0, d % hd == 0.
PD_EXPORT int pd_f16_gemm_qkv_rope2d(const void* w, const void* x, void* q, void* k, void* v,
                                     const void* bias, const void* pos_x, const void* pos_y,
                                     uint32_t in_dim, uint32_t d, uint32_t hd, uint32_t batch,
                                     float ts, float qscale, void* stream) {
    if (batch == 0u || d == 0u) return 0;
    if (d % 128u != 0u || hd == 0u || hd % 4u != 0u || d % hd != 0u || (in_dim & 7u) != 0u ||
        bias == nullptr || pos_x == nullptr || pos_y == nullptr)
        return (int)cudaErrorInvalidValue;
    const PdF16Qkv qv = {(__half*)q, (__half*)k, (__half*)v, nullptr, nullptr, 0u, d, qscale,
                         (const uint32_t*)pos_x, (const uint32_t*)pos_y, hd, ts};
    return pd_f16_mma_blocked<true, PD_F16_EPI_QKV2D>(
        (const __half*)w, (const __half*)x, q, 0.0f, in_dim, 3u * d, batch, (cudaStream_t)stream,
        (const float*)bias, PdF16Conv3{0u, 0u, 0u, 0u, 1u}, qv);
}

// 1103: the 2D rope's sin / cos table EPI_QKV2DT reads: entry p * (hd / 4) +
// i of tab [n_pos][hd / 4] float2 holds {sinf, cosf} of theta = p times ts,
// i times, serially - pd_rope2d_qkv_h's theta for a token at position p and
// pair i of either half, spelled the same way, so a landing that reads it
// rotates by the numbers it would have formed. Built once a tower pass (the
// positions are the same every layer). One thread an entry.
__global__ void pd_rope2d_table_kernel(float2* __restrict__ tab, uint32_t n_pos,
                                       uint32_t quarter, float ts) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_pos * quarter) return;
    const uint32_t i = gid % quarter;
    float theta = (float)(gid / quarter);
    for (uint32_t s = 0; s < i; ++s) theta *= ts;  // ts^i, serial order
    float sn = sinf(theta), cs = cosf(theta);
    tab[gid] = make_float2(sn, cs);
}

PD_EXPORT int pd_rope2d_table(void* tab, uint32_t n_pos, uint32_t hd, float ts, void* stream) {
    if (hd == 0u || hd % 4u != 0u) return (int)cudaErrorInvalidValue;
    const uint32_t total = n_pos * (hd / 4u);
    if (total == 0u) return 0;
    pd_rope2d_table_kernel<<<(total + 255u) / 256u, 256u, 0, (cudaStream_t)stream>>>(
        (float2*)tab, n_pos, hd / 4u, ts);
    return (int)cudaGetLastError();
}

// 1104: slot 1099 with the rotation's sin / cos read from pd_rope2d_table's
// tab [n_pos][hd / 4] (built at the same ts) - the same bits without the
// per-element theta and trig. Every pos_x / pos_y < n_pos.
PD_EXPORT int pd_f16_gemm_qkv_rope2d_t(const void* w, const void* x, void* q, void* k, void* v,
                                       const void* bias, const void* pos_x, const void* pos_y,
                                       const void* tab, uint32_t n_pos, uint32_t in_dim,
                                       uint32_t d, uint32_t hd, uint32_t batch, float qscale,
                                       void* stream) {
    if (batch == 0u || d == 0u) return 0;
    if (d % 128u != 0u || hd == 0u || hd % 4u != 0u || d % hd != 0u || (in_dim & 7u) != 0u ||
        bias == nullptr || pos_x == nullptr || pos_y == nullptr || tab == nullptr || n_pos == 0u)
        return (int)cudaErrorInvalidValue;
    const PdF16Qkv qv = {(__half*)q, (__half*)k, (__half*)v, (const float*)tab, nullptr, n_pos,
                         d, qscale, (const uint32_t*)pos_x, (const uint32_t*)pos_y, hd, 1.0f};
    return pd_f16_mma_blocked<true, PD_F16_EPI_QKV2DT>(
        (const __half*)w, (const __half*)x, q, 0.0f, in_dim, 3u * d, batch, (cudaStream_t)stream,
        (const float*)bias, PdF16Conv3{0u, 0u, 0u, 0u, 1u}, qv);
}

// 671: the landing with bias (optional - null is none) + ReLU in the epilogue:
// y = f16(max(acc + bias[m], 0)). Same election and K order as 618.
PD_EXPORT int pd_f16_gemm_h_relu(const void* w, const void* x, void* y, const void* bias,
                                  unsigned int in_dim, unsigned int out_dim,
                                  unsigned int batch, void* stream) {
    return pd_f16_gemm_h_route<PD_F16_EPI_RELU>(w, x, y, (const float*)bias, in_dim, out_dim, batch, stream);
}

// 672: the GEGLU landing - y is [batch][out_dim / 2] halves, gelu(input) *
// gate per feature, off a weight re-laid in 16-row blocks (see the epilogue
// note). out_dim must be a multiple of 16.
PD_EXPORT int pd_f16_gemm_h_geglu(const void* w, const void* x, void* y,
                                   unsigned int in_dim, unsigned int out_dim,
                                   unsigned int batch, void* stream) {
    if ((out_dim & 15u) != 0u) return (int)cudaErrorInvalidValue;
    return pd_f16_gemm_h_route<PD_F16_EPI_GEGLU>(w, x, y, nullptr, in_dim, out_dim, batch, stream);
}

// 826: Gemma 4's vision GEGLU landing - y is [batch][out_dim / 2] halves,
// gelu_tanh(gate) * up per feature (pd_geglu_kernel's form) off a weight
// re-laid in 16-row blocks, gate rows first. out_dim a multiple of 16.
PD_EXPORT int pd_f16_gemm_h_geglu_g4(const void* w, const void* x, void* y,
                                      unsigned int in_dim, unsigned int out_dim,
                                      unsigned int batch, void* stream) {
    if ((out_dim & 15u) != 0u) return (int)cudaErrorInvalidValue;
    return pd_f16_gemm_h_route<PD_F16_EPI_GEGLU_G4>(w, x, y, nullptr, in_dim, out_dim, batch, stream);
}

// 895: the gated-SiLU landing - y is [batch][out_dim / 2] halves, silu(gate) *
// up per feature off a weight re-laid in 16-row blocks, gate rows first (826's
// layout). out_dim a multiple of 16. The route is 618's - the mma rings only,
// never the GEMV band or the K-split - so a row's bits do not depend on the
// call's row count.
PD_EXPORT int pd_f16_gemm_h_swiglu(const void* w, const void* x, void* y,
                                    unsigned int in_dim, unsigned int out_dim,
                                    unsigned int batch, void* stream) {
    if ((out_dim & 15u) != 0u) return (int)cudaErrorInvalidValue;
    return pd_f16_gemm_h_route<PD_F16_EPI_SWIGLU>(w, x, y, nullptr, in_dim, out_dim, batch, stream);
}

// 1 when the f16 landing is this device's elected wide-batch route, 0 when the
// f32 entry owns an arm the landing has no twin of. That is cc 10.0 today: the
// tcgen05 arms there run 2-4x the mma ring, so a tower keeps pd_f16_gemm and
// pays a convert instead. The engine asks once, at load.
PD_EXPORT int pd_f16_gemm_h_elected(void) {
#if defined(PD_TC5_HOST) && (!defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900))
    return pd_f16_tc5_on() ? 0 : 1;
#else
    return 1;
#endif
}
