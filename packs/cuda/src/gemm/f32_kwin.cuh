// One f32 association for a projection at every row count (slot 1090).
//
// pd_matvec_f32_batch elects its arm by the batch: the block-reduce body
// below 16 rows, the lane-strided tile from 16, a K-split whose window count
// comes from the batch from 256 rows (skinny outs) and the ascending tiled
// GEMM from 384 - four associations of the same dot, so a row's bits depend
// on how many rows walk beside it. A prompt walk that packs prompts must not
// read that (a last-ulp change crosses a bf16 operand rounding downstream and
// compounds through depth into the logits).
//
// The canonical order here: K in PD_F32_KWIN-wide windows, each window an
// ascending f32 FMA chain from zero, the window sums added in ascending
// order starting from the first. Two forms compute exactly that:
//   - windows across grid z (slot 1090's narrow form): the K-split kernel
//     with the window width fixed, then the ascending combine - every block
//     busy at a few rows;
//   - windows inside the tiled GEMM (the wide form): the block walks K, adds
//     each finished window into its running sum - no partial plane at
//     prefill widths.
// The launcher picks a form and a tile by grid fill only: ownership moves,
// the association does not, so every choice is bit-identical.
#define PD_F32_KWIN 256u

template <uint32_t MT, uint32_t NT>
__global__ void __launch_bounds__(256)
pd_gemm_f32_ntw_kernel(const float* __restrict__ w, const float* __restrict__ x,
                       float* __restrict__ out, uint32_t in_dim,
                       uint32_t out_dim, uint32_t batch) {
    constexpr uint32_t BM = 16u * MT, BN = 16u * NT, BK = PD_RGEMM_BK;
    static_assert(PD_F32_KWIN % PD_RGEMM_BK == 0u, "a window is whole K tiles");
    __shared__ float xs[BK][BM + 4];
    __shared__ float ws[BK][BN + 4];
    const uint32_t m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t tm = tid >> 4, tn = tid & 15u;
    float acc[MT][NT] = {};
    float tot[MT][NT];
    for (uint32_t k0 = 0; k0 < in_dim; k0 += BK) {
        #pragma unroll
        for (uint32_t l = 0; l < BM * (BK / 4u) / 256u; ++l) {
            const uint32_t idx = tid + l * 256u;
            const uint32_t r = idx / (BK / 4u), k4 = (idx % (BK / 4u)) * 4u;
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + r < batch)
                xv = *reinterpret_cast<const float4*>(
                    x + (size_t)(m0 + r) * in_dim + k0 + k4);
            xs[k4 + 0][r] = xv.x; xs[k4 + 1][r] = xv.y;
            xs[k4 + 2][r] = xv.z; xs[k4 + 3][r] = xv.w;
        }
        #pragma unroll
        for (uint32_t l = 0; l < BN * (BK / 4u) / 256u; ++l) {
            const uint32_t idx = tid + l * 256u;
            const uint32_t r = idx / (BK / 4u), k4 = (idx % (BK / 4u)) * 4u;
            const float4 wv = *reinterpret_cast<const float4*>(
                w + (size_t)(n0 + r) * in_dim + k0 + k4);
            ws[k4 + 0][r] = wv.x; ws[k4 + 1][r] = wv.y;
            ws[k4 + 2][r] = wv.z; ws[k4 + 3][r] = wv.w;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t kk = 0; kk < BK; ++kk) {
            float xr[MT], wr[NT];
            #pragma unroll
            for (uint32_t i = 0; i < MT; ++i) xr[i] = xs[kk][tm * MT + i];
            #pragma unroll
            for (uint32_t j = 0; j < NT; ++j) wr[j] = ws[kk][tn * NT + j];
            #pragma unroll
            for (uint32_t i = 0; i < MT; ++i)
                #pragma unroll
                for (uint32_t j = 0; j < NT; ++j)
                    acc[i][j] = fmaf(xr[i], wr[j], acc[i][j]);
        }
        __syncthreads();
        // a window ends: its chain joins the running sum the way the narrow
        // form's combine adds it (the first window IS the sum so far)
        if ((k0 + BK) % PD_F32_KWIN == 0u || k0 + BK >= in_dim) {
            const bool first = k0 + BK <= PD_F32_KWIN;
            #pragma unroll
            for (uint32_t i = 0; i < MT; ++i)
                #pragma unroll
                for (uint32_t j = 0; j < NT; ++j) {
                    tot[i][j] = first ? acc[i][j] : __fadd_rn(tot[i][j], acc[i][j]);
                    acc[i][j] = 0.0f;
                }
        }
    }
    #pragma unroll
    for (uint32_t i = 0; i < MT; ++i) {
        const uint32_t m = m0 + tm * MT + i;
        if (m < batch) {
            #pragma unroll
            for (uint32_t j = 0; j < NT; ++j)
                out[(size_t)m * out_dim + n0 + tn * NT + j] = tot[i][j];
        }
    }
}

// The narrow form's combine: the window partials of each output added in
// ascending window order, the first as the start (the wide form's order).
__global__ void pd_f32_kwin_comb_kernel(const float* __restrict__ part,
                                        float* __restrict__ y, uint32_t n,
                                        uint32_t s_count) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    float acc = part[i];
    for (uint32_t s = 1; s < s_count; ++s) acc = __fadd_rn(acc, part[(size_t)s * n + i]);
    y[i] = acc;
}

PD_EXPORT
int pd_matvec_f32_kwin(const void* w, const void* x, void* out, uint32_t in_dim,
                       uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    if ((out_dim % 32u) != 0u || in_dim == 0u || (in_dim % PD_F32_KWIN) != 0u) return -1;
    const cudaStream_t st = (cudaStream_t)stream;
    PD_DEV_STATIC(int, nsm, 0);
    if (nsm == 0) {
        int d = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, d);
        if (nsm <= 0) nsm = 148;
    }
    const uint32_t S = in_dim / PD_F32_KWIN;
    const uint32_t b22 = ((batch + 31u) / 32u) * (out_dim / 32u);
    // narrow: the windows across grid z, each block one window of a 64 x 32
    // tile, then the ascending combine. Without a partial plane (none could
    // be grown: mid-capture, the stream table full, no memory) the wide form
    // below runs instead - the same windows, so the same bits, on a grid that
    // fills the die less.
    const size_t need = (size_t)S * batch * out_dim * 4u;
    size_t cap = 0;
    float* part = (S > 1u && b22 < 2u * (uint32_t)nsm) ? pd_part_scratch(st, need, &cap) : nullptr;
    if (part && need <= cap) {
        const dim3 g((batch + 63u) / 64u, out_dim / 32u, S);
        pd_gemm_f32_nt_ks_kernel<4u, 2u><<<g, 256, 0, st>>>(
            (const float*)w, (const float*)x, part, in_dim, out_dim, batch, PD_F32_KWIN);
        const uint32_t n = batch * out_dim;
        pd_f32_kwin_comb_kernel<<<(n + 255u) / 256u, 256u, 0, st>>>(part, (float*)out, n, S);
        return pd_launch_status();
    }
    // wide: one pass, the tile by grid fill (the router arm's ladder)
    const uint32_t b88 = ((batch + 127u) / 128u) * (out_dim / 128u);
    const uint32_t b44 = ((batch + 63u) / 64u) * (out_dim / 64u);
    if ((out_dim % 128u) == 0u && b88 >= 2u * (uint32_t)nsm) {
        dim3 grid((batch + 127u) / 128u, out_dim / 128u);
        pd_gemm_f32_ntw_kernel<8u, 8u><<<grid, 256, 0, st>>>(
            (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
    } else if ((out_dim % 64u) == 0u && b44 >= 160u) {
        dim3 grid((batch + 63u) / 64u, out_dim / 64u);
        pd_gemm_f32_ntw_kernel<4u, 4u><<<grid, 256, 0, st>>>(
            (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
    } else if ((out_dim % 64u) == 0u && ((batch + 31u) / 32u) * (out_dim / 64u) >= 160u) {
        dim3 grid((batch + 31u) / 32u, out_dim / 64u);
        pd_gemm_f32_ntw_kernel<2u, 4u><<<grid, 256, 0, st>>>(
            (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
    } else {
        dim3 grid((batch + 31u) / 32u, out_dim / 32u);
        pd_gemm_f32_ntw_kernel<2u, 2u><<<grid, 256, 0, st>>>(
            (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
    }
    return pd_launch_status();
}
