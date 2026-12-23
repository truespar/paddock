// bres_norm.cuh - the sandwich norms over a bf16 RESIDUAL stream (slot 1114).
// Textually-included segment of the single pack translation unit, after
// sandwich_norm.cuh (whose slot 1108 this is the bf16-stream twin of) and
// elementwise.cuh (pd_acc_of / pd_df, the norm widths).
//
// Class. The reference runs Muse Glimmer 1.5 in bf16 end to end: every
// projection lands as bf16, the residual stream is a bf16 tensor, the norms
// compute in f32 and land bf16. The engine kept an f32 residual and f32
// projections - more precise than the reference, and twice the bytes on every
// norm pass, which at prefill widths are pure DRAM (GB10, 2K-row ticks: the
// two sandwich passes a layer were 1.5 ms of ~14). This pass serves the bf16
// class over a bf16 residual:
//   A (proj set)  p = bf16(proj) - a projection that landed f32 is rounded on
//                 read, so the value is the one a bf16 landing writes;
//                 x = bf16((x + rmsnorm(p) * w_post) * s), f32 inside
//   B (w_pre set) the next norm of the STORED x - rmsnorm(x) * w_pre at its
//                 own eps - landed as any of: f32 xn, bf16 x16, the NVFP4
//                 codes of the W4A4 FFN input (slot 1108's section D)
// A without B is a layer's last post-norm; B without A is a walk's first
// norm. Any row count (one row a block; the decode width under 64 rows).

template <int ACC, bool P16>
__global__ void pd_rmsnorm_bres_kernel(__nv_bfloat16* __restrict__ x,
                                       const void* __restrict__ proj,
                                       const float* __restrict__ wpost,
                                       const float* __restrict__ wpre,
                                       float* __restrict__ xn,
                                       __nv_bfloat16* __restrict__ x16, uint32_t n4,
                                       float eps_post, float s, float eps_pre,
                                       uint8_t* __restrict__ q4, uint8_t* __restrict__ qs4,
                                       float gs) {
    using A = typename pd_acc_of<ACC>::type;
    const uint32_t b = blockIdx.x, tid = threadIdx.x, nth = blockDim.x;
    __nv_bfloat16* xb = x + (size_t)b * n4 * 4u;
    auto ld4 = [](const __nv_bfloat16* p, uint32_t i) {
        const uint2 u = *reinterpret_cast<const uint2*>(p + 4u * i);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        return make_float4(__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi));
    };
    auto st4 = [](__nv_bfloat16* p, uint32_t i, float4 v) {
        __nv_bfloat16 t[4] = {__float2bfloat16(v.x), __float2bfloat16(v.y), __float2bfloat16(v.z),
                              __float2bfloat16(v.w)};
        *reinterpret_cast<uint2*>(p + 4u * i) = *reinterpret_cast<const uint2*>(t);
    };
    // the projection as bf16 values (rounded on read when it landed f32)
    auto ldp = [&](uint32_t i) {
        if constexpr (P16) {
            return ld4((const __nv_bfloat16*)proj + (size_t)b * n4 * 4u, i);
        } else {
            const float4 v = ((const float4*)proj)[(size_t)b * n4 + i];
            return make_float4(__bfloat162float(__float2bfloat16(v.x)),
                               __bfloat162float(__float2bfloat16(v.y)),
                               __bfloat162float(__float2bfloat16(v.z)),
                               __bfloat162float(__float2bfloat16(v.w)));
        }
    };
    // ---- section A: the post-norm + residual + layer scale
    if (proj) {
        const float4* w4 = (const float4*)wpost;
        __shared__ double wsum[32];
        __shared__ float s_inv;
        double acc = 0.0;
        for (uint32_t i = tid; i < n4; i += nth) {
            const float4 v = ldp(i);
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        for (uint32_t o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if ((tid & 31u) == 0) wsum[tid >> 5] = acc;
        __syncthreads();
        if (tid == 0) {
            double sum = 0.0;
            for (uint32_t wi = 0; wi < (nth + 31u) >> 5; ++wi) sum += wsum[wi];
            s_inv = rsqrtf((float)(sum / (double)(n4 * 4u)) + eps_post);
        }
        __syncthreads();
        const float inv = s_inv;
        for (uint32_t i = tid; i < n4; i += nth) {
            float4 xv = ld4(xb, i);
            const float4 pv = ldp(i), wv = w4[i];
            xv.x = (xv.x + pv.x * inv * wv.x) * s;
            xv.y = (xv.y + pv.y * inv * wv.y) * s;
            xv.z = (xv.z + pv.z * inv * wv.z) * s;
            xv.w = (xv.w + pv.w * inv * wv.w) * s;
            st4(xb, i, xv);
        }
    }
    if (!wpre) return;
    // ---- section B: the next norm of the stored row (each thread re-reads
    // exactly the elements it wrote above - the same partition)
    __shared__ A wsum2[32];
    __shared__ float s_inv2;
    A acc;
    if constexpr (ACC == PD_ACC_DF) { acc.hi = 0.0f; acc.lo = 0.0f; } else { acc = (A)0; }
    for (uint32_t i = tid; i < n4; i += nth) {
        const float4 v = ld4(xb, i);
        if constexpr (ACC == PD_ACC_DF) {
            pd_df_add(acc, v.x * v.x);
            pd_df_add(acc, v.y * v.y);
            pd_df_add(acc, v.z * v.z);
            pd_df_add(acc, v.w * v.w);
        } else {
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    for (uint32_t sh = 16; sh > 0; sh >>= 1) {
        if constexpr (ACC == PD_ACC_DF) {
            pd_df o;
            o.hi = __shfl_down_sync(0xffffffffu, acc.hi, sh);
            o.lo = __shfl_down_sync(0xffffffffu, acc.lo, sh);
            acc = pd_df_merge(acc, o);
        } else {
            acc += __shfl_down_sync(0xffffffffu, acc, sh);
        }
    }
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    if (lane == 0) wsum2[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const uint32_t nwarps = (nth + 31u) >> 5;
        double total;
        if constexpr (ACC == PD_ACC_DF) {
            pd_df sum; sum.hi = 0.0f; sum.lo = 0.0f;
            for (uint32_t wi = 0; wi < nwarps; ++wi) sum = pd_df_merge(sum, wsum2[wi]);
            total = (double)sum.hi + (double)sum.lo;
        } else {
            A sum = (A)0;
            for (uint32_t wi = 0; wi < nwarps; ++wi) sum += wsum2[wi];
            total = (double)sum;
        }
        s_inv2 = 1.0f / sqrtf((float)(total / (double)(n4 * 4u)) + eps_pre);
    }
    __syncthreads();
    const float inv = s_inv2;
    const float4* w4 = reinterpret_cast<const float4*>(wpre);
    float4* o4 = xn ? reinterpret_cast<float4*>(xn + (size_t)b * n4 * 4u) : nullptr;
    __nv_bfloat16* h = x16 ? x16 + (size_t)b * n4 * 4u : nullptr;
    for (uint32_t i = tid; i < n4; i += nth) {
        const float4 v = ld4(xb, i), wv = w4[i];
        float4 r;
        r.x = v.x * inv * wv.x;
        r.y = v.y * inv * wv.y;
        r.z = v.z * inv * wv.z;
        r.w = v.w * inv * wv.w;
        if (o4) o4[i] = r;
        if (h) st4(h, i, r);
        if (q4) {
            // slot 1108's section D: the 16-value block is lanes (lane & ~3)
            // .. +3 (n4 % 32 == 0), amax order-free, pd_nvf4_scale_gs and RN
            float a = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
            float qi;
            const unsigned sb = pd_nvf4_scale_gs(a, gs, &qi);
            const uint32_t p = pd_e2m1_rn(r.x * qi) | (pd_e2m1_rn(r.y * qi) << 4)
                             | (pd_e2m1_rn(r.z * qi) << 8) | (pd_e2m1_rn(r.w * qi) << 12);
            const size_t e0 = (size_t)b * n4 * 4u + 4u * i;
            *reinterpret_cast<uint16_t*>(q4 + (e0 >> 1)) = (uint16_t)p;
            if ((lane & 3u) == 0u) qs4[e0 >> 4] = (uint8_t)sb;
        }
    }
}

// Slot 1114: the sandwich norms over a bf16 residual `x` [rows, n]: section A
// when `proj` is set (f32, or bf16 with proj16), section B when `wpre` is set,
// each output of B optional (xn f32, x16 bf16, q4 / qs4 the NVFP4 codes at the
// static scale gs). -2 off n % 4 (n % 128 with q4), the planes' alignment, or
// with neither section.
PD_EXPORT
int pd_rmsnorm_bres(void* x, const void* proj, uint32_t proj16, const void* wpost,
                    const void* wpre, void* xn, void* x16, void* q4, void* qs4, uint32_t n,
                    float eps_post, float eps_pre, float s, float gs, uint32_t rows,
                    void* stream) {
    if (n == 0 || rows == 0) return 0;
    if ((n & 3u) != 0 || (!proj && !wpre) || (proj && !wpost) ||
        (q4 && ((n & 127u) != 0 || !qs4 || !(gs > 0.0f) || !wpre)) ||
        (((uintptr_t)x | (uintptr_t)x16) & 7u) != 0 ||
        (((uintptr_t)proj) & (proj16 ? 7u : 15u)) != 0 ||
        (((uintptr_t)wpost | (uintptr_t)wpre | (uintptr_t)xn) & 15u) != 0 ||
        (((uintptr_t)q4) & 1u) != 0)
        return -2;
    const uint32_t nth = rows >= 64u ? pd_norm_wide_nth_ws(rows) : pd_norm_decode_nth();
    const int accm = pd_norm_acc_mode();
    cudaStream_t st = (cudaStream_t)stream;
#define PD_BRES_GO(ACC, P16)                                                         \
    pd_rmsnorm_bres_kernel<ACC, P16><<<rows, nth, 0, st>>>(                          \
        (__nv_bfloat16*)x, proj, (const float*)wpost, (const float*)wpre, (float*)xn, \
        (__nv_bfloat16*)x16, n >> 2, eps_post, s, eps_pre, (uint8_t*)q4, (uint8_t*)qs4, gs)
#define PD_BRES_ACC(P16)                                                             \
    if (accm == PD_ACC_DF) PD_BRES_GO(PD_ACC_DF, P16);                               \
    else if (accm == PD_ACC_F64) PD_BRES_GO(PD_ACC_F64, P16);                        \
    else PD_BRES_GO(PD_ACC_F32, P16)
    if (proj16) { PD_BRES_ACC(true); } else { PD_BRES_ACC(false); }
#undef PD_BRES_ACC
#undef PD_BRES_GO
    return pd_launch_status();
}
