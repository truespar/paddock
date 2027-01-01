// face/conv.cuh - the faces lane's convolutions (RetinaFace detectors, the
// IResNet recognizers and the small CNN heads after them). Textually-included
// segment of the single pack translation unit; include order is pack.cu's.
//
// Planes are NHWC halves, [pixels][channels] with a channel stride and offset,
// so a concat is just two convs writing beside each other. A k x k conv is an
// IMPLICIT GEMM on the f16 tensor cores (mma.sync m16n8k16, f32 accumulate):
// M = output pixels, N = output channels, K = taps x input channels, the A
// tile's rows gathered straight from the input plane inside the cp.async
// stage (16 B = 8 channels a copy, zero-filled where a tap falls in the zero
// padding) - no im2row plane is ever materialised. The weights are re-laid at
// load to [cout][ky][kx][cin], so a B row is one output channel's K run.
//
// The epilogue carries what these networks put between convs, in f32 on the
// accumulator: the per-channel scale / bias (BatchNorm folded at load, or the
// conv bias), an activation, a residual add from a same-size, strided
// (MaxPool(1, s) shortcuts) or nearest-upsampled (FPN top-down) plane, a
// second activation, and a SECOND output written as per-channel affine of the
// result - IResNet's next block opens with a BatchNorm whose zero padding
// sits AFTER the norm, so that norm cannot fold into the next conv; writing
// BN_next(x) beside x here keeps the next conv's A stage a plain copy. A
// split column lets one conv feed two destinations (SSH's 3x3 branch and the
// 5x5 branch's first conv read the same input).
//
// Depthwise k x k (MobileNetV2) and the 3-channel stems (u8 pixels in, the
// model's own mean / std folded into the read) are SIMT kernels beside it.

struct PdFaceConv {
    const void* in;           // [n][ih][iw][in_cstride], channels [in_coff, in_coff + cin)
    const void* w;            // [cout][kh][kw][cin]
    const float* scale;       // [cout] or null (1)
    const float* bias;        // [cout] or null (0)
    const float* alpha;       // [cout] PReLU slopes (act 4)
    const void* res;          // residual plane or null
    void* out;                // [n][oh][ow][out_cstride] (f16 class: f32 when out_f32)
    void* out_b;              // columns >= split land here
    void* out2;               // out2_scale * v + out2_bias, or null
    const float* out2_scale;
    const float* out2_bias;
    uint32_t n, ih, iw, cin, in_cstride, in_coff;
    uint32_t oh, ow, cout;
    uint32_t kh, kw, stride, pad_t, pad_l;
    uint32_t out_cstride, out_coff, out_f32;
    uint32_t outb_cstride, outb_coff, split;
    uint32_t out2_cstride;
    uint32_t act1, act2;      // 0 none, 1 relu, 2 relu6, 3 leaky(slope), 4 prelu(alpha), 5 gelu (erf),
                              // 6 hardswish, 7 hardsigmoid, 8 sigmoid, 9 silu (slots 1043+)
    float slope;
    uint32_t res_mode;        // 0 none, 1 res[(oy*rs, ox*rs)], 2 nearest res[(oy*rh/oh, ox*rw/ow)]
    uint32_t rh, rw, r_cstride, r_stride;
    // 0: the f16 class (f16 planes and weights, m16n8k16 f16 MMA); 1: the
    // TF32 class (f32 planes and weights, operands rounded to TF32 for the
    // m16n8k8 MMA - cuDNN's TF32 conv); 2: the F32 class (f32 planes and
    // weights, 3xTF32: each operand split hi + lo, hi*hi + hi*lo + lo*hi -
    // f32-grade products at the tensor cores)
    uint32_t f32io;
};

#define PD_FC_LDSB 80  // smem row stride in BYTES (64 B of K + 16 B pad: ldmatrix conflict-free)

__device__ __forceinline__ float pd_fc_act(float v, uint32_t act, float slope,
                                           const float* __restrict__ alpha, uint32_t c) {
    switch (act) {
        case 1u: return fmaxf(v, 0.0f);
        case 2u: return fminf(fmaxf(v, 0.0f), 6.0f);
        case 3u: return v >= 0.0f ? v : v * slope;
        case 4u: return v >= 0.0f ? v : v * alpha[c];
        // GELU, the exact (erf) form torch.nn.GELU() computes
        case 5u: return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
        // torch's Hardswish x * relu6(x + 3) / 6 and Hardsigmoid relu6(x + 3) / 6
        // (MobileNetV3), in its order: the clamp, then the product, then / 6
        case 6u: return v * fminf(fmaxf(v + 3.0f, 0.0f), 6.0f) / 6.0f;
        case 7u: return fminf(fmaxf(v + 3.0f, 0.0f), 6.0f) / 6.0f;
        case 8u: return 1.0f / (1.0f + expf(-v));
        // SiLU x * sigmoid(x) (PP-OCRv6's recognizer)
        case 9u: return v / (1.0f + expf(-v));
        default: return v;
    }
}

__device__ __forceinline__ void pd_fc_cpa16(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void pd_fc_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void pd_fc_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void pd_fc_ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1,
                                            uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void pd_fc_ldsm2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}
__device__ __forceinline__ void pd_fc_mma(float c[4], const uint32_t a[4], uint32_t b0,
                                          uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pd_fc_tf32(uint32_t x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(__uint_as_float(x)));
    return r;
}
__device__ __forceinline__ void pd_fc_mma_tf32(float c[4], const uint32_t a[4], uint32_t b0,
                                               uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool F32>
__device__ __forceinline__ float2 pd_fc_ld2(const void* p, size_t o) {
    if constexpr (F32) return *(const float2*)((const float*)p + o);
    else return __half22float2(*(const __half2*)((const __half*)p + o));
}
template <bool F32>
__device__ __forceinline__ void pd_fc_st2(void* p, size_t o, float v0, float v1) {
    if constexpr (F32) *(float2*)((float*)p + o) = make_float2(v0, v1);
    else *(__half2*)((__half*)p + o) = __floats2half2_rn(v0, v1);
}

// one output row's epilogue pair (columns col, col + 1 of the group whose
// channels start at gc - zero but in a grouped conv)
template <bool F32>
__device__ __forceinline__ void pd_fc_store2(const PdFaceConv& a, uint32_t row, uint32_t col,
                                             float v0, float v1, uint32_t gc = 0u) {
    const uint32_t lc = col;  // the split is a single-group affair
    col += gc;
    if (a.scale) {
        v0 *= a.scale[col];
        v1 *= a.scale[col + 1];
    }
    if (a.bias) {
        v0 += a.bias[col];
        v1 += a.bias[col + 1];
    }
    v0 = pd_fc_act(v0, a.act1, a.slope, a.alpha, col);
    v1 = pd_fc_act(v1, a.act1, a.slope, a.alpha, col + 1);
    if (a.res_mode) {
        const uint32_t ox = row % a.ow, t = row / a.ow, oy = t % a.oh, img = t / a.oh;
        uint32_t ry, rx;
        if (a.res_mode == 1u) {
            ry = oy * a.r_stride;
            rx = ox * a.r_stride;
        } else {
            ry = oy * a.rh / a.oh;
            rx = ox * a.rw / a.ow;
        }
        const size_t ro = (((size_t)img * a.rh + ry) * a.rw + rx) * a.r_cstride + col;
        const float2 r = pd_fc_ld2<F32>(a.res, ro);
        v0 += r.x;
        v1 += r.y;
    }
    v0 = pd_fc_act(v0, a.act2, a.slope, a.alpha, col);
    v1 = pd_fc_act(v1, a.act2, a.slope, a.alpha, col + 1);
    if (lc >= a.split) {
        pd_fc_st2<F32>(a.out_b, (size_t)row * a.outb_cstride + a.outb_coff + (lc - a.split), v0, v1);
        return;
    }
    const size_t o = (size_t)row * a.out_cstride + a.out_coff + col;
    if (F32 || a.out_f32)
        *(float2*)((float*)a.out + o) = make_float2(v0, v1);
    else
        *(__half2*)((__half*)a.out + o) = __floats2half2_rn(v0, v1);
    if (a.out2) {
        const float u0 = fmaf(v0, a.out2_scale[col], a.out2_bias[col]);
        const float u1 = fmaf(v1, a.out2_scale[col + 1], a.out2_bias[col + 1]);
        pd_fc_st2<F32>(a.out2, (size_t)row * a.out2_cstride + col, u0, u1);
    }
}

// BM x BN output tile, WM_ x WN_ warps, ST-stage cp.async ring over K tiles
// of 64 bytes (32 halves or 16 floats). Each thread owns one fixed 16-byte
// column of the K tile (tid & 3), so its tap / channel walk is a counter
// advanced one tile's channels a step. blockIdx.z is the group of a grouped
// conv (slot 1038): cin / cout are one group's, the group's input channels
// sit cin * z into the input window, its weight rows cout * z into `w`, its
// outputs and per-channel vectors cout * z into theirs.
// `sx` is the column stride (a.stride the row one): equal but in slot
// 1043's (2, 1) convs.
template <int CL, int BM, int BN, int WM_, int WN_, int ST>
__global__ void __launch_bounds__(WM_* WN_ * 32) pd_face_conv_kernel(const PdFaceConv a, uint32_t M,
                                                                     uint32_t ktiles, uint32_t sx) {
    constexpr bool F32 = CL > 0;
    using T = typename std::conditional<F32, float, __half>::type;
    constexpr int CHE = 16 / (int)sizeof(T);  // elements a 16-byte copy
    constexpr int BKE = 4 * CHE;               // elements a K tile
    constexpr int KS = F32 ? 8 : 16;           // the MMA's K
    constexpr int NT = WM_ * WN_ * 32;
    constexpr int WTM = BM / WM_, WTN = BN / WN_;
    constexpr int MT = WTM / 16, NTL = WTN / 8;
    constexpr int ACH = BM * 4 / NT;
    constexpr int BCH = (BN * 4 + NT - 1) / NT;
    static_assert(ACH >= 1 && BM * 4 % NT == 0, "A tile split");
    extern __shared__ __align__(16) unsigned char pd_fc_smem[];
    unsigned char* sA = pd_fc_smem;
    unsigned char* sB = sA + ST * BM * PD_FC_LDSB;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN_, wn = warp % WN_;
    const uint32_t m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const uint32_t gc = blockIdx.z * a.cout;
    const uint32_t ktot = a.kh * a.kw * a.cin, kch = ktot / CHE;
    const T* in = (const T*)a.in + (size_t)blockIdx.z * a.cin;
    const T* w = (const T*)a.w + (size_t)gc * ktot;
    const int kc = tid & 3;

    int a_iy0[ACH], a_ix0[ACH];
    size_t a_base[ACH];
    bool a_ok[ACH];
#pragma unroll
    for (int i = 0; i < ACH; ++i) {
        const uint32_t r = (uint32_t)(tid + i * NT) >> 2, m = m0 + r;
        a_ok[i] = m < M;
        const uint32_t mm = a_ok[i] ? m : 0u;
        const uint32_t ox = mm % a.ow, t = mm / a.ow, oy = t % a.oh, img = t / a.oh;
        a_iy0[i] = (int)(oy * a.stride) - (int)a.pad_t;
        a_ix0[i] = (int)(ox * sx) - (int)a.pad_l;
        a_base[i] = (size_t)img * a.ih * a.iw * a.in_cstride + a.in_coff;
    }
    // this thread's K column: channel within the tap, the tap's (ky, kx)
    int tc = kc * CHE, ty = 0, tx = 0;
    while (tc >= (int)a.cin) {
        tc -= (int)a.cin;
        if (++tx == (int)a.kw) {
            tx = 0;
            ++ty;
        }
    }
    uint32_t kq = (uint32_t)kc;

    auto load_tile = [&](int stage) {
        const bool kok = kq < kch;
        const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sA + stage * BM * PD_FC_LDSB);
#pragma unroll
        for (int i = 0; i < ACH; ++i) {
            const int r = (tid + i * NT) >> 2;
            const int iy = a_iy0[i] + ty, ix = a_ix0[i] + tx;
            const bool ok = kok && a_ok[i] && (unsigned)iy < a.ih && (unsigned)ix < a.iw;
            const T* g = ok ? in + a_base[i] + ((size_t)iy * a.iw + ix) * a.in_cstride + tc : in;
            pd_fc_cpa16(sa + (uint32_t)(r * PD_FC_LDSB + kc * 16), g, ok);
        }
        const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sB + stage * BN * PD_FC_LDSB);
#pragma unroll
        for (int i = 0; i < BCH; ++i) {
            const int q = tid + i * NT;
            if (q < BN * 4) {
                const int r = q >> 2;
                const uint32_t n = n0 + r;
                const bool ok = kok && n < a.cout;
                const T* g = ok ? w + (size_t)n * ktot + (size_t)kq * CHE : w;
                pd_fc_cpa16(sb + (uint32_t)(r * PD_FC_LDSB + kc * 16), g, ok);
            }
        }
        // advance one tile: the next tile's column
        kq += 4u;
        tc += BKE;
        while (tc >= (int)a.cin) {
            tc -= (int)a.cin;
            if (++tx == (int)a.kw) {
                tx = 0;
                ++ty;
            }
        }
    };

    float acc[MT][NTL][4];
    // the F32 class's IEEE sum: the tensor cores' f32 accumulation truncates
    // when it aligns the products, a bias that compounds over a long K and a
    // deep net, so each K tile's MMA partial (16 products a lane) is promoted
    // here on the CUDA cores and the MMA accumulator restarts from zero
    float sum[CL == 2 ? MT : 1][CL == 2 ? NTL : 1][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NTL; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    if constexpr (CL == 2) {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NTL; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) sum[i][j][e] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < (int)ktiles) load_tile(s);
        pd_fc_commit();
    }
    for (uint32_t kt = 0; kt < ktiles; ++kt) {
        pd_fc_wait<ST - 2>();
        __syncthreads();
        const int stage = (int)(kt % ST);
        const unsigned char* tA = sA + stage * BM * PD_FC_LDSB;
        const unsigned char* tB = sB + stage * BN * PD_FC_LDSB;
#pragma unroll
        for (int kk = 0; kk < BKE; kk += KS) {
            // the MMA's K slice as 8 + 8 halves or 4 + 4 floats: 16 bytes apart
            constexpr int HALF = KS / 2 * (int)sizeof(T);
            const int kb = kk * (int)sizeof(T);
            uint32_t af[MT][4], al[CL == 2 ? MT : 1][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int row = wm * WTM + mt * 16 + (lane & 15);
                pd_fc_ldsm4((uint32_t)__cvta_generic_to_shared(tA + row * PD_FC_LDSB + kb + (lane >> 4) * HALF),
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3]);
                if constexpr (F32) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t hi = pd_fc_tf32(af[mt][e]);
                        if constexpr (CL == 2)
                            al[mt][e] = pd_fc_tf32(__float_as_uint(__uint_as_float(af[mt][e]) - __uint_as_float(hi)));
                        af[mt][e] = hi;
                    }
                }
            }
            uint32_t bf[NTL][2];
            if constexpr (NTL % 2 == 0) {
#pragma unroll
                for (int nt = 0; nt < NTL; nt += 2) {
                    const int row = wn * WTN + (nt + (lane >> 4)) * 8 + (lane & 7);
                    pd_fc_ldsm4((uint32_t)__cvta_generic_to_shared(tB + row * PD_FC_LDSB + kb + ((lane >> 3) & 1) * HALF),
                                bf[nt][0], bf[nt][1], bf[nt + 1][0], bf[nt + 1][1]);
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < NTL; ++nt) {
                    const int row = wn * WTN + nt * 8 + (lane & 7);
                    pd_fc_ldsm2((uint32_t)__cvta_generic_to_shared(tB + row * PD_FC_LDSB + kb + ((lane >> 3) & 1) * HALF),
                                bf[nt][0], bf[nt][1]);
                }
            }
            uint32_t bl[CL == 2 ? NTL : 1][2];
            if constexpr (F32) {
#pragma unroll
                for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t hi = pd_fc_tf32(bf[nt][e]);
                        if constexpr (CL == 2)
                            bl[nt][e] = pd_fc_tf32(__float_as_uint(__uint_as_float(bf[nt][e]) - __uint_as_float(hi)));
                        bf[nt][e] = hi;
                    }
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NTL; ++nt) {
                    if constexpr (CL == 2) {
                        // the small cross terms first, then the leading product
                        pd_fc_mma_tf32(acc[mt][nt], al[mt], bf[nt][0], bf[nt][1]);
                        pd_fc_mma_tf32(acc[mt][nt], af[mt], bl[nt][0], bl[nt][1]);
                    }
                    if constexpr (F32)
                        pd_fc_mma_tf32(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
                    else
                        pd_fc_mma(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
                }
        }
        if constexpr (CL == 2) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NTL; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        sum[i][j][e] += acc[i][j][e];
                        acc[i][j][e] = 0.0f;
                    }
        }
        const uint32_t nk = kt + ST - 1;
        if (nk < ktiles) load_tile((int)(nk % ST));
        pd_fc_commit();
    }
    pd_fc_wait<0>();
    if constexpr (CL == 2) {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NTL; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = sum[i][j][e];
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t row = m0 + wm * WTM + mt * 16 + h * 8 + (lane >> 2);
            if (row >= M) continue;
#pragma unroll
            for (int nt = 0; nt < NTL; ++nt) {
                const uint32_t col = n0 + wn * WTN + nt * 8 + (lane & 3) * 2;
                if (col >= a.cout) continue;
                pd_fc_store2<F32>(a, row, col, acc[mt][nt][h * 2], acc[mt][nt][h * 2 + 1], gc);
            }
        }
}

template <int CL, int BM, int BN, int WM_, int WN_, int ST>
static int pd_face_conv_go(const PdFaceConv& a, uint32_t M, uint32_t groups, uint32_t sx,
                           cudaStream_t s) {
    constexpr bool F32 = CL > 0;
    const size_t smem = (size_t)ST * (BM + BN) * PD_FC_LDSB;
    auto k = pd_face_conv_kernel<CL, BM, BN, WM_, WN_, ST>;
    if (smem > 48u * 1024u) {
        const cudaError_t e =
            cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
    }
    const uint32_t bke = F32 ? 16u : 32u;
    const uint32_t ktiles = (a.kh * a.kw * a.cin + bke - 1) / bke;
    const dim3 grid((M + BM - 1) / BM, (a.cout + BN - 1) / BN, groups);
    k<<<grid, WM_ * WN_ * 32, smem, s>>>(a, M, ktiles, sx);
    return pd_launch_status();
}

static int pd_face_sm_count() {
    PD_DEV_STATIC(int, sms, 0);
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 1;
    }
    return sms;
}

template <int F32>
static int pd_face_conv_elect(const PdFaceConv& a, uint32_t M, uint32_t g, uint32_t sx,
                              cudaStream_t s) {
    const uint32_t sms = (uint32_t)pd_face_sm_count();
    auto ctas = [&](uint32_t bm, uint32_t bn) {
        return ((M + bm - 1) / bm) * ((a.cout + bn - 1) / bn) * g;
    };
    if (a.cout > 64u) {
        if (ctas(128, 128) >= sms) return pd_face_conv_go<F32, 128, 128, 4, 2, 3>(a, M, g, sx, s);
        if (ctas(128, 64) >= sms) return pd_face_conv_go<F32, 128, 64, 2, 2, 3>(a, M, g, sx, s);
        return pd_face_conv_go<F32, 64, 64, 2, 2, 3>(a, M, g, sx, s);
    }
    if (a.cout > 32u) {
        if (ctas(128, 64) >= sms) return pd_face_conv_go<F32, 128, 64, 2, 2, 3>(a, M, g, sx, s);
        return pd_face_conv_go<F32, 64, 64, 2, 2, 3>(a, M, g, sx, s);
    }
    if (a.cout > 16u) {
        if (ctas(128, 32) >= sms) return pd_face_conv_go<F32, 128, 32, 4, 1, 3>(a, M, g, sx, s);
        return pd_face_conv_go<F32, 64, 32, 2, 1, 3>(a, M, g, sx, s);
    }
    return pd_face_conv_go<F32, 128, 16, 4, 1, 3>(a, M, g, sx, s);
}

// 1027: the implicit-GEMM conv. Tile elected by the output channels (the N
// tile no wider than cout rounds to) and by grid fill (a 64-row M tile when
// 128 rows leave the die under-filled).
static int pd_face_conv_run(const PdFaceConv& a, uint32_t groups, uint32_t sx, void* stream) {
    const uint32_t q = a.f32io ? 4u : 8u;  // channels a 16-byte copy
    if (a.cin == 0u || a.cin % q || a.in_cstride % q || a.in_coff % q || a.cout % 2u ||
        a.kh == 0u || a.kw == 0u || a.stride == 0u || sx == 0u || groups == 0u ||
        (groups > 1u && a.split < a.cout))
        return (int)cudaErrorInvalidValue;
    if ((a.out_cstride | a.out_coff) % 2u || (a.res_mode && a.r_cstride % 2u) ||
        (a.split < a.cout && (a.outb_cstride | a.outb_coff | a.split) % 2u) ||
        (a.out2 && a.out2_cstride % 2u))
        return (int)cudaErrorInvalidValue;
    const uint32_t M = a.n * a.oh * a.ow;
    if (M == 0u || a.cout == 0u) return 0;
    cudaStream_t s = (cudaStream_t)stream;
    if (a.f32io > 2u) return (int)cudaErrorInvalidValue;
    return a.f32io == 2u   ? pd_face_conv_elect<2>(a, M, groups, sx, s)
           : a.f32io == 1u ? pd_face_conv_elect<1>(a, M, groups, sx, s)
                           : pd_face_conv_elect<0>(a, M, groups, sx, s);
}

PD_EXPORT int pd_face_conv(const PdFaceConv* p, void* stream) {
    return pd_face_conv_run(*p, 1u, p->stride, stream);
}

// Slot 1038: a grouped conv in one launch, `groups` groups of cin -> cout
// (cin / cout one group's; the weights [groups * cout][kh][kw][cin], the
// outputs and per-channel vectors groups * cout wide). No split output.
PD_EXPORT int pd_face_conv_groups(const PdFaceConv* p, uint32_t groups, void* stream) {
    return pd_face_conv_run(*p, groups, p->stride, stream);
}

// Slot 1043: slot 1038's conv with its own column stride - `stride` steps
// the rows, `stride_x` the columns (PP-OCRv6's recognizer halves its
// feature map's height but not its width, (2, 1)); act code 9 (SiLU) is
// this slot's and 1044's.
PD_EXPORT int pd_face_conv_xs(const PdFaceConv* p, uint32_t groups, uint32_t stride_x, void* stream) {
    return pd_face_conv_run(*p, groups, stride_x, stream);
}

// 1028: depthwise k x k over an NHWC plane, eight channels a thread: weights
// f32 [c][k * k] (BatchNorm folded), bias, act. Reads through PdFaceConv's
// in / out geometry (cin = cout = channels, the weights in `w`); f32io picks
// f32 planes over f16 ones (the math is f32 either way).
template <bool F32>
__global__ void __launch_bounds__(256) pd_face_dwconv_kernel(const PdFaceConv a, uint32_t sx) {
    using T = typename std::conditional<F32, float, __half>::type;
    const uint32_t c8 = a.cin >> 3;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)a.n * a.oh * a.ow * c8;
    if (i >= total) return;
    const uint32_t cg = (uint32_t)(i % c8);
    const uint32_t row = (uint32_t)(i / c8);
    const uint32_t ox = row % a.ow, t = row / a.ow, oy = t % a.oh, img = t / a.oh;
    const int y0 = (int)(oy * a.stride) - (int)a.pad_t, x0 = (int)(ox * sx) - (int)a.pad_l;
    const float* w = (const float*)a.w;
    const uint32_t kk = a.kh * a.kw;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    const T* in = (const T*)a.in + (size_t)img * a.ih * a.iw * a.in_cstride + a.in_coff + cg * 8u;
    for (uint32_t ky = 0; ky < a.kh; ++ky) {
        const int iy = y0 + (int)ky;
        if ((unsigned)iy >= a.ih) continue;
        for (uint32_t kx = 0; kx < a.kw; ++kx) {
            const int ix = x0 + (int)kx;
            if ((unsigned)ix >= a.iw) continue;
            const T* px = in + ((size_t)iy * a.iw + ix) * a.in_cstride;
            float f[8];
            if constexpr (F32) {
                const float4 u = *(const float4*)px, v = *(const float4*)(px + 4);
                f[0] = u.x, f[1] = u.y, f[2] = u.z, f[3] = u.w, f[4] = v.x, f[5] = v.y, f[6] = v.z, f[7] = v.w;
            } else {
                const uint4 v = *(const uint4*)px;
                const __half2* h = (const __half2*)&v;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 q = __half22float2(h[j]);
                    f[2 * j] = q.x, f[2 * j + 1] = q.y;
                }
            }
            const uint32_t tap = ky * a.kw + kx;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(f[j], w[(size_t)(cg * 8u + j) * kk + tap], acc[j]);
        }
    }
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t c = cg * 8u + j;
        o[j] = pd_fc_act(acc[j] + (a.bias ? a.bias[c] : 0.0f), a.act1, a.slope, a.alpha, c);
    }
    // slot 1044's same-size residual (SVTR's x + dwconv(x)), after the act
    if (a.res_mode == 1u) {
        const T* r = (const T*)a.res + (size_t)row * a.r_cstride + cg * 8u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (F32) o[j] += r[j];
            else o[j] += __half2float(r[j]);
        }
    }
    const size_t at = (size_t)row * a.out_cstride + a.out_coff + cg * 8u;
    // slot 1044 lands an f16 class's output in f32 on out_f32 (the SVTR
    // neck's residual stream)
    if (F32 || a.out_f32) {
        float* dst = (float*)a.out + at;
        *(float4*)dst = make_float4(o[0], o[1], o[2], o[3]);
        *(float4*)(dst + 4) = make_float4(o[4], o[5], o[6], o[7]);
    } else {
        T* dst = (T*)a.out + at;
        uint4 v;
        __half2* h = (__half2*)&v;
#pragma unroll
        for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(o[2 * j], o[2 * j + 1]);
        *(uint4*)dst = v;
    }
}

static int pd_face_dwconv_run(const PdFaceConv& a, uint32_t sx, void* stream) {
    if (a.cin == 0u || a.cin % 8u || a.cin != a.cout || a.in_cstride % 8u || a.in_coff % 8u ||
        a.out_cstride % 8u || a.out_coff % 8u || a.stride == 0u || sx == 0u ||
        (a.res_mode != 0u && (a.res_mode != 1u || !a.res || a.r_cstride % 8u)))
        return (int)cudaErrorInvalidValue;
    const uint64_t total = (uint64_t)a.n * a.oh * a.ow * (a.cin >> 3);
    if (total == 0u) return 0;
    const uint32_t grid = (uint32_t)((total + 255u) / 256u);
    if (a.f32io) pd_face_dwconv_kernel<true><<<grid, 256u, 0, (cudaStream_t)stream>>>(a, sx);
    else pd_face_dwconv_kernel<false><<<grid, 256u, 0, (cudaStream_t)stream>>>(a, sx);
    return pd_launch_status();
}

PD_EXPORT int pd_face_dwconv(const PdFaceConv* p, void* stream) {
    // slot 1028 never had a residual or an f32 landing: a caller's stale
    // res_mode / out_f32 is ignored
    PdFaceConv a = *p;
    a.res_mode = 0u;
    a.out_f32 = 0u;
    return pd_face_dwconv_run(a, a.stride, stream);
}

// Slot 1044: slot 1028's depthwise conv with its own column stride, kh != kw
// kernels (the weights f32 [c][kh * kw]), an optional same-size residual
// added after the activation (res_mode 1, `res` [n][oh][ow][r_cstride]) and,
// for the f16 class, the output in f32 on out_f32.
PD_EXPORT int pd_face_dwconv_xs(const PdFaceConv* p, uint32_t stride_x, void* stream) {
    return pd_face_dwconv_run(*p, stride_x, stream);
}

// 1029: a 3-channel stem straight off u8 pixels. `in` is u8 [n][ih][iw][3]
// with a row pitch of `in_cstride` BYTES (images of a batch share one size),
// read in `perm` order (model channel c reads pixel channel perm[c]),
// normalized as (x - mean[c]) * inv_std[c] exactly as the reference's
// float32 preprocessing, then a k x k conv with f32 weights [cout][kh][kw][3]
// (a 3-deep K wastes a tensor-core tile; this layer is ~1 % of the FLOPs).
// The epilogue is the implicit-GEMM conv's, out2 included; f32io writes the
// TF32 class's f32 planes.
struct PdFaceStem {
    float mean[3];
    float inv_std[3];
    uint32_t perm[3];
};

template <bool F32>
__global__ void __launch_bounds__(128) pd_face_stem_kernel(const PdFaceConv a, const PdFaceStem st) {
    extern __shared__ float pd_fs_w[];
    const uint32_t nw = a.cout * a.kh * a.kw * 3u;
    for (uint32_t i = threadIdx.x; i < nw; i += blockDim.x) pd_fs_w[i] = ((const float*)a.w)[i];
    __syncthreads();
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.n * a.oh * a.ow) return;
    const uint32_t ox = row % a.ow, t = row / a.ow, oy = t % a.oh, img = t / a.oh;
    const int y0 = (int)(oy * a.stride) - (int)a.pad_t, x0 = (int)(ox * a.stride) - (int)a.pad_l;
    const uint8_t* in = (const uint8_t*)a.in + (size_t)img * a.ih * a.in_cstride;
    // the receptive field, normalized once (zero where it falls in the padding)
    float px[7 * 7 * 3];
    const uint32_t kk = a.kh * a.kw;
    for (uint32_t ky = 0; ky < a.kh; ++ky)
        for (uint32_t kx = 0; kx < a.kw; ++kx) {
            const int iy = y0 + (int)ky, ix = x0 + (int)kx;
            const bool ok = (unsigned)iy < a.ih && (unsigned)ix < a.iw;
            const uint8_t* p = in + (size_t)iy * a.in_cstride + (size_t)ix * 3u;
#pragma unroll
            for (int c = 0; c < 3; ++c)
                px[(ky * a.kw + kx) * 3 + c] =
                    ok ? ((float)p[st.perm[c]] - st.mean[c]) * st.inv_std[c] : 0.0f;
        }
    for (uint32_t co = 0; co < a.cout; co += 2) {
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float* w = pd_fs_w + (size_t)(co + j) * kk * 3u;
            float acc = 0.0f;
            for (uint32_t q = 0; q < kk * 3u; ++q) acc = fmaf(px[q], w[q], acc);
            v[j] = acc;
        }
        pd_fc_store2<F32>(a, row, co, v[0], v[1]);
    }
}

// the 3 x 3 stems both networks open with: a thread a (pixel, eight output
// channels), the 27 normalized taps in registers, the weights in smem
template <bool F32>
__global__ void __launch_bounds__(128) pd_face_stem3_kernel(const PdFaceConv a, const PdFaceStem st) {
    extern __shared__ float pd_fs_w3[];
    const uint32_t nw = a.cout * 27u;
    for (uint32_t i = threadIdx.x; i < nw; i += blockDim.x) pd_fs_w3[i] = ((const float*)a.w)[i];
    __syncthreads();
    const uint32_t groups = a.cout / 8u;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n * a.oh * a.ow * groups) return;
    const uint32_t g = i % groups, row = i / groups;
    const uint32_t ox = row % a.ow, t = row / a.ow, oy = t % a.oh, img = t / a.oh;
    const int y0 = (int)(oy * a.stride) - (int)a.pad_t, x0 = (int)(ox * a.stride) - (int)a.pad_l;
    const uint8_t* in = (const uint8_t*)a.in + (size_t)img * a.ih * a.in_cstride;
    float px[27];
#pragma unroll
    for (int ky = 0; ky < 3; ++ky)
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int iy = y0 + ky, ix = x0 + kx;
            const bool ok = (unsigned)iy < a.ih && (unsigned)ix < a.iw;
            const uint8_t* p = in + (size_t)(ok ? iy : 0) * a.in_cstride + (size_t)(ok ? ix : 0) * 3u;
#pragma unroll
            for (int c = 0; c < 3; ++c)
                px[(ky * 3 + kx) * 3 + c] = ok ? ((float)p[st.perm[c]] - st.mean[c]) * st.inv_std[c] : 0.0f;
        }
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const uint32_t co = g * 8u + j;
        const float* w0 = pd_fs_w3 + (size_t)co * 27u;
        const float* w1 = w0 + 27;
        float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
        for (int q = 0; q < 27; ++q) {
            v0 = fmaf(px[q], w0[q], v0);
            v1 = fmaf(px[q], w1[q], v1);
        }
        pd_fc_store2<F32>(a, row, co, v0, v1);
    }
}

PD_EXPORT int pd_face_stem(const PdFaceConv* p, const PdFaceStem* st, void* stream) {
    const PdFaceConv& a = *p;
    if (a.kh * a.kw > 49u || a.cout % 2u || a.res_mode || (a.out_cstride | a.out_coff) % 2u ||
        a.stride == 0u)
        return (int)cudaErrorInvalidValue;
    const uint32_t rows = a.n * a.oh * a.ow;
    if (rows == 0u) return 0;
    const size_t smem = (size_t)a.cout * a.kh * a.kw * 3u * 4u;
    if (a.kh == 3u && a.kw == 3u && a.cout % 8u == 0u && smem <= 48u * 1024u) {
        const uint64_t threads = (uint64_t)rows * (a.cout / 8u);
        auto k3 = a.f32io ? pd_face_stem3_kernel<true> : pd_face_stem3_kernel<false>;
        k3<<<(uint32_t)((threads + 127u) / 128u), 128u, smem, (cudaStream_t)stream>>>(a, *st);
        return pd_launch_status();
    }
    auto k = a.f32io ? pd_face_stem_kernel<true> : pd_face_stem_kernel<false>;
    if (smem > 48u * 1024u) {
        const cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
    }
    k<<<(rows + 127u) / 128u, 128u, smem, (cudaStream_t)stream>>>(a, *st);
    return pd_launch_status();
}
