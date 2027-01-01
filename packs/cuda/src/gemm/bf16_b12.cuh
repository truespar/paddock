// gemm/bf16_b12.cuh - bf16 planes held in 12 bits, losslessly, for the decode GEMV.
// Textually-included segment of the single pack translation unit (after
// gemm/bf16_dense.cuh, whose staging helpers it uses).
//
// A decode round reads every dense bf16 plane once, so on a part like GB10
// (one DRAM roof for everything) the bytes of those planes are the round's
// floor. Most of a bf16 weight's 16 bits carry information - the sign and the
// 7 mantissa bits look uniform - but its 8 exponent bits do not: within a
// 64-weight run of one row the nonzero exponents of a trained plane span
// fewer than 16 values almost always (RadixArk's NVFP4 checkpoint of Qwen4:
// 99.2 % of the runs of the planes that take the copy, by the tally the load
// prints). So:
//
//   lo [M][K]    u8   sign << 7 | mantissa
//   cd [M][K/2]  u8   4-bit exponent code; weight k in nibble k & 1 of byte k/2
//   tb [M][K/64] u16  the tile's base exponent b: code 0 = exponent 0 (zero,
//                     subnormal), code c = b + c - 1 (c = 1..15) - or, when
//                     the tile's nonzero exponents span more than 15 values,
//                     0x8000 | the tile's rank among its row's exceptions
//   rx [M]       u32  the row's first exception tile in exc
//   exc [n][64]  bf16 the exception tiles, raw
//
// 12.39 bits a weight on that checkpoint, and every weight comes back bit for
// bit. The GEMV below is pd_bf16_gemv_nk_mrs_f32 with only the weight load
// changed: it rebuilds the f32 that __bfloat162float would have made of each
// weight (sign << 31 | exponent << 23 | mantissa << 16) and feeds it to the
// same lane walk, step expression and shuffle tree - so each row is still the
// one-row pd_bf16_gemv_nk_f32's, bit for bit (tests/gpu_bf16_b12.rs).
//
// GB10, launches back to back on one stream, each on another plane so that none
// of its weights is in L2, us a launch (the lower of two runs' medians), slot
// 522 over the bf16 plane -> this arm (weights drawn from a normal
// distribution, a bench that is not in this tree):
//            [2048 -> 8192]  [2048 -> 4096]  [4096 -> 2048]  [2048 -> 248320]
//   2 rows       144 -> 115    72.2 -> 60.5    74.1 -> 60.5      4322 -> 3426
//   8 rows       154 -> 122    72.8 -> 67.9    80.8 -> 63.7      4514 -> 3522
//   16 rows      160 -> 135    82.1 -> 78.0    80.6 -> 70.2      4598 -> 3644
// Past 16 rows the staged kernel stops waiting on DRAM and the unpack is what
// it pays ([2048 -> 8192] at 24 rows, each arm forced: 194 over the bf16 plane,
// 200 here), so the launcher declines there and the bf16 plane serves.

__device__ __forceinline__ uint2 pd_b12_ld8(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t pd_b12_ld4(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// Eight weights of one tile (t = its base exponent) back to the f32 values
// __bfloat162float gives their bf16 originals.
__device__ __forceinline__ void pd_b12_unpack8(uint2 l, uint32_t q, uint32_t t, float* wf) {
    const uint32_t bm1 = t - 1u;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t byte = ((i < 4u ? l.x : l.y) >> (8u * (i & 3u))) & 0xFFu;
        const uint32_t code = (q >> (4u * i)) & 0xFu;
        const uint32_t e = code ? code + bm1 : 0u;
        wf[i] = __uint_as_float(((byte & 0x80u) << 24) | (e << 23) | ((byte & 0x7Fu) << 16));
    }
}

struct PdB12Plane {
    const uint8_t* lo;
    const uint8_t* cd;
    const uint16_t* tb;
    const uint32_t* rx;
    const __nv_bfloat16* exc;
};

// pd_bf16_gemv_nk_mrs_f32_kernel over a b12 plane; grid and smem as there.
template <uint32_t WPB, uint32_t BT, uint32_t WR>
__global__ __launch_bounds__(WPB * 32u) void pd_b12_gemv_nk_mrs_f32_kernel(
    PdB12Plane w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    constexpr uint32_t NTH = WPB * 32u, BUF = BT * 64u;  // float4s a buffer
    extern __shared__ __align__(16) float4 pd_b12_xs[];
    PD_PDL_ARM();
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t o0 = (blockIdx.x * WPB + warp) * WR;
    const uint32_t t0 = blockIdx.y * BT;
    const uint32_t nb = batch - t0 < BT ? batch - t0 : BT;
    const float* xt = pd_pdl_after(x) + (size_t)t0 * in_dim;
    // a warp past the plane's end walks its last row (in bounds, never
    // stored): every warp reaches every barrier
    const uint8_t* lo[WR];
    const uint8_t* cd[WR];
    const uint16_t* tb[WR];
    uint32_t rx[WR];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r) {
        const size_t o = o0 + r < out_dim ? o0 + r : out_dim - 1u;
        lo[r] = w.lo + o * in_dim;
        cd[r] = w.cd + o * (in_dim / 2u);
        tb[r] = w.tb + o * (in_dim / 64u);
        rx[r] = w.rx[o];
    }
    float acc[WR][BT];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) acc[r][b] = 0.0f;
    // step c's x, laid out as the mrs kernel's
    auto stage = [&](uint32_t c, float4* buf) {
        for (uint32_t i = threadIdx.x; i < BUF; i += NTH) {
            const uint32_t b = i >> 6, k = c * 256u + (i & 31u) * 8u + ((i >> 5) & 1u) * 4u;
            const bool ok = b < nb && k < in_dim;
            pd_nkmrs_cpa16(buf + i, ok ? xt + (size_t)b * in_dim + k : xt, ok);
        }
        asm volatile("cp.async.commit_group;");
    };
    const uint32_t nstep = (in_dim + 255u) / 256u;
    stage(0u, pd_b12_xs);
    for (uint32_t c = 0; c < nstep; ++c) {
        const uint32_t base = c * 256u + lane * 8u;
        const bool live = base < in_dim;
        uint2 lv[WR];
        uint32_t qv[WR], tv[WR];
        #pragma unroll
        for (uint32_t r = 0; r < WR; ++r) {
            lv[r] = live ? pd_b12_ld8(lo[r] + base) : make_uint2(0u, 0u);
            qv[r] = live ? pd_b12_ld4(cd[r] + base / 2u) : 0u;
            tv[r] = live ? (uint32_t)tb[r][base >> 6] : 1u;
        }
        if (c + 1u < nstep) {
            stage(c + 1u, pd_b12_xs + ((c + 1u) & 1u) * BUF);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (live) {
            const float4* xs = pd_b12_xs + (c & 1u) * BUF;
            float wf[WR][8];
            #pragma unroll
            for (uint32_t r = 0; r < WR; ++r) {
                if (tv[r] & 0x8000u) {
                    // an exception tile: its eight weights raw
                    const __nv_bfloat16* p =
                        w.exc + (size_t)(rx[r] + (tv[r] & 0x7FFFu)) * 64u + (base & 63u);
                    const int4 v = *reinterpret_cast<const int4*>(p);
                    const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&v);
                    #pragma unroll
                    for (uint32_t i = 0; i < 8u; ++i) wf[r][i] = __bfloat162float(wa[i]);
                } else {
                    pd_b12_unpack8(lv[r], qv[r], tv[r], wf[r]);
                }
            }
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b) {
                if (b >= nb) continue;
                const float4 x0 = xs[b * 64u + lane];
                const float4 x1 = xs[b * 64u + 32u + lane];
                #pragma unroll
                for (uint32_t r = 0; r < WR; ++r)
                    acc[r][b] += wf[r][0] * x0.x + wf[r][1] * x0.y + wf[r][2] * x0.z + wf[r][3] * x0.w
                               + wf[r][4] * x1.x + wf[r][5] * x1.y + wf[r][6] * x1.z + wf[r][7] * x1.w;
            }
        }
        // the next iteration restages this buffer
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r) {
        const uint32_t o = o0 + r;
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            float v = acc[r][b];
            for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
            if (lane == 0 && b < nb && o < out_dim) y[(size_t)(t0 + b) * out_dim + o] = v;
        }
    }
}

// One launch over every BT-row group of the batch, laid out as
// pd_bf16_gemv_nk_mrs_go lays it: 4 output rows a warp, 8 warps a block.
template <uint32_t BT>
static void pd_b12_gemv_nk_mrs_go(const PdB12Plane& w, const void* x, void* y, uint32_t in_dim,
                                  uint32_t out_dim, uint32_t batch, cudaStream_t st) {
    constexpr uint32_t WPB = 8u, WR = 4u, smem = 2u * BT * 64u * 16u;
    PD_DEV_STATIC(bool, set, false);
    if (!set) {
        cudaFuncSetAttribute(pd_b12_gemv_nk_mrs_f32_kernel<WPB, BT, WR>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    pd_pdl_go(pd_b12_gemv_nk_mrs_f32_kernel<WPB, BT, WR>,
              dim3((out_dim + WPB * WR - 1u) / (WPB * WR), (batch + BT - 1u) / BT), WPB * 32u,
              smem, st, w, (const float*)x, (float*)y, in_dim, out_dim, batch);
}

// Slot 1174: y = W x over a b12 plane, x [batch, in_dim] f32, y [batch,
// out_dim] f32, no bias. Serves 2 to 16 rows of the planes the staged
// launches take (pd_bf16_nk_staged); anything else is 801 (declined) and the
// caller reads the bf16 plane: a verify walk through slot 522, whose rows are
// the one-row kernel's as these are, so that a call here changes only which
// bytes a row was read from, and a draft pass through whatever it elects. (Over
// a plane two steps deep, the shared expert's down, slot 522 is the sooner from
// 3 rows on: 11.2 us against 14.0 at 8.)
PD_EXPORT
int pd_b12_gemv_nk_mr_f32(const void* lo, const void* cd, const void* tb, const void* rx,
                          const void* exc, const void* x, void* y, uint32_t in_dim,
                          uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    if (batch < 2u || batch > 16u || (in_dim & 63u) != 0u || !pd_bf16_nk_staged(in_dim, out_dim))
        return (int)cudaErrorNotSupported;
    const PdB12Plane w{(const uint8_t*)lo, (const uint8_t*)cd, (const uint16_t*)tb,
                       (const uint32_t*)rx, (const __nv_bfloat16*)exc};
    const cudaStream_t st = (cudaStream_t)stream;
    if (batch <= 2u) pd_b12_gemv_nk_mrs_go<2u>(w, x, y, in_dim, out_dim, batch, st);
    else if (batch <= 4u) pd_b12_gemv_nk_mrs_go<4u>(w, x, y, in_dim, out_dim, batch, st);
    else if (batch <= 8u) pd_b12_gemv_nk_mrs_go<8u>(w, x, y, in_dim, out_dim, batch, st);
    else pd_b12_gemv_nk_mrs_go<16u>(w, x, y, in_dim, out_dim, batch, st);
    return pd_launch_status();
}

// ---- packing ------------------------------------------------------------

// one thread a 64-weight tile: its base exponent, or 0x8000 when its nonzero
// exponents span more than 15 values (an all-zero tile takes base 1)
__global__ void pd_b12_classify_kernel(const uint16_t* __restrict__ w, uint16_t* __restrict__ tb,
                                       size_t tiles) {
    for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < tiles;
         t += (size_t)gridDim.x * blockDim.x) {
        const uint16_t* p = w + t * 64u;
        uint32_t mx = 0, mn = 255;
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t e = (p[i] >> 7) & 0xFFu;
            if (e) {
                mx = e > mx ? e : mx;
                mn = e < mn ? e : mn;
            }
        }
        if (mx == 0) tb[t] = 1;
        else if (mn + 14u >= mx) tb[t] = (uint16_t)(mx >= 15u ? mx - 14u : 1u);
        else tb[t] = 0x8000u;
    }
}
// one thread a row: each exception tile's rank along the row, and the count
__global__ void pd_b12_rank_kernel(uint16_t* __restrict__ tb, uint32_t* __restrict__ cnt,
                                   uint32_t rows, uint32_t tpr) {
    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < tpr; ++i) {
            uint16_t& t = tb[(size_t)r * tpr + i];
            if (t & 0x8000u) t = (uint16_t)(0x8000u | n++);
        }
        cnt[r] = n;
    }
}
// one thread a group of eight weights (always inside one tile)
__global__ void pd_b12_write_kernel(const uint16_t* __restrict__ w, const uint16_t* __restrict__ tb,
                                    const uint32_t* __restrict__ rx, uint8_t* __restrict__ lo,
                                    uint8_t* __restrict__ cd, uint16_t* __restrict__ exc, uint32_t K,
                                    size_t groups) {
    for (size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x; g < groups;
         g += (size_t)gridDim.x * blockDim.x) {
        const size_t k0 = g * 8u, row = k0 / K, kin = k0 % K;
        const uint32_t t = tb[k0 / 64u];
        uint32_t q = 0;
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t v = w[k0 + i], e = (v >> 7) & 0xFFu;
            lo[k0 + i] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
            const uint32_t code = (!(t & 0x8000u) && e) ? e - t + 1u : 0u;
            q |= code << (4u * i);
        }
        *reinterpret_cast<uint32_t*>(cd + k0 / 2u) = q;
        if (t & 0x8000u) {
            uint16_t* d = exc + ((size_t)rx[row] + (t & 0x7FFFu)) * 64u + (kin & 63u);
            for (uint32_t i = 0; i < 8u; ++i) d[i] = w[k0 + i];
        }
    }
}

// Slot 1173: pack a bf16 plane [rows][in_dim] (in_dim a multiple of 64) into
// b12, in two phases around the host's prefix sum:
//   phase 0: tb and cnt (exception tiles a row) from w
//   phase 1: lo, cd and exc from w, tb and rx (rx = exclusive prefix sum of
//            cnt; exc sized for its total, 64 bf16 a tile)
PD_EXPORT
int pd_b12_pack(const void* w, uint32_t rows, uint32_t in_dim, void* tb, void* cnt,
                const void* rx, void* lo, void* cd, void* exc, uint32_t phase, void* stream) {
    if (rows == 0 || in_dim == 0) return 0;
    if ((in_dim & 63u) != 0u) return (int)cudaErrorInvalidValue;
    const cudaStream_t st = (cudaStream_t)stream;
    const size_t n = (size_t)rows * in_dim;
    const uint32_t blocks = 8u * pd_bf16_nk_sms();
    if (phase == 0u) {
        pd_b12_classify_kernel<<<blocks, 256, 0, st>>>((const uint16_t*)w, (uint16_t*)tb, n / 64u);
        pd_b12_rank_kernel<<<(rows + 255u) / 256u, 256, 0, st>>>((uint16_t*)tb, (uint32_t*)cnt, rows,
                                                                  in_dim / 64u);
    } else if (phase == 1u) {
        pd_b12_write_kernel<<<blocks, 256, 0, st>>>((const uint16_t*)w, (const uint16_t*)tb,
                                                     (const uint32_t*)rx, (uint8_t*)lo,
                                                     (uint8_t*)cd, (uint16_t*)exc, in_dim, n / 8u);
    } else {
        return (int)cudaErrorInvalidValue;
    }
    return pd_launch_status();
}
