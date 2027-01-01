// f32_mv_batch.cuh - pd_matvec_f32_batch, the f32 [out x in] batch matvec's launcher: which arm a
// row count and plane shape take (the tf32 / K-split / tiled GEMM rungs for prefill-wide batches,
// the K-staged tile, the warp-per-row tile, the block-reduce kernel for decode rows).
// Textually-included segment of the single pack translation unit, right after gemm/f32_qkv.cuh,
// whose kernels it launches.
#pragma once

PD_EXPORT
int pd_matvec_f32_batch(const void* w, const void* x, void* out, uint32_t in_dim,
                        uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || batch == 0) return 0;
    // Large-batch (prefill-chunk) router: tiled GEMM instead of the matvec
    // tile - see pd_gemm_f32_nt_kernel. Alignment: BN|out_dim, 4|in_dim's
    // float4 loads, BK|in_dim. It reassociates the K walk against the matvec
    // tile, which is why it waited for a gate rather than defaulting.
    //
    // ELECTED on small dies from 2026-09-16 (GB10, 48 SMs): qwen4exp's router
    // is [2560 -> 512] f32 at 1024 rows, and the matvec tile re-reads x per
    // output tile - 0.996 ms a layer against a ~0.08 ms traffic floor, 47.8 ms
    // of a 725 ms prefill walk. On this arm the same launch is 0.389 (18.7 a
    // walk): -61%, walk 725.5 -> 694.1, prefill 749.5 -> 711.4 ms and 1366 ->
    // 1440 tok/s, all 128 golden tokens and seed 6184 intact. `rg_min` still
    // holds the row floor, so decode and small chunks keep the matvec tile.
    static const bool rgemm = pd_env("PADDOCK_ROUTER_GEMM") != nullptr;
    // skinny-out K-split rung (pd_gemm_f32_nt_ks_kernel above): exact-f32
    // FMA per window, deterministic combine; refills the wave the decay/ba
    // plane class (out <= 128) leaves idle. Opt-in until gated.
    static const bool nt_ks = pd_env("PADDOCK_F32NT_KS") != nullptr;
    // tf32 rung (ba - kernel above): PADDOCK_BA_TF32=1 arms the
    // 3xTF32 arm, ="p1" the single-tf32 arm. Replaces nt_ks across the whole
    // batch>=1024 band: faster at every grid (the 1.3-wave tail zone still
    // halves nt_ks's wall) and ALLOCATION-FREE - nt_ks's per-call
    // cudaMallocAsync was the c16 ctl legs' ~865 ms TTFT p90 straggler class
    // (arm legs read p90 153-155 on the same boots).
    static const int ba_tf32 = [] {
        const char* e = pd_env("PADDOCK_BA_TF32");
        return e ? (e[0] == 'p' ? 1 : (atoi(e) != 0 ? 3 : 0)) : 0;
    }();
    // PADDOCK_ROUTER_GEMM_MIN (bench/A-B): the row floor the three tiled
    // arms engage at (default 1024, the big-die measurement)
    static const uint32_t rg_min = [] {
        const char* e = pd_env("PADDOCK_ROUTER_GEMM_MIN");
        return e ? (uint32_t)atoi(e) : 1024u;
    }();
    if (ba_tf32 && batch >= rg_min && out_dim <= 128u && (out_dim % 32u) == 0u &&
        (in_dim % PD_RGEMM_BK) == 0u) {
        dim3 grid((batch + 31u) / 32u, out_dim / 32u);
        if (ba_tf32 == 1)
            pd_gemm_tf32_nt_kernel<1u><<<grid, 128, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim,
                batch);
        else
            pd_gemm_tf32_nt_kernel<3u><<<grid, 128, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim,
                batch);
        return pd_launch_status();
    }
    // Small dies (< 128 SMs, GB10 2026-09-08): the K-split arm is the
    // election for skinny-out planes from 256 rows, no env needed. The
    // qwen3.8-27b alpha/beta plane ([96 x 5120] f32, 48 layers) on the tile
    // matvec re-reads x 12x and w 255x per launch (~760 MB through a 24 MB
    // L2 for a 23 MB problem): 516 us at 1017 rows, 284 at 512, 153 at
    // 256. Measured on the same die (bench/skinny_f32_gb10_bench.cu, best
    // of 8): K-split 199 / 135 / 95 us, 3xTF32 200 / 137 / 108, exact-f32
    // tiles 227 / 180 / 168. Exact f32 FMA in a fixed-order combine (the
    // regroup class the tile matvec itself ships under - the token gates
    // arbitrate); the big-die floors are untouched.
    PD_DEV_STATIC(int, nsm_sk, 0);
    if (nsm_sk == 0) { int d = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&nsm_sk, cudaDevAttrMultiProcessorCount, d); if (nsm_sk <= 0) nsm_sk = 148; }
    const bool ks_small = nsm_sk < 128 && batch >= 256u && pd_env("PADDOCK_NO_F32NT_KS") == nullptr;
    if ((nt_ks || ks_small) && (ks_small || batch >= rg_min) && out_dim <= 128u && (out_dim % 32u) == 0u &&
        (in_dim % PD_RGEMM_BK) == 0u) {
        const uint32_t base = ((batch + 63u) / 64u) * (out_dim / 32u);
        const uint32_t S = base >= 376u ? 1u : (376u + base - 1u) / base > 16u ? 16u : (376u + base - 1u) / base;
        // S == 1 (the grid already fills, from ~6k rows on 48 SMs) takes the
        // same tiled kernel as one K window rather than falling through to
        // the tile matvec, whose per-output x re-reads fall off L2 at that
        // width (router 128 x 2688 at 7556 rows: 45 ms per 23-layer request
        // against ~4 on the tile; GB10 2026-09-11). Same regroup class as
        // the S >= 2 windows the band already ships.
        // PADDOCK_NO_F32NT_KS1 pins the S == 1 case alone to the tile matvec
        // (the pre-2026-09-11 route at >= 6k rows) - the narrow A/B; the
        // broad PADDOCK_NO_F32NT_KS also pins the S >= 2 windows.
        static const bool no_ks1 = pd_env("PADDOCK_NO_F32NT_KS1") != nullptr;
        if (S >= 2u || (ks_small && !no_ks1))
            return pd_f32nt_ks_go((const float*)w, (const float*)x, (float*)out,
                                  in_dim, out_dim, batch, S, (cudaStream_t)stream);
    }
    const bool rgemm_small = nsm_sk < 128 && pd_env("PADDOCK_NO_ROUTER_GEMM") == nullptr;
    // Small dies take the tiled arm from 384 rows, not 1024 (GB10
    // 2026-12-10): a short prompt's walk sat under the big-die floor and paid
    // the matvec tile's per-output-tile x re-reads - Qwen4's router [2048 ->
    // 256] at 880 rows 0.35 ms a layer, TTFT 311 -> 305 ms on that one change
    // (294 -> 287 beside the MoE pair's lower fill), 405 rows 216 -> 214.
    // Below 384 nothing was measured, so the matvec tile keeps it; an
    // explicit PADDOCK_ROUTER_GEMM_MIN still sets the floor everywhere.
    static const uint32_t rg_floor =
        pd_env("PADDOCK_ROUTER_GEMM_MIN") == nullptr && nsm_sk < 128 ? 384u : rg_min;
    if ((rgemm || rgemm_small) && batch >= rg_floor && (out_dim % 32u) == 0u &&
        (in_dim % PD_RGEMM_BK) == 0u) {
        // Tile by GRID FILL. Per output element the K walk (k0 chunks, kk
        // ascending, one owning thread) is tile-size-invariant, so every
        // rung is BIT-IDENTICAL - BM/BN only choose the owner. 64x64 was
        // the original pick (86 us @ router/2048 vs matvec 269 = 3.1x) but
        // its ceiling was grid fill: router = 128 blocks on a 188-SM die,
        // the alpha/beta plane (out 64) a catastrophic 32. Halving BM (and
        // BN when out allows) restores the wave: fewer rows/block = more
        // blocks, same L2-resident skinny weight.
        const uint32_t b44 = ((batch + 63u) / 64u) * (out_dim / 64u);
        // 128 x 128 (8 x 8 a thread) once that still fills two blocks an SM:
        // a quarter of the 4 x 4 tile's operand loads per FMA. Flint's router
        // ([2048 -> 256] f32 at 8192 rows, GB10) 1.106 -> 0.717 ms; double-
        // buffering it measured slower (the second buffer costs a block).
        const uint32_t b88 = ((batch + 127u) / 128u) * (out_dim / 128u);
        if ((out_dim % 128u) == 0u && b88 >= 2u * (uint32_t)nsm_sk) {
            dim3 grid((batch + 127u) / 128u, out_dim / 128u);
            pd_gemm_f32_nt_kernel<8u, 8u><<<grid, 256, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        } else if (b44 >= 160u) {
            dim3 grid((batch + 63u) / 64u, out_dim / 64u);
            pd_gemm_f32_nt_kernel<4u, 4u><<<grid, 256, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        } else if ((out_dim % 64u) == 0u &&
                   ((batch + 31u) / 32u) * (out_dim / 64u) >= 160u) {
            dim3 grid((batch + 31u) / 32u, out_dim / 64u);
            pd_gemm_f32_nt_kernel<2u, 4u><<<grid, 256, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        } else {
            dim3 grid((batch + 31u) / 32u, out_dim / 32u);
            pd_gemm_f32_nt_kernel<2u, 2u><<<grid, 256, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        }
        return pd_launch_status();
    }
    if (pd_mv_staged_go(w, x, out, in_dim, out_dim, batch, (cudaStream_t)stream)) return pd_launch_status();
    if (batch >= 16u && (out_dim & 7u) == 0u) {
        // Fill the die. The tile grid is (out_dim/8) x ceil(batch/TT), and for
        // the MoE router (out = n_expert = 128) at the decode band that is
        // 16x8 = 128 blocks on a 188-SM part -- 0.34 waves, so the 88-iteration
        // K walk is almost pure exposed latency (~22x this shape's byte floor).
        // Shrinking TT multiplies the block count, and per-token sums are
        // TT-invariant (same i stride, same shfl tree) so every TT is
        // BIT-EXACT: it only trades extra (L2-resident) weight re-reads for
        // wave occupancy. Which way that trade goes is empirical, so TT stays
        // 4 until the sweep says otherwise -- PADDOCK_ROUTER_TT pins it for the
        // A/B and default behaviour is unchanged.
        // SWEPT on the A4B c32 shape (out=128, in=2816, batch=32),
        // 2 interleaved reps each, output throughput:
        //   TT=4  128 blocks  control
        //   TT=2  256 blocks  +1.17%
        //   TT=1  512 blocks  -2.30%
        // So fill-the-die is not monotonic: the second halving's extra weight
        // re-reads (32x the router plane per layer instead of 8x) overtake what
        // the wave fill buys. A "shrink until blocks >= 376" rule would have
        // picked TT=1 and cost 2.3% -- hence one step only, when TT=4 underfills.
        static const int tt_env = pd_env("PADDOCK_ROUTER_TT") ? atoi(pd_env("PADDOCK_ROUTER_TT")) : 0;
        const uint32_t cols = out_dim / 8u;
        const uint32_t tt = (tt_env == 1 || tt_env == 2 || tt_env == 4)
                                ? (uint32_t)tt_env
                                : (cols * ((batch + 3u) / 4u) < 376u ? 2u : 4u);
        dim3 grid(cols, (batch + tt - 1u) / tt);
        if (tt == 1u)
            pd_matvec_f32_tile_kernel<1u><<<grid, 256, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        else if (tt == 2u)
            pd_matvec_f32_tile_kernel<2u><<<grid, 256, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        else
            pd_matvec_f32_tile_kernel<4u><<<grid, 256, 0, (cudaStream_t)stream>>>(
                (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        return pd_launch_status();
    }
    // BT adapts to fill the die: at b=8 a BT=8 grid is (128,1) = 0.7 waves of
    // pure latency (11.4 us in the c8 profile); BT=2 quadruples the blocks
    // for the same L2-resident weight. Per-token sums are BT-invariant.
    //
    // "for the same L2-RESIDENT weight" is the load-bearing clause, and it is
    // false for the qwen4_exp router. Both elections below were swept on
    // laguna's [in=2816, out=128] plane -- 1.44 MB, which stays in L2 across
    // the whole tick, so gridY re-reads cost L2 bandwidth and buying blocks
    // with them is free. qwen4_exp routes over 513 rows of 2560: a 5.25 MB
    // plane, 48 DISTINCT ones per tick, and ~290 MB of other weights streams
    // between two consecutive routers -- so every gridY re-read is a DRAM
    // re-read. Measured in the c8 serve profile (nsys, median tick): grid
    // (512,4), 18.80 us/launch, 903 us/tick, 21 MB of traffic for a 5.25 MB
    // plane -- 0.28 TB/s, where one bf16 router GEMM reads the plane once.
    //
    // BT is therefore PINNABLE while the two regimes are measured apart. The
    // pin is bit-exact by the same argument the elections already carry (same
    // per-thread i stride, same shfl tree, same serial cross-warp sum), so it
    // trades DRAM re-reads against block count and nothing else.
    static const char* bt_e = pd_env("PADDOCK_MATVEC_BT");
    static const int bt_pin = bt_e ? atoi(bt_e) : 0;
    const uint32_t bt = (bt_pin == 2 || bt_pin == 4 || bt_pin == 8 || bt_pin == 16)
                            ? (uint32_t)bt_pin
                            : (batch < 16u ? 2u : 4u);
    dim3 grid(out_dim, (batch + bt - 1u) / bt);
    switch (bt) {
    case 16u:
        pd_pdl_go(pd_matvec_f32_batch_kernel<16u>, grid, 256, 0u, (cudaStream_t)stream,
            (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        break;
    case 8u:
        pd_pdl_go(pd_matvec_f32_batch_kernel<8u>, grid, 256, 0u, (cudaStream_t)stream,
            (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        break;
    case 4u:
        // BT=4 (was 8): at c32 the 8-token tile ran 18.5 us/layer - the 8
        // in-flight x rows starve the per-thread load pipe; 4 doubles the
        // block count for the same L2-resident weight. Per-token sums are
        // BT-invariant (same i stride) - bit-exact across BT.
        pd_pdl_go(pd_matvec_f32_batch_kernel<4u>, grid, 256, 0u, (cudaStream_t)stream,
            (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        break;
    default:
        pd_pdl_go(pd_matvec_f32_batch_kernel<2u>, grid, 256, 0u, (cudaStream_t)stream,
            (const float*)w, (const float*)x, (float*)out, in_dim, out_dim, batch);
        break;
    }
    return pd_launch_status();
}

// The exact walk's twin of the decode-row kernel above (pd_matvec_f32_batch_kernel, which slot
// 1176 below still runs to 8 rows): WR output rows a block, BT rows of x a launch group, so
// each step's x loads serve WR rows and one launch carries a whole verify.
// Every (row, token) keeps pd_matvec_f32_batch_body's walk - thread tid sums i = tid, tid +
// 256, ... ascending, one FMA a step, U steps' loads issued ahead of their FMAs - its shuffle
// tree and its serial cross-warp sum, so its value is the body's bit for bit at any WR, BT or
// batch width (crates/paddock-engine/tests/gpu_f32_rows_exact.rs). Qwen4's router ([2048 ->
// 256] f32) at a 16-row verify was two launches, for a 2 MB plane.
//
// U, how many steps' loads go out ahead of their FMAs, moves no sum either: the
// FMAs keep their ascending order at any U. It is the walk's latency knob - at
// 2048 in, U 8 puts every load of a thread's walk in flight at once.
//
// The walk is a body so a fused launch can run it (slot 1210,
// moe/nvf4_expert.cuh). It reads an f32 plane or the bf16 plane that f32 one
// widens: a checkpoint that stores the plane in bf16 loads it into f32 exactly,
// so each bf16 weight widens to the f32 plane's value and every product - hence
// every sum - is the f32 walk's, off half the bytes.
__device__ __forceinline__ float pd_rows_x_w(const float* p) { return *p; }
__device__ __forceinline__ float pd_rows_x_w(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}

// out[t0 + b][o0 + r] for r < WR, b < nb: the block's WR output rows over its
// group's nb tokens. `xt` is the group's first x row, laundered by the caller
// (pd_pdl_after) and not __restrict__: a predecessor's plane. Every thread of
// the 256-thread block calls it.
template <typename W, uint32_t WR, uint32_t BT, uint32_t U = 2u>
__device__ __forceinline__ void pd_rows_x_body(const W* __restrict__ w,
                                               const float* xt,
                                               float* __restrict__ out, uint32_t in_dim,
                                               uint32_t out_dim, uint32_t o0, uint32_t t0,
                                               uint32_t nb) {
    constexpr uint32_t NTH = 256u;
    const uint32_t tid = threadIdx.x;
    // a ragged last block walks the plane's last row again (in bounds,
    // never stored): every thread reaches the barrier
    const W* rows[WR];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        rows[r] = w + (size_t)(o0 + r < out_dim ? o0 + r : out_dim - 1u) * in_dim;
    float acc[WR][BT];
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) acc[r][b] = 0.0f;
    uint32_t i = tid;
    for (; i + (U - 1u) * NTH < in_dim; i += U * NTH) {
        float wv[U][WR], xv[U][BT];
        #pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            #pragma unroll
            for (uint32_t r = 0; r < WR; ++r) wv[u][r] = pd_rows_x_w(rows[r] + i + u * NTH);
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b)
                xv[u][b] = b < nb ? xt[(size_t)b * in_dim + i + u * NTH] : 0.0f;
        }
        #pragma unroll
        for (uint32_t u = 0; u < U; ++u)
            #pragma unroll
            for (uint32_t b = 0; b < BT; ++b)
                if (b < nb) {
                    #pragma unroll
                    for (uint32_t r = 0; r < WR; ++r) acc[r][b] += wv[u][r] * xv[u][b];
                }
    }
    for (; i < in_dim; i += NTH) {
        float wv[WR];
        #pragma unroll
        for (uint32_t r = 0; r < WR; ++r) wv[r] = pd_rows_x_w(rows[r] + i);
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b)
            if (b < nb) {
                const float xb = xt[(size_t)b * in_dim + i];
                #pragma unroll
                for (uint32_t r = 0; r < WR; ++r) acc[r][b] += wv[r] * xb;
            }
    }
    __shared__ float wsum[NTH / 32u][WR][BT];
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    #pragma unroll
    for (uint32_t r = 0; r < WR; ++r)
        #pragma unroll
        for (uint32_t b = 0; b < BT; ++b) {
            float v = acc[r][b];
            for (uint32_t s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
            if (lane == 0) wsum[warp][r][b] = v;
        }
    __syncthreads();
    for (uint32_t j = tid; j < WR * BT; j += NTH) {
        const uint32_t r = j / BT, b = j % BT, o = o0 + r;
        if (b >= nb || o >= out_dim) continue;
        float v = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < NTH / 32u; ++k) v += wsum[k][r][b];
        out[(size_t)(t0 + b) * out_dim + o] = v;
    }
}

// grid = (ceil(out_dim / WR), ceil(batch / BT)), 256 threads.
template <uint32_t WR, uint32_t BT>
__global__ __launch_bounds__(256) void pd_matvec_f32_rows_x_kernel(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    PD_PDL_ARM();
    const uint32_t o0 = blockIdx.x * WR, t0 = blockIdx.y * BT;
    const uint32_t nb = batch - t0 < BT ? batch - t0 : BT;
    pd_rows_x_body<float, WR, BT>(w, pd_pdl_after(x) + (size_t)t0 * in_dim, out, in_dim, out_dim,
                                  o0, t0, nb);
}

// Slot 1176: out = W x over `batch` rows, each row pd_matvec_f32_batch's decode-row kernel's
// bits, any batch in one launch: past 8 rows the kernel above, to 8 rows the decode-row kernel
// itself. That one is the sooner at 2 and 4 rows; at 8 the router loses 1.0 us by it and GDN's
// plane gains 1.6 (GB10, us a launch at 2 / 4 / 8 rows, that kernel against the one above: the
// router [2048 -> 256] 10.4 / 11.0 / 14.0 against 12.4 / 12.5 / 13.0, GDN's alpha||beta
// [2048 -> 64] 4.0 / 3.9 / 4.3 against 4.3 / 4.3 / 5.9).
PD_EXPORT
int pd_matvec_f32_rows_exact(const void* w, const void* x, void* out, uint32_t in_dim,
                             uint32_t out_dim, uint32_t batch, void* stream) {
    if (out_dim == 0 || in_dim == 0 || batch == 0) return 0;
    if (batch <= 8u) return pd_matvec_f32_batch(w, x, out, in_dim, out_dim, batch, stream);
    PD_DEV_STATIC(uint32_t, sms, 0);
    if (sms == 0) {
        int dev = 0, c = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev);
        sms = c > 0 ? (uint32_t)c : 48u;
    }
    static const int wr_pin = pd_env("PADDOCK_F32X_WR") ? atoi(pd_env("PADDOCK_F32X_WR")) : 0;
    // Four output rows a block share each step's x loads, eight tokens a group:
    // Qwen4's router at a 16-row verify is 64 x 2 blocks reading 4 MB of weight
    // and 8 MB of x through L2, where the chunked decode kernel read 18 + 32 MB.
    // A narrow plane (GDN's [2048 -> 64] alpha||beta) halves WR until the grid
    // has a block an SM. PADDOCK_F32X_WR=1/2/4 pins it; every choice is the
    // same bits.
    constexpr uint32_t BT = 8u;
    const uint32_t groups = (batch + BT - 1u) / BT;
    uint32_t wr = 4u;
    if (wr_pin == 1 || wr_pin == 2 || wr_pin == 4) wr = (uint32_t)wr_pin;
    else
        while (wr > 1u && (out_dim + wr - 1u) / wr * groups < sms) wr >>= 1;
    const dim3 grid((out_dim + wr - 1u) / wr, groups);
    const cudaStream_t st = (cudaStream_t)stream;
    const float* wf = (const float*)w;
    const float* xf = (const float*)x;
    float* of = (float*)out;
#define PD_F32X_GO(WR)                                                                           \
    pd_pdl_go(pd_matvec_f32_rows_x_kernel<WR, BT>, grid, 256u, 0u, st, wf, xf, of, in_dim,      \
              out_dim, batch)
    if (wr == 4u) PD_F32X_GO(4u);
    else if (wr == 2u) PD_F32X_GO(2u);
    else PD_F32X_GO(1u);
#undef PD_F32X_GO
    return pd_launch_status();
}
