// The bf16 GEMM of a walk of several rows - a prompt, a batched tick, a verify
// round - off activations narrowed once (slot 1182): a row's bits are the same in a call of 1 row or of 4096,
// whichever tile the width elects and whether the plane runs split over K or
// not. Included by pack.cu after gemm/bf16_dense.cuh, whose tile kernel, split
// planes and combine it launches.
//
// The association is the plane's shape alone: K in slabs of PD_BF16_SQ_SLAB
// columns, each summed in ascending k16 chunks into the element's own
// fragment, the slabs added in ascending order. Two forms compute it. A walk
// of few rows leaves most of the die idle (a [2048 -> 2048] plane at 128 rows
// is 64 blocks on 188 SMs, each walking 2048 columns one step after another),
// so its slabs run as blocks of their own and a combine adds them; a wide one
// fills the die with whole columns, and a block adds its own slabs.
//
// RTX PRO 6000 Blackwell (cc 12.0, 188 SMs), us, weights rotated through 0.4 GB,
// against slot 1091's f32 tiles at the same rows (the wide ones run on
// gemm/bf16_inv_tma.cuh's feed):
//                     128 rows      384 rows      1024 rows     4096 rows
//   [2048 ->  2048]   41 -> 10.1    43 -> 21      84 -> 39      275 -> 131
//   [4096 ->  2048]   82 -> 18      84 -> 42     169 -> 82      570 -> 271
//   [2048 ->  8192]   61 -> 33     162 -> 65     291 -> 149    1281 -> 577
//   [8192 ->   260]   12 ->  9      22 -> 16      61 ->  35     409 -> 138
// cuBLAS 13 on the same operands: 10.1 / 19 / 37 / 127, 18 / 37 / 82 / 253,
// 28 / 72 / 145 / 530 and 9 / 17 / 34 / 119.
// and at a tick's widths against the K-split tiles that serve it (the same
// slabs, so the same bits):
//                      8 rows       16 rows       32 rows       64 rows
//   [2048 ->  2048]   6.4 -> 5.3   7.6 -> 5.5    8.2 -> 6.2   14.1 -> 7.5
//   [2048 ->  4096]   8.6 -> 7.5    13 -> 7.9     14 -> 9.5     21 -> 11
//   [8192 ->   260]   5.6 -> 4.8   6.6 -> 4.9    8.1 -> 5.9    8.6 -> 7.3
// A narrowing launch is 2 us; the norm and the mix in front of the walk's
// widest planes write theirs at the store.

// Another landing for the first segment of a plane split over K: its rows
// scaled by `by`, through silu and narrowed, as the plane behind a
// hyper-connection's low-rank one reads them (gemm/bf16_hc.cuh).
struct PdInvLow {
    __nv_bfloat16* y = nullptr;
    float by = 1.0f;
};

// pd_bf16_ks_combine_kernel's sums, with pd_q4x_scale_silu and the narrowing
// on the first `oq` of a row.
__global__ void pd_bf16_ks_low_kernel(const float* __restrict__ part, __nv_bfloat16* __restrict__ low,
                                      float* __restrict__ yb, uint32_t n, uint32_t slabs, uint32_t oq,
                                      uint32_t ob, float by) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint32_t z = 0; z < slabs; ++z) acc += part[(size_t)z * n + i];
    const uint32_t m = oq + ob, r = i % m, c = i / m;
    if (r < oq) {
        const float s = acc * by;
        low[(size_t)c * oq + r] = __float2bfloat16(s * pd_q4x_sig(s));
    } else {
        yb[(size_t)c * ob + (r - oq)] = acc;
    }
}

template <uint32_t BM, uint32_t BN, uint32_t NW, uint32_t ST, uint32_t KT,
          uint32_t RG, uint32_t CG>
static int pd_bf16_inv_cfg(const __nv_bfloat16* w, const float* bias, const float* xb, float* ya,
                           float* yb, uint32_t in_dim, uint32_t oq, uint32_t ob, uint32_t batch,
                           float* part, uint32_t slabs, PdInvLow low, cudaStream_t st) {
    constexpr uint32_t smem = ST * (BM + BN) * (KT + 8u) * 2u;
    const uint32_t m = oq + ob;
    const dim3 grid((m + BM - 1u) / BM, (batch + BN - 1u) / BN);
    PD_DEV_STATIC(bool, set, false);
    // split | one block, whole output | one block, two segments
    auto ks = pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, true, false, false, false,
                                      true>;
    auto one = pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, false, false, false, false,
                                       false, true, false, true>;
    auto two = pd_bf16_gemm_mma_kernel<BM, BN, NW, ST, KT, RG, CG, true, false, false, false,
                                       false, true, false, true>;
    if (!set) {
        cudaFuncSetAttribute(ks, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(one, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(two, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    if (part) {
        ks<<<dim3(grid.x, grid.y, slabs), NW * 32u, smem, st>>>(
            w, xb, nullptr, part, in_dim, m, batch, nullptr, nullptr, 0u, 0u);
        const uint32_t n = m * batch;
        if (low.y)
            pd_bf16_ks_low_kernel<<<(n + 255u) / 256u, 256, 0, st>>>(part, low.y, yb, n, slabs, oq, ob, low.by);
        else pd_bf16_ks_combine_kernel<<<(n + 255u) / 256u, 256, 0, st>>>(
            part, bias, ya, yb, yb, n, slabs, m, oq, ob);
    } else if (yb) {
        two<<<grid, NW * 32u, smem, st>>>(w, xb, bias, ya, in_dim, m, batch, yb, yb, oq, ob);
    } else {
        one<<<grid, NW * 32u, smem, st>>>(w, xb, bias, ya, in_dim, m, batch, nullptr, nullptr, 0u,
                                          0u);
    }
    return (int)cudaGetLastError();
}

// ---- which tile, and whole columns or split -----------------------------------
// A launch runs its blocks in rounds of one an SM (every tile below stages more
// than half of an SM's shared memory). A round costs the tile's own time a slab
// of K it walks, or, once most of the die is at work, its blocks' share of the
// L2's traffic, whichever is longer; a split launch adds its combine. In 0.1 us
// on an RTX PRO 6000 Blackwell (cc 12.0, 188 SMs), fitted to 160 shapes from
// [2048 -> 512] at 72 rows to [2048 -> 8192] at 4096: the cheapest by it was
// within 2 % of the fastest of them on average.
struct PdInvTile { uint32_t bm, bn, slab, full; };   // full: a round of the whole die, a slab
static const PdInvTile PD_BF16_INV_TILES[5] = {
    {64u, 64u, 35u, 65u},      // cp.async
    {128u, 64u, 48u, 82u},     // the rest by TMA
    {128u, 128u, 84u, 138u},
    {144u, 128u, 102u, 169u},  // the 260 rows of an [8192 -> 260] plane in two
    {192u, 128u, 132u, 209u}};

struct PdInvPick { uint32_t tile; uint64_t cost; };
static PdInvPick pd_bf16_inv_pick(uint32_t m, uint32_t rows, uint32_t slabs, bool split, bool tma, uint32_t sm) {
    PdInvPick best{0u, ~0ull};
    for (uint32_t i = 0; i < (tma ? 5u : 1u); ++i) {
        const PdInvTile& t = PD_BF16_INV_TILES[i];
        const uint64_t blocks = (uint64_t)((m + t.bm - 1u) / t.bm) * ((rows + t.bn - 1u) / t.bn) * (split ? slabs : 1u);
        const uint64_t round = t.slab > t.full ? t.slab : t.full, left = blocks % sm * t.full / sm;
        uint64_t cost = blocks / sm * round + (blocks % sm ? (left > t.slab ? left : t.slab) : 0u);
        cost = split ? cost + 20u + (uint64_t)m * rows * slabs * 11u / 2000000u : cost * slabs;
        if (cost < best.cost) best = {i, cost};
    }
    return best;
}

// A launch on one of the TMA tiles; the split form as pd_bf16_inv_cfg's.
static int pd_bf16_inv_tma(uint32_t tile, const void* w, const float* bias, const void* x, float* ya, float* yb,
                           uint32_t in_dim, uint32_t oq, uint32_t ob, uint32_t rows, float* part, uint32_t slabs,
                           PdInvLow low, cudaStream_t st) {
#ifdef PD_BF16_IT_HOST
    const uint32_t m = oq + ob, n = m * rows;
    float* y = part ? part : ya;
    auto go = [&](auto ks) {
        constexpr bool KS = decltype(ks)::value;
        switch (tile) {
            case 1u: return pd_bf16_inv_tma_go<128u, 64u, 4u, 2u, KS>(w, bias, x, y, yb, in_dim, oq, m, rows, slabs, st);
            case 2u: return pd_bf16_inv_tma_go<128u, 128u, 4u, 4u, KS>(w, bias, x, y, yb, in_dim, oq, m, rows, slabs, st);
            case 3u: return pd_bf16_inv_tma_go<144u, 128u, 9u, 2u, KS>(w, bias, x, y, yb, in_dim, oq, m, rows, slabs, st);
            default: return pd_bf16_inv_tma_go<192u, 128u, 6u, 4u, KS>(w, bias, x, y, yb, in_dim, oq, m, rows, slabs, st);
        }
    };
    if (!part) return go(std::false_type{});
    const int r = go(std::true_type{});
    if (r) return r;
    if (low.y)
        pd_bf16_ks_low_kernel<<<(n + 255u) / 256u, 256, 0, st>>>(part, low.y, yb, n, slabs, oq, ob, low.by);
    else
        pd_bf16_ks_combine_kernel<<<(n + 255u) / 256u, 256, 0, st>>>(part, bias, ya, yb, yb, n, slabs, m, oq, ob);
    return (int)cudaGetLastError();
#else
    (void)tile; (void)w; (void)bias; (void)x; (void)ya; (void)yb; (void)in_dim; (void)oq; (void)ob; (void)rows;
    (void)part; (void)slabs; (void)low; (void)st;
    return -2;
#endif
}

// What the card gives a launch: its SMs, and whether a TMA tile can run.
struct PdInvDie { int sms; bool tma; };
static PdInvDie pd_bf16_inv_die() {
    PD_DEV_STATIC(PdInvDie, die, PdInvDie{});
    if (die.sms == 0) {
        int dev = 0, major = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
#ifdef PD_BF16_IT_HOST
        die.tma = major >= 9 && pd_tmap_encode() != nullptr;
#endif
        die.sms = n > 0 ? n : 128;
    }
    return die;
}

// Slot 1182: ya [batch, oq] and, with ob, yb [batch, ob] = x W^T + bias, W
// [oq + ob, in_dim] bf16 and xb [batch, in_dim] bf16 (convert_f32_bf16's
// rounding). `yb` null with ob 0. -2 = declined, by shape only.
// With `low` the first segment lands there instead of in `ya`, and a plane of
// one slab is declined.
static int pd_bf16_inv_go(const void* w, const void* bias, const void* xb, void* ya, void* yb,
                          uint32_t in_dim, uint32_t oq, uint32_t ob, uint32_t batch, PdInvLow low,
                          void* stream) {
    if (in_dim == 0u || oq == 0u || batch == 0u) return 0;
    if ((in_dim & 15u) || (ob != 0u) != (yb != nullptr) || (bias && ob)) return -2;
    cudaStream_t st = (cudaStream_t)stream;
    const PdInvDie die = pd_bf16_inv_die();
    const uint32_t sm = (uint32_t)die.sms, m = oq + ob;
    const bool tma = die.tma && (in_dim & 63u) == 0u && (((uintptr_t)w | (uintptr_t)xb) & 15u) == 0u;
    const uint32_t slabs = (in_dim + PD_BF16_SQ_SLAB - 1u) / PD_BF16_SQ_SLAB;
    pd_bf16ks_pool_dev[pd_dev()].ready(st, sizeof(float) * PD_BF16KS_ELEMS);
    float* part = nullptr;
    uint32_t step = batch;
    // a tick's rows go in one launch, a prompt's in launches of whole 128s
    if (slabs >= 2u && m * slabs * (batch <= 64u ? batch : 128u) <= PD_BF16KS_ELEMS) {
        // even launches of as many rows as the partials plane holds
        const uint32_t fit = PD_BF16KS_ELEMS / (m * slabs);
        const uint32_t n = (batch + fit - 1u) / fit;
        uint32_t s = n == 1u ? batch : ((batch + n - 1u) / n + 127u) & ~127u;
        while (s > fit) s -= 128u;
        bool split = low.y != nullptr;
        if (!split && batch <= 64u) {
            // a tick's rows: split while whole columns in 64 x 64 tiles are
            // under one block an SM (two thirds of one past 32 rows)
            const uint32_t u = (m + 63u) / 64u;
            split = !(u >= sm || (batch > 32u && 3u * u >= 2u * sm));
        } else if (!split) {
            uint64_t cost = batch / s * pd_bf16_inv_pick(m, s, slabs, true, tma, sm).cost;
            if (batch % s) cost += pd_bf16_inv_pick(m, batch % s, slabs, true, tma, sm).cost;
            split = cost < pd_bf16_inv_pick(m, batch, slabs, false, tma, sm).cost;
        }
        if (split && (part = pd_bf16ks_scr(st))) step = s;
    }
    if (low.y && !part) return -2;
    for (uint32_t at = 0; at < batch; at += step) {
        const uint32_t rows = batch - at < step ? batch - at : step;
        const auto* wp = (const __nv_bfloat16*)w;
        const auto* x = (const __nv_bfloat16*)xb + (size_t)at * in_dim;
        const float* xf = (const float*)x;   // (a bf16 plane behind the kernel's f32 parameter)
        float* a = (float*)ya + (size_t)at * oq;
        float* b = yb ? (float*)yb + (size_t)at * ob : nullptr;
        const float* bi = (const float*)bias;
        const PdInvLow l{low.y ? low.y + (size_t)at * oq : nullptr, low.by};
        const uint32_t tile = rows <= 64u ? 0u : pd_bf16_inv_pick(m, rows, slabs, part != nullptr, tma, sm).tile;
        int r;
        if (rows <= 16u)
            r = pd_bf16_inv_cfg<64u, 16u, 4u, 3u, 64u, 2u, 1u>(wp, bi, xf, a, b, in_dim, oq, ob, rows, part, slabs, l, st);
        else if (rows <= 32u)
            r = pd_bf16_inv_cfg<64u, 32u, 8u, 3u, 64u, 2u, 1u>(wp, bi, xf, a, b, in_dim, oq, ob, rows, part, slabs, l, st);
        else if (tile == 0u && (tma || rows <= 128u))
            r = pd_bf16_inv_cfg<64u, 64u, 8u, 3u, 64u, 2u, 2u>(wp, bi, xf, a, b, in_dim, oq, ob, rows, part, slabs, l, st);
        else if (tile == 0u)   // no TMA here: the coarse cp.async tile
            r = pd_bf16_inv_cfg<128u, 128u, 8u, 2u, 64u, 4u, 4u>(wp, bi, xf, a, b, in_dim, oq, ob, rows, part, slabs, l, st);
        else
            r = pd_bf16_inv_tma(tile, w, bi, x, a, b, in_dim, oq, ob, rows, part, slabs, l, st);
        if (r) return r;
    }
    return 0;
}

PD_EXPORT
int pd_bf16_gemm_inv16(const void* w, const void* bias, const void* xb, void* ya, void* yb,
                       uint32_t in_dim, uint32_t oq, uint32_t ob, uint32_t batch, void* stream) {
    return pd_bf16_inv_go(w, bias, xb, ya, yb, in_dim, oq, ob, batch, PdInvLow{}, stream);
}
