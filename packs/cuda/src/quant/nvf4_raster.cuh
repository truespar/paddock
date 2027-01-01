// quant/nvf4_raster.cuh - the f4 prefill tiles' CTA -> tile raster and its
// election (f4t in quant/nvf4.cuh, f4t2 in quant/nvf4_f4t2.cuh). Textually-
// included segment of the single pack translation unit, ahead of
// quant/nvf4.cuh; needs only pd_env (abi.cuh).

// The f4 prefill tiles' raster (2026-12-21, GB10): groups of gb batch tiles,
// and inside a group the batch tile fastest - so a run of consecutive CTAs
// shares a weight row block AND the group's activation rows stay in L2 while
// the weights stream past. gb >= the batch tile count is the old walk (one
// group, every weight tile against all batch tiles). That walk is right
// while the whole activation fits L2 - a gate|up plane over 2048 rows of
// K 6656 is 7.7 MB with its scales - and wrong past it: Muse's down (K
// 19968) is 23 MB over 2048 rows against a 24 MB L2 the 75 MB weight plane
// streams through, and every weight row block re-read the activations from
// DRAM. Only the CTA -> tile map moves; every tile's own k walk is untouched,
// so the output is bit-identical at every gb.
__device__ __forceinline__ void pd_f4_tile_rc(uint32_t tile, uint32_t nct, uint32_t nrt,
                                              uint32_t gb, uint32_t& row_base,
                                              uint32_t& col_base) {
    if (gb >= nct) {
        row_base = (tile / nct) * 128u;
        col_base = (tile % nct) * 128u;
        return;
    }
    const uint32_t per = nrt * gb;            // tiles in a full group
    const uint32_t g = tile / per;
    const uint32_t c0 = g * gb;
    const uint32_t w = nct - c0 < gb ? nct - c0 : gb;   // the last group may be narrower
    const uint32_t t = tile - g * per;
    row_base = (t / w) * 128u;
    col_base = (c0 + t % w) * 128u;
}

#ifdef PD_BS_HOST
// Batch tiles a raster group holds: as many 128-row activation tiles (codes
// + e4m3 scales, 72 B a K element) as fit half of L2, so the group's rows
// outlive the weight stream between their reuses (GB10, cold, bit-identical
// at every size: Muse's down at 2048 rows 2734 -> 2125 us with 8 tiles a
// group, 4096 rows 9386 -> 4185; 6 / 4 / 2 tiles lose to 8 - each group
// re-reads the whole weight plane - and the gate|up pair keeps its one
// group, 7.7 MB of activations). 0 from the bench override = elect;
// PADDOCK_NO_NVF4_F4_RASTER pins the one-group walk for A/B.
static uint32_t pd_f4_raster_override = 0u;
static uint32_t pd_f4_raster_gb(uint32_t in_dim, uint32_t nct) {
    if (pd_f4_raster_override) return pd_f4_raster_override;
    static const bool off = pd_env("PADDOCK_NO_NVF4_F4_RASTER") != nullptr;
    if (off) return nct;
    PD_DEV_STATIC(int, l2, -1);
    if (l2 < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0)
            l2 = 24 << 20;
    }
    const uint64_t per_tile = 72ull * in_dim;
    const uint64_t gb = ((uint64_t)l2 / 2u) / (per_tile ? per_tile : 1u);
    return gb < 1u ? 1u : (gb > nct ? nct : (uint32_t)gb);
}
#endif

#ifdef PD_BS_HOST
// Weight-box stages the f4 tiles prefetch into L2 ahead of their smem ring -
// f4tn's stream-ahead - at one or two batch tiles (<= 256 rows: a verify
// round's FFN), where a weight box has one or two readers and the DRAM queue
// depth is the CTAs' own. GB10, Muse's planes, cold, pf 0 -> 2: the down at
// 128 rows 473 -> 435 us, 256 rows 530 -> 506; the split gate|up 843 -> 801
// / 881 -> 865; bit-identical. 0 from the bench override = elect (-1 = force
// none); PADDOCK_NO_NVF4_F4_PF pins 0.
static int pd_f4_pf_override = 0;
static uint32_t pd_f4_prefetch_stages(uint32_t batch) {
    if (pd_f4_pf_override) return pd_f4_pf_override < 0 ? 0u : (uint32_t)pd_f4_pf_override;
    static const bool off = pd_env("PADDOCK_NO_NVF4_F4_PF") != nullptr;
    return (!off && batch <= 256u) ? 2u : 0u;
}
#endif

