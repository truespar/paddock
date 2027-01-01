// quant/nvf4_blocked.cuh - the BLOCKED layout of a W4A4 NVFP4 plane for the
// f4 TMA tiles (f4t, f4t2, f4tn). Textually-included segment of the single
// pack translation unit, after quant/nvf4_raster.cuh and before
// quant/nvf4.cuh (whose map builders and kernels use it); needs tma_desc.cuh.
//
// Why. The f4 tiles stage a weight box of 128 rows x 64 or 128 bytes a K
// step out of a row-major plane: 128 pieces of 64 / 128 B at the row stride
// (3328 B on Muse's gate / up, 9984 B on its down). A strided read of 64-B
// pieces streams ~200 GB/s on GB10, 128-B ones ~215, a contiguous stream
// ~243 (probe) - and at verify widths the FFN is that stream. Blocked, the
// codes are [row tile of 128][256-K chunk][128 rows][128 B] and the scales
// [row tile][chunk][128 rows][16 B]: every box a tile stages (128 x 128 B, or
// the 64-B half of a chunk, or a 64-row half) lies inside one contiguous
// 16 KB block (2 KB of scales). The tiles read it through 4D tensor maps with
// the boxes they always used, so the shared-memory images - and the sums -
// are the row-major plane's.
//
// The engine uploads a plane blocked and marks it here (slot 1111); the map
// builders and launchers ask `pd_nvf4_blocked` per plane. A kernel family
// without a blocked loader refuses a marked plane instead of reading it as
// rows.

struct PdNvf4Blk { const void* d; const void* s; uint32_t out, in; };
static PdNvf4Blk pd_nvf4_blk_reg_dev[PD_MAX_DEV][1024];
#define pd_nvf4_blk_reg (pd_nvf4_blk_reg_dev[pd_dev()])
static PdDevState<uint32_t> pd_nvf4_blk_n_dev{0u};
#define pd_nvf4_blk_n (pd_nvf4_blk_n_dev.v[pd_dev()])

// is (data, scale) a plane the engine uploaded blocked?
static inline bool pd_nvf4_blocked(const void* data, const void* scale) {
    for (uint32_t i = 0; i < pd_nvf4_blk_n; ++i)
        if (pd_nvf4_blk_reg[i].d == data && pd_nvf4_blk_reg[i].s == scale) return true;
    return false;
}

// Slot 1111: mark a plane the engine uploaded blocked (out_dim % 128, in_dim
// % 256). Re-marking is a no-op; -2 off that geometry or past the registry.
PD_EXPORT
int pd_nvf4_blocked_mark(const void* data, const void* scale, uint32_t out_dim, uint32_t in_dim) {
    if ((out_dim & 127u) != 0u || (in_dim & 255u) != 0u || !data || !scale) return -2;
    if (pd_nvf4_blocked(data, scale)) return 0;
    if (pd_nvf4_blk_n >= 1024u) return -2;
    pd_nvf4_blk_reg[pd_nvf4_blk_n++] = PdNvf4Blk{data, scale, out_dim, in_dim};
    return 0;
}

#ifdef PD_BS_HOST
// A blocked plane's 4D map: dims {row bytes (128 codes / 16 scales), 128 rows,
// 256-K chunks, row tiles}, the given box over the first two (the chunk and
// tile dims 1 deep).
static bool pd_tmap_blk(CUtensorMap* m, const void* base, uint32_t out_dim, uint32_t in_dim,
                        uint32_t row_bytes, uint32_t box_inner, uint32_t box_rows,
                        CUtensorMapSwizzle swz) {
    pd_tmap_encode_fn enc = pd_tmap_encode();
    if (!enc || ((uintptr_t)base & 15u)) return false;
    const cuuint64_t nkc = in_dim / 256u, nrt = out_dim / 128u;
    const cuuint64_t gdim[4] = {row_bytes, 128u, nkc, nrt};
    const cuuint64_t gstride[3] = {row_bytes, (cuuint64_t)row_bytes * 128u,
                                   (cuuint64_t)row_bytes * 128u * nkc};
    const cuuint32_t box[4] = {box_inner, box_rows, 1u, 1u};
    const cuuint32_t es[4] = {1u, 1u, 1u, 1u};
    return enc(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4u, (void*)base, gdim, gstride, box, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
#endif

// A weight box (codes: RB 128, kb = the K offset in bytes; scales: RB 16, kb
// = the scale-byte offset) at weight row `row` into `dst`, completing on
// `mbar`: the 2D row-major map, or the blocked plane's 4D one.
template <uint32_t RB>
__device__ __forceinline__ void pd_f4b_load(uint32_t dst, const void* map, int kb, int row,
                                            uint32_t mbar, uint32_t blk) {
    if (blk) {
        asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3, %4, %5}], [%6];" ::"r"(dst), "l"(map),
                     "r"(kb & (int)(RB - 1u)), "r"(row & 127), "r"(kb / (int)RB), "r"(row >> 7),
                     "r"(mbar) : "memory");
    } else {
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];" ::"r"(dst), "l"(map), "r"(kb), "r"(row),
                     "r"(mbar) : "memory");
    }
}

// the same box asked into L2 only (the tiles' stream-ahead)
template <uint32_t RB>
__device__ __forceinline__ void pd_f4b_prefetch(const void* map, int kb, int row, uint32_t blk) {
    if (blk) {
        asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];"
                     ::"l"(map), "r"(kb & (int)(RB - 1u)), "r"(row & 127), "r"(kb / (int)RB),
                     "r"(row >> 7) : "memory");
    } else {
        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];"
                     ::"l"(map), "r"(kb), "r"(row) : "memory");
    }
}
