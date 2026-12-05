//! Kolibri 1.1's sparse-attention op wrappers - pack slots 1015-1020: the
//! NVFP4 rounding its sparse layers were trained with, and the selection -
//! routing queries, block summaries, the indexer's scores, the top-k select,
//! the gather attention.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::f16;

use super::error::check;
use super::{GpuError, GpuExecutor};

impl GpuExecutor {
    /// Whether the pack carries slot 1015.
    pub fn has_kolibri11_round_nvfp4(&self) -> bool {
        self.kernels.kolibri11_round_nvfp4.is_some()
    }

    /// Slot 1015: the first `groups` groups of 16 values of `x` rounded to
    /// NVFP4 and back, in place - scale = e4m3(max(amax / 6, 2^-9)), value =
    /// scale * e2m1(x / scale), both to nearest even, saturated.
    pub fn kolibri11_round_nvfp4(
        &self,
        x: &mut CudaSlice<f32>,
        groups: u32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_round_nvfp4
            .ok_or(GpuError::MissingOp("kolibri11_round_nvfp4"))?;
        if groups as usize * 16 > x.len() {
            return Err(GpuError::Unsupported(
                "kolibri11_round_nvfp4: groups past the plane".into(),
            ));
        }
        let (xp, _g) = x.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1015), the range checked above
        check(unsafe { f(xp as *mut _, groups, self.stream_ptr()) })
    }

    /// Whether the pack carries the selection (slots 1016-1020).
    pub fn has_kolibri11_select(&self) -> bool {
        let k = &self.kernels;
        k.kolibri11_q_route.is_some()
            && k.kolibri11_block_summary.is_some()
            && k.kolibri11_index_scores.is_some()
            && k.kolibri11_topk.is_some()
            && k.kolibri11_sparse_attn.is_some()
    }

    /// Slot 1016: each of `rows` rows' first 12 query heads of `q` (f32,
    /// `q_stride` a row), NVFP4-rounded, into `qr` (f16 [rows][12][128]).
    pub fn kolibri11_q_route(
        &self,
        q: &CudaSlice<f32>,
        qr: &mut CudaSlice<f16>,
        q_stride: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_q_route
            .ok_or(GpuError::MissingOp("kolibri11_q_route"))?;
        if rows * q_stride > q.len() || rows * 12 * 128 > qr.len() {
            return Err(GpuError::Unsupported("kolibri11_q_route: planes".into()));
        }
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (rp, _g2) = qr.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1016), extents checked above
        check(unsafe {
            f(
                qp as *const _,
                rp as *mut _,
                q_stride as u32,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1017: the block summaries of the blocks the rows' positions
    /// complete, out of the K pool `kpool` (f16 [blocks][16][kv_dim]) into
    /// `summ` (f16 [blocks][128]).
    #[allow(clippy::too_many_arguments)]
    pub fn kolibri11_block_summary(
        &self,
        kpool: &CudaSlice<u8>,
        summ: &mut CudaSlice<f16>,
        (pos, slots): (&CudaSlice<u32>, &CudaSlice<u32>),
        (bt, bps): (&CudaSlice<u32>, usize),
        kv_dim: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_block_summary
            .ok_or(GpuError::MissingOp("kolibri11_block_summary"))?;
        let (kp, _g1) = kpool.device_ptr(&self.stream);
        let (sp, _g2) = summ.device_ptr_mut(&self.stream);
        let (pp, _g3) = pos.device_ptr(&self.stream);
        let (lp, _g4) = slots.device_ptr(&self.stream);
        let (bp, _g5) = bt.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1017); the summaries plane holds one row
        // a pool block, the caller's lane sizes both from the same pool
        check(unsafe {
            f(
                kp as *const _,
                sp as *mut _,
                pp as *const _,
                lp as *const _,
                bp as *const _,
                bps as u32,
                kv_dim as u32,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1018: the indexer's scores of `rows` rows' candidates (mode 0
    /// the positions [8, p - 128], 1 the row's `pool` blocks, 2 its complete
    /// blocks over `keys` = the summaries; modes 0 / 1 read `keys` = the K
    /// pool), into `out` [rows][out_stride] f32, `max_c` bounding any row's
    /// candidates.
    #[allow(clippy::too_many_arguments)]
    pub fn kolibri11_index_scores<K>(
        &self,
        qr: &CudaSlice<f16>,
        keys: (&CudaSlice<K>, u32),
        (pos, slots): (&CudaSlice<u32>, &CudaSlice<u32>),
        (bt, bps, kv_dim): (&CudaSlice<u32>, usize, usize),
        pool: Option<(&CudaSlice<u32>, usize)>,
        w: f32,
        (out, out_stride): (&mut CudaSlice<f32>, usize),
        rows: usize,
        max_c: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_index_scores
            .ok_or(GpuError::MissingOp("kolibri11_index_scores"))?;
        if rows * out_stride > out.len() || max_c > out_stride {
            return Err(GpuError::Unsupported("kolibri11_index_scores: out".into()));
        }
        let (k, mode) = keys;
        let (qp, _g1) = qr.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (pp, _g3) = pos.device_ptr(&self.stream);
        let (lp, _g4) = slots.device_ptr(&self.stream);
        let (bp, _g5) = bt.device_ptr(&self.stream);
        let pool_g = pool.map(|(pl, s)| (pl.device_ptr(&self.stream), s));
        let (plp, pls) = match &pool_g {
            Some(((p, _), s)) => (*p as *const core::ffi::c_void, *s as u32),
            None => (std::ptr::null(), 0),
        };
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1018), the out extent checked above
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                mode,
                pp as *const _,
                lp as *const _,
                bp as *const _,
                bps as u32,
                kv_dim as u32,
                plp,
                pls,
                w,
                op as *mut _,
                out_stride as u32,
                rows as u32,
                max_c as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1019: each of `rows` rows' top `k` candidates (slot 1018's
    /// scores, the same mode and pool), into `out` [rows][k + 1] u32 - the
    /// count, then the picks ascending.
    #[allow(clippy::too_many_arguments)]
    pub fn kolibri11_topk(
        &self,
        (scores, stride): (&CudaSlice<f32>, usize),
        mode: u32,
        pos: &CudaSlice<u32>,
        pool: Option<(&CudaSlice<u32>, usize)>,
        k: usize,
        (out, out_stride): (&mut CudaSlice<u32>, usize),
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_topk
            .ok_or(GpuError::MissingOp("kolibri11_topk"))?;
        if rows * out_stride > out.len() || out_stride < k + 1 || rows * stride > scores.len() {
            return Err(GpuError::Unsupported("kolibri11_topk: planes".into()));
        }
        let (sp, _g1) = scores.device_ptr(&self.stream);
        let (pp, _g2) = pos.device_ptr(&self.stream);
        let pool_g = pool.map(|(pl, s)| (pl.device_ptr(&self.stream), s));
        let (plp, pls) = match &pool_g {
            Some(((p, _), s)) => (*p as *const core::ffi::c_void, *s as u32),
            None => (std::ptr::null(), 0),
        };
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1019), extents checked above
        check(unsafe {
            f(
                sp as *const _,
                stride as u32,
                mode,
                pp as *const _,
                plp,
                pls,
                k as u32,
                op as *mut _,
                out_stride as u32,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1020: the sparse attention of `rows` rows over their sinks, last
    /// 128 keys and `sel` picks ([rows][sel_stride] u32), `q` f32 [rows][nh]
    /// [128] against the f16 pools; `n_splits` 1 writes `out`, more the
    /// combine's partials `part` (o, ml).
    #[allow(clippy::too_many_arguments)]
    pub fn kolibri11_sparse_attn(
        &self,
        q: &CudaSlice<f32>,
        (kpool, vpool): (&CudaSlice<u8>, &CudaSlice<u8>),
        (pos, slots): (&CudaSlice<u32>, &CudaSlice<u32>),
        (bt, bps, kv_dim): (&CudaSlice<u32>, usize, usize),
        (sel, sel_stride): (&CudaSlice<u32>, usize),
        (nh, n_kv, scale): (usize, usize, f32),
        out: &mut CudaSlice<f32>,
        part: Option<(&mut CudaSlice<f32>, &mut CudaSlice<f32>, usize)>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_sparse_attn
            .ok_or(GpuError::MissingOp("kolibri11_sparse_attn"))?;
        if rows * nh * 128 > out.len() || rows * nh * 128 > q.len() {
            return Err(GpuError::Unsupported(
                "kolibri11_sparse_attn: planes".into(),
            ));
        }
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = kpool.device_ptr(&self.stream);
        let (vp, _g3) = vpool.device_ptr(&self.stream);
        let (pp, _g4) = pos.device_ptr(&self.stream);
        let (lp, _g5) = slots.device_ptr(&self.stream);
        let (bp, _g6) = bt.device_ptr(&self.stream);
        let (sl, _g7) = sel.device_ptr(&self.stream);
        let (op, _g8) = out.device_ptr_mut(&self.stream);
        let ns = part.as_ref().map_or(1, |p| p.2);
        if let Some((o, ml, _)) = &part
            && (ns * rows * nh * 128 > o.len() || ns * rows * nh * 2 > ml.len())
        {
            return Err(GpuError::Unsupported(
                "kolibri11_sparse_attn: partials".into(),
            ));
        }
        let part_g = part.map(|(o, ml, _)| {
            (
                o.device_ptr_mut(&self.stream),
                ml.device_ptr_mut(&self.stream),
            )
        });
        let (po, pm) = match &part_g {
            Some(((po, _), (pm, _))) => (*po, *pm),
            None => (0, 0),
        };
        // SAFETY: ABI contract (slot 1020), extents checked above
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                pp as *const _,
                lp as *const _,
                bp as *const _,
                bps as u32,
                kv_dim as u32,
                sl as *const _,
                sel_stride as u32,
                nh as u32,
                n_kv as u32,
                scale,
                op as *mut _,
                po as *mut _,
                pm as *mut _,
                ns as u32,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the pack carries the prompt passes' fast arms (slots 1021-1023).
    pub fn has_kolibri11_union(&self) -> bool {
        let k = &self.kernels;
        k.kolibri11_index_scores_rows.is_some()
            && k.kolibri11_union.is_some()
            && k.kolibri11_union_attn.is_some()
    }

    /// Slot 1021: slot 1018's mode 0 over `rows` rows of one slot (8 rows a
    /// key tile), into `out` [rows][out_stride].
    #[allow(clippy::too_many_arguments)]
    pub fn kolibri11_index_scores_rows(
        &self,
        qr: &CudaSlice<f16>,
        kpool: &CudaSlice<u8>,
        (pos, slots): (&CudaSlice<u32>, &CudaSlice<u32>),
        (bt, bps, kv_dim): (&CudaSlice<u32>, usize, usize),
        w: f32,
        (out, out_stride): (&mut CudaSlice<f32>, usize),
        rows: usize,
        max_c: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_index_scores_rows
            .ok_or(GpuError::MissingOp("kolibri11_index_scores_rows"))?;
        if rows * out_stride > out.len() || max_c > out_stride {
            return Err(GpuError::Unsupported(
                "kolibri11_index_scores_rows: out".into(),
            ));
        }
        let (qp, _g1) = qr.device_ptr(&self.stream);
        let (kp, _g2) = kpool.device_ptr(&self.stream);
        let (pp, _g3) = pos.device_ptr(&self.stream);
        let (lp, _g4) = slots.device_ptr(&self.stream);
        let (bp, _g5) = bt.device_ptr(&self.stream);
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1021), the out extent checked above
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                pp as *const _,
                lp as *const _,
                bp as *const _,
                bps as u32,
                kv_dim as u32,
                w,
                op as *mut _,
                out_stride as u32,
                rows as u32,
                max_c as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1022: the unions of `rows` rows (one slot) in groups of 4 over
    /// their `sel` picks, into `urow` / `umask` ([groups][cap]) and `ucount`.
    #[allow(clippy::too_many_arguments)]
    pub fn kolibri11_union(
        &self,
        (pos, slots): (&CudaSlice<u32>, &CudaSlice<u32>),
        (bt, bps): (&CudaSlice<u32>, usize),
        (sel, sel_stride): (&CudaSlice<u32>, usize),
        rows: usize,
        (urow, umask, ucount): (&mut CudaSlice<u32>, &mut CudaSlice<u8>, &mut CudaSlice<u32>),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_union
            .ok_or(GpuError::MissingOp("kolibri11_union"))?;
        let groups = rows.div_ceil(UNION_ROWS);
        if groups * UNION_CAP > urow.len()
            || groups * UNION_CAP > umask.len()
            || groups > ucount.len()
        {
            return Err(GpuError::Unsupported("kolibri11_union: planes".into()));
        }
        let (pp, _g1) = pos.device_ptr(&self.stream);
        let (lp, _g2) = slots.device_ptr(&self.stream);
        let (bp, _g3) = bt.device_ptr(&self.stream);
        let (sp, _g4) = sel.device_ptr(&self.stream);
        let (up, _g5) = urow.device_ptr_mut(&self.stream);
        let (mp, _g6) = umask.device_ptr_mut(&self.stream);
        let (cp, _g7) = ucount.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1022), the planes checked above
        check(unsafe {
            f(
                pp as *const _,
                lp as *const _,
                bp as *const _,
                bps as u32,
                sp as *const _,
                sel_stride as u32,
                rows as u32,
                up as *mut _,
                mp as *mut _,
                cp as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1023: the groups' attention over their unions (slot 1022's
    /// planes), `q` f32 [rows][nh][128] into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn kolibri11_union_attn(
        &self,
        q: &CudaSlice<f32>,
        (kpool, vpool, kv_dim): (&CudaSlice<u8>, &CudaSlice<u8>, usize),
        (urow, umask, ucount): (&CudaSlice<u32>, &CudaSlice<u8>, &CudaSlice<u32>),
        (nh, n_kv, scale): (usize, usize, f32),
        rows: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .kolibri11_union_attn
            .ok_or(GpuError::MissingOp("kolibri11_union_attn"))?;
        if rows * nh * 128 > out.len() || rows * nh * 128 > q.len() {
            return Err(GpuError::Unsupported("kolibri11_union_attn: planes".into()));
        }
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = kpool.device_ptr(&self.stream);
        let (vp, _g3) = vpool.device_ptr(&self.stream);
        let (up, _g4) = urow.device_ptr(&self.stream);
        let (mp, _g5) = umask.device_ptr(&self.stream);
        let (cp, _g6) = ucount.device_ptr(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1023), extents checked above
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                kv_dim as u32,
                up as *const _,
                mp as *const _,
                cp as *const _,
                nh as u32,
                n_kv as u32,
                scale,
                rows as u32,
                op as *mut _,
                self.stream_ptr(),
            )
        })
    }
}

/// Rows a union group spans (slot 1022) and the keys its union may hold.
pub const UNION_ROWS: usize = 4;
pub const UNION_CAP: usize = UNION_ROWS * (8 + 128 + 2048);
