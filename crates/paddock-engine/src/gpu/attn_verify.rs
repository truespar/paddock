//! The spec verify chunk's attention partial (pack slot 1113): DFlash's
//! k1-deep verify rows read as R rows of a slot a CTA, every KV tile staged
//! once for all of them, where the per-row partial stages it once a row.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::types::KvDtype;
use super::{GpuError, GpuExecutor};

impl GpuExecutor {
    /// [`Self::attn_partial_batch_paged`] for spec verify rows laid out in
    /// slot-major `k1`-chunks: slot 1113 where the pack takes the shape (hd
    /// 128, G 9..16, fp8 pools, k1 % 4, 4 slots up), the per-row partial
    /// otherwise - the same partial layout for [`Self::attn_combine_batch`]
    /// either way. The 4-row partials regroup each row's per-tile sums (the
    /// partition follows the slot's union of positions): lagd's class, not
    /// its bits.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_partial_verify_paged(
        &self,
        k1: Option<usize>,
        q: &CudaSlice<f32>,
        pool_k: &CudaSlice<u8>,
        pool_v: &CudaSlice<u8>,
        out_o: &mut CudaSlice<f32>,
        out_ml: &mut CudaSlice<f32>,
        positions: &CudaSlice<u32>,
        slots: Option<&CudaSlice<u32>>,
        block_tables: &CudaSlice<u32>,
        (blocks_per_slot, n_heads, n_kv_heads, head_dim): (usize, usize, usize, usize),
        (kv_dim, swa_window, n_splits, batch): (usize, usize, usize, usize),
        scale: f32,
        kv_dtype: KvDtype,
    ) -> Result<(), GpuError> {
        if let (Some(k1), Some(f)) = (k1, self.kernels.attn_verify_rows_paged) {
            let rc = {
                let (qp, _g1) = q.device_ptr(&self.stream);
                let (kp, _g2) = pool_k.device_ptr(&self.stream);
                let (vp, _g3) = pool_v.device_ptr(&self.stream);
                let (op, _g4) = out_o.device_ptr_mut(&self.stream);
                let (mp, _g5) = out_ml.device_ptr_mut(&self.stream);
                let (pp, _g6) = positions.device_ptr(&self.stream);
                let slot_guard = slots.map(|s| s.device_ptr(&self.stream));
                let slp = match &slot_guard {
                    Some((p, _)) => *p as *const core::ffi::c_void,
                    None => std::ptr::null(),
                };
                let (btp, _g7) = block_tables.device_ptr(&self.stream);
                // SAFETY: ABI contract; the same pools and tables as the
                // per-row partial, rows in slot-major k1-chunks
                unsafe {
                    f(
                        qp as *const _,
                        kp as *const _,
                        vp as *const _,
                        op as *mut _,
                        mp as *mut _,
                        pp as *const _,
                        slp,
                        btp as *const _,
                        blocks_per_slot as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        kv_dim as u32,
                        swa_window as u32,
                        n_splits as u32,
                        batch as u32,
                        k1 as u32,
                        scale,
                        kv_dtype as u32,
                        self.stream_ptr(),
                    )
                }
            };
            if rc != -2 {
                return check(rc);
            }
        }
        self.attn_partial_batch_paged(
            q,
            pool_k,
            pool_v,
            out_o,
            out_ml,
            positions,
            slots,
            block_tables,
            blocks_per_slot,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            swa_window,
            n_splits,
            batch,
            scale,
            kv_dtype,
        )
    }
}
