//! The W4A16 prefill tile (pack `gemm/nvf4_pf.cuh`) over Nemotron's experts
//! (slots 1085-1086): relu^2 up projections and downs over `moe_align_bm(64)`'s
//! sorted blocks, on the planes as loaded - row-major or the nvf4_st tiled
//! layout - with a shared expert routed as one more expert landing at slot k.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor, NVPF_MOE_BLOCK, Nvf4MoeLayout, Nvf4MoePlane};

/// The tile reads either plane layout; the pack's `tiled` flag.
fn tiled(p: &Nvf4MoePlane) -> u32 {
    u32::from(p.layout == Nvf4MoeLayout::Tiled64)
}

impl GpuExecutor {
    /// Slots 1085 / 1086 are in the pack.
    pub fn has_nvf4_pf_moe_r2(&self) -> bool {
        self.kernels.nvf4_pf_moe_r2.is_some() && self.kernels.nvf4_pf_moe_dn_np.is_some()
    }

    /// Slot 1085: `act[t * aw + aoff + slot * ff + r] = bf16(relu((W_e
    /// x_t)_r * s2[e])^2)` over the sorted 64-token blocks of `up` (`ff` =
    /// its rows), `x` bf16 rows of stride `ldx`.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_pf_moe_r2(
        &self,
        up: &Nvf4MoePlane,
        (sorted_row, sorted_slot, block_expert): (
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
        ),
        (x, ldx): (&CudaSlice<half::bf16>, usize),
        act: &mut CudaSlice<half::bf16>,
        (aw, aoff): (usize, usize),
        n_blocks: usize,
    ) -> Result<(), GpuError> {
        const OP: &str = "nvf4_pf_moe_r2";
        let f = self.kernels.nvf4_pf_moe_r2.ok_or(GpuError::MissingOp(OP))?;
        let (ff, in_dim) = (up.ff, up.in_dim);
        if !in_dim.is_multiple_of(64)
            || !ff.is_multiple_of(64)
            || !ldx.is_multiple_of(8)
            || !aw.is_multiple_of(8)
            || !aoff.is_multiple_of(8)
        {
            return Err(GpuError::Unsupported(format!(
                "{OP}: in {in_dim} / ff {ff} / ldx {ldx} / aw {aw} / aoff {aoff} off the tile grid"
            )));
        }
        if sorted_row.len() < n_blocks * NVPF_MOE_BLOCK
            || sorted_slot.len() < n_blocks * NVPF_MOE_BLOCK
            || block_expert.len() < n_blocks
        {
            return Err(GpuError::Unsupported(format!(
                "{OP}: sorting too small for {n_blocks} blocks"
            )));
        }
        debug_assert!(x.len() >= ldx && act.len() >= aw);
        let (dp, _a1) = up.data.device_ptr(&self.stream);
        let (sp, _a2) = up.scale.device_ptr(&self.stream);
        let (s2, _a3) = up.scale2.device_ptr(&self.stream);
        let (sr, _a4) = sorted_row.device_ptr(&self.stream);
        let (ss, _a5) = sorted_slot.device_ptr(&self.stream);
        let (be, _a6) = block_expert.device_ptr(&self.stream);
        let (xp, _a7) = x.device_ptr(&self.stream);
        let (ap, _a8) = act.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1085); shapes checked above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                s2 as *const _,
                sr as *const _,
                ss as *const _,
                be as *const _,
                xp as *const _,
                ldx as u32,
                ap as *mut _,
                aw as u32,
                aoff as u32,
                in_dim as u32,
                ff as u32,
                n_blocks as u32,
                tiled(up),
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1086: the down over the same blocks into bf16 partials `[rows]
    /// [np][embd]` held in an f32-typed buffer (`moe_slot_combine_bf16`'s
    /// storage): pick `slot` of token t lands at `slot_off + slot`, weighted
    /// by `topk_w` (None = 1) and the expert factor; the input is act column
    /// `aoff + slot * ff` of each row.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_pf_moe_dn_np(
        &self,
        down: &Nvf4MoePlane,
        (sorted_row, sorted_slot, block_expert): (
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
        ),
        topk_w: Option<&CudaSlice<f32>>,
        (act, aw, aoff): (&CudaSlice<half::bf16>, usize, usize),
        part: &mut CudaSlice<f32>,
        (k, np, slot_off): (usize, usize, usize),
        n_blocks: usize,
    ) -> Result<(), GpuError> {
        const OP: &str = "nvf4_pf_moe_dn_np";
        let f = self
            .kernels
            .nvf4_pf_moe_dn_np
            .ok_or(GpuError::MissingOp(OP))?;
        let (embd, ff) = (down.ff, down.in_dim);
        if !ff.is_multiple_of(64)
            || !embd.is_multiple_of(128)
            || !aw.is_multiple_of(8)
            || !aoff.is_multiple_of(8)
            || k == 0
            || np < slot_off + 1
        {
            return Err(GpuError::Unsupported(format!(
                "{OP}: ff {ff} / embd {embd} / aw {aw} / aoff {aoff} / slots {k}+{slot_off} of {np} \
                 off the tile grid"
            )));
        }
        if sorted_row.len() < n_blocks * NVPF_MOE_BLOCK
            || sorted_slot.len() < n_blocks * NVPF_MOE_BLOCK
            || block_expert.len() < n_blocks
        {
            return Err(GpuError::Unsupported(format!(
                "{OP}: sorting too small for {n_blocks} blocks"
            )));
        }
        debug_assert!(act.len() >= aw && 2 * part.len() >= np * embd);
        let (dp, _a1) = down.data.device_ptr(&self.stream);
        let (sp, _a2) = down.scale.device_ptr(&self.stream);
        let (s2, _a3) = down.scale2.device_ptr(&self.stream);
        let (sr, _a4) = sorted_row.device_ptr(&self.stream);
        let (ss, _a5) = sorted_slot.device_ptr(&self.stream);
        let (be, _a6) = block_expert.device_ptr(&self.stream);
        let wp = match topk_w {
            Some(w) => w.device_ptr(&self.stream).0 as *const core::ffi::c_void,
            None => core::ptr::null(),
        };
        let (ap, _a8) = act.device_ptr(&self.stream);
        let (pp, _a9) = part.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1086); shapes checked above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                s2 as *const _,
                sr as *const _,
                ss as *const _,
                be as *const _,
                wp,
                ap as *const _,
                aw as u32,
                aoff as u32,
                pp as *mut _,
                ff as u32,
                embd as u32,
                k as u32,
                np as u32,
                slot_off as u32,
                n_blocks as u32,
                tiled(down),
                self.stream_ptr(),
            )
        })
    }
}
