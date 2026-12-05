//! Routed experts of a 128x128 block-scaled FP8 checkpoint (pack slots
//! 1056-1058, `moe/f8g.cuh`): W8A8, activations quantized per token per 128
//! values to e4m3 records, one e4m3 tensor-core tile at every width.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor};

/// One expert plane set of the FP8 checkpoint as it ships: `[n_expert][rows]
/// [in_dim]` e4m3 and an f32 scale per 128x128 block, `[n_expert]
/// [ceil(rows/128)][in_dim/128]` (dequant = e4m3 * scale).
pub struct F8gPlane {
    pub data: CudaSlice<u8>,
    pub scale: CudaSlice<f32>,
    pub rows: usize,
    pub in_dim: usize,
    pub n_expert: usize,
}

impl GpuExecutor {
    /// True when the pack carries the FP8 expert family (slots 1056-1058)
    /// and the die runs it: e4m3 mma.sync is sm_89+, and a single-arch
    /// Ampere pack still exports the entries (with empty bodies).
    pub fn has_f8g_moe(&self) -> bool {
        self.compute_capability() >= (8, 9)
            && self.kernels.f8g_quant.is_some()
            && self.kernels.f8g_moe_gate_up.is_some()
            && self.kernels.f8g_moe_down.is_some()
    }

    /// Upload one plane set (see [`F8gPlane`]); `data` and `scale` are the
    /// experts' bytes / scales concatenated in expert order.
    pub fn upload_f8g_plane(
        &self,
        data: &[u8],
        scale: &[f32],
        n_expert: usize,
        rows: usize,
        in_dim: usize,
    ) -> Result<F8gPlane, GpuError> {
        let want_sc = n_expert * rows.div_ceil(128) * in_dim / 128;
        if !in_dim.is_multiple_of(128)
            || data.len() != n_expert * rows * in_dim
            || scale.len() != want_sc
        {
            return Err(GpuError::Unsupported(format!(
                "f8g plane: {} bytes / {} scales for {n_expert} x [{rows}, {in_dim}] (want {} / {want_sc})",
                data.len(),
                scale.len(),
                n_expert * rows * in_dim
            )));
        }
        Ok(F8gPlane {
            data: self.to_device_u8(data)?,
            scale: self.to_device(scale)?,
            rows,
            in_dim,
            n_expert,
        })
    }

    /// Slot 1056: `rows` f32 rows of `k` into e4m3 records `[k/128][rows]
    /// [144]` (`out` holds `k / 128 * rows * 144` bytes).
    pub fn f8g_quant(
        &self,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<u8>,
        rows: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .f8g_quant
            .ok_or(GpuError::MissingOp("f8g_quant"))?;
        if !k.is_multiple_of(128) || x.len() < rows * k || out.len() < k / 128 * rows * 144 {
            return Err(GpuError::Unsupported(format!(
                "f8g_quant: {rows} rows of {k} against x {} / out {}",
                x.len(),
                out.len()
            )));
        }
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1056); sizes checked above
        check(unsafe {
            f(
                xp as *const _,
                op as *mut _,
                rows as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1057: gate|up + SwiGLU over moe_align_bm's `n_blocks` blocks of
    /// `bm` tokens, `yq` the walk's x records over `tok_rows` rows, `yo` the
    /// down's records `[ff/128][n_blocks*bm][144]`, `act` the f32
    /// `[n_blocks*bm][ff]` plane the bm-8 arm stages its SwiGLU in.
    #[allow(clippy::too_many_arguments)]
    pub fn f8g_moe_gate_up(
        &self,
        gate: &F8gPlane,
        up: &F8gPlane,
        sorted_row: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        yq: &CudaSlice<u8>,
        yo: &mut CudaSlice<u8>,
        act: &mut CudaSlice<f32>,
        tok_rows: usize,
        bm: usize,
        n_blocks: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .f8g_moe_gate_up
            .ok_or(GpuError::MissingOp("f8g_moe_gate_up"))?;
        let (in_dim, ff) = (gate.in_dim, gate.rows);
        if yo.len() < ff / 128 * n_blocks * bm * 144
            || yq.len() < in_dim / 128 * tok_rows * 144
            || (bm == 8 && act.len() < n_blocks * bm * ff)
        {
            return Err(GpuError::Unsupported(format!(
                "f8g_moe_gate_up: {n_blocks} blocks of {bm} against yo {} / yq {}",
                yo.len(),
                yq.len()
            )));
        }
        let (gp, _g1) = gate.data.device_ptr(&self.stream);
        let (gsp, _g2) = gate.scale.device_ptr(&self.stream);
        let (upp, _g3) = up.data.device_ptr(&self.stream);
        let (usp, _g4) = up.scale.device_ptr(&self.stream);
        let (sp, _g5) = sorted_row.device_ptr(&self.stream);
        let (bp, _g6) = block_expert.device_ptr(&self.stream);
        let (yqp, _g7) = yq.device_ptr(&self.stream);
        let (yop, _g8) = yo.device_ptr_mut(&self.stream);
        let (ap, _g9) = act.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1057); sizes checked above
        check(unsafe {
            f(
                gp as *const _,
                gsp as *const _,
                upp as *const _,
                usp as *const _,
                sp as *const _,
                bp as *const _,
                yqp as *const _,
                yop as *mut _,
                ap as *mut _,
                in_dim as u32,
                ff as u32,
                tok_rows as u32,
                bm as u32,
                n_blocks as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1058: the down over the same blocks into `part` `[n_tokens *
    /// n_active][embd]` (fold with `moe_slot_combine`).
    #[allow(clippy::too_many_arguments)]
    pub fn f8g_moe_down(
        &self,
        down: &F8gPlane,
        sorted_row: &CudaSlice<u32>,
        sorted_slot: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        topk_w: &CudaSlice<f32>,
        yo: &CudaSlice<u8>,
        part: &mut CudaSlice<f32>,
        n_active: usize,
        bm: usize,
        n_blocks: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .f8g_moe_down
            .ok_or(GpuError::MissingOp("f8g_moe_down"))?;
        let (ff, embd) = (down.in_dim, down.rows);
        let (dp, _g1) = down.data.device_ptr(&self.stream);
        let (dsp, _g2) = down.scale.device_ptr(&self.stream);
        let (sp, _g3) = sorted_row.device_ptr(&self.stream);
        let (slp, _g4) = sorted_slot.device_ptr(&self.stream);
        let (bp, _g5) = block_expert.device_ptr(&self.stream);
        let (tp, _g6) = topk_w.device_ptr(&self.stream);
        let (yop, _g7) = yo.device_ptr(&self.stream);
        let (pp, _g8) = part.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1058); the partials plane is the
        // caller's, sized for every (token, slot) pair
        check(unsafe {
            f(
                dp as *const _,
                dsp as *const _,
                sp as *const _,
                slp as *const _,
                bp as *const _,
                tp as *const _,
                yop as *const _,
                pp as *mut _,
                ff as u32,
                embd as u32,
                n_active as u32,
                bm as u32,
                n_blocks as u32,
                self.stream_ptr(),
            )
        })
    }
}
