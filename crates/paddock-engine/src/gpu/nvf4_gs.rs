//! The static-scale nvfp4 activation quantize (pack slot 971): activations
//! quantized against a checkpoint's per-tensor input scale (ModelOpt NVFP4's
//! `input_scale`), the W4A4 recipe the checkpoint was calibrated for. Pairs
//! with `nvf4_gemm_f4_scaled` (fp4.rs), which carries the scale back.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor, Nvf4MoePlane};

impl GpuExecutor {
    /// Slot 971 is in the pack.
    pub fn has_quantize_nvf4_gs(&self) -> bool {
        self.kernels.quantize_nvf4_gs.is_some()
    }

    /// [`Self::quantize_nvf4`] against a static per-tensor scale `gs`
    /// (ModelOpt's 1 / input_scale) - pair with `nvf4_gemm_f4_scaled` at
    /// `act_scale = 1 / gs`.
    pub fn quantize_nvf4_gs(
        &self,
        x: &CudaSlice<f32>,
        q: &mut CudaSlice<i8>,
        scale: &mut CudaSlice<u8>,
        n: usize,
        gs: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .quantize_nvf4_gs
            .ok_or(GpuError::MissingOp("quantize_nvf4_gs"))?;
        if x.len() < n || q.len() < n / 2 || scale.len() < n / 16 {
            return Err(GpuError::Unsupported(
                "quantize_nvf4_gs: buffers under n".into(),
            ));
        }
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (qp, _g2) = q.device_ptr_mut(&self.stream);
        let (sp, _g3) = scale.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 971); sizes checked above, n % 32 by the kernel
        check(unsafe {
            f(
                xp as *const _,
                qp as *mut _,
                sp as *mut _,
                n as u32,
                gs,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1084 is in the pack (and the static activation quantize beside it).
    pub fn has_nvf4_moe_gu_swiglu_bs_gs(&self) -> bool {
        self.kernels.nvf4_moe_gu_swiglu_bs_gs.is_some() && self.has_quantize_nvf4_gs()
    }

    /// [`Self::nvf4_moe_gu_swiglu_bs`] on a calibrated W4A4 layer (slot
    /// 1084): `gate_s2` / `up_s2` are the planes' per-expert globals with the
    /// input's folded in, `gs_out` the down inputs' globals (one an expert)
    /// the SwiGLU output is quantized against. `xq` / `xs` come from
    /// [`Self::quantize_nvf4_gs`].
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_gu_swiglu_bs_gs(
        &self,
        gate: &Nvf4MoePlane,
        up: &Nvf4MoePlane,
        (gate_s2, up_s2, gs_out): (&CudaSlice<f32>, &CudaSlice<f32>, &CudaSlice<f32>),
        sorted_row: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        (xq, xs): (&CudaSlice<i8>, &CudaSlice<u8>),
        (fq, fs): (&mut CudaSlice<u8>, &mut CudaSlice<u8>),
        nb: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_gu_swiglu_bs_gs
            .ok_or(GpuError::MissingOp("nvf4_moe_gu_swiglu_bs_gs"))?;
        let name = "nvf4_moe_gu_swiglu_bs_gs";
        Self::moe_layout_ok(gate, super::Nvf4MoeLayout::Row, name)?;
        Self::moe_layout_ok(up, super::Nvf4MoeLayout::Row, name)?;
        if gate.ff != up.ff
            || gate.in_dim != up.in_dim
            || gate_s2.len() < gate.n_expert
            || up_s2.len() < up.n_expert
            || gs_out.len() < gate.n_expert
        {
            return Err(GpuError::Unsupported(format!(
                "{name}: gate / up planes or their calibrated globals disagree"
            )));
        }
        if tok_off * (gate.in_dim / 2) > xq.len() || tok_off * (gate.in_dim / 16) > xs.len() {
            return Err(GpuError::Unsupported(format!(
                "{name}: token offset past the activation pair"
            )));
        }
        debug_assert!(sorted_row.len() >= nb * 32 && block_expert.len() >= nb);
        debug_assert!(fq.len() >= nb * 32 * (gate.ff / 2) && fs.len() >= nb * 32 * (gate.ff / 16));
        let (gd, _a1) = gate.data.device_ptr(&self.stream);
        let (gsp, _a2) = gate.scale.device_ptr(&self.stream);
        let (g2, _a3) = gate_s2.device_ptr(&self.stream);
        let (ud, _a4) = up.data.device_ptr(&self.stream);
        let (us, _a5) = up.scale.device_ptr(&self.stream);
        let (u2, _a6) = up_s2.device_ptr(&self.stream);
        let (rp, _a7) = sorted_row.device_ptr(&self.stream);
        let (bp, _a8) = block_expert.device_ptr(&self.stream);
        let (xqp, _a9) = xq.device_ptr(&self.stream);
        let xqp = xqp + (tok_off * (gate.in_dim / 2)) as u64;
        let (xsp, _a10) = xs.device_ptr(&self.stream);
        let xsp = xsp + (tok_off * (gate.in_dim / 16)) as u64;
        let (fqp, _a11) = fq.device_ptr_mut(&self.stream);
        let (fsp, _a12) = fs.device_ptr_mut(&self.stream);
        let (gop, _a13) = gs_out.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1084); shapes and sizes checked above
        check(unsafe {
            f(
                gd as *const _,
                gsp as *const _,
                g2 as *const _,
                ud as *const _,
                us as *const _,
                u2 as *const _,
                rp as *const _,
                bp as *const _,
                xqp as *const _,
                xsp as *const _,
                fqp as *mut _,
                fsp as *mut _,
                gate.in_dim as u32,
                gate.ff as u32,
                nb as u32,
                gop as *const _,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::nvf4_moe_down_bs_at`] on a calibrated W4A4 layer: the same
    /// kernel (slot 408) with `s2` - the down's per-expert globals with its
    /// input's folded in (`scale2 * input_scale`) - in place of the plane's
    /// own, since its input rows are quantized against that input scale (slot
    /// 1084). The plane's own stay for the W4A16 GEMV, whose input is f32.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_bs_cal_at(
        &self,
        w: &Nvf4MoePlane,
        s2: &CudaSlice<f32>,
        (sorted_row, sorted_slot, block_expert): (
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
        ),
        topk_w: &CudaSlice<f32>,
        (fq, fs): (&CudaSlice<u8>, &CudaSlice<u8>),
        part: &mut CudaSlice<f32>,
        (kw, np, slot_off): (usize, usize, usize),
        nb: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_down_bs
            .ok_or(GpuError::MissingOp("nvf4_moe_down_bs"))?;
        let name = "nvf4_moe_down_bs_cal_at";
        Self::moe_layout_ok(w, super::Nvf4MoeLayout::Row, name)?;
        if s2.len() < w.n_expert || tok_off * kw > topk_w.len() || slot_off >= np {
            return Err(GpuError::Unsupported(format!(
                "{name}: calibrated globals, routing weights or slot past their planes"
            )));
        }
        debug_assert!(sorted_row.len() >= nb * 32 && sorted_slot.len() >= nb * 32);
        debug_assert!(block_expert.len() >= nb);
        debug_assert!(
            fq.len() >= nb * 32 * (w.in_dim / 2) && fs.len() >= nb * 32 * (w.in_dim / 16)
        );
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (s2p, _g3) = s2.device_ptr(&self.stream);
        let (rp, _g4) = sorted_row.device_ptr(&self.stream);
        let (slp, _g5) = sorted_slot.device_ptr(&self.stream);
        let (bp, _g6) = block_expert.device_ptr(&self.stream);
        let (wp, _g7) = topk_w.device_ptr(&self.stream);
        let wp = wp + (tok_off * kw * std::mem::size_of::<f32>()) as u64;
        let (fqp, _g8) = fq.device_ptr(&self.stream);
        let (fsp, _g9) = fs.device_ptr(&self.stream);
        let (pp, _g10) = part.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 408); sizes checked above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                s2p as *const _,
                rp as *const _,
                slp as *const _,
                bp as *const _,
                wp as *const _,
                fqp as *const _,
                fsp as *const _,
                pp as *mut _,
                w.in_dim as u32,
                w.ff as u32,
                kw as u32,
                np as u32,
                slot_off as u32,
                nb as u32,
                self.stream_ptr(),
            )
        })
    }
}
