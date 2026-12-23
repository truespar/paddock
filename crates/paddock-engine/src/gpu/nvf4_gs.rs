//! The static-scale nvfp4 activation quantize (pack slot 971): activations
//! quantized against a checkpoint's per-tensor input scale (ModelOpt NVFP4's
//! `input_scale`), the W4A4 recipe the checkpoint was calibrated for. Pairs
//! with `nvf4_gemm_f4_scaled` (fp4.rs), which carries the scale back.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor, Nvf4Layout, Nvf4MoePlane, Nvf4Plane};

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

    /// Slot 1108: a sandwich block's post-norm + residual + output scale at
    /// `eps_post` (`x = (x + rmsnorm(proj) * w_post) * s`), then the NEXT norm
    /// `rmsnorm(x) * w_pre` at `eps_pre`, landed as any of: its f32 plane
    /// `xn`, its bf16 copy `x16`, its NVFP4 codes `q4` against the static
    /// global scale `gs` (the bytes [`Self::quantize_nvf4_gs`] writes).
    /// Bit-identical to `rmsnorm_add_scale` + `rmsnorm_batch`, and to the
    /// convert and the quantize after them. `Ok(false)` (nothing launched)
    /// without the slot or outside its band (rows < 256, n % 4, n % 128 with
    /// codes, unaligned planes): the caller runs the chain.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_add_scale_norm2(
        &self,
        (x, proj): (&mut CudaSlice<f32>, &CudaSlice<f32>),
        (w_post, w_pre): (&CudaSlice<f32>, &CudaSlice<f32>),
        xn: Option<&mut CudaSlice<f32>>,
        x16: Option<&mut CudaSlice<half::bf16>>,
        q4: Option<(&mut CudaSlice<i8>, &mut CudaSlice<u8>, f32)>,
        n: usize,
        (eps_post, eps_pre, s): (f32, f32, f32),
        rows: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.rmsnorm_add_scale_norm2 else {
            return Ok(false);
        };
        let m = rows * n;
        if rows < 256
            || x.len() < m
            || proj.len() < m
            || xn.as_ref().is_some_and(|v| v.len() < m)
            || x16.as_ref().is_some_and(|v| v.len() < m)
            || q4
                .as_ref()
                .is_some_and(|(q, qs, _)| q.len() < m / 2 || qs.len() < m / 16)
        {
            return Ok(false);
        }
        let (xp, _g1) = x.device_ptr_mut(&self.stream);
        let (pp, _g2) = proj.device_ptr(&self.stream);
        let (wa, _g3) = w_post.device_ptr(&self.stream);
        let (wb, _g4) = w_pre.device_ptr(&self.stream);
        let xn = xn.map(|v| v.device_ptr_mut(&self.stream));
        let x16 = x16.map(|v| v.device_ptr_mut(&self.stream));
        let gs = q4.as_ref().map_or(1.0, |q| q.2);
        let q4 = q4.map(|(q, qs, _)| {
            (
                q.device_ptr_mut(&self.stream),
                qs.device_ptr_mut(&self.stream),
            )
        });
        let null = std::ptr::null_mut();
        // SAFETY: ABI contract (slot 1108); every plane holds rows * n (codes
        // rows * n / 2, scales rows * n / 16), checked above
        let rc = unsafe {
            f(
                xp as *mut _,
                pp as *const _,
                wa as *const _,
                wb as *const _,
                xn.as_ref().map_or(null, |(p, _)| *p as *mut _),
                x16.as_ref().map_or(null, |(p, _)| *p as *mut _),
                q4.as_ref().map_or(null, |((p, _), _)| *p as *mut _),
                q4.as_ref().map_or(null, |(_, (p, _))| *p as *mut _),
                n as u32,
                eps_post,
                eps_pre,
                s,
                gs,
                rows as u32,
                self.stream_ptr(),
            )
        };
        if rc == -2 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// [`Self::nvf4_gemm_f4_scaled`]'s landing (fp4.rs) (no bias, no split part) as
    /// bf16 in `y16` (slot 1116): the f32 values rounded to nearest - what a
    /// bf16 residual stream's norm reads either way. `Ok(false)` where the
    /// pack declines (f4w's shapes and rows only) - the caller lands f32.
    pub fn nvf4_gemm_f4_o16(
        &self,
        w: &Nvf4Plane,
        act_scale: f32,
        (xq, xs): (&CudaSlice<i8>, &CudaSlice<u8>),
        y16: &mut CudaSlice<half::bf16>,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.nvf4_gemm_f4_o16 else {
            return Ok(false);
        };
        if !matches!(w.layout, Nvf4Layout::Row | Nvf4Layout::Blocked)
            || w.scale_tc5.is_some()
            || xq.len() < batch * w.in_dim / 2
            || xs.len() < batch * w.in_dim / 16
            || y16.len() < batch * w.out_dim
        {
            return Ok(false);
        }
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (xqp, _g3) = xq.device_ptr(&self.stream);
        let (xsp, _g4) = xs.device_ptr(&self.stream);
        let (yp, _g5) = y16.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1116); operand sizes checked above
        let rc = unsafe {
            f(
                dp as *const _,
                sp as *const _,
                xqp as *const _,
                xsp as *const _,
                yp as *mut _,
                w.scale2 * act_scale,
                w.in_dim as u32,
                w.out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        };
        if rc == -2 {
            return Ok(false);
        }
        check(rc).map(|_| true)
    }

    /// Slot 1114 is in the pack.
    pub fn has_rmsnorm_bres(&self) -> bool {
        self.kernels.rmsnorm_bres.is_some()
    }

    /// The sandwich norms over a bf16 residual `x` (slot 1114): with `proj`
    /// (`Ok(f32)` / `Err(bf16)` rows), `x = bf16((x + rmsnorm(bf16(proj)) *
    /// w_post) * s)` at `eps_post`; with `w_pre`, the next norm of the stored
    /// row at `eps_pre`, landed as any of `xn`, `x16`, `q4` (codes, scales,
    /// 1 / input scale). `Ok(false)` where the pack declines.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bres(
        &self,
        x: &mut CudaSlice<half::bf16>,
        proj: Option<(
            Result<&CudaSlice<f32>, &CudaSlice<half::bf16>>,
            &CudaSlice<f32>,
        )>,
        w_pre: Option<&CudaSlice<f32>>,
        xn: Option<&mut CudaSlice<f32>>,
        x16: Option<&mut CudaSlice<half::bf16>>,
        q4: Option<(&mut CudaSlice<i8>, &mut CudaSlice<u8>, f32)>,
        n: usize,
        (eps_post, eps_pre, s): (f32, f32, f32),
        rows: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.rmsnorm_bres else {
            return Ok(false);
        };
        let m = rows * n;
        if x.len() < m
            || proj.as_ref().is_some_and(|(p, _)| match p {
                Ok(p) => p.len() < m,
                Err(p) => p.len() < m,
            })
            || xn.as_ref().is_some_and(|v| v.len() < m)
            || x16.as_ref().is_some_and(|v| v.len() < m)
            || q4
                .as_ref()
                .is_some_and(|(q, qs, _)| q.len() < m / 2 || qs.len() < m / 16)
        {
            return Ok(false);
        }
        let st = &self.stream;
        let (xp, _g1) = x.device_ptr_mut(st);
        let (pp, p16, _gp) = match proj.as_ref().map(|(p, _)| p) {
            Some(Ok(p)) => {
                let (d, g) = p.device_ptr(st);
                (d as *const core::ffi::c_void, 0u32, Some(g))
            }
            Some(Err(p)) => {
                let (d, g) = p.device_ptr(st);
                (d as *const core::ffi::c_void, 1u32, Some(g))
            }
            None => (std::ptr::null(), 0u32, None),
        };
        let wa = proj.as_ref().map(|(_, w)| w.device_ptr(st));
        let wb = w_pre.map(|w| w.device_ptr(st));
        let xn = xn.map(|v| v.device_ptr_mut(st));
        let x16 = x16.map(|v| v.device_ptr_mut(st));
        let gs = q4.as_ref().map_or(1.0, |q| q.2);
        let q4 = q4.map(|(q, qs, _)| (q.device_ptr_mut(st), qs.device_ptr_mut(st)));
        let null = std::ptr::null_mut();
        let cnull = std::ptr::null();
        // SAFETY: ABI contract (slot 1114); every plane holds rows * n (codes
        // rows * n / 2, scales rows * n / 16), checked above
        let rc = unsafe {
            f(
                xp as *mut _,
                pp,
                p16,
                wa.as_ref().map_or(cnull, |(p, _)| *p as *const _),
                wb.as_ref().map_or(cnull, |(p, _)| *p as *const _),
                xn.as_ref().map_or(null, |(p, _)| *p as *mut _),
                x16.as_ref().map_or(null, |(p, _)| *p as *mut _),
                q4.as_ref().map_or(null, |((p, _), _)| *p as *mut _),
                q4.as_ref().map_or(null, |(_, (p, _))| *p as *mut _),
                n as u32,
                eps_post,
                eps_pre,
                s,
                gs,
                rows as u32,
                self.stream_ptr(),
            )
        };
        if rc == -2 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// Slot 1102 is in the pack.
    pub fn has_swiglu_quantize_nvf4_gs(&self) -> bool {
        self.kernels.swiglu_quantize_nvf4_gs.is_some()
    }

    /// `swiglu(gate, up)` quantized against the static scale `gs` in one pass
    /// (slot 1102): [`Self::quantize_nvf4_gs`] of the value the swiglu pass
    /// would have written, without writing it - the codes and scales are the
    /// two passes', bit for bit. `n` = rows x ff, a multiple of 32.
    pub fn swiglu_quantize_nvf4_gs(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        q: &mut CudaSlice<i8>,
        scale: &mut CudaSlice<u8>,
        n: usize,
        gs: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .swiglu_quantize_nvf4_gs
            .ok_or(GpuError::MissingOp("swiglu_quantize_nvf4_gs"))?;
        if gate.len() < n || up.len() < n || q.len() < n / 2 || scale.len() < n / 16 {
            return Err(GpuError::Unsupported(
                "swiglu_quantize_nvf4_gs: buffers under n".into(),
            ));
        }
        let (gp, _g1) = gate.device_ptr(&self.stream);
        let (up_, _g2) = up.device_ptr(&self.stream);
        let (qp, _g3) = q.device_ptr_mut(&self.stream);
        let (sp, _g4) = scale.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1102); sizes checked above, n % 32 by the kernel
        check(unsafe {
            f(
                gp as *const _,
                up_ as *const _,
                qp as *mut _,
                sp as *mut _,
                n as u32,
                gs,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1105 is in the pack.
    pub fn has_nvf4_gemm_f4t_swq2_gs(&self) -> bool {
        self.kernels.nvf4_gemm_f4t_swq2_gs.is_some()
    }

    /// Slot 1105: the gate and up planes (`ff` rows each, one global scale)
    /// over the input codes `xq` / `xs` (quantized at `1 / act_scale`),
    /// landing the down projection's codes `q` / `qs` against its static
    /// scale `gs` - the codes [`Self::nvf4_gemm_f4_scaled`] on each plane and
    /// [`Self::swiglu_quantize_nvf4_gs`] make, without the two f32 planes.
    /// `Ok(false)`: not this die's tile geometry (the caller keeps the split
    /// path); the shape gates are the caller's (row layout, equal scale2,
    /// in % 256, ff % 64).
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_gemm_f4t_swq2_gs(
        &self,
        (g, u): (&Nvf4Plane, &Nvf4Plane),
        act_scale: f32,
        (xq, xs): (&CudaSlice<i8>, &CudaSlice<u8>),
        (q, qs): (&mut CudaSlice<i8>, &mut CudaSlice<u8>),
        gs: f32,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let f = self
            .kernels
            .nvf4_gemm_f4t_swq2_gs
            .ok_or(GpuError::MissingOp("nvf4_gemm_f4t_swq2_gs"))?;
        let (k, ff) = (g.in_dim, g.out_dim);
        if !matches!(g.layout, Nvf4Layout::Row | Nvf4Layout::Blocked)
            || u.layout != g.layout
            || (u.in_dim, u.out_dim) != (k, ff)
            || g.scale2.to_bits() != u.scale2.to_bits()
            || xq.len() < batch * k / 2
            || xs.len() < batch * k / 16
            || q.len() < batch * ff / 2
            || qs.len() < batch * ff / 16
        {
            return Err(GpuError::Unsupported(
                "nvf4_gemm_f4t_swq2_gs: planes or buffers off the contract".into(),
            ));
        }
        // the landing product the split GEMMs form (nvf4_gemm_f4_scaled)
        let s2 = g.scale2 * act_scale;
        let st = &self.stream;
        let (gd, _g1) = g.data.device_ptr(st);
        let (gsc, _g2) = g.scale.device_ptr(st);
        let (ud, _g3) = u.data.device_ptr(st);
        let (usc, _g4) = u.scale.device_ptr(st);
        let (xqp, _g5) = xq.device_ptr(st);
        let (xsp, _g6) = xs.device_ptr(st);
        let (qp, _g7) = q.device_ptr_mut(st);
        let (qsp, _g8) = qs.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1105); planes and buffers checked above
        let rc = unsafe {
            f(
                gd as *const _,
                gsc as *const _,
                ud as *const _,
                usc as *const _,
                xqp as *const _,
                xsp as *const _,
                qp as *mut _,
                qsp as *mut _,
                s2,
                gs,
                k as u32,
                ff as u32,
                batch as u32,
                self.stream_ptr(),
            )
        };
        // 801 = cudaErrorNotSupported: not the two-CTAs-an-SM geometry here
        if rc == 801 {
            return Ok(false);
        }
        check(rc).map(|()| true)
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
