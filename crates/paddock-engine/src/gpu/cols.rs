//! Ops over some columns of a wider plane - pack slots 1199-1202. Projections
//! of one input are stacked into one plane and land side by side; these read
//! their part of it where it is.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor};

/// A plane's columns `off..` of `stride`.
#[derive(Clone, Copy)]
pub struct Cols<'a> {
    pub y: &'a CudaSlice<f32>,
    pub stride: usize,
    pub off: usize,
}

impl Cols<'_> {
    pub(super) fn holds(&self, rows: usize, width: usize) -> bool {
        self.off + width <= self.stride && self.y.len() >= rows * self.stride
    }
}

/// Where a result lands: in f32, in bf16, or in both.
pub struct Land<'a> {
    pub f: Option<&'a mut CudaSlice<f32>>,
    pub b: Option<&'a mut CudaSlice<half::bf16>>,
}

impl Land<'_> {
    pub(super) fn holds(&self, n: usize) -> bool {
        self.f.as_ref().is_none_or(|y| y.len() >= n) && self.b.as_ref().is_none_or(|y| y.len() >= n)
    }
}

fn need(ok: bool, what: &str) -> Result<(), GpuError> {
    if ok {
        Ok(())
    } else {
        Err(GpuError::Unsupported(format!("columns of a plane: {what}")))
    }
}

impl GpuExecutor {
    pub fn has_column_ops(&self) -> bool {
        self.kernels.moe_route_at.is_some()
            && self.kernels.quantize_nvf4_gs_at.is_some()
            && self.kernels.rmsnorm_at.is_some()
            && self.kernels.moe_fold_gated.is_some()
    }

    /// Slot 1199: [`Self::m5_route`] over `n_exp` columns.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_at(
        &self,
        logits: Cols<'_>,
        bias: &CudaSlice<f32>,
        (ids, wts): (&mut CudaSlice<u32>, &mut CudaSlice<f32>),
        rows: usize,
        n_exp: usize,
        k: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .moe_route_at
            .ok_or(GpuError::MissingOp("moe_route_at"))?;
        need(
            logits.holds(rows, n_exp)
                && bias.len() >= n_exp
                && ids.len() >= rows * k
                && wts.len() >= rows * k,
            "route planes",
        )?;
        let (lp, _g0) = logits.y.device_ptr(&self.stream);
        let (bp, _g1) = bias.device_ptr(&self.stream);
        let (ip, _g2) = ids.device_ptr_mut(&self.stream);
        let (wp, _g3) = wts.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1199)
        check(unsafe {
            f(
                lp as *const _,
                logits.stride as u32,
                logits.off as u32,
                bp as *const _,
                ip as *mut _,
                wp as *mut _,
                rows as u32,
                n_exp as u32,
                k as u32,
                scale,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1200: [`Self::quantize_nvf4_gs`] over `width` columns, the codes
    /// and scales packed.
    pub fn quantize_nvf4_gs_at(
        &self,
        x: Cols<'_>,
        width: usize,
        (q, scale): (&mut CudaSlice<i8>, &mut CudaSlice<u8>),
        rows: usize,
        gs: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .quantize_nvf4_gs_at
            .ok_or(GpuError::MissingOp("quantize_nvf4_gs_at"))?;
        need(
            x.holds(rows, width) && q.len() >= rows * width / 2 && scale.len() >= rows * width / 16,
            "quantize planes",
        )?;
        let (xp, _g0) = x.y.device_ptr(&self.stream);
        let (qp, _g1) = q.device_ptr_mut(&self.stream);
        let (sp, _g2) = scale.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1200)
        check(unsafe {
            f(
                xp as *const _,
                x.stride as u32,
                x.off as u32,
                width as u32,
                qp as *mut _,
                sp as *mut _,
                rows as u32,
                gs,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1201: `w * rms(x)` over `width` columns.
    pub fn rmsnorm_at(
        &self,
        x: Cols<'_>,
        (w, eps): (&CudaSlice<half::bf16>, f32),
        width: usize,
        out: Land<'_>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .rmsnorm_at
            .ok_or(GpuError::MissingOp("rmsnorm_at"))?;
        need(
            x.holds(rows, width) && w.len() >= width && out.holds(rows * width),
            "norm planes",
        )?;
        let (xp, _g0) = x.y.device_ptr(&self.stream);
        let (wp, _g1) = w.device_ptr(&self.stream);
        let y = out.f.map(|y| y.device_ptr_mut(&self.stream));
        let b = out.b.map(|y| y.device_ptr_mut(&self.stream));
        // SAFETY: ABI contract (slot 1201)
        check(unsafe {
            f(
                xp as *const _,
                x.stride as u32,
                x.off as u32,
                wp as *const _,
                width as u32,
                eps,
                y.as_ref().map_or(0, |p| p.0) as *mut _,
                b.as_ref().map_or(0, |p| p.0) as *mut _,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1202: `[rows][width + ff]` = the sum of a row's `k` weighted
    /// partials `[k][width]`, then `silu(g) * u` of the `2 ff` columns `gu`.
    pub fn moe_fold_gated(
        &self,
        part: &CudaSlice<f32>,
        half: bool,
        (k, width): (usize, usize),
        (gu, ff): (Cols<'_>, usize),
        out: Land<'_>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .moe_fold_gated
            .ok_or(GpuError::MissingOp("moe_fold_gated"))?;
        need(
            part.len() >= rows * k * width / if half { 2 } else { 1 }
                && gu.holds(rows, 2 * ff)
                && out.holds(rows * (width + ff)),
            "fold planes",
        )?;
        let (pp, _g0) = part.device_ptr(&self.stream);
        let (gp, _g1) = gu.y.device_ptr(&self.stream);
        let y = out.f.map(|y| y.device_ptr_mut(&self.stream));
        let b = out.b.map(|y| y.device_ptr_mut(&self.stream));
        // SAFETY: ABI contract (slot 1202)
        check(unsafe {
            f(
                pp as *const _,
                half as u32,
                k as u32,
                width as u32,
                gp as *const _,
                gu.stride as u32,
                gu.off as u32,
                ff as u32,
                y.as_ref().map_or(0, |p| p.0) as *mut _,
                b.as_ref().map_or(0, |p| p.0) as *mut _,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }
}
