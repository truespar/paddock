//! A bf16 plane held in 12 bits, losslessly - the decode GEMV's second copy.
//!
//! A decode round reads every dense bf16 plane once, so on a die with one
//! DRAM roof for everything the planes' bytes are the round's floor. Within a
//! 64-weight run of one row a trained plane's nonzero exponents span fewer
//! than 16 values almost always (RadixArk's NVFP4 checkpoint of Qwen4: 99.2 %
//! of the runs of the planes that take the copy), so a weight keeps its sign
//! and mantissa in a byte and its exponent as a 4-bit code against the run's
//! base; the rare run that does not fit stays raw. The layout and the GEMV
//! over it are `packs/cuda/src/gemm/bf16_b12.cuh`; every weight comes back
//! bit for bit, and every row the GEMV lands is the bf16 plane's
//! (`tests/gpu_bf16_b12.rs`). Nothing is requantized - this is the
//! checkpoint's numbers in fewer bytes.
//!
//! The bf16 plane stays: the one-row tick, the prompt walks and every fused
//! entry read it, and past 16 rows the unpack costs more than the bytes save.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::{check, drv};
use super::{GpuError, GpuExecutor, QuantTensor};

/// Rows a 12-bit plane's GEMV serves. Past them the unpack costs more than
/// the bytes save and the caller reads the bf16 plane - so a plane that has a
/// copy costs up to a third more bytes from the next row on.
pub const B12_MAX_ROWS: usize = 16;

/// One bf16 plane `[out_dim, in_dim]` in the 12-bit layout.
pub struct B12Plane {
    /// sign << 7 | mantissa, a byte a weight
    lo: CudaSlice<u8>,
    /// the exponent's 4-bit code, two weights a byte
    cd: CudaSlice<u8>,
    /// a u16 a 64-weight tile: its base exponent, or 0x8000 | rank
    tb: CudaSlice<u16>,
    /// each row's first raw tile in `exc`
    rx: CudaSlice<u32>,
    /// the raw tiles, 64 bf16 each (at least one, so the pointer is real)
    exc: CudaSlice<u16>,
    pub in_dim: usize,
    pub out_dim: usize,
    /// tiles that did not fit and stay raw
    pub raw_tiles: usize,
}

impl B12Plane {
    /// Device bytes this copy holds.
    pub fn bytes(&self) -> usize {
        self.lo.len() + self.cd.len() + 2 * self.tb.len() + 4 * self.rx.len() + 2 * self.exc.len()
    }

    /// The plane back as its bf16 bits, `[out_dim, in_dim]`, decoded on the
    /// host - the layout's reference decoder (the tests hold the packer to
    /// it, bit for bit).
    pub fn unpack_host(&self, e: &GpuExecutor) -> Result<Vec<u16>, GpuError> {
        let get_u8 = |v: &CudaSlice<u8>| e.stream.clone_dtoh(v).map_err(drv);
        e.synchronize()?;
        let (lo, cd) = (get_u8(&self.lo)?, get_u8(&self.cd)?);
        let tb = e.stream.clone_dtoh(&self.tb).map_err(drv)?;
        let rx = e.stream.clone_dtoh(&self.rx).map_err(drv)?;
        let exc = e.stream.clone_dtoh(&self.exc).map_err(drv)?;
        let (k, tpr) = (self.in_dim, self.in_dim / 64);
        let mut out = Vec::with_capacity(k * self.out_dim);
        for row in 0..self.out_dim {
            for i in 0..k {
                let (t, at) = (tb[row * tpr + i / 64], row * k + i);
                out.push(if t & 0x8000 != 0 {
                    exc[(rx[row] as usize + usize::from(t & 0x7FFF)) * 64 + i % 64]
                } else {
                    let code = u16::from((cd[at / 2] >> (4 * (at & 1))) & 0xF);
                    let ex = if code == 0 { 0 } else { code + t - 1 };
                    let b = u16::from(lo[at]);
                    (b & 0x80) << 8 | ex << 7 | (b & 0x7F)
                });
            }
        }
        Ok(out)
    }
}

impl GpuExecutor {
    /// True when the pack carries the 12-bit packer and the GEMV over it.
    pub fn has_b12(&self) -> bool {
        self.kernels.b12_pack.is_some() && self.kernels.b12_gemv_nk_mr_f32.is_some()
    }

    /// The 12-bit copy of a bf16 plane, packed on the device. `Ok(None)` when
    /// the pack lacks the slots or the plane's in_dim is not a multiple of 64
    /// (a tile never straddles two rows).
    pub fn b12_pack(&self, w: &QuantTensor) -> Result<Option<B12Plane>, GpuError> {
        let Some(f) = self.kernels.b12_pack else {
            return Ok(None);
        };
        if !self.has_b12() {
            return Ok(None);
        }
        let w = self.bf16_plane(w, "b12_pack")?;
        let (in_dim, out_dim) = (w.dims[0], w.dims[1]);
        if in_dim == 0 || out_dim == 0 || !in_dim.is_multiple_of(64) {
            return Ok(None);
        }
        let n = in_dim * out_dim;
        let mut tb = self.stream.alloc_zeros::<u16>(n / 64).map_err(drv)?;
        let mut cnt = self.alloc_u32(out_dim)?;
        let mut lo = self.alloc_u8(n)?;
        let mut cd = self.alloc_u8(n / 2)?;
        let call = |phase: u32,
                    tb: &mut CudaSlice<u16>,
                    cnt: &mut CudaSlice<u32>,
                    rx: Option<&CudaSlice<u32>>,
                    lo: &mut CudaSlice<u8>,
                    cd: &mut CudaSlice<u8>,
                    exc: Option<&mut CudaSlice<u16>>|
         -> Result<(), GpuError> {
            let (wp, _g0) = w.bytes.device_ptr(&self.stream);
            let (tp, _g1) = tb.device_ptr_mut(&self.stream);
            let (np, _g2) = cnt.device_ptr_mut(&self.stream);
            let rg = rx.map(|r| r.device_ptr(&self.stream));
            let (lp, _g4) = lo.device_ptr_mut(&self.stream);
            let (cp, _g5) = cd.device_ptr_mut(&self.stream);
            let eg = exc.map(|e| e.device_ptr_mut(&self.stream));
            let null = core::ptr::null_mut::<core::ffi::c_void>();
            // SAFETY: ABI contract (slot 1173); every plane above is sized
            // for this w's dims, and exc for the tiles rx counts
            check(unsafe {
                f(
                    wp as *const _,
                    out_dim as u32,
                    in_dim as u32,
                    tp as *mut _,
                    np as *mut _,
                    rg.as_ref().map_or(null, |(p, _)| *p as *mut _) as *const _,
                    lp as *mut _,
                    cp as *mut _,
                    eg.as_ref().map_or(null, |(p, _)| *p as *mut _),
                    phase,
                    self.stream_ptr(),
                )
            })
        };
        call(0, &mut tb, &mut cnt, None, &mut lo, &mut cd, None)?;
        // the prefix sum on the host: one u32 a row, once a plane at load
        let counts = self.to_host_u32(&cnt)?;
        let mut rx_host = Vec::with_capacity(out_dim);
        let mut raw_tiles = 0usize;
        for c in counts {
            rx_host.push(u32::try_from(raw_tiles).map_err(|_| {
                GpuError::Unsupported("b12_pack: more raw tiles than a u32 indexes".into())
            })?);
            raw_tiles += c as usize;
        }
        let rx = self.to_device_u32(&rx_host)?;
        let mut exc = self
            .stream
            .alloc_zeros::<u16>(raw_tiles.max(1) * 64)
            .map_err(drv)?;
        call(
            1,
            &mut tb,
            &mut cnt,
            Some(&rx),
            &mut lo,
            &mut cd,
            Some(&mut exc),
        )?;
        self.synchronize()?;
        Ok(Some(B12Plane {
            lo,
            cd,
            tb,
            rx,
            exc,
            in_dim,
            out_dim,
            raw_tiles,
        }))
    }

    /// `y = W x` over `batch` rows of a 12-bit plane, every row bit-identical
    /// to slot 522's over the bf16 plane. `Ok(false)` for one row, for more
    /// than 16 and for a plane the staged launches do not take: the caller
    /// then reads the bf16 plane.
    /// An `x` or `y` too short for the call is an error.
    pub fn b12_gemv_nk_mr(
        &self,
        p: &B12Plane,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<bool, GpuError> {
        self.b12_gemv_nk_mr_rows(p, p.out_dim, x, y, batch)
    }

    /// [`Self::b12_gemv_nk_mr`] over the plane's first `out_rows` output rows
    /// only, landed `[batch, out_rows]`. Every array of the layout is
    /// row-major and `rx` holds absolute indices into `exc`, so a leading row
    /// range is the same pointers with a shorter `out_dim`.
    pub fn b12_gemv_nk_mr_rows(
        &self,
        p: &B12Plane,
        out_rows: usize,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.b12_gemv_nk_mr_f32 else {
            return Ok(false);
        };
        if !(2..=B12_MAX_ROWS).contains(&batch) || out_rows == 0 {
            return Ok(false);
        }
        if out_rows > p.out_dim || x.len() < batch * p.in_dim || y.len() < batch * out_rows {
            return Err(GpuError::Unsupported(format!(
                "b12_gemv_nk_mr: rows ..{out_rows} of {} / x {} / y {} for {batch} rows of {}",
                p.out_dim,
                x.len(),
                y.len(),
                p.in_dim
            )));
        }
        let (lp, _g0) = p.lo.device_ptr(&self.stream);
        let (cp, _g1) = p.cd.device_ptr(&self.stream);
        let (tp, _g2) = p.tb.device_ptr(&self.stream);
        let (rp, _g3) = p.rx.device_ptr(&self.stream);
        let (ep, _g4) = p.exc.device_ptr(&self.stream);
        let (xp, _g5) = x.device_ptr(&self.stream);
        let (yp, _g6) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1174); the plane carries its own dims,
        // out_rows is within them, and x / y were checked above
        let rc = unsafe {
            f(
                lp as *const _,
                cp as *const _,
                tp as *const _,
                rp as *const _,
                ep as *const _,
                xp as *const _,
                yp as *mut _,
                p.in_dim as u32,
                out_rows as u32,
                batch as u32,
                self.stream_ptr(),
            )
        };
        // 801 = cudaErrorNotSupported: the launcher declined the shape
        if rc == 801 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }
}
