//! Dense NVFP4 ops beside fp4.rs's: a 4-bit table's row gather (slot 1096 -
//! Muse Glimmer 1.5's W4A16 embedding) and the W4A16 GEMV landing at an
//! output offset (a fused `[q|k|v]` decode row's writer).

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor, Nvf4Layout, Nvf4Plane};

impl GpuExecutor {
    /// Slot 1111 is in the pack: W4A4 planes can be uploaded blocked.
    pub fn has_nvf4_blocked(&self) -> bool {
        self.kernels.nvf4_blocked_mark.is_some()
    }

    /// Upload a modelopt NVFP4 triple BLOCKED for the f4 TMA tiles: codes
    /// `[row tile 128][256-K chunk][128 rows][128 B]`, scales `[row
    /// tile][chunk][128 rows][16 B]` - the same bytes per element, each box a
    /// tile stages now one contiguous run instead of 128 row pieces - then
    /// registered with the pack (slot 1111), whose f4t / f4t2 / f4tn read it
    /// through 4D maps (every row-major entry refuses it). `None` off its
    /// geometry (`out % 128`, `in % 256`) or without the slot: the caller
    /// keeps the row upload.
    pub fn nvf4_upload_blocked(
        &self,
        packed: &[u8],
        scales: &[u8],
        scale2: f32,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Option<Nvf4Plane>, GpuError> {
        let Some(mark) = self.kernels.nvf4_blocked_mark else {
            return Ok(None);
        };
        if !out_dim.is_multiple_of(128)
            || !in_dim.is_multiple_of(256)
            || packed.len() != out_dim * (in_dim / 2)
            || scales.len() != out_dim * (in_dim / 16)
        {
            return Ok(None);
        }
        let nkc = in_dim / 256;
        let mut pb = vec![0u8; packed.len()];
        let mut sb = vec![0u8; scales.len()];
        for r in 0..out_dim {
            let (t, rr) = (r / 128, r % 128);
            for kc in 0..nkc {
                let blk = (t * nkc + kc) * 128 + rr;
                pb[blk * 128..blk * 128 + 128]
                    .copy_from_slice(&packed[r * (in_dim / 2) + kc * 128..][..128]);
                sb[blk * 16..blk * 16 + 16]
                    .copy_from_slice(&scales[r * (in_dim / 16) + kc * 16..][..16]);
            }
        }
        // stream-ordered upload - see nvf4_upload's note on the 2026-09-08 race
        let data = self.stream.clone_htod(&pb).map_err(super::error::drv)?;
        let scale = self.stream.clone_htod(&sb).map_err(super::error::drv)?;
        let rc = {
            let (dp, _g1) = data.device_ptr(&self.stream);
            let (sp, _g2) = scale.device_ptr(&self.stream);
            // SAFETY: ABI contract (slot 1111); host-side registration of two
            // live device planes of the geometry checked above
            unsafe {
                mark(
                    dp as *const _,
                    sp as *const _,
                    out_dim as u32,
                    in_dim as u32,
                )
            }
        };
        if rc != 0 {
            return Ok(None);
        }
        Ok(Some(Nvf4Plane {
            data,
            scale,
            scale2,
            out_dim,
            in_dim,
            layout: Nvf4Layout::Blocked,
            gu_pairs: false,
            scale_tc5: None,
        }))
    }

    /// Slot 1096 is in the pack.
    pub fn has_nvf4_embed_gather(&self) -> bool {
        self.kernels.nvf4_embed_gather.is_some()
    }

    /// Slot 1096: rows `ids[0..n]` of the NVFP4 table `w` (`[vocab, embd]`
    /// as a plane: out = vocab, in = embd) decoded exactly into `out [n,
    /// embd]`, times `mul`.
    pub fn nvf4_embed_gather(
        &self,
        w: &Nvf4Plane,
        ids: &CudaSlice<u32>,
        out: &mut CudaSlice<f32>,
        n: usize,
        mul: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_embed_gather
            .ok_or(GpuError::MissingOp("nvf4_embed_gather"))?;
        if w.layout != Nvf4Layout::Row || ids.len() < n || out.len() < n * w.in_dim {
            return Err(GpuError::Unsupported(
                "nvf4_embed_gather: plane layout or buffers".into(),
            ));
        }
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (ip, _g3) = ids.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1096); the plane's geometry is its
        // upload's, the buffers checked above (ids index rows < out_dim - the
        // tokenizer's ids, as every embedding gather takes them)
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                w.scale2,
                ip as *const _,
                op as *mut _,
                w.in_dim as u32,
                n as u32,
                mul,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::nvf4_gemv`] landing at `y[off..off + out_dim]` - the same
    /// launch, its output moved (a row-layout plane).
    pub fn nvf4_gemv_at(
        &self,
        w: &Nvf4Plane,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        off: usize,
    ) -> Result<(), GpuError> {
        if x.len() < w.in_dim || y.len() < off + w.out_dim {
            return Err(GpuError::Unsupported(format!(
                "nvf4_gemv_at: x {} / y {} at {off} for [{}, {}]",
                x.len(),
                y.len(),
                w.out_dim,
                w.in_dim
            )));
        }
        if w.layout == Nvf4Layout::Frag {
            // a fragment plane's row goes through its tile (the class every
            // fragment-plane row walks - see gemma4's nvf4_a16), which at one
            // row writes [1, out_dim] from the pointer it is handed: the same
            // call at the offset
            let f = self
                .kernels
                .nvf4_gemm_tc_tf
                .ok_or(GpuError::MissingOp("nvf4_gemm_tc_tf"))?;
            let (dp, _g1) = w.data.device_ptr(&self.stream);
            let (sp, _g2) = w.scale.device_ptr(&self.stream);
            let (xp, _g3) = x.device_ptr(&self.stream);
            let (yp, _g4) = y.device_ptr_mut(&self.stream);
            // SAFETY: ABI contract (nvf4_gemm_tc_tf, batch 1); y holds
            // off + out_dim (checked)
            return check(unsafe {
                f(
                    dp as *const _,
                    sp as *const _,
                    core::ptr::null(),
                    xp as *const _,
                    (yp + (off * 4) as u64) as *mut _,
                    w.scale2,
                    w.in_dim as u32,
                    w.out_dim as u32,
                    1,
                    self.stream_ptr(),
                )
            });
        }
        let f = self
            .kernels
            .nvf4_gemv
            .ok_or(GpuError::MissingOp("nvf4_gemv"))?;
        if w.layout != Nvf4Layout::Row {
            return Err(GpuError::Unsupported(format!(
                "nvf4_gemv_at: x {} / y {} at {off} for [{}, {}]",
                x.len(),
                y.len(),
                w.out_dim,
                w.in_dim
            )));
        }
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (xp, _g3) = x.device_ptr(&self.stream);
        let (yp, _g4) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (nvf4_gemv); y holds off + out_dim (checked)
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                core::ptr::null(),
                xp as *const _,
                (yp + (off * 4) as u64) as *mut _,
                w.scale2,
                w.in_dim as u32,
                w.out_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::nvf4_gemm_tc`] reading its `batch` activation rows from row
    /// `x0` of `x` - a walk's trailing rows without a copy.
    pub fn nvf4_gemm_tc_at(
        &self,
        w: &Nvf4Plane,
        (x, x0): (&CudaSlice<f32>, usize),
        y: &mut CudaSlice<f32>,
        bias: Option<&CudaSlice<f32>>,
        batch: usize,
    ) -> Result<(), GpuError> {
        // tiled/frag planes ride their layout's twin - each bit-exact vs
        // the row-major tc family's class on the same logical plane
        let f = match w.layout {
            Nvf4Layout::Blocked => return Err(GpuError::Unsupported("blocked plane on tc".into())),
            Nvf4Layout::Frag => self
                .kernels
                .nvf4_gemm_tc_tf
                .ok_or(GpuError::MissingOp("nvf4_gemm_tc_tf"))?,
            Nvf4Layout::Tiled => self
                .kernels
                .nvf4_gemm_tc_tm
                .ok_or(GpuError::MissingOp("nvf4_gemm_tc_tm"))?,
            Nvf4Layout::Row => self
                .kernels
                .nvf4_gemm_tc
                .ok_or(GpuError::MissingOp("nvf4_gemm_tc"))?,
        };
        if x.len() < (x0 + batch) * w.in_dim || y.len() < batch * w.out_dim {
            return Err(GpuError::Unsupported(format!(
                "nvf4_gemm_tc x {} (from row {x0}) / y {} too small for {batch} x [{}, {}]",
                x.len(),
                y.len(),
                w.out_dim,
                w.in_dim
            )));
        }
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (xp, _g3) = x.device_ptr(&self.stream);
        let (yp, _g4) = y.device_ptr_mut(&self.stream);
        let bp = match bias {
            Some(b) => {
                let (p, _g) = b.device_ptr(&self.stream);
                p as *const core::ffi::c_void
            }
            None => core::ptr::null(),
        };
        // SAFETY: ABI contract; geometry validated above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                bp,
                (xp as *const f32).wrapping_add(x0 * w.in_dim) as *const _,
                yp as *mut _,
                w.scale2,
                w.in_dim as u32,
                w.out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1120 (the grouped tile's per-plane bf16 landing) is in the pack.
    pub fn has_nvf4_tcw_group_o16(&self) -> bool {
        self.kernels.nvf4_tcw_group_o16.is_some()
    }

    /// True when slot 1112 (the grouped fragment tile) loaded.
    pub fn has_nvf4_tcw_group(&self) -> bool {
        self.kernels.nvf4_tcw_group.is_some()
    }

    /// [`Self::nvf4_gemm_tc16`] over 2..4 fragment planes that read the same
    /// staged bf16 rows, in ONE launch (slot 1112), each landing in its own
    /// `y`. `Ok(false)` where the pack declines the shape (out_dim % 128, the
    /// width band) - the caller runs the per-plane GEMMs.
    pub fn nvf4_gemm_tc16_group(
        &self,
        planes: &[&Nvf4Plane],
        x16: &CudaSlice<half::bf16>,
        ys: &mut [&mut CudaSlice<f32>],
        batch: usize,
        o16m: u32,
    ) -> Result<bool, GpuError> {
        // o16m: plane p lands bf16 in its own storage where bit p is set
        // (slot 1120 - the f32 landing rounded to nearest)
        let f: Option<
            unsafe extern "C" fn(
                *const core::ffi::c_void,
                *const *const core::ffi::c_void,
                *const *const core::ffi::c_void,
                *const *mut core::ffi::c_void,
                *const f32,
                *const u32,
                u32,
                u32,
                u32,
                *mut core::ffi::c_void,
            ) -> i32,
        > = if o16m == 0 {
            self.kernels.nvf4_tcw_group
        } else {
            None
        };
        let fo = self.kernels.nvf4_tcw_group_o16.filter(|_| o16m != 0);
        if f.is_none() && fo.is_none() {
            return Ok(false);
        }
        let k = planes.first().map_or(0, |p| p.in_dim);
        if planes.len() != ys.len()
            || !(2..=4).contains(&planes.len())
            || x16.len() < batch * k
            || planes.iter().zip(ys.iter()).any(|(p, y)| {
                p.layout != Nvf4Layout::Frag || p.in_dim != k || y.len() < batch * p.out_dim
            })
        {
            return Ok(false);
        }
        let st = &self.stream;
        let mut guards = Vec::with_capacity(planes.len() * 3);
        let (mut dp, mut sp, mut yp) = (
            [core::ptr::null(); 4],
            [core::ptr::null(); 4],
            [core::ptr::null_mut(); 4],
        );
        let (mut s2, mut m) = ([0f32; 4], [0u32; 4]);
        for (i, (p, y)) in planes.iter().zip(ys.iter_mut()).enumerate() {
            let (d, g1) = p.data.device_ptr(st);
            let (s, g2) = p.scale.device_ptr(st);
            let (o, g3) = y.device_ptr_mut(st);
            dp[i] = d as *const core::ffi::c_void;
            sp[i] = s as *const core::ffi::c_void;
            yp[i] = o as *mut core::ffi::c_void;
            s2[i] = p.scale2;
            m[i] = p.out_dim as u32;
            guards.push((g1, g2, g3));
        }
        let (xp, _gx) = x16.device_ptr(st);
        // SAFETY: ABI contract; every plane's geometry validated above, the
        // pointer tables outlive the call
        let n = planes.len() as u32;
        let rc = unsafe {
            match (f, fo) {
                (Some(f), _) => f(
                    xp as *const _,
                    dp.as_ptr(),
                    sp.as_ptr(),
                    yp.as_ptr(),
                    s2.as_ptr(),
                    m.as_ptr(),
                    n,
                    k as u32,
                    batch as u32,
                    self.stream_ptr(),
                ),
                (None, Some(fo)) => fo(
                    xp as *const _,
                    dp.as_ptr(),
                    sp.as_ptr(),
                    yp.as_ptr(),
                    s2.as_ptr(),
                    m.as_ptr(),
                    n,
                    k as u32,
                    batch as u32,
                    o16m,
                    self.stream_ptr(),
                ),
                (None, None) => unreachable!("checked above"),
            }
        };
        drop(guards);
        if rc == -2 {
            return Ok(false);
        }
        check(rc).map(|_| true)
    }

    /// True when slot 1107 (the fragment tile over bf16 activations) loaded.
    pub fn has_nvf4_gemm_tc16(&self) -> bool {
        self.kernels.nvf4_gemm_tc_tf16.is_some()
    }

    /// True when slot 1115 (tcw landed as bf16) loaded.
    pub fn has_nvf4_gemm_tc16_o16(&self) -> bool {
        self.kernels.nvf4_gemm_tc16_o16.is_some()
    }

    /// [`Self::nvf4_gemm_tc16`] landed as bf16 (slot 1115): `y16` holds the
    /// f32 landing rounded to nearest - what a bf16 residual stream's norm
    /// reads either way, at half the bytes. `Ok(false)` where the pack
    /// declines (a shape off tcw's, a split fold) - the caller lands f32.
    pub fn nvf4_gemm_tc16_o16(
        &self,
        w: &Nvf4Plane,
        x16: &CudaSlice<half::bf16>,
        y16: &mut CudaSlice<half::bf16>,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.nvf4_gemm_tc16_o16 else {
            return Ok(false);
        };
        if w.layout != Nvf4Layout::Frag
            || x16.len() < batch * w.in_dim
            || y16.len() < batch * w.out_dim
        {
            return Ok(false);
        }
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (xp, _g3) = x16.device_ptr(&self.stream);
        let (yp, _g4) = y16.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; geometry validated above
        let rc = unsafe {
            f(
                dp as *const _,
                sp as *const _,
                xp as *const _,
                yp as *mut _,
                w.scale2,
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

    /// [`Self::nvf4_gemm_tc`] on a fragment plane over activations already
    /// narrowed to bf16 (`x16`, `[batch, in_dim]` - the same rounding the
    /// f32 entry applies in its stage, so the same bits): the tile streams
    /// them instead of converting f32 out of L2 every K-stage.
    pub fn nvf4_gemm_tc16(
        &self,
        w: &Nvf4Plane,
        x16: &CudaSlice<half::bf16>,
        y: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_gemm_tc_tf16
            .ok_or(GpuError::MissingOp("nvf4_gemm_tc_tf16"))?;
        if w.layout != Nvf4Layout::Frag
            || x16.len() < batch * w.in_dim
            || y.len() < batch * w.out_dim
        {
            return Err(GpuError::Unsupported(format!(
                "nvf4_gemm_tc16 {:?} x {} / y {} for {batch} x [{}, {}]",
                w.layout,
                x16.len(),
                y.len(),
                w.out_dim,
                w.in_dim
            )));
        }
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (xp, _g3) = x16.device_ptr(&self.stream);
        let (yp, _g4) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; geometry validated above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                core::ptr::null(),
                xp as *const _,
                yp as *mut _,
                w.scale2,
                w.in_dim as u32,
                w.out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        })
    }
}
