//! A prompt walk's hyper-connection chain in one launch (pack slots 1199, 1200
//! and 1214, gemm/f16_hc_chain.cuh): the combine, the norm, the down and the up
//! + mix, each group of rows through them while its state is in the L2.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, SyncOnDrop};

use super::error::check;
use super::{GpuError, GpuExecutor, HcPlane, HcShape, S8Rows};

/// A mix's planes for the chain ([`GpuExecutor::f16_hc_mix`]).
pub struct F16HcMix {
    /// `[lr + hc, hc * hidden]` the down's low-rank rows and its inject rows,
    /// each column times its `1 + norm_w`
    down: CudaSlice<half::f16>,
    /// `[hc * hidden, lr]` the up, in slot 530's row order
    up: CudaSlice<half::f16>,
    /// `[hc * hidden]` the grouped norm's weight
    norm_w: CudaSlice<f32>,
}

/// What one stream's chains work in ([`GpuExecutor::f16_hc_room`]).
pub struct F16HcRoom {
    /// `[rows, hc]` each stream's 1/rms
    nscale: CudaSlice<f32>,
    /// the partial sums of the groups on their way
    part: CudaSlice<f32>,
    /// the counters, zero between launches
    ctl: CudaSlice<u32>,
}

impl F16HcRoom {
    /// `[rows, hc]` each stream's 1/rms, as the last chain left them.
    pub fn nscale(&self) -> &CudaSlice<f32> {
        &self.nscale
    }

    /// The counters, zero between launches.
    pub fn counters(&self) -> &CudaSlice<u32> {
        &self.ctl
    }
}

/// Where a chain lands the mixed rows, `[rows, hidden]`: in every plane given.
#[derive(Default)]
pub struct MixedRows<'a> {
    pub f32: Option<&'a mut CudaSlice<f32>>,
    pub f16: Option<&'a mut CudaSlice<half::f16>>,
    /// What [`GpuExecutor::f16_to_s8_rows`] makes of the f16 ones, which are
    /// then the place they pass through: that plane and the low-rank rows hold
    /// nothing afterwards.
    pub s8: Option<&'a mut S8Rows>,
    /// The codes and block scales `quantize_nvf4_gs` makes of the f32 rows
    /// against this static scale, or with 0 `quantize_nvf4`'s.
    pub nvf4: Option<(&'a mut CudaSlice<i8>, &'a mut CudaSlice<u8>, f32)>,
}

/// A mix over a walk's rows, for [`GpuExecutor::f16_hc_chain`].
pub struct HcChain<'a> {
    pub mix: &'a F16HcMix,
    pub room: &'a mut F16HcRoom,
    /// `[rows, hc * hidden]` the walk's state, updated in place
    pub state: &'a mut CudaSlice<half::f16>,
    /// `[rows, hidden]` what the block before the mix put out; `None` where the
    /// state is complete
    pub block: Option<HcPlane<'a>>,
    /// `[rows, hc]` the inject logits that weigh it, and then this mix's own
    pub inject: &'a mut CudaSlice<f32>,
    /// `[rows, lr]` the low-rank rows behind their silu
    pub low: &'a mut CudaSlice<half::f16>,
    pub out: MixedRows<'a>,
}

impl GpuExecutor {
    /// One of slot 1200's sizes for walks of up to `rows` rows; 0 where the
    /// pack lacks the chain or the device or the shape is not its own.
    fn f16_hc_chain_size(&self, what: u32, rows: usize, s: HcShape) -> usize {
        match (self.kernels.f16_hc_chain, self.kernels.f16_hc_chain_size) {
            (Some(_), Some(f)) => {
                let (hc, hidden, lr) = (s.hc as u32, s.hidden as u32, s.lr as u32);
                // SAFETY: ABI contract (slot 1200): a pure function of its
                // arguments
                (unsafe { f(what, rows as u32, hc, hidden, lr) }) as usize
            }
            _ => 0,
        }
    }

    /// Whether a prompt walk's mixes of shape `s` run in one launch.
    pub fn f16_hc_chain_takes(&self, s: HcShape) -> bool {
        self.f16_hc_chain_size(0, 1, s) > 0
    }

    /// ...and land their rows in s8 ([`MixedRows::s8`]).
    pub fn f16_hc_chain_lands_s8(&self, s: HcShape) -> bool {
        self.kernels.f16_hc_chain_s8.is_some()
            && self.f16_hc_chain_takes(s)
            // the units the launch makes are one for 256 columns
            && self.pf_tile_seg(s.hidden) == Some(256)
    }

    /// The scratch of a stream's chains over walks of up to `rows` rows,
    /// `None` where they do not run.
    pub fn f16_hc_room(&self, rows: usize, s: HcShape) -> Result<Option<F16HcRoom>, GpuError> {
        Ok(match self.f16_hc_chain_size(0, rows, s) {
            0 => None,
            words => Some(F16HcRoom {
                nscale: self.alloc(rows * s.hc)?,
                part: self.alloc(self.f16_hc_chain_size(1, rows, s))?,
                ctl: self.alloc_u32(words)?,
            }),
        })
    }

    /// A mix's planes for the chain: `down` `[lr + hc, hc * hidden]` the
    /// low-rank rows and then the inject rows, `up` `[hc * hidden, lr]`, and
    /// the weight of the grouped norm in front of them. Nothing normalized is
    /// stored in a chain: the norm's `1 + w` goes into the down's columns here,
    /// the product formed in f32 as the norm's passes form a value's, and what
    /// a row's sum over a stream lacks then is that (row, stream)'s 1/rms.
    /// `Ok(None)` where the chain does not run, where a product leaves f16's
    /// range, or where the pack declines the up's row order: the mix keeps its
    /// passes then, and the load says so.
    pub fn f16_hc_mix(
        &self,
        down: &[f32],
        up: &CudaSlice<half::f16>,
        norm_w: &[f32],
        s: HcShape,
    ) -> Result<Option<F16HcMix>, GpuError> {
        if !self.f16_hc_chain_takes(s) {
            return Ok(None);
        }
        let hw = s.hc * s.hidden;
        if down.len() != (s.lr + s.hc) * hw || up.len() != hw * s.lr || norm_w.len() != hw {
            return Err(GpuError::Unsupported(format!(
                "f16_hc_mix: {s:?} out of a down of {}, an up of {} and a norm of {}",
                down.len(),
                up.len(),
                norm_w.len()
            )));
        }
        let mut folded = Vec::with_capacity(down.len());
        for row in down.chunks_exact(hw) {
            for (w, nw) in row.iter().zip(norm_w) {
                let v = w.mul_add(*nw, *w);
                let h = half::f16::from_f32(v);
                if v.is_finite() && !h.is_finite() {
                    return Ok(None);
                }
                folded.push(h);
            }
        }
        let Some(up) = self.f16_hcmix_permute(up, s.lr, s.hidden, s.hc)? else {
            return Ok(None);
        };
        Ok(Some(F16HcMix {
            down: self.f16_to_device(&folded)?,
            up,
            norm_w: self.to_device(norm_w)?,
        }))
    }

    /// The combine of a block's output into the walk's f16 state, the norm
    /// and the down of the mix behind it off that state, and its up + mix, as
    /// one launch (slot 1199, with rows in s8 1214) over `rows` rows. The state
    /// is [`Self::q4x_combine_norm`]'s, bit for bit. A row's bits are its own
    /// at every width of the walk.
    pub fn f16_hc_chain(
        &self,
        p: HcChain<'_>,
        rows: usize,
        s: HcShape,
        eps: f32,
    ) -> Result<(), GpuError> {
        let k = &self.kernels;
        let HcChain {
            mix,
            room,
            state,
            block,
            inject,
            low,
            out,
        } = p;
        let (hw, mixed) = (s.hc * s.hidden, rows * s.hidden);
        let words = self.f16_hc_chain_size(0, rows, s);
        if words == 0
            || room.ctl.len() < words
            || room.part.len() < self.f16_hc_chain_size(1, rows, s)
            || room.nscale.len() < rows * s.hc
            || mix.norm_w.len() != hw
            || mix.down.len() != (s.lr + s.hc) * hw
            || mix.up.len() != hw * s.lr
            || state.len() < rows * hw
            || block.as_ref().is_some_and(|b| b.len() < mixed)
            || inject.len() < rows * s.hc
            || low.len() < rows * s.lr
            || out.f32.as_ref().is_some_and(|b| b.len() < mixed)
            || out.f16.as_ref().is_some_and(|b| b.len() < mixed)
            || (out.s8.as_ref()).is_some_and(|b| out.f16.is_none() || !b.holds(rows, s.hidden))
            || out
                .nvf4
                .as_ref()
                .is_some_and(|(q, s, _)| q.len() < mixed / 2 || s.len() < mixed / 16)
        {
            return Err(GpuError::Unsupported(format!(
                "f16_hc_chain: {rows} rows of {s:?} against undersized planes"
            )));
        }
        let gs = out.nvf4.as_ref().map_or(0.0, |(_, _, gs)| *gs);
        let (nv_q, nv_s) = match out.nvf4 {
            Some((q, s, _)) => (Some(q), Some(s)),
            None => (None, None),
        };
        let in_s8 = out.s8.is_some();
        let (codes, units) = out.s8.map(|r| (&mut r.codes, &mut r.units)).unzip();
        let st = &self.stream;
        let (hp, _g1) = state.device_ptr_mut(st);
        let block16 = block.as_ref().is_some_and(HcPlane::is_h16);
        let block = block.as_ref().map(|b| b.ptr(st));
        let (ip, _g2) = inject.device_ptr_mut(st);
        let (np, _g3) = mix.norm_w.device_ptr(st);
        let (dp, _g4) = mix.down.device_ptr(st);
        let (up, _g5) = mix.up.device_ptr(st);
        let (sp, _g6) = room.nscale.device_ptr_mut(st);
        let (pp, _g7) = room.part.device_ptr_mut(st);
        let (cp, _g8) = room.ctl.device_ptr_mut(st);
        let (lp, _g9) = low.device_ptr_mut(st);
        let (b32, _g10) = opt_mut(out.f32, st);
        let (b16, _g11) = opt_mut(out.f16, st);
        let (q4, _g12) = opt_mut(nv_q, st);
        let (qs, _g13) = opt_mut(nv_s, st);
        let (x8, _g14) = opt_mut(codes, st);
        let (xe, _g15) = opt_mut(units, st);
        // a slot's call: what both take, and between the NVFP4 rows' scale and
        // the counters what one of them does
        macro_rules! go {
            ($f:ident $(, $s8:expr)*) => {{
                let f = k.$f.ok_or(GpuError::MissingOp(stringify!($f)))?;
                // SAFETY: ABI contract (slots 1199, 1214); every plane checked
                // against the shape above
                check(unsafe {
                    f(
                        hp as *mut _,
                        block.as_ref().map_or(0, |(p, _)| *p) as *const _,
                        u32::from(block16),
                        ip as *const _,
                        np as *const _,
                        dp as *const _,
                        up as *const _,
                        sp as *mut _,
                        pp as *mut _,
                        lp as *mut _,
                        ip as *mut _,
                        b32,
                        b16,
                        q4,
                        qs,
                        gs,
                        $($s8,)*
                        cp as *mut _,
                        eps,
                        rows as u32,
                        s.hc as u32,
                        s.hidden as u32,
                        s.lr as u32,
                        self.stream_ptr(),
                    )
                })
            }};
        }
        if in_s8 {
            go!(f16_hc_chain_s8, x8, xe)
        } else {
            go!(f16_hc_chain)
        }
    }
}

/// An output plane's pointer, null where there is none.
fn opt_mut<'a, T>(
    p: Option<&'a mut CudaSlice<T>>,
    stream: &'a std::sync::Arc<cudarc::driver::CudaStream>,
) -> (*mut core::ffi::c_void, Option<SyncOnDrop<'a>>) {
    match p {
        Some(p) => {
            let (ptr, guard) = p.device_ptr_mut(stream);
            (ptr as *mut _, Some(guard))
        }
        None => (core::ptr::null_mut(), None),
    }
}
