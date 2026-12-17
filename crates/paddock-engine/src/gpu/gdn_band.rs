//! The linear attention (GDN) of a decode walk in one launch (pack slots 1190
//! to 1192, deltanet/band.cuh): a slot's state in f16, written once in sixteen
//! tokens, and beside it the rows since. A row's bits are the same however its
//! sequence came in walks.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor};

/// The rows a run of [`GpuExecutor::gdn_band`] has at most.
pub const GDN_BAND_RUN: usize = 16;

/// A GDN layer's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnShape {
    pub hidden: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub head_dim: usize,
    /// the conv's taps
    pub taps: usize,
    /// value head `i` reads key head `i % k_heads`, else `i / (v_heads /
    /// k_heads)`
    pub tiled: bool,
}

impl GdnShape {
    /// The conv's channels: q and k of every key head, v of every value head.
    pub(super) fn channels(&self) -> usize {
        (2 * self.k_heads + self.v_heads) * self.head_dim
    }
    /// A slot's state in its own plane, in f32 words: the plane is in the
    /// state class (`GpuExecutor::dn_state_esz`).
    fn state(&self) -> usize {
        let values = self.v_heads * self.head_dim * self.head_dim;
        (values * GpuExecutor::dn_state_esz() as usize).div_ceil(4)
    }
    /// The conv's inputs before a row, in values.
    pub(super) fn window(&self) -> usize {
        (self.taps - 1) * self.channels()
    }
}

/// What a layer reads beside its projections: `ab [2 * v_heads, hidden]`,
/// `ssm_a` and `dt [v_heads]`, `conv [channels, taps]`, the gated norm's
/// `norm [head_dim]` and epsilon.
pub struct GdnWeights<'a> {
    pub ab: &'a CudaSlice<f32>,
    pub ssm_a: &'a CudaSlice<f32>,
    pub dt: &'a CudaSlice<f32>,
    pub conv: &'a CudaSlice<f32>,
    pub norm: &'a CudaSlice<f32>,
    pub eps: f32,
}

/// The next rows of one slot's sequence, as the launches read them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct GdnBandRun {
    pub slot: u32,
    /// its rows `off .. off + len` of the walk, the first at position `pos`
    pub off: u32,
    pub len: u32,
    pub pos: u32,
    /// the position the slot's state stands at
    pub base: u32,
    /// where the sequence came into the band: what lies before is the
    /// window's
    pub since: u32,
    /// the state is still the slot's own plane's (1), else 0
    pub fresh: u32,
    /// the slot of the planes that [`GpuExecutor::gdn_band_leave`] writes
    pub to: u32,
}

impl GdnBandRun {
    pub const WORDS: usize = 8;
    pub fn words(self) -> [u32; Self::WORDS] {
        [
            self.slot, self.off, self.len, self.pos, self.base, self.since, self.fresh, self.to,
        ]
    }
}

impl GpuExecutor {
    /// The bytes a slot of the band has of a layer of shape `s`; `None` where
    /// the device, the layer's shape or the state class has no such launch.
    pub fn gdn_band_slot(&self, s: GdnShape) -> Option<usize> {
        let (Some(_), Some(_), Some(f)) = (
            self.kernels.gdn_band,
            self.kernels.gdn_band_leave,
            self.kernels.gdn_band_slot,
        ) else {
            return None;
        };
        // SAFETY: ABI contract (slot 1190): a function of its arguments
        let bytes = unsafe {
            f(
                s.k_heads as u32,
                s.v_heads as u32,
                s.head_dim as u32,
                s.taps as u32,
                GDN_BAND_RUN as u32,
            )
        } as usize;
        (bytes > 0 && s.hidden == 16 * s.head_dim).then_some(bytes)
    }

    /// Rows of a decode walk from their projections to the out projection's
    /// input `out [rows, v_heads * head_dim]` (slot 1191): `runs [n_runs]` of
    /// [`GdnBandRun`] over the block input `x [rows, hidden]`, `qkv [rows,
    /// channels]` and `z [rows, v_heads * head_dim]`. `band`: every slot's
    /// [`Self::gdn_band_slot`] bytes. The slots' own planes, `state` in the
    /// state class and the conv windows `win`, are read for a slot that has
    /// just come, never written.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_band(
        &self,
        s: GdnShape,
        w: &GdnWeights<'_>,
        (x, qkv, z): (&CudaSlice<f32>, &CudaSlice<f32>, &CudaSlice<f32>),
        (state, win): (&CudaSlice<f32>, &CudaSlice<f32>),
        band: &mut CudaSlice<u8>,
        (runs, n_runs, rows): (&CudaSlice<u32>, usize, usize),
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let name = "gdn_band";
        let f = self.kernels.gdn_band.ok_or(GpuError::MissingOp(name))?;
        let slots = self.gdn_band_slots(s, band, name)?;
        let width = s.v_heads * s.head_dim;
        if w.ab.len() < 2 * s.v_heads * s.hidden
            || w.ssm_a.len() < s.v_heads
            || w.dt.len() < s.v_heads
            || w.conv.len() < s.channels() * s.taps
            || w.norm.len() < s.head_dim
            || x.len() < rows * s.hidden
            || qkv.len() < rows * s.channels()
            || z.len() < rows * width
            || out.len() < rows * width
            || state.len() < slots * s.state()
            || win.len() < slots * s.window()
            || runs.len() < n_runs * GdnBandRun::WORDS
        {
            return Err(GpuError::Unsupported(format!(
                "{name}: {rows} rows in {n_runs} runs of {s:?} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (xp, _g1) = x.device_ptr(st);
        let (qp, _g2) = qkv.device_ptr(st);
        let (zp, _g3) = z.device_ptr(st);
        let (abp, _g4) = w.ab.device_ptr(st);
        let (sp, _g5) = w.ssm_a.device_ptr(st);
        let (dp, _g6) = w.dt.device_ptr(st);
        let (cp, _g7) = w.conv.device_ptr(st);
        let (np, _g8) = w.norm.device_ptr(st);
        let (stp, _g9) = state.device_ptr(st);
        let (wp, _g10) = win.device_ptr(st);
        let (bp, _g11) = band.device_ptr_mut(st);
        let (op, _g12) = out.device_ptr_mut(st);
        let (rp, _g13) = runs.device_ptr(st);
        // SAFETY: ABI contract (slot 1191); planes sized as checked above
        check(unsafe {
            f(
                xp as *const _,
                qp as *const _,
                zp as *const _,
                abp as *const _,
                sp as *const _,
                dp as *const _,
                cp as *const _,
                np as *const _,
                stp as *const _,
                wp as *const _,
                bp as *mut _,
                op as *mut _,
                rp as *const _,
                n_runs as u32,
                w.eps,
                s.hidden as u32,
                s.k_heads as u32,
                s.v_heads as u32,
                u32::from(s.tiled),
                self.stream_ptr(),
            )
        })
    }

    /// What the slots of `runs` stand for (slot 1192): each run's state at its
    /// `pos`, in the state class, and the conv's last inputs into slot `to` of
    /// the slots' own planes `state` and `win`, or into a record: `to` is a
    /// pool and the f32 words its state and its window begin at. The band
    /// stays as it is.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_band_leave(
        &self,
        s: GdnShape,
        band: &CudaSlice<u8>,
        (runs, first, n_runs): (&CudaSlice<u32>, usize, usize),
        (state, win): (&mut CudaSlice<f32>, &mut CudaSlice<f32>),
        to: Option<(&mut CudaSlice<f32>, usize, usize)>,
    ) -> Result<(), GpuError> {
        let name = "gdn_band_leave";
        let f = self
            .kernels
            .gdn_band_leave
            .ok_or(GpuError::MissingOp(name))?;
        let slots = self.gdn_band_slots(s, band, name)?;
        let fits = match &to {
            Some((pool, so, wo)) => pool.len() >= (so + s.state()).max(wo + s.window()),
            None => state.len() >= slots * s.state(),
        };
        if !fits
            || win.len() < slots * s.window()
            || runs.len() < (first + n_runs) * GdnBandRun::WORDS
        {
            return Err(GpuError::Unsupported(format!(
                "{name}: {n_runs} runs of {s:?} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (bp, _g1) = band.device_ptr(st);
        let (rp, _g2) = runs.device_ptr(st);
        let (wp, _g3) = win.device_ptr_mut(st);
        let (sp, _g4) = state.device_ptr_mut(st);
        let (ts, tw) = match to {
            Some((pool, so, wo)) => {
                let (p, _g5) = pool.device_ptr_mut(st);
                (p + 4 * so as u64, p + 4 * wo as u64)
            }
            None => (sp, wp),
        };
        // SAFETY: ABI contract (slot 1192); planes sized as checked above
        check(unsafe {
            f(
                wp as *const _,
                bp as *const _,
                (rp + (4 * first * GdnBandRun::WORDS) as u64) as *const _,
                n_runs as u32,
                ts as *mut _,
                tw as *mut _,
                s.k_heads as u32,
                s.v_heads as u32,
                u32::from(s.tiled),
                self.stream_ptr(),
            )
        })
    }

    /// How many slots `band` holds of a layer the launches take.
    fn gdn_band_slots(
        &self,
        s: GdnShape,
        band: &CudaSlice<u8>,
        name: &'static str,
    ) -> Result<usize, GpuError> {
        self.gdn_band_slot(s)
            .map(|b| band.len() / b)
            .ok_or_else(|| GpuError::Unsupported(format!("{name}: no launch for {s:?}")))
    }
}
