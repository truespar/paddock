//! The linear attention (GDN) of a prompt's run in one launch off its
//! projections in f16 (pack slots 1235, 1236 and 1246, deltanet/run_blk.cuh):
//! the conv, the recurrence sixteen tokens at a time and the gated norm.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GdnShape, GpuError, GpuExecutor, S8Rows};

/// What [`GpuExecutor::gdn_walk`] reads of a prompt walk's rows.
pub struct GdnRows<'a> {
    /// `[rows, channels]` the qkv projection, before the conv
    pub qkv: &'a CudaSlice<half::f16>,
    /// `[rows, v_heads]` the log decay
    pub g: &'a CudaSlice<f32>,
    /// `[rows, v_heads]` the write weight
    pub beta: &'a CudaSlice<f32>,
}

/// The gated norm's rows of a walk in s8, `[rows, v_heads * head_dim]`: what
/// [`GpuExecutor::f16_to_s8_rows`] makes of them under `top`.
pub struct GdnS8<'a> {
    pub to: &'a mut S8Rows,
    /// the walk's, by which the units lie
    pub rows: usize,
    pub top: i32,
}

/// Rows `from..to` of a run of the walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnSpan {
    /// the walk's row the run begins at
    pub off: usize,
    /// the position of the run's first row in its sequence
    pub pos: usize,
    pub from: usize,
    pub to: usize,
}

impl GpuExecutor {
    /// Whether [`Self::gdn_walk`] takes layers of shape `s` on this device, at
    /// the process's state class (slot 1236).
    pub fn gdn_walk_takes(&self, s: GdnShape) -> bool {
        let (Some(_), Some(takes)) = (
            self.kernels.q4x_gdn_seg_blk,
            self.kernels.q4x_gdn_seg_blk_takes,
        ) else {
            return false;
        };
        let (d, taps) = (s.head_dim as u32, s.taps as u32);
        // SAFETY: ABI contract (slot 1236): a function of its arguments
        (unsafe { takes(s.k_heads as u32, s.v_heads as u32, d, d, taps) }) != 0
    }

    /// ...and whether it lands their rows in s8 ([`GdnS8`]).
    pub fn gdn_walk_lands_s8(&self, s: GdnShape) -> bool {
        self.kernels.q4x_gdn_seg_blk_s8.is_some()
            && self.gdn_walk_takes(s)
            // the units a head's block makes are one for its columns
            && self.pf_tile_seg(s.v_heads * s.head_dim) == Some(s.head_dim)
    }

    /// Slot 1235: the run's rows `at` of a walk through the conv (`conv
    /// [channels, taps]`), the recurrence and the gated norm (`norm
    /// [head_dim]`, `eps`), whose rows take the places of the output gate's in
    /// `z [rows, v_heads * head_dim]`, or with `s8` (slot 1246) land there and
    /// leave `z` as it is. `win`: the `taps - 1` raw rows before the run at
    /// that offset, `None` for a fresh one; `state`: the slot's, at an offset
    /// in state elements. A run cut where its position is a multiple of 16
    /// lands the bits of one launch, rows and state, and so does one that comes
    /// back to such a state. They are not slot 1061's bits.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_walk(
        &self,
        s: GdnShape,
        (conv, norm, eps): (&CudaSlice<f32>, &CudaSlice<f32>, f32),
        rows: &GdnRows<'_>,
        at: GdnSpan,
        win: Option<(&CudaSlice<f32>, usize)>,
        (state, state_off): (&mut CudaSlice<f32>, usize),
        z: &mut CudaSlice<half::f16>,
        s8: Option<GdnS8<'_>>,
    ) -> Result<(), GpuError> {
        let k = &self.kernels;
        let (ch, width) = (s.channels(), s.v_heads * s.head_dim);
        let end = at.off + at.to;
        let state_end = (state_off + width * s.head_dim) * Self::dn_state_esz() as usize;
        if at.from > at.to
            || rows.qkv.len() < end * ch
            || rows.g.len() < end * s.v_heads
            || rows.beta.len() < end * s.v_heads
            || z.len() < end * width
            || (s8.as_ref()).is_some_and(|l| l.rows < end || !l.to.holds(l.rows, width))
            || conv.len() < ch * s.taps
            || norm.len() < s.head_dim
            || state.len() * size_of::<f32>() < state_end
            || win.is_some_and(|(w, off)| w.len() < off + s.window())
        {
            return Err(GpuError::Unsupported(format!(
                "q4x_gdn_seg_blk: {at:?} of {s:?} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (qp, _g1) = rows.qkv.device_ptr(st);
        let (gp, _g2) = rows.g.device_ptr(st);
        let (bp, _g3) = rows.beta.device_ptr(st);
        let (cp, _g4) = conv.device_ptr(st);
        let (np, _g5) = norm.device_ptr(st);
        let (sp, _g6) = state.device_ptr_mut(st);
        let (zp, _g7) = z.device_ptr_mut(st);
        let win = win.map(|(w, off)| (w.device_ptr(st), off));
        let wp = (win.as_ref()).map_or(0, |((p, _), off)| p + (off * size_of::<f32>()) as u64);
        // the run's first row in a plane of `width` values a row
        let run = |p: u64, width: usize, bytes: usize| p + (at.off * width * bytes) as u64;
        // a slot's call: what both take, and where its rows go
        macro_rules! go {
            ($f:ident, $($to:expr),*) => {{
                let f = k.$f.ok_or(GpuError::MissingOp(stringify!($f)))?;
                // SAFETY: ABI contract (slots 1235, 1246); planes sized as
                // checked above
                check(unsafe {
                    f(
                        run(qp, ch, 2) as *const _,
                        cp as *const _,
                        wp as *const _,
                        run(gp, s.v_heads, 4) as *const _,
                        run(bp, s.v_heads, 4) as *const _,
                        (sp + state_off as u64 * Self::dn_state_esz()) as *mut _,
                        run(zp, width, 2) as *const _,
                        np as *const _,
                        $($to,)*
                        eps,
                        at.from as u32,
                        ((at.pos + at.from) % 16) as u32,
                        (at.to - at.from) as u32,
                        s.taps as u32,
                        s.k_heads as u32,
                        s.v_heads as u32,
                        s.head_dim as u32,
                        s.head_dim as u32,
                        u32::from(s.tiled),
                        self.stream_ptr(),
                    )
                })
            }};
        }
        let Some(GdnS8 { to, rows, top }) = s8 else {
            return go!(q4x_gdn_seg_blk, run(zp, width, 2) as *mut _);
        };
        let (codes, _g8) = to.codes.device_ptr_mut(st);
        let (units, _g9) = to.units.device_ptr_mut(st);
        go!(
            q4x_gdn_seg_blk_s8,
            run(codes, width, 1) as *mut _,
            run(units, 1, 1) as *mut _,
            rows.next_multiple_of(16) as u32,
            top
        )
    }
}
