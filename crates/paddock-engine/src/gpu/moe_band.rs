//! A decode walk's routed experts in one launch (pack slots 1187, 1188 and
//! 1189, moe/band.cuh): an expert read once for up to eight of the walk's
//! picks of it, a pick's bits the same whatever rows run beside it.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{F8gPlane, GpuError, GpuExecutor, Nvf4MoeLayout, Nvf4MoePlane};

/// The rows a launch of [`GpuExecutor::moe_band`] takes at most.
pub const MOE_BAND_ROWS: usize = 64;

/// What the launches of [`GpuExecutor::moe_band`] work in, those of one walk
/// at a time: the rows in f16, and tickets that are zero between launches.
pub struct MoeBandRoom {
    room: CudaSlice<u8>,
    /// launches so far: one that starts while the one before it ends has
    /// tickets of its own
    turn: u32,
    /// the experts it is for: the hidden width, their ff, how many there are,
    /// the picks a row
    shape: (usize, usize, usize, usize),
}

/// The planes a launch of [`GpuExecutor::moe_band`] reads: the experts' gate,
/// up and down.
#[derive(Clone, Copy)]
pub enum BandExperts<'a> {
    /// row-major NVFP4 (slot 1188)
    Nvf4([&'a Nvf4MoePlane; 3]),
    /// FP8 over 128x128 blocks (slot 1189)
    F8g([&'a F8gPlane; 3]),
}

impl GpuExecutor {
    /// A room for experts of `shape` (the hidden width, their ff, how many
    /// there are, the picks a row); `None` where no launch takes them.
    pub fn moe_band_room(
        &self,
        shape: (usize, usize, usize, usize),
    ) -> Result<Option<MoeBandRoom>, GpuError> {
        let (embd, ff, experts, k) = shape;
        let t = &self.kernels;
        let bytes = match (t.nvf4_moe_band, t.f8g_moe_band, t.moe_band_room) {
            // SAFETY: ABI contract (slot 1187): a function of its arguments
            (Some(_), Some(_), Some(f)) => {
                (unsafe { f(embd as u32, ff as u32, experts as u32, k as u32) }) as usize
            }
            _ => 0,
        };
        if bytes == 0 {
            return Ok(None);
        }
        Ok(Some(MoeBandRoom {
            room: self.alloc_u8(bytes)?,
            turn: 0,
            shape,
        }))
    }

    /// The routed `experts` of rows `[row_off, row_off + rows)` of `x` (up to
    /// [`MOE_BAND_ROWS`] of them), each with its picks `idx` and their weights
    /// `topk_w`: `part [rows * k, hidden]` = weight * (silu(gate x) * up x)
    /// down^T from the first of these rows on, whose sum over a row's picks is
    /// [`Self::moe_slot_combine_init_at`]'s. `act [rows * k, ff]` holds what
    /// lies between, in an order of its own.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_band(
        &self,
        experts: BandExperts<'_>,
        idx: &CudaSlice<u32>,
        topk_w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: &mut CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        room: &mut MoeBandRoom,
        (row_off, rows): (usize, usize),
    ) -> Result<(), GpuError> {
        let name = "moe_band";
        let (embd, ff, n_expert, k) = room.shape;
        let shapes = match experts {
            BandExperts::Nvf4(w) => {
                for p in w {
                    Self::moe_layout_ok(p, Nvf4MoeLayout::Row, name)?;
                }
                w.map(|p| (p.ff, p.in_dim, p.n_expert))
            }
            BandExperts::F8g(w) => w.map(|p| (p.rows, p.in_dim, p.n_expert)),
        };
        let end = row_off + rows;
        let wide = (ff, embd, n_expert);
        if shapes != [wide, wide, (embd, ff, n_expert)]
            || rows > MOE_BAND_ROWS
            || idx.len() < end * k
            || topk_w.len() < end * k
            || x.len() < end * embd
            || act.len() < rows * k * ff
            || part.len() < rows * k * embd
        {
            return Err(GpuError::Unsupported(format!(
                "{name}: rows {row_off}..{end} of {embd} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (ip, _g1) = idx.device_ptr(st);
        let (wp, _g2) = topk_w.device_ptr(st);
        let (xp, _g3) = x.device_ptr(st);
        let (ap, _g4) = act.device_ptr_mut(st);
        let (pp, _g5) = part.device_ptr_mut(st);
        let (rp, _g6) = room.room.device_ptr_mut(st);
        let word = |p: u64, at: usize| (p + at as u64 * 4) as *const core::ffi::c_void;
        let picks = word(ip, row_off * k);
        let weights = word(wp, row_off * k);
        let from = word(xp, row_off * embd);
        let missing = || GpuError::MissingOp(name);
        match experts {
            BandExperts::Nvf4([gate, up, down]) => {
                let f = self.kernels.nvf4_moe_band.ok_or_else(missing)?;
                let (gd, _g7) = gate.data.device_ptr(st);
                let (gs, _g8) = gate.scale.device_ptr(st);
                let (g2, _g9) = gate.scale2.device_ptr(st);
                let (ud, _g10) = up.data.device_ptr(st);
                let (us, _g11) = up.scale.device_ptr(st);
                let (u2, _g12) = up.scale2.device_ptr(st);
                let (dd, _g13) = down.data.device_ptr(st);
                let (ds, _g14) = down.scale.device_ptr(st);
                let (d2, _g15) = down.scale2.device_ptr(st);
                // SAFETY: ABI contract (slot 1188); planes sized as checked
                // above
                check(unsafe {
                    f(
                        gd as *const _,
                        gs as *const _,
                        g2 as *const _,
                        ud as *const _,
                        us as *const _,
                        u2 as *const _,
                        dd as *const _,
                        ds as *const _,
                        d2 as *const _,
                        picks,
                        weights,
                        from,
                        rows as u32,
                        ap as *mut _,
                        pp as *mut _,
                        rp as *mut _,
                        room.turn,
                        self.stream_ptr(),
                    )
                })?;
            }
            BandExperts::F8g([gate, up, down]) => {
                let f = self.kernels.f8g_moe_band.ok_or_else(missing)?;
                let (gd, _g7) = gate.data.device_ptr(st);
                let (gs, _g8) = gate.scale.device_ptr(st);
                let (ud, _g9) = up.data.device_ptr(st);
                let (us, _g10) = up.scale.device_ptr(st);
                let (dd, _g11) = down.data.device_ptr(st);
                let (ds, _g12) = down.scale.device_ptr(st);
                // SAFETY: ABI contract (slot 1189); planes sized as checked
                // above
                check(unsafe {
                    f(
                        gd as *const _,
                        gs as *const _,
                        ud as *const _,
                        us as *const _,
                        dd as *const _,
                        ds as *const _,
                        picks,
                        weights,
                        from,
                        rows as u32,
                        ap as *mut _,
                        pp as *mut _,
                        rp as *mut _,
                        room.turn,
                        self.stream_ptr(),
                    )
                })?;
            }
        }
        room.turn = room.turn.wrapping_add(1);
        Ok(())
    }
}
