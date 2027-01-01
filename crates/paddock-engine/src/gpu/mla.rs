//! Multi-head latent attention over paged FP8 rows, and the pooled index that
//! picks what a sparse layer's rows see - pack slots 1190-1194 (attn/mla.cuh
//! has the row formats).
//!
//! A pass's rows are named by `row_sp` (slot << 24 | position) and, for the
//! rotary parts, `pos3` (time, height, width). Offsets and strides are in
//! elements of the slice's type.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::cols::Cols;
use super::error::check;
use super::{GpuError, GpuExecutor};

/// Tokens a page holds.
pub const MLA_BLOCK: usize = 16;
/// Bytes of a token's row: 512 e4m3 | 4 scales | 64 bf16.
pub const MLA_ROW: usize = 656;
/// Bytes of a pooled group key (128 bf16); four tokens share one.
pub const IPOOL_KEY: usize = 256;
/// A slot's ring of raw index keys: positions, and floats each.
pub const IPOOL_RING: (usize, usize) = (32, 132);

/// Floats the split form's partials take.
pub const fn mla_part(rows: usize, heads: usize, splits: usize) -> usize {
    rows * heads / 16 * splits * 8224
}

/// The rows of a pass.
#[derive(Clone, Copy)]
pub struct MlaRows<'a> {
    pub row_sp: &'a CudaSlice<u32>,
    /// `[rows][3]`
    pub pos3: &'a CudaSlice<u32>,
    pub n: usize,
}

/// What a row attends.
#[derive(Clone, Copy)]
pub enum MlaSees<'a> {
    /// Its last `n` positions, itself included; 0 = all of them.
    Last(usize),
    /// Its open group and `count[r]` ascending complete ones of `sel[r * k..]`.
    Groups {
        sel: &'a CudaSlice<i32>,
        k: usize,
        count: &'a CudaSlice<u32>,
    },
}

/// The types [`GpuExecutor::mla_values`] lands in.
pub trait MlaValue: cudarc::driver::DeviceRepr {
    const MODE: u32;
}
impl MlaValue for f32 {
    const MODE: u32 = 1;
}
impl MlaValue for half::bf16 {
    const MODE: u32 = 2;
}

/// The pooled index's planes.
pub struct IndexPool<'a> {
    pub token_norm: &'a CudaSlice<half::bf16>,
    /// `[128][128]`
    pub value: &'a CudaSlice<f32>,
    pub gate: &'a CudaSlice<f32>,
    /// `[4][128]`
    pub ape: &'a CudaSlice<f32>,
    pub key_norm: &'a CudaSlice<f32>,
    pub eps: f32,
}

fn need(ok: bool, what: &str) -> Result<(), GpuError> {
    if ok {
        Ok(())
    } else {
        Err(GpuError::Unsupported(format!("latent attention: {what}")))
    }
}

macro_rules! op {
    ($self:ident, $slot:ident) => {
        $self
            .kernels
            .$slot
            .ok_or(GpuError::MissingOp(stringify!($slot)))?
    };
}

impl GpuExecutor {
    pub fn has_mla(&self) -> bool {
        self.kernels.mla_store.is_some()
            && self.kernels.mla_heads.is_some()
            && self.kernels.mla_attn.is_some()
            && self.kernels.ipool_keys.is_some()
            && self.kernels.ipool_scores.is_some()
    }

    /// Slot 1190: a pass's raw latents and rotary keys (576 columns of `y`)
    /// into the paged store.
    pub fn mla_store(
        &self,
        y: Cols<'_>,
        (norm, eps): (&CudaSlice<half::bf16>, f32),
        inv: &CudaSlice<f32>,
        rows: MlaRows<'_>,
        (bt, bt_stride): (&CudaSlice<u32>, usize),
        pool: &mut CudaSlice<u8>,
    ) -> Result<(), GpuError> {
        let f = op!(self, mla_store);
        need(
            y.holds(rows.n, 576)
                && norm.len() >= 512
                && inv.len() >= 32
                && rows.row_sp.len() >= rows.n
                && rows.pos3.len() >= 3 * rows.n,
            "store planes",
        )?;
        let (yp, _g0) = y.y.device_ptr(&self.stream);
        let (np, _g1) = norm.device_ptr(&self.stream);
        let (ip, _g2) = inv.device_ptr(&self.stream);
        let (pp, _g3) = rows.pos3.device_ptr(&self.stream);
        let (rp, _g4) = rows.row_sp.device_ptr(&self.stream);
        let (bp, _g5) = bt.device_ptr(&self.stream);
        let (kp, _g6) = pool.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1190); the table names pages of `pool`
        check(unsafe {
            f(
                yp as *const _,
                y.stride as u32,
                y.off as u32,
                np as *const _,
                eps,
                ip as *const _,
                pp as *const _,
                rp as *const _,
                bp as *const _,
                bt_stride as u32,
                kp as *mut _,
                rows.n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1191, mode 0: every head's query `[rows][heads][576]` in the
    /// latent's space, from its 256 columns of `q`. `w` `[heads][512][192]`.
    pub fn mla_query(
        &self,
        q: Cols<'_>,
        w: &CudaSlice<half::bf16>,
        heads: usize,
        inv: &CudaSlice<f32>,
        rows: MlaRows<'_>,
        out: &mut CudaSlice<half::bf16>,
    ) -> Result<(), GpuError> {
        let f = op!(self, mla_heads);
        need(
            q.holds(rows.n, heads * 256)
                && w.len() >= heads * 512 * 192
                && inv.len() >= 32
                && rows.pos3.len() >= 3 * rows.n
                && out.len() >= rows.n * heads * 576,
            "query planes",
        )?;
        let (qp, _g0) = q.y.device_ptr(&self.stream);
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (ip, _g2) = inv.device_ptr(&self.stream);
        let (pp, _g3) = rows.pos3.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1191)
        check(unsafe {
            f(
                0,
                qp as *const _,
                core::ptr::null(),
                q.stride as u32,
                q.off as u32,
                wp as *const _,
                heads as u32,
                op as *mut _,
                ip as *const _,
                pp as *const _,
                rows.n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1191, modes 1 and 2: `out [rows][heads * 256]`, f32 or bf16, =
    /// each head's value of its attended latent, times the sigmoid of its
    /// columns of `gate`. `w` `[heads][256][512]`.
    pub fn mla_values<T: MlaValue>(
        &self,
        lat: &CudaSlice<half::bf16>,
        gate: Cols<'_>,
        w: &CudaSlice<half::bf16>,
        heads: usize,
        out: &mut CudaSlice<T>,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, mla_heads);
        need(
            gate.holds(n, heads * 256)
                && w.len() >= heads * 256 * 512
                && lat.len() >= n * heads * 512
                && out.len() >= n * heads * 256,
            "value planes",
        )?;
        let (lp, _g0) = lat.device_ptr(&self.stream);
        let (gp, _g1) = gate.y.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1191)
        check(unsafe {
            f(
                T::MODE,
                lp as *const _,
                gp as *const _,
                gate.stride as u32,
                gate.off as u32,
                wp as *const _,
                heads as u32,
                op as *mut _,
                core::ptr::null(),
                core::ptr::null(),
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1192: `lat [rows][heads][512]` = the attended latents of the rows
    /// `list` names (None: all of them). `split`: (blocks a row's keys go to,
    /// keys a block, partials of [`mla_part`] floats) - the bits follow from
    /// the two numbers and the row, never from the rows beside it.
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attn(
        &self,
        q: &CudaSlice<half::bf16>,
        (heads, sink): (usize, &CudaSlice<f32>),
        list: Option<(&CudaSlice<u32>, usize)>,
        rows: MlaRows<'_>,
        sees: MlaSees<'_>,
        (bt, bt_stride): (&CudaSlice<u32>, usize),
        pool: &CudaSlice<u8>,
        lat: &mut CudaSlice<half::bf16>,
        split: Option<(usize, usize, &mut CudaSlice<f32>)>,
    ) -> Result<(), GpuError> {
        let f = op!(self, mla_attn);
        let n = list.map_or(rows.n, |(_, n)| n);
        need(
            q.len() >= rows.n * heads * 576
                && sink.len() >= heads
                && list.is_none_or(|(l, n)| l.len() >= n)
                && lat.len() >= rows.n * heads * 512
                && split
                    .as_ref()
                    .is_none_or(|(s, _, p)| p.len() >= mla_part(n, heads, *s)),
            "attention planes",
        )?;
        let (last, picked) = match sees {
            MlaSees::Last(w) => (w, None),
            MlaSees::Groups { sel, k, count } => {
                need(
                    sel.len() >= rows.n * k && count.len() >= rows.n,
                    "picked groups",
                )?;
                (0, Some((sel, k, count)))
            }
        };
        let (qp, _g0) = q.device_ptr(&self.stream);
        let (sp, _g1) = sink.device_ptr(&self.stream);
        let lp = list.map(|(l, _)| l.device_ptr(&self.stream));
        let (rp, _g2) = rows.row_sp.device_ptr(&self.stream);
        let ep = picked.map(|(s, _, _)| s.device_ptr(&self.stream));
        let cp = picked.map(|(_, _, c)| c.device_ptr(&self.stream));
        let (bp, _g3) = bt.device_ptr(&self.stream);
        let (kp, _g4) = pool.device_ptr(&self.stream);
        let (op, _g5) = lat.device_ptr_mut(&self.stream);
        let (splits, span, part) = match split {
            Some((s, w, p)) => (s, w, Some(p.device_ptr_mut(&self.stream))),
            None => (1, 0, None),
        };
        // SAFETY: ABI contract (slot 1192); every key's page is in the table
        check(unsafe {
            f(
                qp as *const _,
                heads as u32,
                sp as *const _,
                lp.as_ref().map_or(0, |(p, _)| *p) as *const _,
                rp as *const _,
                ep.as_ref().map_or(0, |(p, _)| *p) as *const _,
                picked.map_or(0, |(_, k, _)| k) as u32,
                cp.as_ref().map_or(0, |(p, _)| *p) as *const _,
                last as u32,
                bp as *const _,
                bt_stride as u32,
                kp as *const _,
                op as *mut _,
                n as u32,
                splits as u32,
                span as u32,
                part.as_ref().map_or(0, |(p, _)| *p) as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1193: the group keys the pass's rows complete, and the slots'
    /// rings of raw keys. `y`: 128 raw key columns; `runs` = (row in its run
    /// << 16 | run, run lengths).
    #[allow(clippy::too_many_arguments)]
    pub fn ipool_keys(
        &self,
        y: Cols<'_>,
        w: &IndexPool<'_>,
        inv: &CudaSlice<f32>,
        rows: MlaRows<'_>,
        (run_of, run_len): (&CudaSlice<u32>, &CudaSlice<u32>),
        (bt, bt_stride): (&CudaSlice<u32>, usize),
        ring: &mut CudaSlice<f32>,
        pool: &mut CudaSlice<u8>,
    ) -> Result<(), GpuError> {
        let f = op!(self, ipool_keys);
        need(
            y.holds(rows.n, 128)
                && w.token_norm.len() >= 128
                && w.value.len() >= 128 * 128
                && w.gate.len() >= 128 * 128
                && w.ape.len() >= 4 * 128
                && w.key_norm.len() >= 128
                && inv.len() >= 32
                && rows.pos3.len() >= 3 * rows.n
                && run_of.len() >= rows.n,
            "index planes",
        )?;
        let (yp, _g0) = y.y.device_ptr(&self.stream);
        let (tp, _g1) = w.token_norm.device_ptr(&self.stream);
        let (vp, _g2) = w.value.device_ptr(&self.stream);
        let (gp, _g3) = w.gate.device_ptr(&self.stream);
        let (ap, _g4) = w.ape.device_ptr(&self.stream);
        let (np, _g5) = w.key_norm.device_ptr(&self.stream);
        let (ip, _g6) = inv.device_ptr(&self.stream);
        let (pp, _g7) = rows.pos3.device_ptr(&self.stream);
        let (rp, _g8) = rows.row_sp.device_ptr(&self.stream);
        let (op, _g9) = run_of.device_ptr(&self.stream);
        let (lp, _g10) = run_len.device_ptr(&self.stream);
        let (bp, _g11) = bt.device_ptr(&self.stream);
        let (qp, _g12) = ring.device_ptr_mut(&self.stream);
        let (kp, _g13) = pool.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1193)
        check(unsafe {
            f(
                yp as *const _,
                y.stride as u32,
                y.off as u32,
                tp as *const _,
                vp as *const _,
                gp as *const _,
                ap as *const _,
                np as *const _,
                w.eps,
                ip as *const _,
                pp as *const _,
                rp as *const _,
                op as *const _,
                lp as *const _,
                bp as *const _,
                bt_stride as u32,
                qp as *mut _,
                kp as *mut _,
                rows.n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1194: `scores[i][n]`, `n < pos / 4`, of pass row `list[i]`
    /// against every complete group before its own; `q` its 16 x 128 query
    /// columns, `hw` the 16 head weights'.
    #[allow(clippy::too_many_arguments)]
    pub fn ipool_scores(
        &self,
        q: Cols<'_>,
        hw: Cols<'_>,
        inv: &CudaSlice<f32>,
        rows: MlaRows<'_>,
        (list, n): (&CudaSlice<u32>, usize),
        (bt, bt_stride): (&CudaSlice<u32>, usize),
        pool: &CudaSlice<u8>,
        (scores, lmax): (&mut CudaSlice<f32>, usize),
    ) -> Result<(), GpuError> {
        let f = op!(self, ipool_scores);
        need(
            q.holds(rows.n, 2048)
                && hw.holds(rows.n, 16)
                && inv.len() >= 32
                && list.len() >= n
                && scores.len() >= n * lmax,
            "score planes",
        )?;
        let (yp, _g0) = q.y.device_ptr(&self.stream);
        let (xp, _g1) = hw.y.device_ptr(&self.stream);
        let (ip, _g2) = inv.device_ptr(&self.stream);
        let (pp, _g3) = rows.pos3.device_ptr(&self.stream);
        let (lp, _g4) = list.device_ptr(&self.stream);
        let (rp, _g5) = rows.row_sp.device_ptr(&self.stream);
        let (bp, _g6) = bt.device_ptr(&self.stream);
        let (kp, _g7) = pool.device_ptr(&self.stream);
        let (sp, _g8) = scores.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1194)
        check(unsafe {
            f(
                yp as *const _,
                q.stride as u32,
                q.off as u32,
                xp as *const _,
                hw.stride as u32,
                hw.off as u32,
                ip as *const _,
                pp as *const _,
                lp as *const _,
                rp as *const _,
                bp as *const _,
                bt_stride as u32,
                kp as *const _,
                sp as *mut _,
                lmax as u32,
                n as u32,
                self.stream_ptr(),
            )
        })
    }
}
