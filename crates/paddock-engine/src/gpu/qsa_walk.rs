//! The sparse attention of a prompt walk by groups of eight positions (pack
//! slots 1239 and 1240, attn/qsa_group.cuh).

use std::ops::Range;

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::types::KvDtype;
use super::{GpuError, GpuExecutor, QsaAt, QsaShape};

/// Positions a group holds, from a multiple of it on: the pack's.
const GROUP: usize = 8;

/// The rows of a prompt walk as its attention takes them, and what that works
/// in.
pub struct QsaWalk {
    shape: QsaShape,
    kv: KvDtype,
    /// `[groups][2]` a group's first row and its rows
    grp: CudaSlice<u32>,
    room: CudaSlice<u8>,
    staged: Rows,
}

/// A walk's rows by eight positions.
#[derive(Debug, Default, PartialEq)]
struct Rows {
    /// `[groups][2]` a group's first row and its rows
    grp: Vec<u32>,
    /// the walk's
    rows: usize,
    /// those that see more blocks than they may pick
    deep: Vec<Range<usize>>,
}

impl QsaWalk {
    /// The walk's rows that see more blocks than they may pick, and so want a
    /// selection: the others attend to every block they see.
    pub fn deep(&self) -> &[Range<usize>] {
        &self.staged.deep
    }
}

impl Rows {
    /// Of a walk's runs: the first position and the length of each, in row
    /// order.
    fn of(s: &QsaShape, runs: impl IntoIterator<Item = (usize, usize)>) -> Self {
        // the first position that sees more blocks than a row may pick
        let deep = s.block * (s.picks + 1) - 1;
        let mut w = Rows::default();
        for (pos, len) in runs {
            let end = pos + len;
            let mut at = pos;
            while at < end {
                let rows = (GROUP - at % GROUP).min(end - at);
                w.grp.extend([(w.rows + at - pos) as u32, rows as u32]);
                at += rows;
            }
            let from = w.rows + deep.clamp(pos, end) - pos;
            w.rows += len;
            match w.deep.last_mut() {
                Some(last) if last.end == from => last.end = w.rows,
                _ if from < w.rows => w.deep.push(from..w.rows),
                _ => {}
            }
        }
        w
    }
}

impl GpuExecutor {
    fn qsa_walk_bytes(&self, groups: usize, s: &QsaShape, kv: KvDtype) -> usize {
        let (Some(_), Some(f)) = (self.kernels.q4x_qsa_walk, self.kernels.q4x_qsa_walk_room) else {
            return 0;
        };
        // SAFETY: ABI contract (slot 1239): a function of its arguments
        (unsafe {
            f(
                groups as u32,
                s.heads as u32,
                s.kv_heads as u32,
                s.head_dim as u32,
                s.rotary.0 as u32,
                s.picks as u32,
                kv as u32,
            )
        }) as usize
    }

    /// Whether [`Self::q4x_qsa_walk`] takes the attention's shape and its
    /// pools' type on this device.
    pub fn q4x_qsa_walk_takes(&self, s: &QsaShape, kv: KvDtype) -> bool {
        self.qsa_walk_bytes(1, s, kv) > 0
    }

    /// Room for prompt walks of up to `rows` rows of at most `runs` sequences;
    /// `None` where [`Self::q4x_qsa_walk`] does not take the attention's shape
    /// or its pools' type on this device.
    pub fn q4x_qsa_walk_room(
        &self,
        (rows, runs): (usize, usize),
        s: &QsaShape,
        kv: KvDtype,
    ) -> Result<Option<QsaWalk>, GpuError> {
        // each sequence's rows may begin and end inside a group
        let groups = rows.min(rows / GROUP + 2 * runs).max(1);
        let bytes = self.qsa_walk_bytes(groups, s, kv);
        if bytes == 0 {
            return Ok(None);
        }
        Ok(Some(QsaWalk {
            shape: *s,
            kv,
            grp: self.alloc_u32(2 * groups)?,
            room: self.alloc_u8(bytes)?,
            staged: Rows::default(),
        }))
    }

    /// Set out the walk about to run: the first position and the length of
    /// each of its runs, in row order.
    pub fn q4x_qsa_walk_stage(
        &self,
        walk: &mut QsaWalk,
        runs: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<(), GpuError> {
        walk.staged = Rows::of(&walk.shape, runs);
        let grp = &walk.staged.grp;
        if grp.len() > walk.grp.len() {
            return Err(GpuError::Unsupported(format!(
                "q4x_qsa_walk: {} groups, room for {}",
                grp.len() / 2,
                walk.grp.len() / 2
            )));
        }
        self.upload_u32(grp, &mut walk.grp)
    }

    /// The staged walk's sparse attention: from the q | gate projection's rows
    /// `qg [rows, heads, 2, head_dim]` as they land to `out [rows, heads *
    /// head_dim]`, the out projection's input. The q norm (`q_norm`, with its
    /// one), the rotary positions and the sigmoid gate run on the way. `picks`:
    /// the selection, read for [`QsaWalk::deep`]'s rows; the order of a row's
    /// blocks does not matter. `scale`: the scores'. Queries and softmax
    /// weights are rounded to e4m3 as the pools' K and V are, and a row's bits
    /// depend on its eight positions alone. Beside another stream's work the
    /// blocks come in turns ([`Self::lane_share`]).
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_qsa_walk(
        &self,
        walk: &mut QsaWalk,
        at: QsaAt<'_>,
        (sel, cnt): (&CudaSlice<u32>, &CudaSlice<u32>),
        (qg, q_norm): (&CudaSlice<half::f16>, &CudaSlice<f32>),
        (kc, vc): (&CudaSlice<u8>, &CudaSlice<u8>),
        out: &mut CudaSlice<half::f16>,
        scale: f32,
    ) -> Result<(), GpuError> {
        let name = "q4x_qsa_walk";
        let f = self.kernels.q4x_qsa_walk.ok_or(GpuError::MissingOp(name))?;
        let (s, n) = (walk.shape, at.rows);
        let (width, groups) = (s.heads * s.head_dim, walk.staged.grp.len() / 2);
        if n != walk.staged.rows
            || !at.holds()
            || qg.len() < n * 2 * width
            || q_norm.len() < s.head_dim
            || sel.len() < n * s.picks
            || cnt.len() < n
            || out.len() < n * width
            || walk.room.len() < self.qsa_walk_bytes(groups, &s, walk.kv)
        {
            return Err(GpuError::Unsupported(format!(
                "{name}: {n} rows of {s:?}, {} staged, against undersized planes",
                walk.staged.rows
            )));
        }
        let st = &self.stream;
        let (gp, _g1) = walk.grp.device_ptr(st);
        let (pp, _g2) = at.pos.device_ptr(st);
        let (rp, _g3) = at.rope.device_ptr(st);
        let (lp, _g4) = at.slots.device_ptr(st);
        let (tp, _g5) = at.pages.device_ptr(st);
        let (sp, _g6) = sel.device_ptr(st);
        let (np, _g7) = cnt.device_ptr(st);
        let (qp, _g8) = qg.device_ptr(st);
        let (wp, _g9) = q_norm.device_ptr(st);
        let (kp, _g10) = kc.device_ptr(st);
        let (vp, _g11) = vc.device_ptr(st);
        let (op, _g12) = out.device_ptr_mut(st);
        let (mp, _g13) = walk.room.device_ptr_mut(st);
        let (turned, theta, [s0, s1, s2]) = s.rotary;
        // SAFETY: ABI contract (slot 1240); planes sized as checked above, the
        // pools' by the pages the caller gave the slots
        check(unsafe {
            f(
                gp as *const _,
                pp as *const _,
                rp as *const _,
                lp as *const _,
                tp as *const _,
                at.pages_per_slot as u32,
                sp as *const _,
                np as *const _,
                qp as *const _,
                wp as *const _,
                kp as *const _,
                vp as *const _,
                op as *mut _,
                mp as *mut _,
                groups as u32,
                n as u32,
                s.heads as u32,
                s.kv_heads as u32,
                s.head_dim as u32,
                turned as u32,
                s.picks as u32,
                theta,
                s0,
                s1,
                s2,
                s.eps,
                scale,
                walk.kv as u32,
                self.stream_ptr(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_walks_rows_by_eight_positions() {
        let shape = QsaShape {
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            idx: (4, 128),
            block: 4,
            picks: 512,
            rotary: (64, 1.0, [11, 11, 10]),
            eps: 1e-6,
        };
        // inside a group to inside the next; one row; whole groups; the last
        // position that sees 512 blocks and two that see more; a deep run
        let w = Rows::of(&shape, [(5, 6), (16, 1), (8, 16), (2050, 3), (4096, 8)]);
        let want = [[0, 3], [3, 3], [6, 1], [7, 8], [15, 8], [23, 3], [26, 8]];
        assert_eq!(w.grp, want.concat());
        let deep = 24..34;
        assert_eq!((w.rows, &w.deep[..]), (34, &[deep][..]));
        // a run that sees few blocks parts those that see more
        let w = Rows::of(&shape, [(2051, 5), (0, 4), (9000, 2), (9000, 1)]);
        assert_eq!(w.deep, [0..5, 9..12]);
        let w = Rows::of(&shape, [(0, 2051)]);
        assert!(w.deep.is_empty() && w.grp.len() == 2 * 257);
    }
}
