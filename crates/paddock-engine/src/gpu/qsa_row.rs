//! The sparse attention of a decode walk by rows (pack slots 1224 to 1226;
//! attn/qsa_append.cuh, attn/qsa_row.cuh): one launch between the projections
//! and the blocks' scores, one between the picks and the out projection. A
//! row's bits are the same whichever rows are beside it.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::types::KvDtype;
use super::{GpuError, GpuExecutor};

/// The shape of an attention layer and its indexer, with what its rotary
/// positions and norms go by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// the indexer's query heads and their width
    pub idx: (usize, usize),
    /// tokens a block of the index
    pub block: usize,
    /// blocks a row attends to at most
    pub picks: usize,
    /// what of a head turns, a pair's share of the pair's before it, the pairs
    /// of the t, h and w axes
    pub rotary: (usize, f32, [u32; 3]),
    pub eps: f32,
}

impl QsaShape {
    fn kv(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// A row of the index projection: its queries, then a raw key.
    fn index(&self) -> usize {
        (self.idx.0 + 1) * self.idx.1
    }
    /// Whether the launches by rows (slots 1224 and 1226) are written for it:
    /// Qwen4's, 16 query heads of 256 over two kv heads, 64 of a head's values
    /// turned, an index of four query heads of 128 over blocks of four tokens.
    fn by_rows(&self) -> bool {
        (self.heads, self.kv_heads, self.head_dim, self.rotary.0) == (16, 2, 256, 64)
            && (self.idx, self.block) == ((4, 128), 4)
    }
}

/// Where the rows of a walk stand: their positions, those by rotary axis
/// `[4, rows]`, their slots, and the slots' tables of 16-token pages.
#[derive(Clone, Copy)]
pub struct QsaAt<'a> {
    pub pos: &'a CudaSlice<u32>,
    pub rope: &'a CudaSlice<u32>,
    pub slots: &'a CudaSlice<u32>,
    pub pages: &'a CudaSlice<u32>,
    pub pages_per_slot: usize,
    pub rows: usize,
}

impl QsaAt<'_> {
    pub(super) fn holds(&self) -> bool {
        self.pos.len() >= self.rows
            && self.rope.len() >= 4 * self.rows
            && self.slots.len() >= self.rows
    }
}

/// What a layer keeps of its rows: the pools' K and V in e4m3, the pooled keys
/// and the slots' rings of raw ones `[slots, ring_len, idx.1]`.
pub struct QsaCaches<'a> {
    pub k: &'a mut CudaSlice<u8>,
    pub v: &'a mut CudaSlice<u8>,
    pub keys: &'a mut CudaSlice<half::bf16>,
    pub ring: &'a mut CudaSlice<f32>,
    pub ring_len: usize,
}

impl GpuExecutor {
    /// Whether the pack has [`Self::q4x_qsa_append`].
    pub fn has_qsa_append(&self) -> bool {
        self.kernels.q4x_qsa_append.is_some()
    }

    /// The projections `k`, `v [rows, kv]` and `iqk [rows, (heads + 1) * width]`
    /// of a walk's rows into the layer's caches, and the index queries `q
    /// [rows, heads, width]` (slot 1224). `norms`: k's, which carries its one,
    /// the index query's and the index key's, which do not. `block_rope`: as
    /// `at.rope`, of the first token of the block a row stands in. Rows of one
    /// slot are neighbours at consecutive positions, at most `run` of them.
    /// False: declined, nothing touched.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_qsa_append(
        &self,
        s: &QsaShape,
        at: QsaAt<'_>,
        (block_rope, run): (&CudaSlice<u32>, usize),
        (k, v, iqk): (&CudaSlice<f32>, &CudaSlice<f32>, &CudaSlice<f32>),
        norms: [&CudaSlice<f32>; 3],
        to: QsaCaches<'_>,
        q: &mut CudaSlice<f32>,
        kv_dtype: KvDtype,
    ) -> Result<bool, GpuError> {
        let name = "q4x_qsa_append";
        let Some(f) = self.kernels.q4x_qsa_append else {
            return Ok(false);
        };
        let n = at.rows;
        if !at.holds()
            || block_rope.len() < 4 * n
            || k.len() < n * s.kv()
            || v.len() < n * s.kv()
            || iqk.len() < n * s.index()
            || norms[0].len() < s.head_dim
            || norms[1].len().min(norms[2].len()) < s.idx.1
            || q.len() < n * s.idx.0 * s.idx.1
        {
            return Err(GpuError::Unsupported(format!(
                "{name}: {n} rows of {s:?} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (kp, _g1) = k.device_ptr(st);
        let (vp, _g2) = v.device_ptr(st);
        let (ip, _g3) = iqk.device_ptr(st);
        let (w0, _g4) = norms[0].device_ptr(st);
        let (w1, _g5) = norms[1].device_ptr(st);
        let (w2, _g6) = norms[2].device_ptr(st);
        let (pp, _g7) = at.pos.device_ptr(st);
        let (rp, _g8) = at.rope.device_ptr(st);
        let (bp, _g9) = block_rope.device_ptr(st);
        let (sp, _g10) = at.slots.device_ptr(st);
        let (tp, _g11) = at.pages.device_ptr(st);
        let (kc, _g12) = to.k.device_ptr_mut(st);
        let (vc, _g13) = to.v.device_ptr_mut(st);
        let (xp, _g14) = to.keys.device_ptr_mut(st);
        let (gp, _g15) = to.ring.device_ptr_mut(st);
        let (qp, _g16) = q.device_ptr_mut(st);
        let (turned, theta, [s0, s1, s2]) = s.rotary;
        // SAFETY: ABI contract (slot 1224); planes sized as checked above, the
        // pools' by the pages the caller gave the slots
        let rc = unsafe {
            f(
                kp as *const _,
                vp as *const _,
                ip as *const _,
                w0 as *const _,
                w1 as *const _,
                w2 as *const _,
                pp as *const _,
                rp as *const _,
                bp as *const _,
                sp as *const _,
                tp as *const _,
                at.pages_per_slot as u32,
                kc as *mut _,
                vc as *mut _,
                xp as *mut _,
                gp as *mut _,
                to.ring_len as u32,
                qp as *mut _,
                n as u32,
                run as u32,
                s.kv_heads as u32,
                s.head_dim as u32,
                s.idx.0 as u32,
                s.idx.1 as u32,
                s.block as u32,
                turned as u32,
                theta,
                s0,
                s1,
                s2,
                s.eps,
                kv_dtype as u32,
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// What [`Self::q4x_qsa_row`]'s launches on one stream share, zero at
    /// first; `None` where the pack does not take the layers' shape on this
    /// device or lacks the launches.
    pub fn q4x_qsa_row_room(&self, s: &QsaShape) -> Result<Option<CudaSlice<u8>>, GpuError> {
        let t = &self.kernels;
        let bytes = match (t.q4x_qsa_row_room, t.q4x_qsa_row) {
            // SAFETY: ABI contract (slot 1225): a function of its argument
            (Some(f), Some(_)) if s.by_rows() => (unsafe { f(s.picks as u32) }) as usize,
            _ => 0,
        };
        if bytes == 0 {
            return Ok(None);
        }
        Ok(Some(self.alloc_u8(bytes)?))
    }

    /// The attention of a walk's rows over their picks `sel [rows, picks]`
    /// (ascending, `cnt [rows]` of them) and the tokens of the block each
    /// stands in (slot 1226): from the q | gate projection's rows `qg [rows,
    /// heads, 2, head_dim]` to `out [rows, heads * head_dim]`, normalized and
    /// gated. `scale`: the scores'. False: declined, nothing touched.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_qsa_row(
        &self,
        s: &QsaShape,
        at: QsaAt<'_>,
        (qg, q_norm): (&CudaSlice<f32>, &CudaSlice<f32>),
        (kc, vc, kv_dtype): (&CudaSlice<u8>, &CudaSlice<u8>, KvDtype),
        (sel, cnt): (&CudaSlice<u32>, &CudaSlice<u32>),
        out: &mut CudaSlice<f32>,
        room: &mut CudaSlice<u8>,
        scale: f32,
    ) -> Result<bool, GpuError> {
        let name = "q4x_qsa_row";
        let Some(f) = self.kernels.q4x_qsa_row else {
            return Ok(false);
        };
        let (n, width) = (at.rows, s.heads * s.head_dim);
        // what `q4x_qsa_row_room` sizes the room by for rows of these picks
        let needs = self
            .kernels
            .q4x_qsa_row_room
            // SAFETY: ABI contract (slot 1225): a function of its argument
            .map_or(0, |f| (unsafe { f(s.picks as u32) }) as usize);
        if !at.holds()
            || qg.len() < n * 2 * width
            || q_norm.len() < s.head_dim
            || sel.len() < n * s.picks
            || cnt.len() < n
            || out.len() < n * width
            || room.len() < needs
        {
            return Err(GpuError::Unsupported(format!(
                "{name}: {n} rows of {s:?} against undersized planes (a room of {} of {needs})",
                room.len()
            )));
        }
        let st = &self.stream;
        let (gp, _g1) = qg.device_ptr(st);
        let (wp, _g2) = q_norm.device_ptr(st);
        let (kp, _g3) = kc.device_ptr(st);
        let (vp, _g4) = vc.device_ptr(st);
        let (pp, _g5) = at.pos.device_ptr(st);
        let (rp, _g6) = at.rope.device_ptr(st);
        let (sp, _g7) = at.slots.device_ptr(st);
        let (tp, _g8) = at.pages.device_ptr(st);
        let (lp, _g9) = sel.device_ptr(st);
        let (np, _g10) = cnt.device_ptr(st);
        let (op, _g11) = out.device_ptr_mut(st);
        let (mp, _g12) = room.device_ptr_mut(st);
        let (turned, theta, [s0, s1, s2]) = s.rotary;
        // SAFETY: ABI contract (slot 1226); planes and room sized as checked
        // above
        let rc = unsafe {
            f(
                gp as *const _,
                wp as *const _,
                kp as *const _,
                vp as *const _,
                pp as *const _,
                rp as *const _,
                sp as *const _,
                tp as *const _,
                at.pages_per_slot as u32,
                lp as *const _,
                np as *const _,
                op as *mut _,
                mp as *mut _,
                n as u32,
                s.heads as u32,
                s.kv_heads as u32,
                s.head_dim as u32,
                s.picks as u32,
                turned as u32,
                theta,
                s0,
                s1,
                s2,
                s.eps,
                scale,
                kv_dtype as u32,
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_launches_by_rows_are_for_one_shape() {
        let qwen4 = QsaShape {
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            idx: (4, 128),
            block: 4,
            picks: 512,
            rotary: (64, 1.0, [11, 11, 10]),
            eps: 1e-6,
        };
        assert!(qwen4.by_rows());
        // Qwen3.8-Flash-Next's query heads, over the same kv heads
        let more = QsaShape { heads: 24, ..qwen4 };
        assert!(!more.by_rows());
    }
}
