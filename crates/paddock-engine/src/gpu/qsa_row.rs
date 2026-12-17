//! The sparse attention of a decode walk by rows (pack slot 1193;
//! attn/qsa_append.cuh): one launch between the projections and the blocks'
//! scores.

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
    fn holds(&self) -> bool {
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
    /// [rows, heads, width]` (slot 1193). `norms`: k's, which carries its one,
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
        // SAFETY: ABI contract (slot 1193); planes sized as checked above, the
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
}
