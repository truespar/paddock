//! The slots' pages. A token keeps one row a layer whatever the head count
//! (`MLA_ROW` bytes: an e4m3 latent, its scales, a rotary key), and on the
//! sparse layers a quarter of a pooled group key. Two pools, since the two
//! kinds of layer forget differently: the sparse layers' pages last as long as
//! the sequence, the window layers' only while a later token can still see
//! them. Pages are refcounted, so a cached prefix and the slots that resume
//! over it share them.
//!
//! A group of four tokens is pooled when its last one arrives, off a small
//! ring of the slot's latest raw keys; a sequence that starts over at a page's
//! edge needs nothing from it.

use std::collections::VecDeque;

use cudarc::driver::CudaSlice;
use paddock_models::hyv4flash::{HyV4Block, HyV4FlashConfig};

use super::pictures::Pictures;
use crate::gpu::{GpuExecutor, IPOOL_KEY, IPOOL_RING, MLA_BLOCK, MLA_ROW};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::kv_pool::{BlockId, KvPool};

/// Tokens a slot's window keeps past what its layers read: a checkpoint is cut
/// at a page's edge, up to a page behind the slot.
const MARGIN: usize = 32;

/// One slot's pages: consecutive ones from page `first` of the sequence.
#[derive(Default)]
struct Pages {
    first: usize,
    ids: VecDeque<BlockId>,
}

/// A pool and every slot's table over it, on the host and on the device
/// (`[slots][stride]`, entry `p / 16` is position `p`'s page).
pub(crate) struct Store {
    pub pool: KvPool,
    pub bt: CudaSlice<u32>,
    pub stride: usize,
    slots: Vec<Pages>,
}

impl Store {
    fn alloc(
        e: &GpuExecutor,
        slots: usize,
        stride: usize,
        pages: usize,
    ) -> Result<Self, GpuModelError> {
        Ok(Self {
            pool: KvPool::with_blocks(pages as u32),
            bt: e.alloc_u32(slots * stride)?,
            stride,
            slots: (0..slots).map(|_| Pages::default()).collect(),
        })
    }

    /// Pages for the positions up to `upto` of `slot`, which stands at `from`.
    fn ensure(
        &mut self,
        e: &GpuExecutor,
        slot: usize,
        from: usize,
        upto: usize,
    ) -> Result<(), GpuModelError> {
        let s = &mut self.slots[slot];
        if s.ids.is_empty() {
            s.first = from / MLA_BLOCK;
        }
        let have = s.first + s.ids.len();
        let mut new = Vec::new();
        for _ in have..pages(upto) {
            match self.pool.alloc() {
                Ok(b) => new.push(b),
                Err(_) => {
                    new.into_iter().for_each(|b| self.pool.release(b));
                    return Err(GpuModelError::PoolExhausted);
                }
            }
        }
        if !new.is_empty() {
            e.m5_htod_at(&new, &mut self.bt, slot * self.stride + have)?;
            s.ids.extend(new);
        }
        Ok(())
    }

    /// Give back the pages that end at or before position `pos`.
    fn forget(&mut self, slot: usize, pos: usize) {
        let s = &mut self.slots[slot];
        while (s.first + 1) * MLA_BLOCK <= pos {
            let Some(b) = s.ids.pop_front() else { break };
            self.pool.release(b);
            s.first += 1;
        }
    }

    /// The first `n` pages of `slot`, which holds its sequence from the start.
    pub(super) fn first_pages(&self, slot: usize, n: usize) -> Vec<BlockId> {
        self.slots[slot].ids.iter().copied().take(n).collect()
    }

    /// Pages `slot` lacks for positions up to `upto`.
    pub(super) fn short_of(&self, slot: usize, upto: usize) -> usize {
        let s = &self.slots[slot];
        pages(upto).saturating_sub(s.first + s.ids.len())
    }

    /// Share `ids` as an empty `slot`'s pages, the last ending at `pos`.
    fn adopt(
        &mut self,
        e: &GpuExecutor,
        slot: usize,
        ids: &[BlockId],
        pos: usize,
    ) -> Result<(), GpuModelError> {
        let first = pos / MLA_BLOCK - ids.len();
        ids.iter().for_each(|&b| self.pool.retain(b));
        self.slots[slot] = Pages {
            first,
            ids: ids.iter().copied().collect(),
        };
        Ok(e.m5_htod_at(ids, &mut self.bt, slot * self.stride + first)?)
    }

    fn clear(&mut self, slot: usize) {
        for b in std::mem::take(&mut self.slots[slot].ids) {
            self.pool.release(b);
        }
    }
}

pub(crate) struct Kv {
    pub slots: usize,
    pub sparse: Store,
    pub window: Store,
    /// tokens a window layer's row sees, itself included
    span: usize,
    /// a sparse layer's rows, group keys, and `[slots]` rings of raw keys
    pub rows: Vec<CudaSlice<u8>>,
    pub keys: Vec<CudaSlice<u8>>,
    pub rings: Vec<CudaSlice<f32>>,
    /// a window layer's rows
    pub wrows: Vec<CudaSlice<u8>>,
    /// the tokens each slot holds (a picture's rows by their keys,
    /// pictures.rs): their count is where it stands
    pub toks: Vec<Vec<u32>>,
    /// how many at a slot's end are drafts its stream has yet to take
    pub guessed: Vec<usize>,
    /// (first, count) positions of a slot the drafter may start behind
    pub kept: Vec<(usize, usize)>,
    /// the pictures among a slot's rows, and among those on their way in
    pub pictures: Vec<Pictures>,
}

/// Pages that hold `n` tokens.
pub(crate) fn pages(n: usize) -> usize {
    n.div_ceil(MLA_BLOCK)
}

/// Window pages for `slots` slots, up to `rows` tokens of theirs on the way,
/// and `more`.
pub(super) fn window_pages(slots: usize, window: usize, rows: usize, more: usize) -> usize {
    slots * (pages(window + MARGIN) + 2) + pages(rows) + more
}

/// Device bytes of one page across the layers of its kind.
pub(crate) fn page_bytes(c: &HyV4FlashConfig, kind: HyV4Block) -> u64 {
    let layers = c.blocks.iter().filter(|b| **b == kind).count();
    let key = match kind {
        HyV4Block::Sparse => MLA_BLOCK / 4 * IPOOL_KEY,
        HyV4Block::Window => 0,
    };
    (layers * (MLA_BLOCK * MLA_ROW + key)) as u64
}

impl Kv {
    pub(crate) fn alloc(
        e: &GpuExecutor,
        c: &HyV4FlashConfig,
        held: &[usize],
        slots: usize,
        max_ctx: usize,
        (npages, wpages): (usize, usize),
    ) -> Result<Self, GpuModelError> {
        let of = |kind| held.iter().filter(|&&il| c.blocks[il] == kind).count();
        let each = |n: usize, bytes: usize| -> Result<Vec<_>, GpuModelError> {
            (0..n).map(|_| Ok(e.alloc_u8(bytes)?)).collect()
        };
        let (ns, nw) = (of(HyV4Block::Sparse), of(HyV4Block::Window));
        let stride = pages(max_ctx);
        Ok(Self {
            slots,
            sparse: Store::alloc(e, slots, stride, npages)?,
            window: Store::alloc(e, slots, stride, wpages)?,
            span: c.window,
            rows: each(ns, npages * MLA_BLOCK * MLA_ROW)?,
            keys: each(ns, npages * MLA_BLOCK / 4 * IPOOL_KEY)?,
            rings: (0..ns)
                .map(|_| Ok(e.alloc(slots * IPOOL_RING.0 * IPOOL_RING.1)?))
                .collect::<Result<_, GpuModelError>>()?,
            wrows: each(nw, wpages * MLA_BLOCK * MLA_ROW)?,
            toks: vec![Vec::new(); slots],
            guessed: vec![0; slots],
            kept: vec![(0, 0); slots],
            pictures: vec![Pictures::default(); slots],
        })
    }

    pub(crate) fn len(&self, slot: usize) -> usize {
        self.toks[slot].len()
    }

    /// Seat `ids` behind what `slot` holds.
    pub(crate) fn append(
        &mut self,
        e: &GpuExecutor,
        slot: usize,
        ids: &[u32],
    ) -> Result<(), GpuModelError> {
        let at = self.len(slot);
        let upto = at + ids.len();
        self.sparse.ensure(e, slot, at, upto)?;
        self.window
            .ensure(e, slot, at.saturating_sub(self.span), upto)?;
        self.toks[slot].extend_from_slice(ids);
        self.guessed[slot] = 0;
        Ok(())
    }

    /// `slot` stands at `pos`: where it is, or among the drafts at its end,
    /// and then those from there on are forgotten. Nothing but the count has to
    /// change: a row is written before a later one reads it, and the ring and
    /// the window reach further back than a round.
    pub(super) fn stand(&mut self, slot: usize, pos: usize) -> Result<(), GpuModelError> {
        let held = self.toks.get(slot).map_or(0, Vec::len);
        if pos > held || pos + self.guessed.get(slot).map_or(0, |g| *g) < held {
            return Err(GpuModelError::Config(format!(
                "hy_v4_flash: slot {slot} goes on at {pos} but holds {held} tokens"
            )));
        }
        if pos < held {
            self.toks[slot].truncate(pos);
            self.guessed[slot] -= held - pos;
        }
        Ok(())
    }

    /// Pages of the sparse layers for the `n` positions past what `slot` holds.
    pub(super) fn reach(
        &mut self,
        e: &GpuExecutor,
        slot: usize,
        n: usize,
    ) -> Result<(), GpuModelError> {
        let at = self.len(slot);
        self.sparse.ensure(e, slot, at, at + n)
    }

    /// An empty `slot` takes over `toks`, a cached prefix that ends at a
    /// page's edge, on its pages of the two pools.
    pub(super) fn adopt(
        &mut self,
        e: &GpuExecutor,
        slot: usize,
        toks: &[u32],
        (sparse, window): (&[BlockId], &[BlockId]),
    ) -> Result<(), GpuModelError> {
        self.sparse.adopt(e, slot, sparse, toks.len())?;
        self.window.adopt(e, slot, window, toks.len())?;
        self.toks[slot].extend_from_slice(toks);
        Ok(())
    }

    /// The window layers' pages a token at `pos`, a page's edge, still sees;
    /// None once `slot` has let go of some.
    pub(super) fn window_before(&self, slot: usize, pos: usize) -> Option<Vec<BlockId>> {
        let s = &self.window.slots[slot];
        let from = pos.saturating_sub(self.span) / MLA_BLOCK;
        let take = pos / MLA_BLOCK - from;
        let held = s.ids.iter().skip(from.checked_sub(s.first)?);
        let ids: Vec<_> = held.copied().take(take).collect();
        (ids.len() == take).then_some(ids)
    }

    /// A pass over `slot` is on its way: the pages no later row reads go.
    pub(crate) fn settle(&mut self, slot: usize) {
        let keep = self.span + MARGIN;
        let pos = self.len(slot).saturating_sub(keep);
        self.window.forget(slot, pos);
        self.pictures[slot].settle(self.toks[slot].len());
    }

    pub(crate) fn bytes(&self) -> u64 {
        let planes: usize = [&self.rows, &self.keys, &self.wrows]
            .into_iter()
            .flatten()
            .map(|p| p.len())
            .sum();
        let rings: usize = self.rings.iter().map(|r| r.len() * 4).sum();
        (planes + rings) as u64
    }

    pub(crate) fn reset(&mut self, slot: usize) {
        self.sparse.clear(slot);
        self.window.clear(slot);
        self.toks[slot].clear();
        self.guessed[slot] = 0;
        self.kept[slot] = (0, 0);
        self.pictures[slot] = Pictures::default();
    }
}
