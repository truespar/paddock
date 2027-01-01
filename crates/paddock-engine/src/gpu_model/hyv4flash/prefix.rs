//! The prefix cache: a radix tree over the sparse layers' pages, and
//! checkpoints of what it cannot hold - the window layers' last 512 tokens.
//! Those are pages too, so a checkpoint is 32 references and no copy: a slot
//! that resumes writes its first row at the start of a page of its own, and
//! nothing ever writes to a page that is full. A resume stands at a page's
//! edge, where no group of the pooled index is half done.
//!
//! Checkpoints this cheap go wherever a prompt may come back: a prompt's end,
//! its last picture's, the start of a reply's first tool call, a reply's end.
//! And where it may come back with another ending: a few steps behind its end
//! (the same document, another question), and where it was seen to part from a
//! cached prompt or from one queued behind it (a system prompt several
//! sessions share).

use super::pictures::Pictures;
use super::{HyV4FlashGpu, kv};
use crate::gpu::MLA_BLOCK;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::kv_pool::BlockId;
use crate::paged_radix::PagedRadix;

/// A shorter prefix is not worth a checkpoint.
const MIN_PREFIX: usize = 4 * MLA_BLOCK;

/// How far behind a prompt's end it is filed once more, tokens. A prompt whose
/// ending was rewritten reads at most four times what is new.
const BEHIND: [usize; 4] = [256, 1024, 4096, 16384];

/// Checkpoints held at `slots` slots.
pub(super) fn checkpoints(slots: usize) -> usize {
    (16 * slots).clamp(64, 512)
}

/// Where a prompt of `len` tokens is filed on its way in, its end apart:
/// page's edges, ascending. `seen` tokens of it are cached.
fn cuts(len: usize, seen: usize) -> Vec<usize> {
    let end = len.saturating_sub(1);
    let behind = BEHIND.iter().filter_map(|b| end.checked_sub(*b));
    let mut cuts: Vec<usize> = behind
        .chain([seen])
        .map(|c| c / MLA_BLOCK * MLA_BLOCK)
        .filter(|&c| c >= MIN_PREFIX)
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

pub(crate) struct Prefix {
    radix: PagedRadix,
    /// a checkpoint's window pages, up to its boundary
    windows: Vec<Vec<BlockId>>,
    /// tokens each slot's last prompt resumed over
    reused: Vec<usize>,
    /// where each slot's prompt is yet to be filed on its way in
    cuts: Vec<Vec<usize>>,
}

impl Prefix {
    pub(super) fn new(slots: usize) -> Self {
        let n = checkpoints(slots);
        let mut radix = PagedRadix::new();
        radix.set_state_capacity(n as u32);
        Self {
            radix,
            windows: vec![Vec::new(); n],
            reused: vec![0; slots],
            cuts: vec![Vec::new(); slots],
        }
    }
}

impl HyV4FlashGpu {
    /// Empty `slot` and seat the longest cached prefix of `prompt`, whose
    /// pictures are `pics`, that leaves a token to run. Returns its length.
    pub(super) fn resume(
        &mut self,
        slot: usize,
        prompt: &[u32],
        pics: Pictures,
    ) -> Result<usize, GpuModelError> {
        self.kv.reset(slot);
        self.kv.pictures[slot] = pics;
        let Some(p) = self.prefix.as_mut() else {
            return Ok(0);
        };
        p.reused[slot] = 0;
        let short = &prompt[..prompt.len().saturating_sub(1)];
        let m = p.radix.match_full(short);
        p.cuts[slot] = cuts(prompt.len(), m.blocks.len() * MLA_BLOCK);
        let Some((pos, idx)) = m.ckpt.filter(|c| c.0 >= MIN_PREFIX) else {
            return Ok(0);
        };
        let pages = pos / MLA_BLOCK;
        if pages > m.blocks.len() {
            return Ok(0);
        }
        let window = &p.windows[idx as usize];
        self.kv.adopt(
            &self.exec,
            slot,
            &prompt[..pos],
            (&m.blocks[..pages], window),
        )?;
        p.reused[slot] = pos;
        Ok(pos)
    }

    /// The cuts `slot`'s prompt still has before it.
    pub(super) fn cuts_of(&self, slot: usize) -> Vec<usize> {
        let p = self.prefix.as_ref();
        p.map_or(Vec::new(), |p| p.cuts[slot].clone())
    }

    /// A prompt parts from `slot`'s, still on its way in, behind `at` tokens.
    pub(super) fn parts_at(&mut self, slot: usize, at: usize) {
        let at = at / MLA_BLOCK * MLA_BLOCK;
        if let Some(p) = self.prefix.as_mut().filter(|_| at >= MIN_PREFIX)
            && let Err(i) = p.cuts[slot].binary_search(&at)
        {
            p.cuts[slot].insert(i, at);
        }
    }

    /// The last `n` tokens of `slot` are through: file it at the cuts among
    /// them, and where its last picture ends (another question about the same
    /// pictures parts from this one there).
    pub(super) fn file_cuts(&mut self, slot: usize, n: usize) {
        let now = self.kv.len(slot);
        let Some(p) = self.prefix.as_mut() else {
            return;
        };
        let through = p.cuts[slot].partition_point(|&c| c <= now);
        let passed: Vec<usize> = p.cuts[slot].drain(..through).collect();
        let pictures = self.kv.pictures[slot].end();
        for at in passed.into_iter().chain([pictures]) {
            if at > now - n && at <= now {
                self.file(slot, at);
            }
        }
    }

    /// File what `slot` holds up to the last page edge at or before `upto`.
    pub(super) fn file(&mut self, slot: usize, upto: usize) {
        let Some(p) = self.prefix.as_mut() else {
            return;
        };
        let pos = upto.min(self.kv.len(slot)) / MLA_BLOCK * MLA_BLOCK;
        if pos < MIN_PREFIX {
            return;
        }
        let key = self.kv.toks[slot][..pos].to_vec();
        let Some(window) = self.kv.window_before(slot, pos) else {
            return;
        };
        let blocks = self.kv.sparse.first_pages(slot, pos / MLA_BLOCK);
        p.radix.insert(&key, &blocks, &mut self.kv.sparse.pool);
        if p.radix.resume_state_at(&key, pos).is_some() {
            return;
        }
        let Some(idx) = p.radix.reserve_state_slot() else {
            return;
        };
        let pool = &mut self.kv.window.pool;
        window.iter().for_each(|&b| pool.retain(b));
        let old = std::mem::replace(&mut p.windows[idx as usize], window);
        old.into_iter().for_each(|b| pool.release(b));
        if !p.radix.attach_state_at(&key, pos, idx) {
            p.radix.recycle_state(idx);
        }
    }

    /// Seat `ids` behind what `slot` holds, giving up cached pages when the
    /// pool runs dry.
    pub(super) fn seat(&mut self, slot: usize, ids: &[u32]) -> Result<(), GpuModelError> {
        match self.kv.append(&self.exec, slot, ids) {
            Err(GpuModelError::PoolExhausted) => {}
            r => return r,
        }
        let need = self.kv.sparse.short_of(slot, self.kv.len(slot) + ids.len());
        let made = self
            .prefix
            .as_mut()
            .is_some_and(|p| p.radix.make_room(&mut self.kv.sparse.pool, need, 0));
        if !made {
            return Err(GpuModelError::PoolExhausted);
        }
        self.kv.append(&self.exec, slot, ids)
    }

    /// Free pages for `adds` (slot, rows) together, giving up cached ones, so
    /// that seating them cannot fail half way.
    pub(super) fn make_room(&mut self, adds: &[(usize, usize)]) -> Result<(), GpuModelError> {
        let short =
            |&(slot, n): &(usize, usize)| self.kv.sparse.short_of(slot, self.kv.len(slot) + n);
        let need: usize = adds.iter().map(short).sum();
        let pool = &mut self.kv.sparse.pool;
        let made = pool.free_blocks() >= need
            || self
                .prefix
                .as_mut()
                .is_some_and(|p| p.radix.make_room(pool, need, 0));
        if made {
            Ok(())
        } else {
            Err(GpuModelError::PoolExhausted)
        }
    }

    pub(super) fn take_reused(&mut self, slot: usize) -> usize {
        self.prefix
            .as_mut()
            .and_then(|p| p.reused.get_mut(slot).map(std::mem::take))
            .unwrap_or(0)
    }

    pub(super) fn anchor(&mut self, tokens: &[u32], upto: usize) {
        if let Some(p) = self.prefix.as_mut() {
            p.radix.mark_anchor(tokens, upto);
        }
    }
}

/// Window pages the checkpoints may hold at `slots` slots.
pub(super) fn window_pages(slots: usize, window: usize) -> usize {
    checkpoints(slots) * kv::pages(window)
}

#[cfg(test)]
mod tests {
    use super::cuts;

    #[test]
    fn a_prompt_is_filed_behind_its_end_and_where_it_was_seen_to_part() {
        assert_eq!(cuts(20_001, 0), [3616, 15_904, 18_976, 19_744]);
        // 5,003 tokens of it are cached: the page they end in is not
        assert_eq!(cuts(20_001, 5_003), [3616, 4992, 15_904, 18_976, 19_744]);
        assert_eq!(cuts(600, 0), [336]);
        // nothing worth keeping of a short one
        assert!(cuts(300, 48).is_empty());
        assert!(cuts(0, 0).is_empty());
    }
}
