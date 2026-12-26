//! Mistral 5's prefix cache: a `PagedRadix` over the KV pool's blocks (zero
//! copy - a hit adopts the cached blocks by refcount, the MTP head's rows
//! with them) plus checkpoints of the state the radix cannot hold: the 32
//! GDP layers' recurrent states and conv windows (28 MB a checkpoint), so a
//! prompt resumes at a checkpointed block boundary instead of position 0.
//!
//! **The cut.** A prompt checkpoints at its last block boundary short of its
//! end, C = 16 floor((len - 1) / 16) - where the next agentic turn (this
//! prompt + the reply as re-sent + new messages) or a re-asked question
//! resumes. C sits inside the prompt, so token C is known and the MTP head's
//! rows up to C - 1 are final in the same pass: a resume carries no pending
//! drafter row. The GDP state at C is captured MID-PASS by the recurrence
//! and conv kernels (slots 1134 / 1130, `run_cap`) into a reserved
//! checkpoint; once the prompt has landed its full blocks enter the radix
//! and the checkpoint attaches at C.
//!
//! **Sharing needs no copy-on-write:** a resume adopts only blocks before its
//! boundary, and every row the slot writes after (the prompt's tail, decode
//! rows, verify rows, the MTP head's draft rows) lands at or past it.
//!
//! Pictures key their `[IMG]` rows by the picture's digest (mm.rs), not the
//! shared placeholder id, so two pictures under the same text never share a
//! path.

use cudarc::driver::CudaSlice;

use super::GpuMistral5;
use super::kv::{self, BLOCK, GDP_STATE};
use crate::gpu::GpuExecutor;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::paged_radix::PagedRadix;
use paddock_models::mistral5 as m5;

/// Don't resume prefixes shorter than this (the restore beats the prefill).
pub(crate) const MIN_CACHE_PREFIX: usize = 64;
/// Don't checkpoint prompts shorter than this.
const MIN_SNAPSHOT_LEN: usize = 4 * BLOCK;

/// Checkpoints the cache holds: four a seated slot, between a floor and a
/// cap (28 MB each; past eight sessions the radix recycles the stalest).
pub(crate) fn ckpts(slots: usize) -> usize {
    (4 * slots).clamp(8, 32)
}

pub(crate) struct Prefix {
    pub radix: PagedRadix,
    /// per GDP layer: `[ckpts][GDP_STATE]` f32, `[ckpts][3][16896]` bf16
    pub ck: (Vec<CudaSlice<f32>>, Vec<CudaSlice<half::bf16>>),
    /// per checkpoint: whether the MTP head followed the prompt it came from
    pub warm: Vec<bool>,
    /// per slot: the rows its last prompt resumed over
    pub reused: Vec<usize>,
    /// per slot: the checkpoint staged for its landing prompt (key, cut, idx)
    pub staged: Vec<Option<(Vec<u32>, usize, u32)>>,
}

impl Prefix {
    /// The cache for `slots` slots (None under the dev switch
    /// `PADDOCK_M5_NO_PREFIX`).
    pub(crate) fn build(exec: &GpuExecutor, slots: usize) -> Result<Option<Self>, GpuModelError> {
        if paddock_models::dev_var_os!("PADDOCK_M5_NO_PREFIX").is_some() {
            return Ok(None);
        }
        let n = ckpts(slots);
        let mut radix = PagedRadix::new();
        radix.set_state_capacity(n as u32);
        let mut gdp = Vec::with_capacity(32);
        let mut conv = Vec::with_capacity(32);
        for _ in 0..32 {
            gdp.push(exec.alloc(n * GDP_STATE)?);
            conv.push(exec.stream_alloc_bf16(n * 3 * m5::GDP_CHANNELS)?);
        }
        Ok(Some(Self {
            radix,
            ck: (gdp, conv),
            warm: vec![false; n],
            reused: vec![0; slots],
            staged: vec![None; slots],
        }))
    }

    /// Where a prompt of `len` tokens checkpoints, if it does.
    pub(crate) fn cut_for(len: usize) -> Option<usize> {
        if len < MIN_SNAPSHOT_LEN {
            return None;
        }
        let c = (len - 1) / BLOCK * BLOCK;
        (c >= MIN_CACHE_PREFIX).then_some(c)
    }
}

impl GpuMistral5 {
    /// Seat `slot` for a prompt keyed `key` (its ids, pictures by digest):
    /// resume over the deepest cached checkpoint short of its end, or start
    /// clean; then stage the checkpoint its cut will capture. Returns the
    /// rows already in place and the capture (row of the prompt, index).
    pub(crate) fn cache_begin(
        &mut self,
        slot: usize,
        key: &[u32],
    ) -> Result<(usize, Option<(usize, u32)>), GpuModelError> {
        let e = self.exec.clone();
        self.kv.reset_slot(&e, slot)?;
        let len = key.len();
        let mut start = 0;
        let mut warm = true;
        if let Some(p) = self.prefix.as_mut() {
            let m = p.radix.match_full(key);
            if let Some((pos, idx)) = m.ckpt
                && pos >= MIN_CACHE_PREFIX
                && pos < len
                && pos / BLOCK <= m.blocks.len()
            {
                self.kv.share(&e, slot, &m.blocks[..pos / BLOCK])?;
                self.kv
                    .ckpt_copy(&e, slot, &mut p.ck, idx as usize, false)?;
                self.kv.lens[slot] = pos;
                warm = p.warm[idx as usize];
                start = pos;
            }
            p.reused[slot] = start;
        }
        self.spec_reset_slot(slot, warm);
        let mut cap = None;
        if let Some(p) = self.prefix.as_mut() {
            if let Some((_, _, idx)) = p.staged[slot].take() {
                p.radix.recycle_state(idx);
            }
            if let Some(c) = Prefix::cut_for(len).filter(|&c| c > start)
                && let Some(idx) = p.radix.reserve_state_slot()
            {
                p.warm[idx as usize] = self.spec.slots.get(slot).is_some_and(|s| s.warm);
                p.staged[slot] = Some((key.to_vec(), c, idx));
                cap = Some((c - 1, idx));
            }
        }
        Ok((start, cap))
    }

    /// `slot`'s prompt has landed: its full blocks enter the radix and the
    /// staged checkpoint attaches at its cut.
    pub(crate) fn cache_land(&mut self, slot: usize) {
        let Some(p) = self.prefix.as_mut() else {
            return;
        };
        let Some((key, cut, idx)) = p.staged[slot].take() else {
            return;
        };
        let full = (key.len() / BLOCK).min(self.kv.tables[slot].blocks().len());
        let blocks: Vec<_> = self.kv.tables[slot].blocks()[..full].to_vec();
        p.radix
            .insert(&key[..full * BLOCK], &blocks, &mut self.kv.pool);
        if !p.radix.attach_state_at(&key, cut, idx) {
            p.radix.recycle_state(idx);
        }
    }

    /// Back `slot`'s rows up to `upto`, evicting from the prefix cache when
    /// the pool runs dry.
    pub(crate) fn ensure_rows(&mut self, slot: usize, upto: usize) -> Result<(), GpuModelError> {
        let e = self.exec.clone();
        match self.kv.ensure(&e, slot, upto) {
            Err(GpuModelError::PoolExhausted) => {
                let Some(p) = self.prefix.as_mut() else {
                    return Err(GpuModelError::PoolExhausted);
                };
                let need = upto.div_ceil(BLOCK) - self.kv.tables[slot].blocks().len();
                if !p.radix.make_room(&mut self.kv.pool, need, 0) {
                    return Err(GpuModelError::PoolExhausted);
                }
                self.kv.ensure(&e, slot, upto)
            }
            r => r,
        }
    }

    /// The rows `slot`'s last prompt resumed over (0 when it prefilled whole).
    pub(crate) fn take_reused(&mut self, slot: usize) -> usize {
        self.prefix
            .as_mut()
            .and_then(|p| p.reused.get_mut(slot).map(std::mem::take))
            .unwrap_or(0)
    }

    /// Device bytes the prefix cache's checkpoints take at `slots` slots.
    pub(crate) fn prefix_bytes(slots: usize) -> u64 {
        ckpts(slots) as u64 * kv::ckpt_bytes()
    }

    /// Gates: the largest |difference| between checkpoint `idx` and `slot`'s
    /// live GDP states / conv windows, per layer - (layer, state, window).
    pub fn ckpt_vs_slot(
        &self,
        idx: usize,
        slot: usize,
    ) -> Result<Vec<(usize, f32, f32)>, GpuModelError> {
        let p = self
            .prefix
            .as_ref()
            .ok_or_else(|| GpuModelError::Unsupported("no prefix cache".into()))?;
        let e = &self.exec;
        let cw = 3 * m5::GDP_CHANNELS;
        let mut out = Vec::new();
        for l in 0..32 {
            let a = e.m5_to_host(&p.ck.0[l], (idx + 1) * GDP_STATE)?;
            let b = e.m5_to_host(&self.kv.gdp[l], (slot + 1) * GDP_STATE)?;
            let ds = a[idx * GDP_STATE..]
                .iter()
                .zip(&b[slot * GDP_STATE..])
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            let c = e.m5_to_host(&p.ck.1[l], (idx + 1) * cw)?;
            let d = e.m5_to_host(&self.kv.conv[l], (slot + 1) * cw)?;
            let dc = c[idx * cw..]
                .iter()
                .zip(&d[slot * cw..])
                .fold(0f32, |m, (x, y)| m.max((x.to_f32() - y.to_f32()).abs()));
            out.push((l, ds, dc));
        }
        Ok(out)
    }

    /// Gates: the checkpoint index attached at boundary `pos` of `key`.
    pub fn ckpt_at(&mut self, key: &[u32], pos: usize) -> Option<usize> {
        self.prefix
            .as_mut()?
            .radix
            .resume_state_at(key, pos)
            .map(|i| i as usize)
    }
}
