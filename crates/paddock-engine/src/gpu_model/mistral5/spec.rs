//! Speculative decoding with the release's MTP head: the per-slot drafter
//! bookkeeping, the verify pass, and the one rollback a rejected draft needs.
//!
//! K / V and indexer keys (the trunk's and the MTP head's) are kept by
//! position, so rows past an accepted prefix are rewritten before anything
//! reads them. The GDP layers are not: their states and conv windows advance
//! with every row of a verify run. A verify run therefore lands every row's
//! state and window in the stash (slots 1130 / 1134), and syncing a slot to a
//! position inside its last run copies the accepted row's back - the greedy
//! round learns that position from `spec_ensure_warm` / the next verify's
//! start, the sampled round from `spec_commit`.
//!
//! The MTP head keeps one row a trunk position (its input: the next token
//! and the trunk's final hidden there). A slot's MTP rows cover every
//! committed position except its PENDING ones - rows whose next token is not
//! known yet; their hiddens wait in `phid` and their next tokens in `ptok`
//! (one short: the last pending row's next token is the slot's pending
//! token, handed over with the draft call). A decode tick or prompt pass
//! warms the rows it can in the same pass (mtp.rs), a draft round's first
//! MTP pass warms the rest, and depths 2..3 chain on the head's own output at
//! positions the verify then rewrites.

use cudarc::driver::CudaSlice;
use paddock_models::mistral5 as m5;

use super::GpuMistral5;
use super::forward::{Logits, Out, Seg};
use crate::gpu_model::gpt_oss::GpuModelError;

/// Rows of a verify run: the pending token + the head's 3 drafts.
pub(crate) const MAX_VERIFY: usize = 1 + m5::MTP_DEPTH;
/// Slots a round verifies at most (the stash holds LIVE_CAP x MAX_VERIFY).
pub(crate) const LIVE_CAP: usize = 8;
/// Pending MTP rows a slot may hold (a verify run on top of a few pending).
pub(crate) const PH_MAX: usize = 8;
/// A draft is worth its verify row while the chance the verify keeps it
/// beats the round's token rate x what the row costs: ~0.35 at every live
/// count on GB10 (rate x step / live: 0.035 x 9.5 at 1, 0.09 x 17 / 4 at 4,
/// 0.13 x 21 / 8 at 8). The chance is the product of the chain's top-1
/// probabilities so far.
pub(crate) const DRAFT_TAU: f32 = 0.35;

/// A slot's open verify run.
#[derive(Clone, Debug)]
pub(crate) struct VRun {
    pub pos0: usize,
    pub len: usize,
    /// the slot's pending MTP rows before the run (the run's hiddens follow)
    pub pend0: usize,
    pub stash: usize,
    pub toks: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SlotSpec {
    /// the MTP head's rows cover every committed position but the pending
    pub warm: bool,
    pub pend: usize,
    pub ptok: Vec<u32>,
    pub run: Option<VRun>,
}

/// Running draft acceptance: per depth j, the verify runs that offered draft
/// j and the ones that kept it (decaying counts, ~a hundred runs deep), on a
/// prior from the release's probe prompts.
#[derive(Clone, Debug)]
pub(crate) struct Accept {
    offered: [f64; 3],
    kept: [f64; 3],
}

/// Prior keep rates a depth (a chat corpus: 0.65 / 0.42 / 0.26), worth this
/// many runs.
const PRIOR: [f64; 3] = [0.65, 0.42, 0.26];
const PRIOR_RUNS: f64 = 8.0;
const DECAY: f64 = 0.99;

impl Accept {
    fn new() -> Self {
        Self {
            offered: [0.0; 3],
            kept: [0.0; 3],
        }
    }

    /// A settled verify run that offered `drafts` and kept `kept`.
    pub(crate) fn note(&mut self, drafts: usize, kept: usize) {
        if drafts == 0 {
            return;
        }
        for j in 0..3 {
            self.offered[j] *= DECAY;
            self.kept[j] *= DECAY;
        }
        for j in 0..drafts.min(3) {
            self.offered[j] += 1.0;
            if j < kept {
                self.kept[j] += 1.0;
            }
        }
    }

    /// P(at least j + 1 drafts kept | j + 1 offered).
    fn q(&self, j: usize) -> f64 {
        (self.kept[j] + PRIOR[j] * PRIOR_RUNS) / (self.offered[j] + PRIOR_RUNS)
    }

    /// The draft depth (0..=3) with the best expected token rate at `live`
    /// slots: `live x (1 + sum q_j) / cost(live, depth)`.
    pub(crate) fn best_depth(&self, live: usize, cost: &RoundCost) -> usize {
        let mut best = (0usize, 0.0f64);
        let mut gain = 1.0;
        for d in 0..=3usize {
            if d > 0 {
                gain += self.q(d - 1).min(self.q(d.saturating_sub(2)));
            }
            let rate = live as f64 * gain / cost.ms(live, d);
            if rate > best.1 {
                best = (d, rate);
            }
        }
        best.0
    }
}

/// A spec round's cost, ms, at 1 / 4 / 8 live slots (rows) and draft depth
/// 0..=3 (columns), lerped between the live counts - per artifact class,
/// since what a depth level costs against the tick differs by the planes'
/// bytes. Measured on GB10, 2026-12-25.
pub(crate) struct RoundCost([[f64; 4]; 3]);

impl RoundCost {
    /// The release (bf16 GDP planes and head, MXFP8 elsewhere; drafts over
    /// the bf16 head's 64K prefix; 1 / 4 / 8 chat prompts): each level costs
    /// its MTP pass, its share of the draft head and the routed experts its
    /// verify rows pull in - concave, the first level carries the head's warm
    /// pass.
    pub(crate) const RELEASE: RoundCost = RoundCost([
        [44.0, 53.4, 57.3, 59.5],
        [62.6, 76.5, 86.2, 91.1],
        [79.5, 100.2, 111.3, 116.0],
    ]);
    /// A GGUF export (Q8_0 dense, the NVFP4 draft head over its 64K-rank
    /// prefix; 1 / 4 / 8 chat prompts, `mistral5_spec_batch` at each depth):
    /// a level costs 13-16% of the tick here against 22-27% on the release.
    pub(crate) const GGUF: RoundCost = RoundCost([
        [30.8, 37.0, 40.5, 43.2],
        [47.7, 59.0, 69.8, 71.5],
        [65.7, 82.1, 93.4, 97.2],
    ]);

    pub(crate) fn ms(&self, live: usize, d: usize) -> f64 {
        let l = live.clamp(1, 8) as f64;
        let t = &self.0;
        let d = d.min(3);
        if l <= 4.0 {
            t[0][d] + (t[1][d] - t[0][d]) * (l - 1.0) / 3.0
        } else {
            t[1][d] + (t[2][d] - t[1][d]) * (l - 4.0) / 4.0
        }
    }
}

/// The drafts pick within the first 65536 ids: the 1000 control tokens and
/// tekken's 64536 lowest BPE ranks (merge order, so the most frequent
/// pieces) - a quarter of the head, read three times a round. FR-Spec's
/// frequency-ranked draft vocabulary (Zhao et al., 2025); a token outside it
/// is drafted wrong and the verify takes the true one. GGUF lane, GB10:
/// acceptance 64.0 -> 63.3% / 74.4 -> 73.4% (two chat prompts), spec c1
/// 47.1 -> 52.1 / 55.4 -> 60.0 tok/s; at 32768 the acceptance falls to 55 /
/// 63%.
pub(crate) const DRAFT_VOCAB: usize = 65536;

pub(crate) struct Spec {
    pub slots: Vec<SlotSpec>,
    /// running draft acceptance (every slot's settled runs)
    pub accept: Accept,
    /// draft-budget calls, for the periodic full-depth probe
    pub ticks: std::sync::atomic::AtomicU64,
    /// `[slots][PH_MAX][3072]` f32 - the pending rows' trunk hiddens
    pub phid: Option<CudaSlice<f32>>,
    /// stash allocated + the head loaded: spec rounds may run
    pub armed: bool,
    /// the scheduler's warm hint (off past the spec engagement cap)
    pub hint: bool,
    /// (slot, start position) of the last verify, for `spec_commit`
    pub last_verify: Vec<(usize, usize)>,
    /// trunk head rows the drafts are picked over (a vocab prefix; the
    /// whole head by default)
    pub draft_vocab: usize,
    /// a slot's chain stops once the product of its drafts' top-1
    /// probabilities falls under this
    pub tau: f32,
    /// the last draft call's per-entry log p(top1), one a draft
    pub last_conf: Vec<Vec<f32>>,
}

impl Spec {
    pub(crate) fn new(slots: usize) -> Self {
        let draft_vocab = paddock_models::dev_var_os!("PADDOCK_M5_DRAFT_VOCAB")
            .and_then(|v| v.to_str()?.parse().ok())
            .filter(|&v: &usize| v > 1000 && v <= m5::VOCAB)
            .unwrap_or(DRAFT_VOCAB);
        let tau = paddock_models::dev_var_os!("PADDOCK_M5_DRAFT_TAU")
            .and_then(|v| v.to_str()?.parse().ok())
            .unwrap_or(DRAFT_TAU);
        Self {
            slots: vec![SlotSpec::default(); slots],
            accept: Accept::new(),
            tau,
            last_conf: Vec::new(),
            ticks: std::sync::atomic::AtomicU64::new(0),
            phid: None,
            armed: false,
            hint: true,
            last_verify: Vec::new(),
            draft_vocab,
        }
    }
}

impl GpuMistral5 {
    /// Forget `slot`'s drafter state; `warm` = the slot starts a sequence
    /// from position 0 the head will follow.
    pub(crate) fn spec_reset_slot(&mut self, slot: usize, warm: bool) {
        if let Some(s) = self.spec.slots.get_mut(slot) {
            *s = SlotSpec {
                warm: warm && self.spec.armed && self.spec.hint,
                ..SlotSpec::default()
            };
        }
    }

    /// Bring `slot` to hold exactly `pos` rows: equal is a no-op (an open
    /// verify run settles whole), a position inside the slot's last verify
    /// run restores the accepted row's GDP state; anything else is an error
    /// (the GDP layers cannot rewind further).
    pub(crate) fn sync_slot(&mut self, slot: usize, pos: usize) -> Result<(), GpuModelError> {
        let len = self.kv.lens[slot];
        let run = self.spec.slots.get_mut(slot).and_then(|s| s.run.take());
        match run {
            None if len == pos => Ok(()),
            Some(r) if len == r.pos0 + r.len && pos > r.pos0 && pos <= len => {
                let keep = pos - r.pos0;
                self.spec.accept.note(r.len - 1, keep - 1);
                if keep < r.len {
                    self.kv.restore(&self.exec, slot, r.stash + keep - 1)?;
                    self.kv.lens[slot] = pos;
                }
                let st = &mut self.spec.slots[slot];
                if st.warm {
                    // the kept rows join the pending ones: the prior last
                    // pending row's next token is the run's first, row j's
                    // the run's j + 1 - the last kept row's is pending
                    if r.pend0 > 0 {
                        st.ptok.push(r.toks[0]);
                    }
                    st.ptok.extend_from_slice(&r.toks[1..keep]);
                    st.pend = r.pend0 + keep;
                }
                Ok(())
            }
            other => Err(GpuModelError::Unsupported(format!(
                "mistral5: slot {slot} asked at {pos} but holds {len} rows (open run {:?})",
                other.map(|r| (r.pos0, r.len))
            ))),
        }
    }

    fn verify_segs<'a>(
        &mut self,
        reqs: &'a [(usize, usize, Vec<u32>)],
    ) -> Result<Vec<Seg<'a>>, GpuModelError> {
        let mut rows = 0;
        for r in reqs {
            self.sync_slot(r.0, r.1)?;
            if r.2.is_empty() || r.2.len() > MAX_VERIFY {
                return Err(GpuModelError::Unsupported(format!(
                    "mistral5: a verify chunk of {} rows (1..={MAX_VERIFY})",
                    r.2.len()
                )));
            }
            rows += r.2.len();
        }
        if rows > self.kv.stash_rows {
            return Err(GpuModelError::Unsupported(format!(
                "mistral5: a round of {rows} verify rows past the {} stashed",
                self.kv.stash_rows
            )));
        }
        Ok(reqs
            .iter()
            .map(|r| Seg {
                slot: r.0,
                ids: &r.2,
                want: Logits::All,
                stash: true,
                next: None,
                cap: None,
            })
            .collect())
    }

    /// The verify pass of a round: `reqs[i] = (slot, pos, chunk)`, each slot
    /// synced to `pos` first; every chunk row's logits, flat in request
    /// order. The runs stay open until the slots are next synced.
    pub(crate) fn verify(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Vec<f32>, GpuModelError> {
        let segs = self.verify_segs(reqs)?;
        let v = m5::VOCAB;
        let mut base = Vec::with_capacity(reqs.len());
        let mut rows = 0;
        for r in reqs {
            base.push(rows);
            rows += r.2.len();
        }
        let mut out = vec![0.0f32; rows * v];
        self.forward_segs(&segs, &mut |si, r, l| {
            let at = (base[si] + r) * v;
            out[at..at + v].copy_from_slice(l);
        })?;
        self.spec.last_verify = reqs.iter().map(|r| (r.0, r.1)).collect();
        Ok(out)
    }

    /// [`Self::verify`] with every row's greedy pick on the device (lowest id
    /// on ties); only the ids come back.
    pub(crate) fn verify_picks(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Vec<u32>, GpuModelError> {
        let segs = self.verify_segs(reqs)?;
        let mut ids = Vec::new();
        self.forward_segs_out(&segs, &mut Out::Picks(&mut ids))?;
        self.spec.last_verify = reqs.iter().map(|r| (r.0, r.1)).collect();
        Ok(ids)
    }

    /// [`Self::verify`] with every row sampled on the device by its plan
    /// (flat in request order); only the ids come back. RS plans decline.
    pub(crate) fn verify_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: &[crate::sampler::DevicePlan],
    ) -> Result<Option<Vec<u32>>, GpuModelError> {
        use crate::sampler::DevicePlan;
        let rows: usize = reqs.iter().map(|r| r.2.len()).sum();
        if plans.len() != rows
            || plans
                .iter()
                .any(|p| matches!(p, DevicePlan::RsVerify { .. } | DevicePlan::RsTrunc { .. }))
            || !self.exec.has_sample_rows()
            || (plans
                .iter()
                .any(|p| matches!(p, DevicePlan::TruncCat { .. }))
                && !(self.exec.has_sample_rows_t() && self.exec.has_sample_rows_p()))
        {
            return Ok(None);
        }
        let segs = self.verify_segs(reqs)?;
        let rp: Vec<crate::generator::RowSample> = plans
            .iter()
            .map(|&p| crate::generator::RowSample::Device(p))
            .collect();
        let mut step = crate::generator::SampledStep {
            ids: Vec::with_capacity(rows),
            host_rows: Vec::new(),
        };
        self.forward_segs_out(&segs, &mut Out::Sampled(&rp, &mut step))?;
        self.spec.last_verify = reqs.iter().map(|r| (r.0, r.1)).collect();
        Ok(Some(step.ids))
    }

    /// The sampled round's commit: request i of the last verify keeps
    /// `committed[i]` rows.
    pub(crate) fn commit(&mut self, committed: &[u32]) -> Result<(), GpuModelError> {
        let want: Vec<(usize, usize)> = self
            .spec
            .last_verify
            .iter()
            .zip(committed)
            .map(|(&(slot, pos), &c)| (slot, pos + c as usize))
            .collect();
        for (slot, pos) in want {
            self.sync_slot(slot, pos)?;
        }
        Ok(())
    }
}
