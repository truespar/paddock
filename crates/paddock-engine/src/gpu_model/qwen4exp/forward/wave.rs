//! The scheduler's admitted wave of prompts in one walk (`prefill_slots`):
//! every prompt a run of the fused row planes, each against its own slot and
//! positions.

use super::*;

impl Qwen4ExpGpu {
    /// Prefill SEVERAL prompts in one walk - the scheduler's whole admitted
    /// wave. Row `i` of the fused planes belongs to run `r` at position
    /// `i - off_r`, and `d_slots`/`d_pos` carry that per row, which is all the
    /// row-parallel majority of the walk needs. Returns each prompt's last
    /// logits, in the order given.
    ///
    /// Why this exists: the scheduler already calls `forward_prefill_batch`
    /// with the whole wave, and the trait default prefills one at a time. At
    /// c32 that is a 1.66 s blocking prefill tick (32 x ~50 ms) against a
    /// 14.6 ms decode tick - TTFT p50 1706 ms and 40% of the cell's wall.
    ///
    /// v1 scope: FRESH prompts only (each slot is reset first). Every op is
    /// shared except the three sequence-shaped ones - and of those, the two
    /// convs are just their Prefill entry at a row offset, so only the
    /// recurrence needed a new kernel (slot 534).
    pub fn prefill_slots(
        &mut self,
        items: &[(usize, Vec<u32>)],
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        self.prefill_wave(items, &vec![None; items.len()])
    }

    /// [`Self::prefill_slots`] with a picture plan per prompt (`None` for a
    /// text prompt): each run's picture rows are spliced at its offset.
    pub(super) fn prefill_wave(
        &mut self,
        items: &[(usize, Vec<u32>)],
        plans: &[Option<Arc<multimodal::MmPlan>>],
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        // (what the band holds of these slots is over: `prefix_resume` drops it)
        if self.band.is_none() {
            self.gdn_settle()?;
        }
        if items.len() == 1 {
            // one run is the single-sequence walk, and that one is captured,
            // fork-enabled and already the best shape for it
            let (slot, ids) = &items[0];
            let keys = multimodal::keyed(plans[0].as_deref(), ids).into_owned();
            let start = self.prefix_resume(*slot, &keys)?;
            self.mm_pending = plans[0].clone();
            let logits = self.prefill_from(*slot, ids, start);
            self.mm_pending = None;
            return Ok(vec![logits?]);
        }
        let n: usize = items.iter().map(|(_, t)| t.len()).sum();
        if n > self.walk_rows {
            return Err(GpuModelError::Unsupported(format!(
                "prefill wave of {n} rows; the walk is sized for {}",
                self.walk_rows
            )));
        }
        let mut seen = vec![false; self.slots];
        for (slot, toks) in items {
            if *slot >= self.slots {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {slot} but this instance carries {}",
                    self.slots
                )));
            }
            if seen[*slot] {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {slot} appears twice in one prefill wave"
                )));
            }
            seen[*slot] = true;
            if toks.is_empty() {
                return Err(GpuModelError::Unsupported(
                    "a prefill wave carries an empty prompt".into(),
                ));
            }
        }

        // where every item starts: the prefix cache's resume point (its
        // carried state restored), or 0 with the slot reset - a fresh run's
        // conv arms rely on a zero window at their offset base, a resumed
        // run's on the re-staged one (see the `row0` arms)
        let mut starts = Vec::with_capacity(items.len());
        for ((slot, toks), plan) in items.iter().zip(plans) {
            let start = self.prefix_resume(*slot, &multimodal::keyed(plan.as_deref(), toks))?;
            if start == 0 {
                self.reset_slot(*slot)?;
            }
            self.mtp_begin(*slot, start, plan.is_none().then_some(&toks[..]))?;
            self.mm[*slot] = plan.clone();
            self.stream[*slot] = vec![self.cfg.bos_id as i64; 2];
            self.stream[*slot].extend(toks.iter().map(|&i| i as i64));
            starts.push(start);
        }
        // every item's stops: its checkpoint cuts past the start, then its end
        // - the same chunk geometry the single-slot path walks, so a cold
        // cohort leaves the checkpoints its next turn resumes from
        let stops: Vec<Vec<usize>> = items
            .iter()
            .zip(&starts)
            .map(|((_, toks), &start)| {
                let n = toks.len();
                let mut v: Vec<usize> = if self.prefix.is_some() {
                    super::super::prefix::ckpt_cuts(n)
                        .into_iter()
                        .filter(|&c| c > start && c < n)
                        .collect()
                } else {
                    Vec::new()
                };
                v.push(n);
                v
            })
            .collect();
        let mut cur = starts;
        let mut done = vec![false; items.len()];
        let mut out: Vec<Option<Vec<f32>>> = vec![None; items.len()];
        let mut stage = 0usize;
        while done.iter().any(|d| !d) {
            let mut runs = Vec::with_capacity(items.len());
            let mut which = Vec::with_capacity(items.len());
            let mut off = 0usize;
            for (i, (slot, _)) in items.iter().enumerate() {
                if done[i] {
                    continue;
                }
                let to = stops[i][stage.min(stops[i].len() - 1)];
                if to <= cur[i] {
                    continue;
                }
                runs.push(Run {
                    slot: *slot,
                    off,
                    len: to - cur[i],
                    row0: cur[i],
                });
                which.push(i);
                off += to - cur[i];
            }
            if runs.is_empty() {
                break;
            }
            let rows = off;
            self.cur_runs = runs.clone();
            self.cur_slots = runs
                .iter()
                .flat_map(|r| std::iter::repeat_n(r.slot, r.len))
                .collect();
            let prompts: Vec<(usize, Vec<u32>)> = which.iter().map(|&i| items[i].clone()).collect();
            self.stage_inputs_runs(&prompts, &runs)?;
            self.walk_qsa = self.qsa_for_runs(&runs);
            self.walk_splice = which
                .iter()
                .zip(&runs)
                .flat_map(|(&i, r)| {
                    let mut sp = multimodal::splices(plans[i].as_deref(), r.row0, r.row0 + r.len);
                    sp.iter_mut().for_each(|s| s.dst += r.off);
                    sp
                })
                .collect();
            let walked = self.device_walk(rows, Phase::PrefillRuns);
            self.walk_splice.clear();
            self.cur_runs.clear();
            walked?;
            let all = self
                .exec
                .to_host_len(&self.sc.d_out, runs.len() * self.cfg.vocab)?;
            // the head seeds off the wave's streams, run by run in row order
            for (&i, r) in which.iter().zip(&runs) {
                self.mtp_seed(r.slot, r.off, r.row0, r.row0 + r.len, &items[i].1)?;
            }
            for (k, (&i, r)) in which.iter().zip(&runs).enumerate() {
                let (slot, toks) = &items[i];
                let to = r.row0 + r.len;
                self.pos[*slot] = to;
                cur[i] = to;
                if to == toks.len() {
                    self.prefix_publish(*slot, toks, to, false)?;
                    self.reply_track_admit(*slot);
                    out[i] = Some(all[k * self.cfg.vocab..(k + 1) * self.cfg.vocab].to_vec());
                    done[i] = true;
                } else {
                    self.prefix_cut(*slot, toks, to)?;
                }
            }
            stage += 1;
        }
        Ok(out
            .into_iter()
            .map(|l| l.expect("every item walked"))
            .collect())
    }

    /// Everything a `PrefillRuns` walk reads from the host: the fused token
    /// plane, each row's position within its own run, the slot map, the run
    /// table, and the PLE n-gram ids hashed against each run's own stream.
    fn stage_inputs_runs(
        &mut self,
        items: &[(usize, Vec<u32>)],
        runs: &[Run],
    ) -> Result<(), GpuModelError> {
        let n: usize = runs.iter().map(|r| r.len).sum();
        let mut ids = Vec::with_capacity(n);
        for ((_, toks), r) in items.iter().zip(runs) {
            ids.extend_from_slice(&toks[r.row0..r.row0 + r.len]);
        }
        self.stage_inputs_runs_ids(&ids, runs, 0)
    }
}
