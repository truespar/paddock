//! The `Generator` face of the Flash Next lane - the engine's scheduler
//! calls in here; everything it forwards to lives in `forward.rs` and its
//! siblings.

use super::*;
use crate::generator::{RowSample, SampledStep};

impl crate::generator::Generator for Qwen4ExpGpu {
    fn release_idle_memory(&mut self) {
        self.settle_flight();
        self.exec.trim_mem_pool();
    }

    /// The resident-weight line `/api/stats` publishes and the catalog's
    /// shape generator measures from (see `weights_mem_bytes` above).
    fn weights_mem_bytes(&self) -> Option<u64> {
        Self::weights_mem_bytes(self)
    }

    /// The live mempool counter every family publishes as its device ledger
    /// (`/api/stats` `model_mem`): without it the manager had nothing to
    /// reconcile this lane's NVML figure against.
    fn device_mem_used(&self) -> Option<u64> {
        self.exec.process_mem_used()
    }

    fn reply_pin(&mut self, slot: usize) {
        Qwen4ExpGpu::reply_pin(self, slot);
    }
    fn anchor_at(&mut self, _slot: usize, tokens: &[u32], upto: usize) {
        self.pages.anchor(tokens, upto);
    }
    fn set_slot_background(&mut self, slot: usize, on: bool) {
        self.pages.set_slot_low(slot, on);
    }

    fn release_inactive_slots(&mut self, occupied: &[bool]) {
        self.lane_if_flight(|m| Qwen4ExpGpu::release_inactive_slots(m, occupied));
    }
    fn reset(&mut self) {
        self.settle_flight();
        self.flight_settled.clear();
        self.flight_lost = None;
        // trait returns unit; a state-clear failure here would surface on the
        // next forward as a driver error rather than being swallowed silently
        if let Err(e) = Qwen4ExpGpu::reset(self) {
            tracing::warn!("qwen4exp reset: {e}");
        }
    }

    fn forward(&mut self, token: u32) -> Result<Vec<f32>, crate::generator::GenError> {
        self.settle_flight();
        self.decode_step(token).map_err(q4x_gen_err)
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab
    }
    fn max_context(&self) -> usize {
        self.max_tokens
    }

    /// Slots are allocated at LOAD (the GDN recurrent state, both conv windows
    /// and every scratch plane are sized by them), so this reports what the
    /// instance already carries rather than allocating. `serving.rs` passes the
    /// serve width into `load_with_slots` for exactly this reason.
    fn enable_batch(&mut self, max_batch: usize) -> Result<usize, crate::generator::GenError> {
        self.elect_spec_width();
        Ok(self.slots.min(max_batch.max(1)).max(1))
    }

    fn forward_prefill(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, crate::generator::GenError> {
        self.settle_flight();
        self.prefill_slot(slot, tokens).map_err(q4x_gen_err)
    }

    /// The scheduler's whole admitted wave in one walk. The trait default
    /// prefills one prompt at a time, which at c32 is a 1.66 s blocking
    /// prefill tick against a 14.6 ms decode tick.
    fn forward_prefill_batch(
        &mut self,
        items: &[(usize, Vec<u32>)],
    ) -> Result<Vec<Vec<f32>>, crate::generator::GenError> {
        self.settle_flight();
        if !super::super::prefill_wave_enabled() || !self.exec.has_gated_delta_recurrent_runs() {
            return items
                .iter()
                .map(|(s, t)| self.forward_prefill(*s, t))
                .collect();
        }
        // A wave wider than the walk's scratch is SPLIT, not abandoned: at
        // imax the prompts are 1024 tokens, so a 32-wide admission is 32768
        // rows against a 4096-row walk and the whole cell would otherwise fall
        // back to one prompt at a time. Four per sub-wave still fills the
        // recurrence grid four times over.
        let mut out = Vec::with_capacity(items.len());
        let mut lo = 0usize;
        while lo < items.len() {
            let mut hi = lo;
            let mut rows = 0usize;
            while hi < items.len() && (hi == lo || rows + items[hi].1.len() <= self.walk_rows) {
                rows += items[hi].1.len();
                hi += 1;
            }
            if rows > self.walk_rows {
                // a single prompt longer than the walk: the serial entry owns
                // that case (it is the one the chunked lane would take)
                let (s, t) = &items[lo];
                out.push(self.forward_prefill(*s, t)?);
            } else {
                out.extend(self.prefill_slots(&items[lo..hi]).map_err(q4x_gen_err)?);
            }
            lo = hi;
        }
        Ok(out)
    }

    fn forward_prefill_stream(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<f32>, crate::generator::GenError> {
        self.settle_flight();
        self.forward_prompt(tokens).map_err(q4x_gen_err)
    }

    /// Row i drives slot i. The scheduler passes positions explicitly while
    /// this model tracks them per slot; they are CHECKED rather than trusted,
    /// so a desync fails loudly here instead of silently decoding at the wrong
    /// position (the failure mode a wrong-position KV read would give is
    /// plausible text, which no gate would catch).
    fn forward_batch(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<Vec<f32>, crate::generator::GenError> {
        // beside a prompt span in flight: on the decode lane (forward/lane.rs)
        self.lane_if_flight(|m| m.tick_logits(tokens, positions))
    }

    /// The service checks this before drawing per-row uniforms, so answering
    /// truthfully is what keeps a slot's seed stream from paying for a path
    /// that will not run.
    /// Pictures prefill into a batch slot, whole-prompt (the chunked queue
    /// takes text only).
    fn supports_mm_slots(&self) -> bool {
        self.has_vision()
    }

    fn forward_prefill_multimodal(
        &mut self,
        slot: usize,
        chunks: &[crate::service::MmChunk],
    ) -> Result<(Vec<f32>, usize), crate::generator::GenError> {
        self.settle_flight();
        self.prefill_multimodal(slot, chunks).map_err(q4x_gen_err)
    }

    /// The pass's picture prompts together: one tower pass, prefill waves.
    fn forward_prefill_multimodal_batch(
        &mut self,
        items: Vec<(usize, Vec<crate::service::MmChunk>)>,
    ) -> Vec<(usize, Result<(Vec<f32>, usize), crate::generator::GenError>)> {
        self.settle_flight();
        self.prefill_multimodal_batch(items)
            .into_iter()
            .map(|(s, r)| (s, r.map_err(q4x_gen_err)))
            .collect()
    }

    /// Picture prompts join the chunked queue like text.
    fn supports_chunked_multimodal(&self) -> bool {
        self.has_vision() && self.chunked_supported()
    }

    fn prefill_begin_multimodal(
        &mut self,
        items: Vec<(usize, Vec<crate::service::MmChunk>)>,
    ) -> Vec<(usize, crate::generator::MmAdmit)> {
        self.settle_flight();
        // (as `prefill_begin`: what a reused slot's last prompt left is stale)
        self.flight_settled
            .retain(|f| items.iter().all(|i| i.0 != f.0));
        self.prefill_begin_multimodal_impl(items)
    }

    /// The serial lane: slot 0 is the single stream `forward` decodes.
    fn forward_multimodal(
        &mut self,
        chunks: &[crate::service::MmChunk],
    ) -> Result<Option<(Vec<f32>, usize)>, crate::generator::GenError> {
        self.settle_flight();
        if !self.has_vision() {
            return Ok(None);
        }
        self.reset().map_err(q4x_gen_err)?;
        self.prefill_multimodal(0, chunks)
            .map(Some)
            .map_err(q4x_gen_err)
    }

    fn vision_budget(&self) -> Option<crate::generator::VisionBudget> {
        Qwen4ExpGpu::vision_budget(self)
    }

    fn take_prefill_reused(&mut self, slot: usize) -> usize {
        self.prefix.as_mut().map_or(0, |p| p.take_reused(slot))
    }
    fn supports_device_sampling(&self) -> bool {
        self.exec.has_sample_rows()
    }

    fn supports_device_trunc(&self) -> bool {
        self.exec.has_sample_rows_t() && self.exec.has_sample_rows_p()
    }

    fn supports_stop_mask(&self) -> bool {
        self.exec.has_stop_mask_rows() && self.exec.has_sample_rows()
    }

    fn set_stop_masks(&mut self, masks: Vec<Option<crate::sampler::StopMask>>) {
        self.stop.set(masks);
    }

    fn take_stop_pressure(&mut self) -> Vec<bool> {
        self.lane_if_flight(|m| m.stop.take(&m.exec))
    }

    /// Device-sampled decode tick: the walk lands `[rows, vocab]` in `d_out`,
    /// the sampler reduces it on device, and only `Host`-plan rows read a
    /// vocab row back. This is the method whose absence made the first serving
    /// measurement 27.6 ms/tok against the engine's 7.9 - without it the
    /// service reads 0.99 MB of logits per token at c1 (31.8 MB/step at c32)
    /// and samples on the host.
    fn forward_batch_sampled(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> Result<SampledStep, crate::generator::GenError> {
        // beside a prompt span in flight: on the decode lane (forward/lane.rs)
        self.lane_if_flight(|m| m.tick_sampled(tokens, positions, plans))
    }

    // ---- chunked prefill: the mixed tick (forward/chunked.rs) ----------

    fn supports_chunked_prefill(&self) -> bool {
        self.chunked_supported()
    }

    /// An idle multi-slot server gathers a near-simultaneous text burst into
    /// one tick (the service bounds the wait to 2 ms and asks only with
    /// nothing in flight and one admission): a lone first arrival otherwise
    /// walks alone, and the peers landing a millisecond later wait its walk
    /// out before theirs. A resident prefix hit never waits.
    fn idle_admission_grace(&self, prompt: &[u32]) -> std::time::Duration {
        let hit = self
            .pages
            .radix
            .as_ref()
            .is_some_and(|r| r.chain_depth(prompt) >= 2);
        if self.slots > 1 && prompt.len() > 32 && self.chunked_supported() && !hit {
            std::time::Duration::from_millis(2)
        } else {
            std::time::Duration::ZERO
        }
    }

    fn prefill_begin(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
    ) -> Result<(), crate::generator::GenError> {
        // a slot the span in flight still walks was given up and is reused:
        // the span lands first, and its finish there is stale
        if self.flight_holds(slot) {
            self.settle_flight();
        }
        self.flight_settled.retain(|f| f.0 != slot);
        // an admission's restore rides the decode lane while a span is in
        // flight: in stream order ahead of any page a lane tick takes
        self.lane_if_flight(|m| m.prefill_begin_impl(slot, tokens))
            .map_err(q4x_gen_err)
    }

    fn prefill_abort(&mut self, slot: usize) -> bool {
        // a span in flight walks it: the service retries next tick
        if self.flight_holds(slot) {
            self.prefill_give_up(slot);
            return false;
        }
        self.prefill_abort_impl(slot)
    }

    fn supports_span_lane(&self) -> bool {
        self.span_lane_ready()
    }

    /// Measured on GB10 only, with Qwen 4: there the memory bounds a span and
    /// a decode round alike. Side by side each goes at a part of its own
    /// speed, and the two parts come to 1.08 beside 4 streams and 1.05 beside
    /// 8 (the recorded agent request's rate against its rate alone, a cold
    /// 16.7K-token prompt's first token alone against beside it). Other boards
    /// keep a round beside every span until measured.
    fn span_stands_aside(&self) -> bool {
        self.cfg.qwen4 && self.exec.compute_capability() == (12, 1)
    }

    fn unified_span_launch(
        &mut self,
        budget: usize,
        fin_plans: &[(usize, RowSample)],
    ) -> Result<bool, crate::generator::GenError> {
        // (a span beside the lane ends in its prompts' last logits: a plan
        // would be dropped, and its caller would not know)
        if !fin_plans.is_empty() {
            return Err(crate::generator::GenError::Backend(
                "qwen4exp: a span beside the decode lane takes no sampling plans".into(),
            ));
        }
        self.span_launch(budget).map_err(q4x_gen_err)
    }

    fn unified_span_done(&self) -> bool {
        self.span_done()
    }

    fn unified_span_live(&self) -> bool {
        self.span_live()
    }

    fn unified_span_finish(
        &mut self,
    ) -> Result<Vec<(usize, crate::generator::FinishSample, usize)>, crate::generator::GenError>
    {
        self.span_finish().map_err(q4x_gen_err)
    }

    fn prefill_queue(&self) -> Vec<(usize, usize, usize)> {
        self.prefill_queue_impl()
    }

    fn prefill_tick_cap(&self, decode_rows: usize) -> usize {
        self.prefill_tick_cap_impl(decode_rows)
    }

    /// The mixed tick with host sampling: the decode rows' `[nd, vocab]`
    /// logits in `decodes` order, and each finished prompt's last logits.
    fn forward_mixed(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>, usize)>), crate::generator::GenError> {
        self.settle_flight();
        let mut w = self.mixed_walk(decodes, budget).map_err(q4x_gen_err)?;
        // the host waits on the walk below: gather the next one's PLE rows
        let room = budget.min(self.prefill_tick_cap_impl(decodes.len()));
        self.prefetch_next_walk(&w, room);
        let logits = if w.nd > 0 {
            self.exec
                .to_host_len(&self.sc.d_out, w.nd * self.cfg.vocab)
                .map_err(|e| q4x_gen_err(e.into()))?
        } else {
            Vec::new()
        };
        let fins: Vec<(usize, usize, usize)> = w.finishers(self).collect();
        // the prompts that finished alone ahead of the mixed walk come first:
        // they finished first
        let mut finished = std::mem::take(&mut w.early);
        for (slot, row, rows) in fins {
            finished.push((slot, self.out_row(row).map_err(q4x_gen_err)?, rows));
        }
        self.mixed_commit(w).map_err(q4x_gen_err)?;
        Ok((logits, finished))
    }

    /// The mixed tick, decode rows sampled on device (plans in `decodes`
    /// order); a finishing prompt hands back its last logits.
    fn forward_mixed_sampled(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
        plans: &[RowSample],
        _fin_plans: &[(usize, RowSample)],
    ) -> Result<
        (
            SampledStep,
            Vec<(usize, crate::generator::FinishSample, usize)>,
        ),
        crate::generator::GenError,
    > {
        self.settle_flight();
        if plans.len() != decodes.len() {
            return Err(crate::generator::GenError::Backend(format!(
                "forward_mixed_sampled: {} decode rows, {} plans",
                decodes.len(),
                plans.len()
            )));
        }
        let mut w = self.mixed_walk(decodes, budget).map_err(q4x_gen_err)?;
        // the host waits on the walk below: gather the next one's PLE rows
        let room = budget.min(self.prefill_tick_cap_impl(decodes.len()));
        self.prefetch_next_walk(&w, room);
        let at: Vec<usize> = (0..w.nd).collect();
        let (ids, host_rows) = self
            .sample_out_rows(&plans[..w.nd], &at)
            .map_err(q4x_gen_err)?;
        let fins: Vec<(usize, usize, usize)> = w.finishers(self).collect();
        let mut finished: Vec<_> = std::mem::take(&mut w.early)
            .into_iter()
            .map(|(slot, logits, rows)| {
                (slot, crate::generator::FinishSample::Logits(logits), rows)
            })
            .collect();
        for (slot, row, rows) in fins {
            let logits = self.out_row(row).map_err(q4x_gen_err)?;
            finished.push((slot, crate::generator::FinishSample::Logits(logits), rows));
        }
        // after the reads: seeding the drafter reuses the walk's scratch
        self.mixed_commit(w).map_err(q4x_gen_err)?;
        Ok((SampledStep { ids, host_rows }, finished))
    }

    /// The speculative mixed tick: the decode rows' verify round - the pure
    /// round, row for row, so their tokens are its bits and its stop masks
    /// ride - then the prompt spans as a walk of their own (no decode rows,
    /// so no band). Without it every tick that admitted a prompt drafted for
    /// nothing and advanced its decode rows one token each through the band:
    /// under trickling arrivals at c32 that was most ticks with a prompt in
    /// flight. A declined round leaves the queued spans untouched, the
    /// service's fallback contract.
    fn forward_mixed_spec_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        budget: usize,
        plans: &[crate::sampler::DevicePlan],
        fin_plans: &[(usize, RowSample)],
    ) -> Result<
        (
            Option<Vec<u32>>,
            Vec<(usize, crate::generator::FinishSample, usize)>,
        ),
        crate::generator::GenError,
    > {
        self.settle_flight();
        let Some(picks) = self.verify_round_plans(reqs, plans).map_err(q4x_gen_err)? else {
            return Ok((None, Vec::new()));
        };
        // the streams wait for this walk too, though none rides in it: it takes
        // the rows a tick with riders does, which is what paces it. (The
        // Flash-Next lane takes a whole walk here, as it did.)
        let budget = if self.cfg.qwen4 {
            budget.min(self.prefill_tick_cap_impl(reqs.len()))
        } else {
            budget
        };
        let (_, finished) = self.forward_mixed_sampled(&[], budget, &[], fin_plans)?;
        Ok((Some(picks), finished))
    }

    fn mixed_spec_stop_masks(&self) -> bool {
        self.supports_stop_mask()
    }

    /// A drafter exists once a head GGUF is attached (`attach_mtp`); the
    /// service's policy resolution handles --spec / --no-spec on top.
    fn spec_capable(&self) -> bool {
        self.mtp.is_some() && self.exec.has_argmax_rows()
    }

    /// Per-tick: keep feeding the draft head only while speculation is the
    /// plan for this width. Stashing every decode row and draining it through
    /// a head pass is most of the cost of having a drafter attached at all -
    /// at 8 live slots it was 19 ms of a 45 ms tick that no round consumed.
    fn spec_fuse_hint(&mut self, on: bool) {
        if let Some(m) = self.mtp.as_mut() {
            m.feed = on;
        }
    }

    /// Same question for the eager prefill seed.
    fn spec_warm_hint(&mut self, on: bool) {
        if let Some(m) = self.mtp.as_mut() {
            m.warm_prefills = on;
        }
    }

    fn forward_spec_batch(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<u32>>, crate::generator::GenError> {
        self.lane_round(round_rows(reqs), |m| m.verify_round(reqs))
            .map_err(q4x_gen_err)
    }

    /// The sampled twin: every verify row drawn on device from its own plan.
    /// Without it a temperature > 0 serve never speculated at all - see
    /// `verify_round_plans` for the exactness argument and what it measured.
    fn forward_spec_batch_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: &[crate::sampler::DevicePlan],
    ) -> Result<Option<Vec<u32>>, crate::generator::GenError> {
        self.lane_round(round_rows(reqs), |m| m.verify_round_plans(reqs, plans))
            .map_err(q4x_gen_err)
    }

    /// The host-sampled round - the one constrained slots, i.e. every
    /// tool-carrying request, speculate through: raw row logits out, the
    /// service samples them through the slot's sampler and grammar, then
    /// `spec_commit` keeps what it accepted (see `verify_open`).
    fn forward_spec_verify(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<f32>>, crate::generator::GenError> {
        // the round's rows exactly, in zeroed pages straight from the
        // allocator: nothing is written to them before the logits land
        let n = round_rows(reqs);
        let mut rows = vec![0.0; n * self.cfg.vocab];
        let open = self
            .lane_round(n, |m| m.verify_open(reqs, &mut rows))
            .map_err(q4x_gen_err)?;
        Ok(open.then_some(rows))
    }

    /// The same round into the service's own buffer, which it keeps from
    /// round to round.
    fn forward_spec_verify_into(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        rows: &mut Vec<f32>,
    ) -> Result<bool, crate::generator::GenError> {
        self.lane_round(round_rows(reqs), |m| m.verify_open(reqs, rows))
            .map_err(q4x_gen_err)
    }

    /// The same round with each row's device head in place of the row (see
    /// `verify_open_heads`), on packs that ship the top-K select.
    fn supports_spec_heads(&self) -> bool {
        self.exec.has_topk_rows()
    }

    fn forward_spec_verify_heads(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        reach: &[f32],
        heads: &mut Vec<(u32, f32)>,
    ) -> Result<bool, crate::generator::GenError> {
        self.lane_round(round_rows(reqs), |m| {
            m.verify_open_heads(reqs, reach, heads)
        })
        .map_err(q4x_gen_err)
    }

    fn spec_verify_row(
        &mut self,
        row: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), crate::generator::GenError> {
        // (the service commits nothing of a round that it could not read)
        self.lane_if_flight(|m| m.verify_row(row, out).inspect_err(|_| m.spec_open = None))
            .map_err(q4x_gen_err)
    }

    fn spec_commit(&mut self, committed: &[u32]) -> Result<(), crate::generator::GenError> {
        self.lane_if_flight(|m| m.verify_close(committed))
            .map_err(q4x_gen_err)
    }

    fn spec_draft_batch(
        &mut self,
        pendings: &[(usize, u32)],
        k: usize,
    ) -> Result<Option<Vec<Vec<u32>>>, crate::generator::GenError> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        self.lane_if_flight(|m| m.draft_batch(pendings, k))
            .map(Some)
            .map_err(q4x_gen_err)
    }

    /// No re-warm path: every walk feeds the head's stash, so a cold slot is
    /// one whose rows outran what it tracks - it drafts nothing until its next
    /// prompt, and the verify still serves it one token a round.
    fn spec_ensure_warm(
        &mut self,
        slot: usize,
        _committed: &[u32],
        want_pos: u32,
    ) -> Result<bool, crate::generator::GenError> {
        Ok(self.lane_if_flight(|m| m.mtp_warm(slot, want_pos as usize + 1)))
    }

    /// Depth 3, elected in serving - the row budget asks for 7 at one live
    /// slot and this family cannot repay it.
    ///
    /// Every extra verify row costs a full per-row pass over the routed
    /// experts it touches, while the tokens it returns grow only with
    /// acceptance. GB10, code prompt, greedy, MTP head attached, decode-only
    /// tok/s with TTFT excluded (2026-09-19):
    ///
    ///   depth 1   29.95 median of 5   (acceptance 90.2%)
    ///   depth 3   33.95 median of 3   (acceptance 81.2%)   ELECTED
    ///
    /// Depth 7 - what the row budget asks for at one live slot - was capped
    /// here without ever being measured until 2026-09-20, when the line above
    /// said only that this family "cannot repay it". It does not: on
    /// syn_128x128_c1, 3 reps each, depth 3 medians 30.45 (30.45/32.12/30.01)
    /// against depth 7's 26.70 (26.70/27.23/23.73), -12.3%, losing every rep.
    /// A/B it with `PADDOCK_Q38FN_SPEC_DEPTH`.
    ///
    /// Why it loses is worth keeping, because the original reasoning here was
    /// wrong in a way that invites re-litigation. It used to say each extra
    /// row "re-streams" its experts; it does not - the rows of a verify batch
    /// share experts ~10x more than chance (26.3 distinct of 35.5 rows,
    /// measured in serving) and L2 banks ~41% of that for free, so the bytes
    /// are largely not re-read. The cost is per-row unpack on the i-quant
    /// seat, which no routing trick removes (priced on the seat formats,
    /// 2026-09-20), and on top of it the dense side is not flat in n either:
    /// GDN's per-token recurrence, attention over the wider batch and the K
    /// sequential MTP draft passes all grow with depth. Two terms growing
    /// against an acceptance curve that decays is why deeper does not pay.
    ///
    /// Elect this in serving, not in the harness. `examples/q38fn_spec_bench`
    /// prices the same depths at 31.60 (d1) against 28.09 (d3) - it inverts
    /// the ordering, and an earlier cut of this election took its answer and
    /// shipped depth 1. The harness is a bare loop over draft + verify and
    /// says so itself ("its numbers are never a serving cell"); a serving
    /// round also carries the state save, the rollback bookkeeping, the accept
    /// walk and the stream, and those are per-ROUND costs that a deeper draft
    /// amortizes over more committed tokens. Acceptance moves the other way
    /// (a single draft is easier to hit) and is not the thing to maximize -
    /// tokens per round against the round's real cost is.
    ///
    /// Re-measure in serving when the verify row's cost moves (the
    /// routed-expert seat, the expert byte count, the walk's kernel election).
    ///
    /// Qwen4 elects depth 1, measured the same way (Q8_0 GGUF, greedy, 400
    /// tokens, serving): 56.1 / 61.5 tok/s at depth 1 (80% accepted), 49.3 /
    /// 56.4 at 2, 47.5 / 53.0 at 3, against 54 with no drafting at all. Its
    /// head's second step is right about half the time it is reached.
    ///
    /// On the NVFP4 seat (RadixArk's checkpoint) a verify row costs less - the
    /// routed experts are 4-bit, and the verify twins read each dense weight
    /// once for all of a round's rows - and on GB10, where that was measured
    /// (`nvf4_lane`), Qwen4 drafts deeper: up to three a round for one and two
    /// live slots, two up to 5, one from 6 on (`spec_batch_draft_budget`). A
    /// 16.7K-token agent prompt sampled at the model's own settings, tok/s a
    /// stream at depth 1 / 2 (on each of two servers three replies of up to 512
    /// tokens at 1 live, two a stream at the others): 1 live 67.4 / 81.3, 2
    /// live 57.7 / 68.7, 3 live 50.5 / 57.5, 4 live 45.1 / 51.7, 5 live 40.2 /
    /// 45.2, 6 live 37.5 / 38.5, 8 live 33.4 / 33.5; from 6 on the second draft
    /// gives the median stream under 3% and takes 3 to 4% from all of them
    /// together. One stream at depth 2 / 3: that prompt 81.1 / 88.0, one of 88K
    /// tokens 69.3 / 71.8, code 78.0 / 83.3, a chat that thinks 62.7 / 65.4, a
    /// rename over a given file 94.5 / 113.1. At 2 / 3 live the third draft
    /// gives the median stream +3.4 / +1.7% on average over seven kinds of
    /// request, +1.3 / -0.2% without the rename (the chat -1.7 / -4.8%).
    fn spec_depth_cap(&self) -> Option<usize> {
        let elected = match (self.cfg.qwen4, self.nvf4_lane) {
            (true, false) => 1,
            _ => 3,
        };
        Some(super::super::spec_depth_override().unwrap_or(elected))
    }

    /// The NVFP4 lane's drafts a round by the slots it decodes (a prompt read
    /// beside them does not count), as measured (`spec_depth_cap`): three up
    /// to 2, two up to 5, one from 6 on. Where a verify walk runs on the
    /// batched tick's kernels three pay at every width the round's 96 rows
    /// hold them (3 at 24 slots, 2 at 32: `elect_spec_width`). An A/B depth
    /// (`PADDOCK_Q38FN_SPEC_DEPTH`) holds at every width.
    fn spec_batch_draft_budget(&self, live: usize) -> Option<usize> {
        let by_width =
            self.cfg.qwen4 && self.nvf4_lane && super::super::spec_depth_override().is_none();
        by_width.then_some(match live {
            _ if self.verify_wide(live, 0) => 3,
            0..=2 => 3,
            3..=5 => 2,
            _ => 1,
        })
    }

    /// Where a verify walk runs on the batched tick's kernels, a slot keeps its
    /// three drafts after a miss: a row more costs little there (8 slots, 16 ->
    /// 32 rows, +24 % of the walk), and rounds of one row count replay one
    /// capture where uneven ones each launch by hand.
    fn spec_k_miss_floor(&self) -> Option<usize> {
        self.verify_wide(usize::MAX, 0).then_some(3)
    }

    /// The host-sampled round, which every live slot rides when one of them has
    /// tools, speculates on the NVFP4 lane up to 16 live slots, where the
    /// service's default stops at 4 (it once lost at 8 on another lane). The
    /// round reads each row's top 64 back (the whole rows if a slot draws
    /// greedily or without a top-k) and draws on the host; at depth 1 it
    /// verifies two rows a slot, which the verify twins read in one pass up to
    /// 32. GB10, the same request sampled, tok/s a stream without / with drafts
    /// (four replies of up to 512 tokens a stream): 8 live 20.9 / 33.4, 12 live
    /// 17.5 / 23.2, 16 live 15.5 / 18.8. 16 is the widest round the routed
    /// experts verify on the GEMV band, the tick's numerics (moe_layer.rs,
    /// `VERIFY_BAND_ROWS`); past it a walk takes the W4A4 pair from
    /// `PADDOCK_Q38FN_NVF4_BS_MIN` rows and stops reproducing the tick's
    /// logits.
    /// `PADDOCK_SPEC_SAMPLED_LIVE_MAX` overrides (the service's knob). An A/B
    /// depth (`PADDOCK_Q38FN_SPEC_DEPTH`) narrows the cap to the rounds whose
    /// rows stay on that band at the depth.
    fn spec_sampled_live_cap(&self) -> Option<usize> {
        // (the band's 32 rows over the rows a slot verifies)
        let rows = 1 + super::super::spec_depth_override().unwrap_or(1);
        (self.cfg.qwen4 && self.nvf4_lane).then(|| (32 / rows).min(self.spec_live_cap()))
    }

    /// The NVFP4 lane's verify walks keep every row on the tick's numerics up
    /// to `VERIFY_BAND_ROWS`: the routed experts stay on the GEMV band and the
    /// dense planes on the verify twins, which reduce each row as the one-row
    /// tick does. Gated by `gpu_qwen4_verify_exact`'s checkpoint leg inside
    /// the band: by default at 1:3 and 8:1, and with copy chunks of 7 drafts
    /// at 1:3:1:7 and, beside drafted slots, at 4:2:1:7 and 8:1:2:7; by hand
    /// (`QWEN4_VERIFY_WIDTHS`) at 1:2, 3:3 and 16:1. The leg's 32:1 is a
    /// round of 64 rows, past the band.
    /// The GGUF lane makes its own promise row by row and states no band.
    fn spec_exact_rows(&self) -> Option<usize> {
        (self.cfg.qwen4 && self.nvf4_lane && spec::verify_exact_on())
            .then_some(moe_layer::VERIFY_BAND_ROWS)
    }

    /// The dense planes' 12-bit copies serve a verify walk up to
    /// `gpu::B12_MAX_ROWS` rows; from the next row every plane that has one
    /// reads bf16, 29 % more bytes. `gpu_qwen4_verify_exact`'s cost leg on
    /// GB10 (greedy verify walks, ms a round, the lower of two medians): 4
    /// slots at 12 / 14 / 16 / 17 / 22 rows 40.3 / 45.4 / 48.7 / 58.0 / 64.2,
    /// 8 slots at 16 / 17 / 22 rows 46.2 / 57.3 / 66.4 - at 4 slots 2 ms a row
    /// up to the knee, and 9 for the first row past it.
    /// `None` on a load whose planes have no such copies: of the planes a
    /// verify reads, the lm_head gets its copy last (`mtp.rs`, `seat_b12`).
    fn spec_row_knee(&self) -> Option<usize> {
        let copied = matches!(&self.lm_head, DensePlane::Dual { b12: Some(_), .. });
        (self.cfg.qwen4 && self.nvf4_lane && copied).then_some(crate::gpu::B12_MAX_ROWS)
    }

    /// Elected on the exact NVFP4 lane, where the verify rows the copies add
    /// are bit-identical to the tick's. Measured on GB10 (without copies /
    /// with them, tok/s a stream, the mean over two servers, sampled at their
    /// own settings): a rewrite of a 2.5K-token source file 112.2 / 180.5 at 1
    /// stream, 48.3 / 62.4 at 4, 26.9 / 36.4 at 8; a recorded 16.7K-token
    /// agent request 87.8 / 88.4, 53.0 / 53.7 and 33.3 / 33.5. The second
    /// needs the knee (`spec_row_knee`): an earlier build, whose copies began
    /// at six tokens of evidence and passed it at will, lost 7 % there at 8
    /// streams. This build's copies on 32 or more tokens of evidence kept
    /// 99.8 % of their drafts (2834 chunks).
    fn spec_copy_drafts(&self) -> bool {
        self.cfg.qwen4 && self.nvf4_lane && spec::verify_exact_on()
    }

    /// Widths Qwen4 speculates at: every width its 64-row depth-1 round holds
    /// (`PADDOCK_Q4X_SPEC_LIVE_MAX`, default 32). The cap used to be 8, on
    /// measurements that never had the head warm past it - the prefill warm
    /// hint stopped at 8 live slots, so a wider burst verified cold slots as
    /// one-row chunks and paid the round for no drafts (c16 10.5 spec against
    /// 13.2 without). Warm at every width (`elect_spec_width`), GB10, Q8_0,
    /// 100-word prompts, tok/s a stream, spec / no spec: greedy c12 19.0 /
    /// 17.0, c16 15.8 / 14.3, c24 11.8 / 11.5, c32 9.8 / 9.3; sampled at the
    /// model's own settings c16 15.0 / 14.2, c32 9.4 / 9.1; c8 unchanged.
    /// Flash-Next keeps no cap of its own.
    fn spec_live_cap(&self) -> usize {
        if self.cfg.qwen4 {
            super::super::q4x_spec_live_max()
        } else {
            usize::MAX
        }
    }

    /// The drafter decides warmth per slot (a cold slot gets an empty draft
    /// list and rides the verify as a one-row chunk).
    fn spec_draft_per_slot_warm(&self) -> bool {
        self.mtp.is_some()
    }

    /// The MTP head drafts in KV-row space: warmth is the slot's own KV
    /// position (`mtp_warm`), its rows are the trunk's streams, and its token
    /// stream is the engine's - a picture's rows included, their embeddings
    /// spliced into the head's passes as into the trunk's. So a picture slot,
    /// whose position runs past the scheduler's token history, drafts like a
    /// text one. Answered false, every picture request decoded at the
    /// no-draft rate (44 against 57 tok/s at one stream).
    fn spec_draft_kv_space(&self) -> bool {
        self.mtp.is_some()
    }

    /// Canonical rejection sampling: armed only when the head's RS buffers
    /// exist, which needs PADDOCK_SPEC_RS *and* a pack carrying both kernels
    /// (`mtp::RsBufs`). Answering truthfully is load-bearing - the service
    /// stashes chain draws exactly when this is true, and a backend that
    /// claimed the arm without the buffers would take sampled rounds it cannot
    /// resolve and emit the wrong distribution.
    fn supports_spec_rs(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.rs.is_some())
    }

    fn spec_rs_stash(&mut self, draws: Vec<crate::generator::SpecRsDraw>) {
        self.spec_rs_draws = Some(draws);
    }
}

/// A speculative round's verify rows: each request's chunk.
fn round_rows(reqs: &[(usize, usize, Vec<u32>)]) -> usize {
    reqs.iter().map(|r| r.2.len()).sum()
}

/// The plain tick's bodies, which `forward_batch` and
/// `forward_batch_sampled` run here or on the decode lane.
impl Qwen4ExpGpu {
    /// `Generator::spec_draft_batch`'s drafts, the head attached.
    fn draft_batch(
        &mut self,
        pendings: &[(usize, u32)],
        k: usize,
    ) -> Result<Vec<Vec<u32>>, GpuModelError> {
        // several slots: one head pass a chain step for all of them
        if pendings.len() > 1 && super::super::mtp_multi_on() {
            return self.mtp_draft_multi(pendings, k);
        }
        pendings
            .iter()
            .map(|&(slot, tok)| self.mtp_draft(slot, tok, k))
            .collect()
    }

    fn tick_logits(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<Vec<f32>, crate::generator::GenError> {
        if tokens.len() != positions.len() {
            return Err(crate::generator::GenError::Backend(format!(
                "forward_batch: {} tokens vs {} positions",
                tokens.len(),
                positions.len()
            )));
        }
        // The scheduler ticks its whole occupied PREFIX, not just the live
        // rows: a slot that finished (or is occupied but not yet prefilled)
        // rides along as a HOLE feeding (token 0, position 0), and the rows
        // are only meaningful where it is not. `forward_batch` has no plans
        // to read, so position 0 is the hole marker - a decode row is always
        // at position >= 1 because it follows a prompt.
        let rows: Vec<(usize, u32)> = tokens
            .iter()
            .copied()
            .enumerate()
            .filter(|&(i, _)| positions[i] != 0)
            .collect();
        Self::check_positions(&self.pos, &rows, positions)?;
        let per_row = self.decode_step_batch(&rows).map_err(q4x_gen_err)?;
        self.mtp_flush().map_err(q4x_gen_err)?;
        // hand back a full [rows, vocab] plane: hole rows keep their zeros,
        // which is what the caller's own Hole arm discards
        let mut out = vec![0f32; tokens.len() * self.cfg.vocab];
        for ((i, _), row) in rows.iter().copied().zip(per_row) {
            out[i * self.cfg.vocab..(i + 1) * self.cfg.vocab].copy_from_slice(&row);
        }
        Ok(out)
    }

    fn tick_sampled(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> Result<SampledStep, crate::generator::GenError> {
        if tokens.len() != positions.len() || plans.len() != tokens.len() {
            return Err(crate::generator::GenError::Backend(format!(
                "forward_batch_sampled: {} tokens, {} positions, {} plans",
                tokens.len(),
                positions.len(),
                plans.len()
            )));
        }
        // Hole rows are the scheduler's own convention for a slot inside the
        // occupied prefix that must not decode this tick (finished, or
        // occupied with no KV behind it yet) and they feed (0, 0). Ticking
        // them anyway is what a first cut did, and the position check then
        // failed the whole tick: 269 requests died as "slot 0: scheduler says
        // position 0, model is at 309" across the first serve ladder.
        let rows: Vec<(usize, u32)> = tokens
            .iter()
            .copied()
            .enumerate()
            .filter(|&(i, _)| !matches!(plans[i], RowSample::Hole))
            .collect();
        Self::check_positions(&self.pos, &rows, positions)?;
        if rows.is_empty() {
            return Ok(SampledStep {
                ids: vec![0u32; tokens.len()],
                host_rows: Vec::new(),
            });
        }
        self.decode_batch_walk(&rows).map_err(q4x_gen_err)?;
        let step = self
            .sample_rows_from_logits(&rows, plans)
            .map_err(q4x_gen_err)?;
        // after the sample: feeding the head reuses the walk's scratch
        self.mtp_flush().map_err(q4x_gen_err)?;
        Ok(step)
    }
}
