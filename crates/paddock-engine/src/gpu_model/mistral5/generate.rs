//! The lane behind the service's `Generator`. The single stream is slot 0;
//! `enable_batch` seats as many slots as the plan backs. Prompts run whole on
//! their slot in chunk-sized passes (several prompts share a pass), a decode
//! tick is one pass over a row a live slot. A slot's GDP state carries the
//! sequence forward and cannot rewind: every row continues its slot exactly
//! where it stands.

use super::GpuMistral5;
use super::forward::{Logits, Seg};
use super::kv::{self, Kv};
use super::spec::{self, LIVE_CAP, MAX_VERIFY, PH_MAX};
use crate::generator::{GenError, Generator};
use crate::gpu::GpuError;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::kv_plan;
use paddock_models::mistral5 as m5;

fn gen_err(e: GpuModelError) -> GenError {
    match e {
        GpuModelError::PoolExhausted => GenError::PoolExhausted,
        GpuModelError::Config(msg) => GenError::Config(msg),
        other => GenError::Backend(other.to_string()),
    }
}

/// The CUDA graph / stream pool's working room the plan keeps out.
const VRAM_HEADROOM: u64 = 1 << 30;

impl GpuMistral5 {
    pub fn enable_batch_impl(&mut self, max_batch: usize) -> Result<usize, GpuModelError> {
        if max_batch == 0 {
            return Err(GpuModelError::Config("mistral5: max_batch 0".into()));
        }
        let bps = self.max_ctx.div_ceil(kv::BLOCK);
        let layers = self.kv.mqa_layers;
        // the verify stash (LIVE_CAP slots x MAX_VERIFY rows) when the MTP
        // head can draft
        let stash_rows = if self.mtp.is_some() {
            LIVE_CAP.min(max_batch) * MAX_VERIFY
        } else {
            0
        };
        // free the single-slot store first: the plan reads what is free without it
        self.kv = Kv::alloc(&self.exec, 1, kv::BLOCK, 1, layers)?;
        self.spec.phid = None;
        self.prefix = None;
        self.exec.synchronize()?;
        self.exec.trim_mem_pool();
        let grant = self
            .exec
            .vram_headroom()
            .ok_or_else(|| GpuError::Driver("no free-VRAM reading".into()))?;
        let demand = kv_plan::Demand {
            family: "mistral5",
            max_ctx: self.max_ctx,
            slots: max_batch,
            blocks_per_slot: bps,
            block_bytes: kv::block_bytes(layers),
            per_slot_bytes: kv::slot_bytes(),
            // every slot must hold a whole prompt chunk
            floor_blocks_per_slot: self.chunk.div_ceil(kv::BLOCK),
            floor_blocks_min: 64,
            reserves: vec![
                kv_plan::Reserve::new("graph/scratch slack", VRAM_HEADROOM),
                kv_plan::Reserve::new("MTP verify stash", kv::stash_bytes(stash_rows)),
                kv_plan::Reserve::new("prefix checkpoints", GpuMistral5::prefix_bytes(max_batch)),
            ],
            ..Default::default()
        };
        let plan = match demand.plan(grant) {
            Ok(p) => p,
            Err(err) => {
                self.kv = Kv::alloc(&self.exec, 1, self.max_ctx, bps, layers)?;
                return Err(GpuModelError::WontFit(err.message));
            }
        };
        plan.report(&demand, grant);
        self.kv = Kv::alloc(
            &self.exec,
            plan.slots,
            self.max_ctx,
            plan.pool_blocks,
            layers,
        )?;
        self.spec = spec::Spec::new(plan.slots);
        self.prefix = super::prefix::Prefix::build(&self.exec, plan.slots)?;
        if stash_rows > 0 {
            self.kv.alloc_stash(&self.exec, stash_rows)?;
            self.spec.phid = Some(self.exec.alloc(plan.slots * PH_MAX * m5::WIDTH)?);
            self.spec.armed = true;
        }
        tracing::info!(
            "mistral5 batch: {} slots, {} pool blocks ({} tokens), {:.2} GiB",
            plan.slots,
            plan.pool_blocks,
            plan.token_capacity,
            self.kv.bytes() as f64 / (1u64 << 30) as f64
        );
        Ok(plan.slots)
    }

    /// Prefill several `(slot, prompt)` as whole sequences (from position 0),
    /// packed into shared passes of up to a chunk of rows; each prompt's last
    /// logits, in order.
    pub fn prefill_slots(
        &mut self,
        items: &[(usize, &[u32])],
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        for &(slot, tokens) in items {
            if slot >= self.kv.slots {
                return Err(GpuModelError::Config(format!(
                    "mistral5: slot {slot} past the {} seated",
                    self.kv.slots
                )));
            }
            if tokens.is_empty() {
                return Err(GpuModelError::Config("mistral5: empty prompt".into()));
            }
            if tokens.len() > self.max_ctx {
                return Err(GpuModelError::ContextExceeded {
                    got: tokens.len(),
                    max: self.max_ctx,
                });
            }
        }
        // each prompt resumes over the deepest cached checkpoint short of its
        // end (or starts clean) and stages the checkpoint its cut captures
        let rows = self.scratch.rows;
        let mut done = vec![0usize; items.len()];
        let mut caps = vec![None; items.len()];
        for (i, &(slot, tokens)) in items.iter().enumerate() {
            let (start, cap) = self.cache_begin(slot, tokens)?;
            done[i] = start;
            caps[i] = cap;
        }
        let mut out = vec![Vec::new(); items.len()];
        loop {
            let mut left = rows;
            let mut segs = Vec::new();
            let mut which = Vec::new();
            for (i, &(slot, tokens)) in items.iter().enumerate() {
                if left == 0 {
                    break;
                }
                let take = (tokens.len() - done[i]).min(left);
                if take == 0 {
                    continue;
                }
                let end = done[i] + take;
                segs.push(Seg {
                    slot,
                    ids: &tokens[done[i]..end],
                    want: if end == tokens.len() {
                        Logits::Last
                    } else {
                        Logits::None
                    },
                    stash: false,
                    // a chunk short of the prompt's end knows its next token
                    next: tokens.get(end).copied(),
                    // the checkpoint's row, when this chunk holds it
                    cap: caps[i]
                        .filter(|&(row, _)| row >= done[i] && row < end)
                        .map(|(row, idx)| (row - done[i], idx)),
                });
                which.push(i);
                left -= take;
            }
            if segs.is_empty() {
                for &(slot, _) in items {
                    self.cache_land(slot);
                }
                return Ok(out);
            }
            self.forward_segs(&segs, &mut |si, _, l| out[which[si]] = l.to_vec())?;
            for (si, &i) in which.iter().enumerate() {
                done[i] += segs[si].ids.len();
            }
        }
    }

    /// One decode tick: row i feeds `tokens[i]` at `positions[i]` to slot i;
    /// a row at position 0 is a hole (nothing runs, its logits stay zero).
    pub fn decode_tick(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<Vec<f32>, GpuModelError> {
        let v = m5::VOCAB;
        let mut out = vec![0.0f32; tokens.len() * v];
        let mut segs = Vec::with_capacity(tokens.len());
        let mut rows = Vec::with_capacity(tokens.len());
        for (i, (t, &p)) in tokens.iter().zip(positions).enumerate() {
            if p == 0 {
                continue;
            }
            // a slot inside an open verify run settles there first
            if i < self.kv.slots && self.kv.lens[i] != p as usize {
                self.sync_slot(i, p as usize)?;
            }
            if i >= self.kv.slots || self.kv.lens[i] != p as usize {
                return Err(GpuModelError::Config(format!(
                    "mistral5: slot {i} decodes at {p} but holds {} rows",
                    self.kv.lens.get(i).copied().unwrap_or(0)
                )));
            }
            segs.push(Seg::new(i, std::slice::from_ref(t), Logits::Last));
            rows.push(i);
        }
        if segs.is_empty() {
            return Ok(out);
        }
        self.forward_segs(&segs, &mut |si, _, l| {
            let r = rows[si];
            out[r * v..(r + 1) * v].copy_from_slice(l);
        })?;
        Ok(out)
    }

    /// A decode tick with every live row sampled on the device by its plan
    /// (plans by row index, holes skipped); `Host` rows' logits come back.
    pub fn decode_tick_sampled(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[crate::generator::RowSample],
    ) -> Result<crate::generator::SampledStep, GpuModelError> {
        use crate::generator::{RowSample, SampledStep};
        let mut segs = Vec::with_capacity(tokens.len());
        let mut rows = Vec::with_capacity(tokens.len());
        for (i, (t, &p)) in tokens.iter().zip(positions).enumerate() {
            if p == 0 || matches!(plans.get(i), Some(RowSample::Hole) | None) {
                continue;
            }
            if i < self.kv.slots && self.kv.lens[i] != p as usize {
                self.sync_slot(i, p as usize)?;
            }
            if i >= self.kv.slots || self.kv.lens[i] != p as usize {
                return Err(GpuModelError::Config(format!(
                    "mistral5: slot {i} decodes at {p} but holds {} rows",
                    self.kv.lens.get(i).copied().unwrap_or(0)
                )));
            }
            segs.push(Seg::new(i, std::slice::from_ref(t), Logits::Last));
            rows.push(i);
        }
        let mut out = SampledStep {
            ids: vec![0u32; tokens.len()],
            host_rows: Vec::new(),
        };
        if segs.is_empty() {
            return Ok(out);
        }
        let live: Vec<RowSample> = rows.iter().map(|&i| plans[i]).collect();
        let mut step = SampledStep {
            ids: Vec::with_capacity(rows.len()),
            host_rows: Vec::new(),
        };
        self.forward_segs_out(&segs, &mut super::forward::Out::Sampled(&live, &mut step))?;
        for (j, &i) in rows.iter().enumerate() {
            out.ids[i] = step.ids[j];
        }
        out.host_rows = step
            .host_rows
            .into_iter()
            .map(|(j, row)| (rows[j], row))
            .collect();
        Ok(out)
    }

    /// Feed `tokens` to slot 0 where it stands; the last row's logits.
    pub fn forward_last(&mut self, tokens: &[u32]) -> Result<Vec<f32>, GpuModelError> {
        let mut out = Vec::new();
        let rows = self.scratch.rows;
        for (ci, c) in tokens.chunks(rows).enumerate() {
            let last = (ci + 1) * rows >= tokens.len();
            self.forward_segs(
                &[Seg::new(
                    0,
                    c,
                    if last { Logits::Last } else { Logits::None },
                )],
                &mut |_, _, l| out = l.to_vec(),
            )?;
        }
        Ok(out)
    }

    /// Gates: `tokens` as slot 0's whole sequence, every row's logits.
    pub fn prefill_logits_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, GpuModelError> {
        self.kv.reset_slot(&self.exec, 0)?;
        self.spec_reset_slot(0, false);
        let mut out = Vec::with_capacity(tokens.len());
        let rows = self.scratch.rows;
        for c in tokens.chunks(rows) {
            self.forward_segs(&[Seg::new(0, c, Logits::All)], &mut |_, _, l| {
                out.push(l.to_vec())
            })?;
        }
        Ok(out)
    }

    /// Tokens slot 0 holds.
    pub fn len(&self) -> usize {
        self.kv.lens[0]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check_room(&self, n: usize) -> Result<(), GenError> {
        if self.len() + n > self.max_ctx {
            return Err(GenError::Backend(format!(
                "context full: {} + {n} tokens at max_ctx {}",
                self.len(),
                self.max_ctx
            )));
        }
        Ok(())
    }
}

impl Generator for GpuMistral5 {
    fn device_mem_used(&self) -> Option<u64> {
        self.exec.process_mem_used()
    }

    fn weights_mem_bytes(&self) -> Option<u64> {
        Some(self.weights_bytes)
    }

    fn kv_mem_bytes(&self) -> Option<u64> {
        Some(self.kv.bytes())
    }

    fn release_idle_memory(&mut self) {
        // the tower's pass planes follow the largest pass seen; idle drops them
        if let Some(v) = self.vision.as_mut() {
            v.release();
        }
        self.exec.trim_mem_pool();
    }

    fn reset(&mut self) {
        // a failure leaves the next forward on a stale GDP state - say it
        if let Err(e) = self.kv.reset_slot(&self.exec, 0) {
            tracing::error!("mistral5: reset failed: {e}");
        }
        self.spec_reset_slot(0, false);
    }

    fn forward(&mut self, token: u32) -> Result<Vec<f32>, GenError> {
        self.check_room(1)?;
        self.forward_last(&[token]).map_err(gen_err)
    }

    fn vocab(&self) -> usize {
        m5::VOCAB
    }

    fn max_context(&self) -> usize {
        self.max_ctx
    }

    fn enable_batch(&mut self, max_batch: usize) -> Result<usize, GenError> {
        self.enable_batch_impl(max_batch).map_err(gen_err)
    }

    fn forward_batch(&mut self, tokens: &[u32], positions: &[u32]) -> Result<Vec<f32>, GenError> {
        self.decode_tick(tokens, positions).map_err(gen_err)
    }

    fn take_prefill_reused(&mut self, slot: usize) -> usize {
        self.take_reused(slot)
    }

    fn supports_mm_slots(&self) -> bool {
        self.vision.is_some()
    }

    fn forward_prefill_multimodal(
        &mut self,
        slot: usize,
        chunks: &[crate::service::MmChunk],
    ) -> Result<(Vec<f32>, usize), GenError> {
        self.prefill_mm(slot, chunks).map_err(gen_err)
    }

    fn forward_multimodal(
        &mut self,
        chunks: &[crate::service::MmChunk],
    ) -> Result<Option<(Vec<f32>, usize)>, GenError> {
        if self.vision.is_none() {
            return Ok(None);
        }
        self.prefill_mm(0, chunks).map(Some).map_err(gen_err)
    }

    fn vision_budget(&self) -> Option<crate::generator::VisionBudget> {
        self.vision_budget_impl()
    }

    fn supports_device_sampling(&self) -> bool {
        self.exec.has_sample_rows()
    }

    fn supports_device_trunc(&self) -> bool {
        self.exec.has_sample_rows()
            && self.exec.has_sample_rows_t()
            && self.exec.has_sample_rows_p()
    }

    fn forward_batch_sampled(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[crate::generator::RowSample],
    ) -> Result<crate::generator::SampledStep, GenError> {
        self.decode_tick_sampled(tokens, positions, plans)
            .map_err(gen_err)
    }

    fn forward_prefill(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>, GenError> {
        let mut out = self.prefill_slots(&[(slot, tokens)]).map_err(gen_err)?;
        Ok(out.pop().unwrap_or_default())
    }

    fn forward_prefill_batch(
        &mut self,
        items: &[(usize, Vec<u32>)],
    ) -> Result<Vec<Vec<f32>>, GenError> {
        let items: Vec<(usize, &[u32])> = items.iter().map(|(s, t)| (*s, t.as_slice())).collect();
        self.prefill_slots(&items).map_err(gen_err)
    }

    fn forward_prefill_stream(&mut self, tokens: &[u32]) -> Result<Vec<f32>, GenError> {
        Generator::forward_prefill(self, 0, tokens)
    }

    fn release_inactive_slots(&mut self, occupied: &[bool]) {
        for slot in 0..self.kv.slots {
            if !occupied.get(slot).copied().unwrap_or(false) && self.kv.holds(slot) {
                if let Err(e) = self.kv.reset_slot(&self.exec, slot) {
                    tracing::error!("mistral5: releasing slot {slot}: {e}");
                }
                self.spec_reset_slot(slot, false);
            }
        }
    }

    // ---- speculative rounds with the release's MTP head (spec.rs, mtp.rs) ----

    fn spec_capable(&self) -> bool {
        self.spec.armed
    }

    // Measured where it pays: every verify row past the first adds its 10
    // routed experts' planes, so the round's cost climbs with live slots.
    fn spec_live_cap(&self) -> usize {
        LIVE_CAP
    }

    // the head drafts 3 deep (its trained depth), every round: measured
    // live, the service's per-slot ladder (capped at 3) lost 10% at c4 and
    // 3% at c8 - a slot re-climbing after each miss drafts short rounds the
    // fixed depth would have filled
    fn spec_fixed_draft_depth(&self) -> Option<usize> {
        self.spec.armed.then_some(m5::MTP_DEPTH)
    }

    // The depth a round drafts, by the running acceptance and what a round
    // costs at this many live slots (spec.rs): measured over 8 chat prompts,
    // depth 1 beat 3 by 15% at 8 live and 11% at 4, while one live slot wants
    // all 3. Every 32nd call drafts the full 3 so the deeper keep rates stay
    // measured.
    fn spec_batch_draft_budget(&self, live: usize) -> Option<usize> {
        if !self.spec.armed || paddock_models::dev_var_os!("PADDOCK_M5_SPEC_FIXED").is_some() {
            return None;
        }
        let t = self
            .spec
            .ticks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if t % 32 == 31 {
            return Some(m5::MTP_DEPTH);
        }
        Some(self.spec.accept.best_depth(live, self.round_cost()))
    }

    fn spec_depth_cap(&self) -> Option<usize> {
        self.spec.armed.then_some(m5::MTP_DEPTH)
    }

    fn spec_warm_hint(&mut self, on: bool) {
        self.spec.hint = on;
    }

    fn spec_ensure_warm(
        &mut self,
        slot: usize,
        _committed: &[u32],
        want_pos: u32,
    ) -> Result<bool, GenError> {
        // `want_pos` is the last committed position: the slot holds one more
        if !self.spec.armed || slot >= self.kv.slots {
            return Ok(false);
        }
        self.sync_slot(slot, want_pos as usize + 1)
            .map_err(gen_err)?;
        let st = &self.spec.slots[slot];
        Ok(st.warm && st.pend > 0)
    }

    fn spec_draft_batch(
        &mut self,
        pendings: &[(usize, u32)],
        k: usize,
    ) -> Result<Option<Vec<Vec<u32>>>, GenError> {
        if !self.spec.armed {
            return Ok(None);
        }
        self.draft_for(pendings, k).map(Some).map_err(gen_err)
    }

    fn spec_draft_conf(&self) -> Option<Vec<Vec<f32>>> {
        self.spec.armed.then(|| self.spec.last_conf.clone())
    }

    fn forward_spec_batch(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<u32>>, GenError> {
        if !self.spec.armed {
            return Ok(None);
        }
        self.verify_picks(reqs).map(Some).map_err(gen_err)
    }

    fn forward_spec_batch_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: &[crate::sampler::DevicePlan],
    ) -> Result<Option<Vec<u32>>, GenError> {
        if !self.spec.armed {
            return Ok(None);
        }
        self.verify_plans(reqs, plans).map_err(gen_err)
    }

    fn forward_spec_verify(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<f32>>, GenError> {
        if !self.spec.armed {
            return Ok(None);
        }
        self.verify(reqs).map(Some).map_err(gen_err)
    }

    fn spec_commit(&mut self, committed: &[u32]) -> Result<(), GenError> {
        self.commit(committed).map_err(gen_err)
    }
}
