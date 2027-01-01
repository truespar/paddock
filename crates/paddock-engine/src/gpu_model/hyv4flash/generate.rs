//! The lane behind the service's `Generator`. The single stream is slot 0;
//! `enable_batch` seats as many slots as the plan backs. Prompts run on their
//! slots in passes of up to `scratch.rows` rows that several may share; a
//! decode tick is one pass over a row a live slot.

use super::draft::{DRAFTS, LIVE, SEATS};
use super::forward::{Beside, Kind, Out, Run, Want};
use super::pictures::{Pictures, Tower};
use super::{HyV4FlashGpu, kv, prefix};
use crate::generator::{
    FinishSample, GenError, Generator, MmAdmit, RowSample, SampledStep, VisionBudget,
};
use crate::gpu::{GpuError, IPOOL_RING};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::kv_plan;
use crate::sampler::DevicePlan;
use crate::service::MmChunk;
use paddock_models::hyv4flash::HyV4Block;

fn gen_err(e: GpuModelError) -> GenError {
    match e {
        GpuModelError::PoolExhausted => GenError::PoolExhausted,
        GpuModelError::Config(msg) => GenError::Config(msg),
        other => GenError::Backend(other.to_string()),
    }
}

/// Finished prompts as the service takes them.
fn finished(ends: Vec<(usize, Vec<f32>, usize)>) -> Vec<(usize, FinishSample, usize)> {
    let ends = ends.into_iter();
    ends.map(|(s, l, n)| (s, FinishSample::Logits(l), n))
        .collect()
}

/// The rows of a step over every slot: position 0 is a hole.
fn live_rows(
    tokens: &[u32],
    positions: &[u32],
    live: impl Fn(usize) -> bool,
) -> Vec<(usize, u32, u32)> {
    let each = tokens.iter().zip(positions).enumerate();
    each.filter(|&(slot, (_, &p))| p > 0 && live(slot))
        .map(|(slot, (&t, &p))| (slot, t, p))
        .collect()
}

/// What the driver and the stream's pool may still take.
const HEADROOM: u64 = 1 << 30;

impl HyV4FlashGpu {
    fn enable_batch_impl(&mut self, slots: usize) -> Result<usize, GpuModelError> {
        if slots == 0 || slots > 255 {
            return Err(GpuModelError::Config(format!("hy_v4_flash: {slots} slots")));
        }
        let e = self.exec.clone();
        let held: Vec<usize> = self.layers.iter().map(|l| l.il).collect();
        let (c, rows, ctx) = (&self.cfg, self.scratch.rows, self.max_ctx);
        let single = (kv::pages(ctx), kv::window_pages(1, c.window, rows, 0));
        // the plan reads what is free without the single stream's pages
        self.prefix = None;
        self.kv = kv::Kv::alloc(&e, c, &held, 1, crate::gpu::MLA_BLOCK, (1, 1))?;
        e.synchronize()?;
        e.trim_mem_pool();
        let grant = e
            .vram_headroom()
            .ok_or_else(|| GpuError::Driver("no free-VRAM reading".into()))?;
        let grant = e.tp_agree_min(grant)?;
        let window = |n: usize| {
            kv::window_pages(n, c.window, rows, prefix::window_pages(n, c.window)) as u64
                * kv::page_bytes(c, HyV4Block::Window)
        };
        let sparse_layers = c.blocks.iter().filter(|b| **b == HyV4Block::Sparse).count();
        let ring = (sparse_layers * IPOOL_RING.0 * IPOOL_RING.1 * 4) as u64;
        let demand = kv_plan::Demand {
            family: "hy_v4_flash",
            max_ctx: ctx,
            slots,
            blocks_per_slot: kv::pages(ctx),
            block_bytes: kv::page_bytes(c, HyV4Block::Sparse),
            per_slot_bytes: ring,
            floor_blocks_per_slot: kv::pages(rows.min(ctx)),
            floor_blocks_min: 64,
            reserves: vec![
                kv_plan::Reserve::new("graph/scratch slack", HEADROOM),
                kv_plan::Reserve::new("window layers and prefix checkpoints", window(slots)),
                kv_plan::Reserve::new(
                    "picture tower pass and store",
                    self.tower.as_ref().map_or(0, Tower::reserve),
                ),
            ],
            ..Default::default()
        };
        let plan = match demand.plan(grant) {
            Ok(p) => p,
            Err(err) => {
                self.kv = kv::Kv::alloc(&e, c, &held, 1, ctx, single)?;
                return Err(GpuModelError::WontFit(err.message));
            }
        };
        plan.report(&demand, grant);
        let n = plan.slots;
        let wpages = kv::window_pages(n, c.window, rows, prefix::window_pages(n, c.window));
        self.kv = kv::Kv::alloc(&e, c, &held, n, ctx, (plan.pool_blocks, wpages))?;
        if let Some(d) = self.draft.as_mut() {
            d.seat(&e, n)?;
        }
        self.prefix = paddock_models::dev_var_os!("PADDOCK_HY4_NO_PREFIX")
            .is_none()
            .then(|| prefix::Prefix::new(n));
        tracing::info!(
            "hy_v4_flash batch: {n} slots, {} pages ({} tokens), {:.2} GiB",
            plan.pool_blocks,
            plan.token_capacity,
            self.kv.bytes() as f64 / (1u64 << 30) as f64
        );
        Ok(n)
    }

    /// Prompts as their slots' whole sequences; each one's last logits.
    pub fn prefill_slots(
        &mut self,
        items: &[(usize, &[u32])],
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        self.prefill(items, vec![Pictures::default(); items.len()])
    }

    /// The same, `pics[i]` being the pictures among the rows of `items[i]`.
    fn prefill(
        &mut self,
        items: &[(usize, &[u32])],
        pics: Vec<Pictures>,
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        for &(slot, toks) in items {
            self.check_prompt(slot, toks)?;
        }
        let mut done = Vec::with_capacity(items.len());
        for (&(slot, toks), pics) in items.iter().zip(pics) {
            done.push(self.resume(slot, toks, pics)?);
        }
        let mut out = vec![Vec::new(); items.len()];
        loop {
            let mut left = self.scratch.rows;
            let (mut runs, mut which) = (Vec::new(), Vec::new());
            for (i, &(slot, toks)) in items.iter().enumerate() {
                let take = (toks.len() - done[i]).min(left);
                if take == 0 {
                    continue;
                }
                let end = done[i] + take;
                runs.push(Run {
                    slot,
                    ids: &toks[done[i]..end],
                    want: if end == toks.len() {
                        Want::Last
                    } else {
                        Want::None
                    },
                });
                which.push(i);
                left -= take;
            }
            if runs.is_empty() {
                return Ok(out);
            }
            let mut land = |ri: usize, _: usize, l: &[f32]| out[which[ri]] = l.to_vec();
            self.pass(&runs, Kind::Prompt, &mut Out::Logits(&mut land))?;
            for (r, &i) in runs.iter().zip(&which) {
                done[i] += r.ids.len();
                if r.want == Want::Last {
                    self.file(r.slot, items[i].1.len() - 1);
                }
            }
        }
    }

    /// A prompt of text and pictures as `slot`'s whole sequence: its last
    /// logits and how many rows it is.
    pub fn prefill_chunks(
        &mut self,
        slot: usize,
        chunks: Vec<MmChunk>,
    ) -> Result<(Vec<f32>, usize), GpuModelError> {
        let (ids, pics) = self.read_chunks(chunks)?;
        let mut out = self.prefill(&[(slot, &ids)], vec![pics])?;
        Ok((out.pop().unwrap_or_default(), ids.len()))
    }

    /// Whether a round of `reqs` can be drawn on the device by `plans`.
    fn round_fits(&self, reqs: &[(usize, usize, Vec<u32>)], plans: &[DevicePlan]) -> bool {
        use DevicePlan::{RsTrunc, RsVerify, TruncCat};
        let rows: usize = reqs.iter().map(|r| r.2.len()).sum();
        let any = |f: fn(&DevicePlan) -> bool| plans.iter().any(f);
        self.draft.is_some()
            && plans.len() == rows
            && !any(|p| matches!(p, RsVerify { .. } | RsTrunc { .. }))
            && self.supports_device_sampling()
            && (self.supports_device_trunc() || !any(|p| matches!(p, TruncCat { .. })))
    }

    /// A tick's rows, `(slot, token, position)` each.
    fn tick_runs<'a>(
        &mut self,
        rows: &'a [(usize, u32, u32)],
    ) -> Result<Vec<Run<'a>>, GpuModelError> {
        let run = |(slot, token, pos): &'a (usize, u32, u32)| {
            self.kv.stand(*slot, *pos as usize)?;
            Ok(Run {
                slot: *slot,
                ids: std::slice::from_ref(token),
                want: Want::Last,
            })
        };
        rows.iter().map(run).collect()
    }

    /// Every row's logits, in order.
    fn tick(
        &mut self,
        rows: &[(usize, u32, u32)],
        beside: Option<Beside<'_>>,
    ) -> Result<Vec<f32>, GpuModelError> {
        let v = self.cfg.vocab;
        let mut out = vec![0.0f32; rows.len() * v];
        if rows.is_empty() {
            return Ok(out);
        }
        let runs = self.tick_runs(rows)?;
        let mut land = |ri: usize, _: usize, l: &[f32]| out[ri * v..][..v].copy_from_slice(l);
        self.pass_beside(&runs, beside, &mut Out::Logits(&mut land))?;
        Ok(out)
    }

    /// `plans[i]` is of `rows[i]`: the row of the service's call it is, and how
    /// to sample it. Ids in order, and `Host` rows by their place.
    fn tick_sampled(
        &mut self,
        rows: &[(usize, u32, u32)],
        plans: &[(usize, RowSample)],
        beside: Option<Beside<'_>>,
    ) -> Result<SampledStep, GpuModelError> {
        let mut step = SampledStep {
            ids: Vec::with_capacity(rows.len()),
            host_rows: Vec::new(),
        };
        if !rows.is_empty() {
            let runs = self.tick_runs(rows)?;
            self.pass_beside(&runs, beside, &mut Out::Sampled(plans, &mut step))?;
        }
        Ok(step)
    }

    /// Slot 0 takes `tokens` where it stands; the last row's logits.
    fn extend(&mut self, tokens: &[u32], kind: Kind) -> Result<Vec<f32>, GpuModelError> {
        let mut out = Vec::new();
        let chunks = tokens.chunks(self.scratch.rows);
        let last = chunks.len().saturating_sub(1);
        for (i, ids) in chunks.enumerate() {
            let want = if i == last { Want::Last } else { Want::None };
            let run = Run { slot: 0, ids, want };
            let mut land = |_: usize, _: usize, l: &[f32]| out = l.to_vec();
            self.pass(&[run], kind, &mut Out::Logits(&mut land))?;
        }
        Ok(out)
    }

    /// Gates: `tokens` as slot 0's whole sequence, `step` a pass; every row's
    /// logits to `each(row, logits)`.
    pub fn all_logits(
        &mut self,
        tokens: &[u32],
        (step, kind): (usize, Kind),
        each: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), GpuModelError> {
        self.kv.reset(0);
        for (i, ids) in tokens.chunks(step).enumerate() {
            let run = Run {
                slot: 0,
                ids,
                want: Want::All,
            };
            let mut land = |_: usize, r: usize, l: &[f32]| each(i * step + r, l);
            self.pass(&[run], kind, &mut Out::Logits(&mut land))?;
        }
        Ok(())
    }
}

impl Generator for HyV4FlashGpu {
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
        self.scratch.scores = None;
        self.exec.trim_mem_pool();
    }

    fn reset(&mut self) {
        self.kv.reset(0);
    }

    fn forward(&mut self, token: u32) -> Result<Vec<f32>, GenError> {
        self.extend(&[token], Kind::Tick).map_err(gen_err)
    }

    fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    fn max_context(&self) -> usize {
        self.max_ctx
    }

    fn enable_batch(&mut self, max_batch: usize) -> Result<usize, GenError> {
        self.enable_batch_impl(max_batch).map_err(gen_err)
    }

    fn forward_batch(&mut self, tokens: &[u32], positions: &[u32]) -> Result<Vec<f32>, GenError> {
        let rows = live_rows(tokens, positions, |_| true);
        let got = self.tick(&rows, None).map_err(gen_err)?;
        let v = self.cfg.vocab;
        let mut out = vec![0.0f32; tokens.len() * v];
        for (r, l) in rows.iter().zip(got.chunks_exact(v)) {
            out[r.0 * v..][..v].copy_from_slice(l);
        }
        Ok(out)
    }

    fn supports_device_sampling(&self) -> bool {
        self.exec.has_sample_rows()
    }

    fn supports_device_trunc(&self) -> bool {
        self.exec.has_sample_rows()
            && self.exec.has_sample_rows_t()
            && self.exec.has_sample_rows_p()
    }

    fn supports_stop_mask(&self) -> bool {
        self.exec.has_sample_rows() && self.exec.has_stop_mask_rows()
    }

    fn set_stop_masks(&mut self, masks: Vec<Option<crate::sampler::StopMask>>) {
        self.stop.set(masks);
    }

    fn take_stop_pressure(&mut self) -> Vec<bool> {
        self.stop.take(&self.exec)
    }

    fn forward_batch_sampled(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> Result<SampledStep, GenError> {
        let live = |i: usize| !matches!(plans.get(i), Some(RowSample::Hole) | None);
        let rows = live_rows(tokens, positions, live);
        let of: Vec<_> = rows.iter().map(|r| (r.0, plans[r.0])).collect();
        let step = self.tick_sampled(&rows, &of, None).map_err(gen_err)?;
        let mut ids = vec![0u32; tokens.len()];
        for (r, id) in rows.iter().zip(step.ids) {
            ids[r.0] = id;
        }
        let whole = step.host_rows.into_iter();
        Ok(SampledStep {
            ids,
            host_rows: whole.map(|(i, l)| (rows[i].0, l)).collect(),
        })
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

    fn supports_chunked_prefill(&self) -> bool {
        true
    }

    fn prefill_begin(&mut self, slot: usize, tokens: Vec<u32>) -> Result<(), GenError> {
        self.queue_prompt(slot, tokens, Pictures::default())
            .map(drop)
            .map_err(gen_err)
    }

    fn prefill_begin_hinted(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        // the queue sees for itself where its prompts part (`queue_prompt`)
        _hints: &[usize],
    ) -> Result<usize, GenError> {
        self.queue_prompt(slot, tokens, Pictures::default())
            .map_err(gen_err)
    }

    fn supports_mm_slots(&self) -> bool {
        self.tower.is_some()
    }

    fn supports_chunked_multimodal(&self) -> bool {
        self.tower.is_some()
    }

    fn vision_budget(&self) -> Option<VisionBudget> {
        self.tower.as_ref().map(|t| t.vm.budget())
    }

    fn forward_multimodal(
        &mut self,
        chunks: &[MmChunk],
    ) -> Result<Option<(Vec<f32>, usize)>, GenError> {
        if self.tower.is_none() {
            return Ok(None);
        }
        let got = self.prefill_chunks(0, chunks.to_vec());
        got.map(Some).map_err(gen_err)
    }

    fn forward_prefill_multimodal(
        &mut self,
        slot: usize,
        chunks: &[MmChunk],
    ) -> Result<(Vec<f32>, usize), GenError> {
        self.prefill_chunks(slot, chunks.to_vec()).map_err(gen_err)
    }

    /// A picture goes through the tower when the piece with its first row is
    /// up, so a prompt that resumes behind one never runs it.
    fn prefill_begin_multimodal(
        &mut self,
        items: Vec<(usize, Vec<MmChunk>)>,
    ) -> Vec<(usize, MmAdmit)> {
        let mut out = Vec::with_capacity(items.len());
        for (slot, chunks) in items {
            let queued = self
                .read_chunks(chunks)
                .and_then(|(ids, pics)| self.queue_prompt(slot, ids, pics));
            let admit = match queued {
                Ok(_) => MmAdmit::Queued,
                Err(e) => MmAdmit::Failed(gen_err(e)),
            };
            out.push((slot, admit));
        }
        out
    }

    fn prefill_prepare(&mut self, budget: usize) -> Result<(), GenError> {
        self.rematch(budget).map_err(gen_err)
    }

    fn prefill_queue(&self) -> Vec<(usize, usize, usize)> {
        self.queued()
    }

    fn prefill_tick_cap(&self, _decode_rows: usize) -> usize {
        self.scratch.rows
    }

    fn prefill_abort(&mut self, slot: usize) -> bool {
        self.drop_prompt(slot)
    }

    fn forward_mixed(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>, usize)>), GenError> {
        let one = decodes.iter().map(|d| (d.0, 1));
        self.mixed(one, budget, |m, beside| m.tick(decodes, beside))
            .map_err(gen_err)
    }

    /// A finished prompt hands back its logits whatever its plan.
    fn forward_mixed_sampled(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
        plans: &[RowSample],
        _fin_plans: &[(usize, RowSample)],
    ) -> Result<(SampledStep, Vec<(usize, FinishSample, usize)>), GenError> {
        if plans.len() != decodes.len() {
            return Err(GenError::Backend(format!(
                "hy_v4_flash: {} decode rows, {} plans",
                decodes.len(),
                plans.len()
            )));
        }
        let plans: Vec<_> = plans.iter().copied().enumerate().collect();
        let one = decodes.iter().map(|d| (d.0, 1));
        let (step, ends) = self
            .mixed(one, budget, |m, beside| {
                m.tick_sampled(decodes, &plans, beside)
            })
            .map_err(gen_err)?;
        Ok((step, finished(ends)))
    }

    fn spec_capable(&self) -> bool {
        self.draft.is_some()
    }

    fn spec_live_cap(&self) -> usize {
        LIVE
    }

    fn spec_block_width(&self) -> Option<usize> {
        self.draft.as_ref().map(|_| SEATS)
    }

    fn spec_fixed_draft_depth(&self) -> Option<usize> {
        self.draft.as_ref().map(|_| DRAFTS)
    }

    fn spec_batch_draft_budget(&self, _live: usize) -> Option<usize> {
        Some(if self.drafts_now() { DRAFTS } else { 0 })
    }

    fn spec_depth_cap(&self) -> Option<usize> {
        self.draft.as_ref().map(|_| DRAFTS)
    }

    fn spec_draft_per_slot_warm(&self) -> bool {
        true
    }

    fn spec_draft_kv_space(&self) -> bool {
        true
    }

    fn spec_ensure_warm(
        &mut self,
        slot: usize,
        _committed: &[u32],
        want_pos: u32,
    ) -> Result<bool, GenError> {
        // the position of its last row: the slot goes on behind it
        self.warm(slot, want_pos as usize + 1).map_err(gen_err)
    }

    fn spec_draft_batch(
        &mut self,
        pendings: &[(usize, u32)],
        k: usize,
    ) -> Result<Option<Vec<Vec<u32>>>, GenError> {
        if self.draft.is_none() {
            return Ok(None);
        }
        self.draft_round(pendings, k).map(Some).map_err(gen_err)
    }

    fn spec_draft_conf(&self) -> Option<Vec<Vec<f32>>> {
        let ln = |of: &Vec<f32>| of.iter().map(|p| p.ln()).collect();
        let d = self.draft.as_ref()?;
        Some(d.sure.iter().map(ln).collect())
    }

    fn forward_spec_batch(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<u32>>, GenError> {
        let rows = reqs.iter().map(|r| r.2.len()).sum();
        self.forward_spec_batch_plans(reqs, &vec![DevicePlan::Greedy; rows])
    }

    fn forward_spec_batch_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: &[DevicePlan],
    ) -> Result<Option<Vec<u32>>, GenError> {
        if !self.round_fits(reqs, plans) {
            return Ok(None);
        }
        self.verify(reqs, plans, None).map(Some).map_err(gen_err)
    }

    /// The same round after a piece of the prompts that are on their way in.
    #[allow(clippy::type_complexity)]
    fn forward_mixed_spec_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        budget: usize,
        plans: &[DevicePlan],
        _fin_plans: &[(usize, RowSample)],
    ) -> Result<(Option<Vec<u32>>, Vec<(usize, FinishSample, usize)>), GenError> {
        if !self.round_fits(reqs, plans) {
            return Ok((None, Vec::new()));
        }
        let rows = reqs.iter().map(|r| (r.0, r.2.len()));
        match self.mixed(rows, budget, |m, beside| m.verify(reqs, plans, beside)) {
            Ok((picks, ends)) => Ok((Some(picks), finished(ends))),
            // nothing has run: the plain tick needs fewer pages, and says so
            // itself where even those are not to be had
            Err(GpuModelError::PoolExhausted) => Ok((None, Vec::new())),
            Err(e) => Err(gen_err(e)),
        }
    }

    fn mixed_spec_stop_masks(&self) -> bool {
        self.supports_stop_mask()
    }

    fn forward_spec_verify(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<f32>>, GenError> {
        if self.draft.is_none() {
            return Ok(None);
        }
        self.verify_logits(reqs).map(Some).map_err(gen_err)
    }

    fn spec_commit(&mut self, committed: &[u32]) -> Result<(), GenError> {
        self.take(committed).map_err(gen_err)
    }

    fn take_prefill_reused(&mut self, slot: usize) -> usize {
        self.take_reused(slot)
    }

    fn release_inactive_slots(&mut self, occupied: &[bool]) {
        for slot in 0..self.kv.slots {
            if occupied.get(slot).copied().unwrap_or(false) {
                continue;
            }
            self.queue.retain(|q| q.slot != slot);
            if self.kv.len(slot) > 0 {
                self.file(slot, usize::MAX);
                self.kv.reset(slot);
            }
        }
    }

    fn reply_pin(&mut self, slot: usize) {
        // not the drafts the stream may yet turn down: a filed page is shared
        let sure = self.kv.len(slot) - self.kv.guessed[slot];
        self.file(slot, sure);
    }

    fn anchor_at(&mut self, _slot: usize, tokens: &[u32], upto: usize) {
        self.anchor(tokens, upto);
    }
}
