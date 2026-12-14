use super::*;
use paddock_engine::generator::{FinishSample, GenError, Generator, RowSample, SampledStep};
use paddock_engine::sampler::DevicePlan;

/// q4x_sample_rows plan words for one output row. Hole/Host rows are host
/// rows (mode 0). Only greedy and temperature-only categorical run on this
/// device; `supports_host_head`/`supports_device_trunc` stay false, so the
/// scheduler never hands us a truncation or rejection-sampling plan - refuse
/// one loudly rather than return an id nobody computed.
pub(super) fn plan_words(plan: &RowSample) -> std::result::Result<[u32; 4], GenError> {
    Ok(match plan {
        RowSample::Device(DevicePlan::Greedy) => [1, 0, 0, u32::MAX],
        RowSample::Device(DevicePlan::Categorical { inv_t, u }) => {
            [2, inv_t.to_bits(), u.to_bits(), u32::MAX]
        }
        RowSample::Device(other) => {
            return Err(GenError::Backend(format!(
                "Flash Next device sampling cannot execute {other:?}"
            )));
        }
        RowSample::Hole | RowSample::Host => [0, 0, 0, u32::MAX],
    })
}

type MixedOut = (Vec<f32>, Vec<u32>, Vec<(usize, FinishSample, usize)>);

#[cfg(test)]
thread_local! {
    pub(super) static POLICY_FOR_TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    // Arithmetic experiment only. Do not expose a runner bypass for the
    // prefix compatibility guard: qualify the graph before changing it.
    pub(super) static CANONICAL_PREFILL_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Mixed ticks as two passes (see FlashNext::vector_rows).
    pub(super) static SPLIT_MIXED_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

impl Generator for FlashNext {
    fn idle_upkeep(&mut self, quiet: std::time::Duration) {
        // Keep the GPU from parking between requests (device/upkeep.rs).
        self.device.idle_upkeep(quiet);
    }
    fn idle_admission_grace(&self, prompt: &[u32]) -> std::time::Duration {
        // An idle multi-slot server gathers a near-simultaneous text burst
        // into one prompt wave (the service bounds the wait to 2 ms and asks
        // only with nothing in flight and one admission). Without it a lone
        // first arrival commits its own prefill pass, and peers landing a
        // millisecond later wait it out: four concurrent 76-token prompts
        // measured TTFT 0.212 s together, 0.249/0.267 s split (+3% wall).
        // A lone request pays the grace once; resident prefix hits never do.
        if self.slots.len() > 1 && prompt.len() > 32 && !self.prefix.may_hit(prompt) {
            std::time::Duration::from_millis(2)
        } else {
            std::time::Duration::ZERO
        }
    }
    fn reset(&mut self) {
        if self.pipe_active() {
            // settle (and verify) in-flight ticks before any slot goes away
            let _ = self.pipe_drain();
        }
        self.pending.clear();
        self.pictures.encoding.clear();
        self.pictures.ready.clear();
        for i in 0..self.slots.len() {
            self.release(i);
        }
        // Never clear poison: reset/cancel is not recovery from GPU failure.
    }
    fn vocab(&self) -> usize {
        VOCAB
    }
    fn max_context(&self) -> usize {
        self.context
    }
    fn enable_batch(&mut self, max: usize) -> std::result::Result<usize, GenError> {
        self.healthy()?;
        Ok(max.min(self.slots.len()))
    }
    fn weights_mem_bytes(&self) -> Option<u64> {
        Some(self.weight_bytes)
    }
    fn kv_mem_bytes(&self) -> Option<u64> {
        Some(self.cache_bytes)
    }
    fn device_mem_used(&self) -> Option<u64> {
        Some(self.device.allocated_bytes())
    }
    fn pool_free_blocks(&self) -> Option<usize> {
        Some(self.pool.free_blocks())
    }
    fn pool_admission_blocks(&self) -> Option<usize> {
        Some(self.pool.free_blocks() + self.prefix.reclaimable_blocks(&self.pool))
    }
    fn take_prefill_reused(&mut self, slot: usize) -> usize {
        self.slots
            .get_mut(slot)
            .map_or(0, |s| std::mem::take(&mut s.reused))
    }
    fn forward(&mut self, token: u32) -> std::result::Result<Vec<f32>, GenError> {
        if self.pending.iter().any(|p| p.slot == 0) {
            return Err(GenError::Backend("Flash Next slot is prefilling".into()));
        }
        Ok(self.execute(&[(0, token, self.slots[0].length as u32)], &[0])?)
    }
    fn forward_prefill_stream(
        &mut self,
        tokens: &[u32],
    ) -> std::result::Result<Vec<f32>, GenError> {
        Ok(self.prefill(0, tokens)?)
    }
    fn forward_prefill(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> std::result::Result<Vec<f32>, GenError> {
        Ok(self.prefill(slot, tokens)?)
    }
    fn forward_batch(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
    ) -> std::result::Result<Vec<f32>, GenError> {
        self.healthy()?;
        if tokens.len() != positions.len() || tokens.len() > self.slots.len() {
            return Err(GenError::Backend("Flash Next batch shape mismatch".into()));
        }
        let rows = tokens
            .iter()
            .zip(positions)
            .enumerate()
            .filter(|(_, (_, p))| **p != 0)
            .map(|(i, (&t, &p))| (i, t, p))
            .collect::<Vec<_>>();
        if rows
            .iter()
            .any(|r| self.pending.iter().any(|p| p.slot == r.0))
        {
            return Err(GenError::Backend(
                "Flash Next decode overlaps pending prefill".into(),
            ));
        }
        let mut out = vec![0.; tokens.len() * VOCAB];
        if !rows.is_empty() {
            let logits = self.execute(&rows, &(0..rows.len()).collect::<Vec<_>>())?;
            for (i, r) in rows.iter().enumerate() {
                out[r.0 * VOCAB..(r.0 + 1) * VOCAB]
                    .copy_from_slice(&logits[i * VOCAB..(i + 1) * VOCAB]);
            }
        }
        Ok(out)
    }
    fn release_inactive_slots(&mut self, occupied: &[bool]) {
        for i in 0..self.slots.len() {
            if !occupied.get(i).copied().unwrap_or(false)
                && !self.pending.iter().any(|p| p.slot == i)
                && !self.picture_slot(i)
            {
                self.release(i);
            }
        }
    }
    fn supports_chunked_prefill(&self) -> bool {
        true
    }
    // the scheduler's tick pacer reads the FIFO queue from each offset
    fn prefill_queue(&self) -> Vec<(usize, usize, usize)> {
        self.pending
            .iter()
            .map(|p| (p.slot, p.offset, p.tokens.len() - p.offset))
            .collect()
    }
    // the pass chunk less the decode rows sharing it
    fn prefill_tick_cap(&self, decode_rows: usize) -> usize {
        // The wider physical pass is cold-prefill only. A live decoder must
        // not inherit twice the previous maximum work between tokens.
        if decode_rows == 0 {
            self.capacity
        } else {
            self.chunk
        }
        .saturating_sub(decode_rows)
    }
    fn prefill_begin(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
    ) -> std::result::Result<(), GenError> {
        let reused = self.prepare(slot, &tokens)?;
        self.pending.push_back(Pending {
            slot,
            keys: tokens.clone(),
            tokens,
            offset: reused,
        });
        Ok(())
    }
    fn prefill_abort(&mut self, slot: usize) -> bool {
        self.abort_pictures(slot);
        self.pending.retain(|p| p.slot != slot);
        self.release(slot);
        true
    }
    fn vision_budget(&self) -> Option<paddock_engine::generator::VisionBudget> {
        self.vision().map(|v| v.budget)
    }
    fn supports_mm_slots(&self) -> bool {
        self.vision().is_some()
    }
    fn supports_chunked_multimodal(&self) -> bool {
        self.vision().is_some()
    }
    fn forward_multimodal(
        &mut self,
        chunks: &[paddock_engine::service::MmChunk],
    ) -> std::result::Result<Option<(Vec<f32>, usize)>, GenError> {
        self.prefill_pictures(0, chunks).map(Some)
    }
    fn forward_prefill_multimodal(
        &mut self,
        slot: usize,
        chunks: &[paddock_engine::service::MmChunk],
    ) -> std::result::Result<(Vec<f32>, usize), GenError> {
        self.prefill_pictures(slot, chunks)
    }
    fn prefill_begin_multimodal(
        &mut self,
        items: Vec<(usize, Vec<paddock_engine::service::MmChunk>)>,
    ) -> Vec<(usize, paddock_engine::generator::MmAdmit)> {
        self.admit_pictures(items)
    }
    fn encode_step(&mut self) -> Vec<(usize, paddock_engine::generator::MmAdmit)> {
        self.step_pictures()
    }
    fn encoding_pending(&self) -> bool {
        self.pictures_pending()
    }
    fn supports_device_sampling(&self) -> bool {
        true
    }
    fn supports_decode_pipe(&self) -> bool {
        self.pipe_supported()
    }
    fn decode_pipe_begin(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> std::result::Result<(), GenError> {
        self.pipe_begin(tokens, positions, plans)
    }
    fn decode_pipe_next(&mut self, plans: &[RowSample]) -> std::result::Result<Vec<u32>, GenError> {
        self.pipe_next(plans)
    }
    fn decode_pipe_drain(&mut self) -> std::result::Result<Vec<u32>, GenError> {
        self.pipe_drain()
    }
    fn forward_batch_sampled(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> std::result::Result<SampledStep, GenError> {
        self.healthy()?;
        if tokens.len() != positions.len()
            || tokens.len() != plans.len()
            || tokens.len() > self.slots.len()
        {
            return Err(GenError::Backend("Flash Next batch shape mismatch".into()));
        }
        // Same row selection as forward_batch: holes feed (0, 0).
        let live = (0..tokens.len())
            .filter(|&i| positions[i] != 0 && !matches!(plans[i], RowSample::Hole))
            .collect::<Vec<_>>();
        let rows = live
            .iter()
            .map(|&i| (i, tokens[i], positions[i]))
            .collect::<Vec<_>>();
        if rows
            .iter()
            .any(|r| self.pending.iter().any(|p| p.slot == r.0))
        {
            return Err(GenError::Backend(
                "Flash Next decode overlaps pending prefill".into(),
            ));
        }
        let mut step = SampledStep {
            ids: vec![0; tokens.len()],
            host_rows: Vec::new(),
        };
        if rows.is_empty() {
            return Ok(step);
        }
        let words = live
            .iter()
            .map(|&i| plan_words(&plans[i]))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (logits, ids) =
            self.execute_sampled(&rows, &(0..rows.len()).collect::<Vec<_>>(), false, &words)?;
        let mut host = logits.chunks_exact(VOCAB);
        for (j, &i) in live.iter().enumerate() {
            if matches!(words[j][0], 1 | 2) {
                step.ids[i] = ids[j];
            } else {
                let row = host.next().expect("one logits row per host row");
                step.host_rows.push((i, row.to_vec()));
            }
        }
        Ok(step)
    }
    fn forward_mixed_sampled(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
        plans: &[RowSample],
        fin_plans: &[(usize, RowSample)],
    ) -> std::result::Result<(SampledStep, Vec<(usize, FinishSample, usize)>), GenError> {
        if plans.len() != decodes.len() {
            return Err(GenError::Backend(
                "Flash Next mixed plan count mismatch".into(),
            ));
        }
        let (logits, ids, done) =
            self.forward_mixed_core(decodes, budget, Some((plans, fin_plans)))?;
        let mut step = SampledStep {
            ids: vec![0; decodes.len()],
            host_rows: Vec::new(),
        };
        let mut host = logits.chunks_exact(VOCAB);
        for (i, plan) in plans.iter().enumerate() {
            if matches!(plan_words(plan)?[0], 1 | 2) {
                step.ids[i] = ids[i];
            } else {
                let row = host.next().expect("one logits row per host decode row");
                step.host_rows.push((i, row.to_vec()));
            }
        }
        Ok((step, done))
    }
    fn forward_mixed(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
    ) -> std::result::Result<(Vec<f32>, Vec<(usize, Vec<f32>, usize)>), GenError> {
        let (logits, _, done) = self.forward_mixed_core(decodes, budget, None)?;
        let done = done
            .into_iter()
            .map(|(slot, out, n)| match out {
                FinishSample::Logits(v) => (slot, v, n),
                FinishSample::Sampled(_) => unreachable!("unsampled mixed tick"),
            })
            .collect();
        Ok((logits, done))
    }
}

impl FlashNext {
    /// Which rows of a mixed tick keep singleton (vector) arithmetic, when the
    /// tick holds both classes: decode rows and prompt spans below the routed
    /// experts' matrix threshold (logical x active >= 4 x experts, the
    /// election in moe.rs) next to matrix-class prompt spans. One pass over
    /// both takes the mixed routes for all of its rows - matrix experts on the
    /// masked prefetch/direct tiles plus a vector launch over every entry, F32
    /// HC staging, the vector router over every row - so it runs as two
    /// passes instead (execute_split). 4 x 4047-token prompts arriving one
    /// tick apart: 2047 prompt rows + a 1-row tail 766 -> 521 ms. Every row
    /// keeps its own contract either way: only the physical grouping changes,
    /// and slots never span the two passes (a grant has a single class).
    fn vector_rows(&self, rows: &[(usize, u32, u32)], decodes: usize) -> Option<Vec<bool>> {
        #[cfg(test)]
        if !SPLIT_MIXED_FOR_TEST.with(|v| v.get()) {
            return None;
        }
        let g = self.device.qwen_geometry();
        let vector = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                i < decodes
                    || self.slots[r.0].plan.execution_at(r.2 as usize).0 * g.active < g.experts * 4
            })
            .collect::<Vec<_>>();
        (vector.iter().any(|&v| v) && vector.iter().any(|&v| !v)).then_some(vector)
    }

    /// `execute_planned` / `execute_sampled` of a mixed tick as two passes:
    /// the vector rows first, then the matrix rows. Results come back in the
    /// original output order (logits of host rows concatenated, one id per
    /// output row), exactly as one pass would return them.
    fn execute_split(
        &mut self,
        rows: &[(usize, u32, u32)],
        outputs: &[usize],
        words: Option<&[[u32; 4]]>,
        vector: &[bool],
    ) -> std::result::Result<(Vec<f32>, Vec<u32>), GenError> {
        // (group, index in that group's outputs) per output row
        let mut place = Vec::with_capacity(outputs.len());
        let mut parts = Vec::new();
        for class in [true, false] {
            let members = (0..rows.len())
                .filter(|&i| vector[i] == class)
                .collect::<Vec<_>>();
            let sub_rows = members.iter().map(|&i| rows[i]).collect::<Vec<_>>();
            let mut sub_outputs = Vec::new();
            let mut sub_words = Vec::new();
            for (k, &o) in outputs.iter().enumerate() {
                if vector[o] == class {
                    place.push((k, parts.len(), sub_outputs.len()));
                    sub_outputs.push(members.binary_search(&o).expect("output row in its group"));
                    if let Some(words) = words {
                        sub_words.push(words[k]);
                    }
                }
            }
            let result = match words {
                Some(_) => self.execute_sampled(&sub_rows, &sub_outputs, true, &sub_words)?,
                None => (self.execute_planned(&sub_rows, &sub_outputs)?, Vec::new()),
            };
            parts.push(result);
        }
        place.sort_unstable();
        let host = |k: usize| words.is_none_or(|w| !matches!(w[k][0], 1 | 2));
        let mut cursor = [0usize; 2];
        let mut logits = Vec::new();
        let mut ids = Vec::new();
        for &(k, group, j) in &place {
            if host(k) {
                let at = cursor[group];
                logits.extend_from_slice(&parts[group].0[at * VOCAB..(at + 1) * VOCAB]);
                cursor[group] += 1;
            }
            if words.is_some() {
                ids.push(parts[group].1[j]);
            }
        }
        Ok((logits, ids))
    }

    /// One mixed decode+prefill tick. Without plans: every decode row's
    /// logits plus each finisher's logits (the classic contract). With plans:
    /// host decode rows' logits only (decode order), one id per decode row,
    /// and each finisher sampled on device when its fin_plan is a device plan.
    fn forward_mixed_core(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
        sampling: Option<(&[RowSample], &[(usize, RowSample)])>,
    ) -> std::result::Result<MixedOut, GenError> {
        self.healthy()?;
        if decodes.len() > self.slots.len()
            || decodes
                .iter()
                .any(|r| self.pending.iter().any(|p| p.slot == r.0))
        {
            return Err(GenError::Backend(
                "invalid Flash Next mixed decode slots".into(),
            ));
        }
        let mut rows = decodes.to_vec();
        let mut complete = Vec::new();
        let mlx = self.is_mlx();
        #[cfg(test)]
        let policy = POLICY_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let policy = 0;
        let budget = if policy == 2 && !decodes.is_empty() {
            budget.min(crate::schedule::row_cap(decodes.len(), self.chunk) - decodes.len())
        } else {
            budget
        };
        let work = self
            .pending
            .iter()
            .map(|p| {
                // Cap eligible work before apportionment. Otherwise a
                // logical boundary discards most of a grant while a
                // neighbouring prompt could have used the spare rows.
                let mut remaining = if mlx {
                    let plan = &self.slots[p.slot].plan;
                    if decodes.is_empty() && self.groups_prompt_chunks() {
                        let cap = if self.prefix.enabled() {
                            self.capacity.min(plan.until_cut(p.offset))
                        } else {
                            self.capacity
                        };
                        plan.pass_rows(p.offset, cap)
                    } else {
                        plan.at(p.offset).1
                    }
                } else {
                    p.tokens.len() - p.offset
                };
                if self.prefix.enabled() {
                    remaining = remaining.min(self.slots[p.slot].plan.until_cut(p.offset));
                }
                (remaining, p.tokens.len())
            })
            .collect::<Vec<_>>();
        // Pair admission is diagnostic only until full-model arithmetic and
        // serving tails qualify it. Pending order remains FIFO; no completed
        // output is withheld and no request is moved to a hidden queue.
        #[cfg(test)]
        let work = if policy == 3 && decodes.is_empty() {
            work.into_iter()
                .enumerate()
                .map(|(i, (n, total))| (if i < 2 { n } else { 0 }, total))
                .collect::<Vec<_>>()
        } else {
            work
        };
        let advances = crate::schedule::aligned_grants(
            &work,
            budget.min(self.prefill_tick_cap(decodes.len())),
            decodes.is_empty() && (policy == 0 || policy == 3),
        );
        for (p, &n) in self.pending.iter().zip(&advances) {
            for i in p.offset..p.offset + n {
                rows.push((p.slot, p.tokens[i], i as u32));
            }
            if n > 0 && p.offset + n == p.tokens.len() {
                complete.push((p.slot, rows.len() - 1, p.tokens.len()));
            }
        }
        if rows.is_empty() {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let outputs = (0..decodes.len())
            .chain(complete.iter().map(|r| r.1))
            .collect::<Vec<_>>();
        let words = match sampling {
            None => None,
            Some((plans, fin_plans)) => {
                let mut words = plans
                    .iter()
                    .map(plan_words)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                for &(slot, _, _) in &complete {
                    let plan = fin_plans
                        .iter()
                        .find(|f| f.0 == slot)
                        .map_or(&RowSample::Host, |f| &f.1);
                    words.push(plan_words(plan)?);
                }
                Some(words)
            }
        };
        let split = if mlx {
            self.vector_rows(&rows, decodes.len())
        } else {
            None
        };
        let (logits, ids) = match (split, &words) {
            (Some(vector), words) => {
                self.execute_split(&rows, &outputs, words.as_deref(), &vector)?
            }
            (None, Some(words)) => self.execute_sampled(&rows, &outputs, mlx, words)?,
            (None, None) if mlx => (self.execute_planned(&rows, &outputs)?, Vec::new()),
            (None, None) => (self.execute(&rows, &outputs)?, Vec::new()),
        };
        for (p, n) in self.pending.iter_mut().zip(advances) {
            p.offset += n;
        }
        let captures = self
            .pending
            .iter()
            .filter(|p| {
                self.prefix.enabled()
                    && p.offset > 0
                    && p.offset < p.tokens.len()
                    && self.slots[p.slot].plan.cuts().contains(&p.offset)
            })
            .map(|p| (p.slot, p.keys.clone()))
            .collect::<Vec<_>>();
        for (slot, keys) in captures {
            self.capture_prefix(slot, &keys)?;
        }
        self.pending.retain(|p| p.offset < p.tokens.len());
        // Finished prompts' picture rows are in the KV now.
        for &(slot, _, _) in &complete {
            self.drop_pictures(slot);
        }
        let Some(words) = words else {
            let done = complete
                .iter()
                .enumerate()
                .map(|(i, &(slot, _, n))| {
                    let r = decodes.len() + i;
                    (
                        slot,
                        FinishSample::Logits(logits[r * VOCAB..(r + 1) * VOCAB].to_vec()),
                        n,
                    )
                })
                .collect();
            return Ok((logits[..decodes.len() * VOCAB].to_vec(), Vec::new(), done));
        };
        // Host rows' logits arrive concatenated in output order: decode host
        // rows first, then host finishers.
        let host_decodes = words[..decodes.len()]
            .iter()
            .filter(|w| !matches!(w[0], 1 | 2))
            .count();
        let mut finisher_logits = logits[host_decodes * VOCAB..].chunks_exact(VOCAB);
        let done = complete
            .iter()
            .enumerate()
            .map(|(i, &(slot, _, n))| {
                let r = decodes.len() + i;
                let out = if matches!(words[r][0], 1 | 2) {
                    FinishSample::Sampled(ids[r])
                } else {
                    FinishSample::Logits(
                        finisher_logits
                            .next()
                            .expect("one logits row per host finisher")
                            .to_vec(),
                    )
                };
                (slot, out, n)
            })
            .collect();
        Ok((logits[..host_decodes * VOCAB].to_vec(), ids, done))
    }
}

/// (Arithmetic shape, rows before the next boundary). Prompt-only serial
/// execution and arbitrary bounded mixed grants must use the same graph.
#[cfg(test)]
pub(super) fn logical_chunk(tokens: usize, offset: usize, chunk: usize) -> (usize, usize) {
    assert!(tokens > 0 && offset < tokens);
    let body = tokens - 1;
    if offset == body {
        return (1, 1);
    }
    let start = offset / chunk * chunk;
    let length = (body - start).min(chunk);
    #[cfg(test)]
    let logical = if CANONICAL_PREFILL_FOR_TEST.with(|v| v.get()) {
        chunk
    } else {
        length
    };
    #[cfg(not(test))]
    let logical = length;
    (logical, start + length - offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn logical_prompt_chunks_do_not_depend_on_grants() {
        for chunk in [CHUNK, MLX_CHUNK] {
            for tokens in [1, 8, 9, 13, 26, 128, 129, 130, 813, 2048, 4096] {
                for budget in [1, 3, 8, 13, 32, 63, 125, 128] {
                    let mut offset = 0;
                    while offset < tokens {
                        let (logical, remaining) = logical_chunk(tokens, offset, chunk);
                        let n = remaining.min(budget);
                        assert!(n > 0 && logical <= chunk && n <= logical);
                        assert!(offset + n <= tokens);
                        if offset < tokens - 1 {
                            assert!(offset + n < tokens);
                            assert_eq!(logical, (tokens - 1 - offset / chunk * chunk).min(chunk));
                        } else {
                            assert_eq!((logical, n), (1, 1));
                        }
                        offset += n;
                    }
                }
            }
        }
    }
}
