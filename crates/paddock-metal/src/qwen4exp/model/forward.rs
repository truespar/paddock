use super::*;
use crate::device::Completion;

/// Fewest rows for a hazard-tracked concurrent pass (prompt passes).
const TRACKED_ROWS: usize = 64;

#[cfg(test)]
thread_local! {
    pub(super) static CACHE_ONLY_TAIL_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static LAYER_FUSION_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Fewest rows a pass needs for hazard-tracked concurrent encoding.
    pub(super) static TRACKED_ROWS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(TRACKED_ROWS) };
    pub(super) static BF16_RESIDUAL_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static PLE_LOOKAHEAD_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static ADAPTIVE_PLE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn trace_work() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_METAL_WORK_TRACE").is_some())
}

impl FlashNext {
    pub(super) fn execute(
        &mut self,
        rows: &[(usize, u32, u32)],
        outputs: &[usize],
    ) -> Result<Vec<f32>> {
        self.execute_contracts(rows, outputs, None)
    }
    pub(super) fn execute_contracts(
        &mut self,
        rows: &[(usize, u32, u32)],
        outputs: &[usize],
        contracts: Option<&[usize]>,
    ) -> Result<Vec<f32>> {
        objc2::rc::autoreleasepool(|_| {
            self.execute_inner(rows, outputs, contracts, false, None, None)
        })
        .map(|r| r.done().0)
    }
    /// A physical pass may cross logical prompt boundaries. Derive each
    /// projection's original contraction from the immutable token plan, never
    /// from the total number of rows or the scheduler's current grant.
    pub(super) fn execute_planned(
        &mut self,
        rows: &[(usize, u32, u32)],
        outputs: &[usize],
    ) -> Result<Vec<f32>> {
        objc2::rc::autoreleasepool(|_| self.execute_inner(rows, outputs, None, true, None, None))
            .map(|r| r.done().0)
    }
    /// `execute`/`execute_planned` with device sampling: `plans[i]` is output
    /// row i's (mode, inv_t bits, u bits, unused) plan - mode 1 greedy, 2
    /// categorical, anything else a host row. Returns the host rows' logits
    /// (concatenated, output order) and one id per output row (meaningful
    /// only where the plan was a device mode).
    pub(super) fn execute_sampled(
        &mut self,
        rows: &[(usize, u32, u32)],
        outputs: &[usize],
        planned: bool,
        plans: &[[u32; 4]],
    ) -> Result<(Vec<f32>, Vec<u32>)> {
        objc2::rc::autoreleasepool(|_| {
            self.execute_inner(rows, outputs, None, planned, Some(plans), None)
        })
        .map(Step::done)
    }
    /// One decode pipe tick: every row is an output row with a device plan
    /// whose fourth word is the row's slot (the carry index). With
    /// `carried` the rows' input tokens come from the previous tick's picks
    /// on device - the host tokens in `rows` are placeholders. Committed,
    /// never waited on: the pipe verifies status and reads the picks.
    pub(super) fn execute_pipe(
        &mut self,
        rows: &[(usize, u32, u32)],
        plans: &[[u32; 4]],
        carried: bool,
    ) -> Result<Completion> {
        let outputs = (0..rows.len()).collect::<Vec<_>>();
        objc2::rc::autoreleasepool(|_| {
            self.execute_inner(rows, &outputs, None, false, Some(plans), Some(carried))
        })
        .map(|step| match step {
            Step::Submitted(done) => done,
            Step::Done(..) => unreachable!("pipe ticks are only submitted"),
        })
    }
    fn execute_inner(
        &mut self,
        rows: &[(usize, u32, u32)],
        outputs: &[usize],
        contracts: Option<&[usize]>,
        planned: bool,
        plans: Option<&[[u32; 4]]>,
        pipe: Option<bool>,
    ) -> Result<Step> {
        let g = self.device.qwen_geometry();
        // A pipe tick runs while its predecessor is unverified (poisoned
        // until the pipe drains); the pipe owns that check.
        if pipe.is_none() {
            self.healthy()?;
        }
        let carried = pipe == Some(true);
        let n = rows.len();
        if n == 0
            || n > self.capacity
            || outputs.len() > self.slots.len()
            || outputs.iter().any(|&i| i >= n)
            || plans.is_some_and(|p| p.len() != outputs.len())
        {
            return Err(MetalError::Model(
                "invalid Flash Next execution/output rows".into(),
            ));
        }
        // Opt-in prefill diagnostics only. Never log token IDs, prompt text,
        // weights or activations; no per-decode logging or extra GPU barrier.
        let trace_started = (n > self.slots.len() && trace_work()).then(std::time::Instant::now);
        let lengths = self.slots.iter().map(|s| s.length).collect::<Vec<_>>();
        let positions = rows.iter().map(|r| (r.0, r.2 as usize)).collect::<Vec<_>>();
        // All three plans are immutable control data, built once per batch,
        // never once per layer. Validate the entire batch before GPU mutation.
        let pp = ple::Plan::new(
            &rows
                .iter()
                .map(|r| (r.0, r.2 as usize, r.1))
                .collect::<Vec<_>>(),
            &lengths,
            self.capacity,
            self.context,
        )?;
        let dp = deltanet::Plan::new(&positions, &lengths, self.capacity, self.context)?;
        let mut qp = qsa::Plan::new(&positions, &lengths, self.capacity, self.context)?;
        // Rows before a picture prompt's tail turn by explicit (t, h, w).
        if let Some(rope) = self.pass_rope(rows) {
            qp.set_rope(&rope)?;
        }
        let mut projection_rows = Vec::new();
        if self.is_mlx() {
            let mut span_end = 0;
            for (i, row) in rows.iter().enumerate() {
                if i == 0 || rows[i - 1].0 != row.0 || (planned && i == span_end) {
                    let (logical, remaining) = if planned {
                        // Active decoders have consumed their prompt already;
                        // their rows retain singleton arithmetic.
                        self.slots[row.0].plan.execution_at(row.2 as usize)
                    } else {
                        (1, 1)
                    };
                    span_end = i + remaining;
                    projection_rows.push((i, 1, logical));
                } else {
                    projection_rows
                        .last_mut()
                        .expect("the first row started a projection span")
                        .1 += 1;
                }
            }
            if contracts.is_some_and(|v| v.len() != projection_rows.len()) {
                return Err(MetalError::Model(
                    "invalid Flash Next logical chunk count".into(),
                ));
            }
            for (i, span) in projection_rows.iter_mut().enumerate() {
                if !planned {
                    span.2 = contracts.map_or(span.1, |v| v[i]);
                }
                if span.2 < span.1 || span.2 > self.chunk {
                    return Err(MetalError::Model(
                        "invalid Flash Next logical chunk size".into(),
                    ));
                }
            }
        }
        // Fenced compressed-row reads precede GPU mutation. Failed I/O is
        // not a cache miss or a reason to consume stale staging bytes.
        let planned = trace_started.map(|t| t.elapsed());
        #[cfg(test)]
        let ple_started = std::time::Instant::now();
        self.ple_table.stage(&pp, &self.scratch.ple)?;
        let staged = trace_started.map(|t| t.elapsed());
        #[cfg(test)]
        if n > 8 && std::env::var_os("PADDOCK_FLASH_NEXT_PLE_TIMING").is_some() {
            eprintln!(
                "FLASH_PLE_STAGE rows={n} position={} host_ms={:.3}",
                rows[0].2,
                ple_started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let mut next = lengths.clone();
        for r in rows {
            next[r.0] += 1;
        }
        let needed = self
            .slots
            .iter()
            .zip(&next)
            .map(|(s, &len)| {
                len.div_ceil(BLOCK_TOKENS)
                    .saturating_sub(s.table.blocks().len())
            })
            .sum::<usize>();
        if !self.reclaim_prefix_pages(needed) {
            return Err(MetalError::Memory(
                "Flash Next paged KV exhausted before submission".into(),
            ));
        }
        for (slot, &len) in self.slots.iter_mut().zip(&next) {
            if len > 0 {
                slot.table
                    .ensure(len - 1, &mut self.pool)
                    .map_err(|_| MetalError::Memory("Flash Next KV reservation failed".into()))?;
            }
        }
        let mut pages = vec![0; self.pages * self.slots.len()];
        for (i, slot) in self.slots.iter().enumerate() {
            pages[i * self.pages..i * self.pages + slot.table.blocks().len()]
                .copy_from_slice(slot.table.blocks());
        }
        let s = &self.scratch;
        // Previous whole-model work has completed; only bounded host control
        // buffers are written here. Model math and status accumulation stay GPU.
        // Pipe ticks after the first write only the double-buffered set
        // (see Scratch::swap_control): ids/PLE tokens arrive on device, and
        // the status word keeps accumulating until the pipe drains.
        unsafe {
            if !carried {
                s.ids
                    .write_u32(&rows.iter().map(|r| r.1).collect::<Vec<_>>());
                s.bad.write_u32(&[0]);
            }
            s.output_rows
                .write_u32(&outputs.iter().map(|&r| r as u32).collect::<Vec<_>>());
            s.qsa.pages.write_u32(&pages);
            if let Some(plans) = plans {
                s.plans
                    .write_u32(&plans.iter().flatten().copied().collect::<Vec<_>>());
            }
        }
        s.dn.stage(&dp);
        s.qsa.stage(&qp);
        if carried {
            s.ple.stage_positions(&pp);
        } else {
            s.ple.stage(&pp);
        }
        self.poisoned = true;
        // Prompt-sized passes encode concurrently under hazard tracking
        // (MetalDevice::begin_tracked): the same dispatches in the same
        // order, but neighbours with disjoint buffers may overlap - the
        // DeltaNet Z projection beside the latency-bound recurrence (see
        // deltanet.rs). 4047-token chat prompt: 0.885 -> 0.858 s. Decode
        // and short tails stay serial (no gain there: barrier calls cost).
        #[cfg(test)]
        let tracked_rows = TRACKED_ROWS_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let tracked_rows = TRACKED_ROWS;
        let mut cmd = if n >= tracked_rows {
            self.device.begin_tracked()?
        } else {
            self.device.begin()?
        };
        if let Some(workspace) = &self.affine_scratch {
            let independent = projection_rows.iter().all(|r| r.2 == 1);
            cmd = cmd
                .with_projection_workspace(workspace)
                .with_projection_rows(&projection_rows)
                .with_independent_rows(independent);
        }
        macro_rules! trace {
            ($layer:expr, $name:expr, $buffer:expr, $count:expr) => {
                #[cfg(test)]
                if std::env::var("PADDOCK_FLASH_NEXT_MLX_TRACE_POSITION")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    == Some(rows[0].2)
                {
                    cmd = cmd.trace_row(
                        &format!("rows={n} layer={} stage={}", $layer, $name),
                        $buffer,
                        $count,
                    )?;
                }
            };
        }
        if carried {
            let mut p = vec![n as u32];
            p.extend(rows.iter().map(|r| r.0 as u32));
            cmd.dispatch(
                "q4x_pipe_ids",
                &[&s.pipe_ids, &s.ids, &s.ple.tokens],
                &p,
                [n.div_ceil(64), 1, 1],
                64,
            );
        }
        for (slot, (&before, &after)) in lengths.iter().zip(&next).enumerate() {
            if before == 0 && after > 0 {
                s.ple.encode_reset(&cmd, slot);
                for layer in &self.layers {
                    match &layer.mixer {
                        Mixer::Delta(_, cache) => cache.reset(&cmd, slot),
                        Mixer::Qsa(_, cache) => cache.reset(&cmd, slot, self.pages),
                    }
                }
            }
        }
        if self.is_mlx() {
            super::super::affine::gather(&cmd, &self.embedding, &s.ids, &s.x, n);
            // Picture rows take the tower's (BF16-valued) rows before the
            // streams are broadcast, as every value the BF16 residual holds.
            self.splice_pictures(&cmd, rows);
        } else {
            cmd.dispatch(
                "embed",
                &[&self.embedding.buffer, &s.ids, &s.x],
                &[g.width as u32, n as u32, 14, 1f32.to_bits()],
                [(n * g.width).div_ceil(256), 1, 1],
                256,
            );
        }
        // Layer seams: the FFN residual combine also normalizes for the next
        // layer's attention HC (q4b_hc_combine_norm, bit-identical to
        // combine + norm), and one q4x_layer_status replaces the separate
        // routing/selection/finiteness checks. Both only remove launches.
        #[cfg(test)]
        let layer_fusion = LAYER_FUSION_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let layer_fusion = true;
        // Prompt passes whose HC sites all take the BF16 norm route keep the
        // four residual streams in BF16 storage: every value written there is
        // BF16-rounded already (embeddings, combines, the PLE add), and the
        // per-layer combine/norm streams the whole plane both ways (2048
        // rows: 64 MB each way at F32). Rows without logits only - the
        // output HC reads an F32 copy of selected rows.
        #[cfg(test)]
        let bf16_residual = BF16_RESIDUAL_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let bf16_residual = true;
        let bf16_residual = bf16_residual
            && self.is_mlx()
            && layer_fusion
            && outputs.is_empty()
            && self.layers.first().is_some_and(|l| l.hc.bf16_norm(&cmd, n));
        cmd = cmd.with_bf16_residual(bf16_residual);
        cmd.dispatch(
            if bf16_residual {
                "q4x_hc_init_bh"
            } else {
                "q4x_hc_init"
            },
            &[&s.x, &s.h],
            &[g.width as u32, n as u32],
            [(n * g.wide()).div_ceil(256), 1, 1],
            256,
        );
        let mut ahead = Ahead::Raw;
        for (li, layer) in self.layers.iter().enumerate() {
            // GGUF blk.1 is the PLE site. It adds to all four residual streams
            // before the attention HC mixer, not after attention or the FFN.
            if li == 1 {
                debug_assert!(ahead == Ahead::Raw);
                self.ple_table
                    .encode(&s.ple, &cmd, &self.ple_weights, &pp, &s.h);
            }
            layer.hc.encode_ahead(&cmd, &s.h, &s.hc, n, ahead);
            trace!(li, "hc_norm", &s.hc.norm, g.wide());
            trace!(li, "hc_low", &s.hc.low, g.low);
            trace!(li, "hc_gate", &s.hc.gate, g.wide());
            trace!(li, "hc_mix", &s.hc.mixed, g.width);
            // execute's only consumers are the requested logits and carried
            // caches; no draft head consumes s.h. Do not select/compact rows
            // for mixed calls: their original projection contracts stay intact.
            let cache_only = self.is_mlx() && outputs.is_empty() && li + 1 == self.layers.len();
            #[cfg(test)]
            let cache_only = cache_only && CACHE_ONLY_TAIL_FOR_TEST.with(|v| v.get());
            if cache_only && let Mixer::Qsa(w, cache) = &layer.mixer {
                s.qsa.encode_cache(&cmd, w, cache, &qp, &s.hc.mixed, &s.bad);
                continue;
            }
            // Decode: the mixer's output projection commits the attention
            // residual in its epilogue when the FFN's HC site can take a
            // committed residual (q4a_hc_norm_down). Same bits, fewer launches.
            let commit = (layer_fusion && layer.ffn.commit_eligible(&cmd, n)).then(|| {
                super::super::affine::Commit {
                    h: &s.h,
                    gain: &s.hc.inject,
                }
            });
            let committed = match &layer.mixer {
                Mixer::Delta(w, cache) => {
                    s.dn.encode(&cmd, w, cache, &dp, &s.hc.mixed, &s.delta, commit.as_ref())
                }
                Mixer::Qsa(w, cache) => {
                    let committed =
                        s.qsa
                            .encode(&cmd, w, cache, &qp, &s.hc.mixed, &s.delta, commit.as_ref());
                    if !layer_fusion {
                        cmd.dispatch(
                            "q4x_status",
                            &[&s.qsa.counts, &s.bad],
                            &[n as u32, 512, 2],
                            [n.div_ceil(256), 1, 1],
                            256,
                        );
                    }
                    committed
                }
            };
            trace!(li, "mixer", &s.delta, g.width);
            let ffn_ahead = if committed {
                Ahead::Committed
            } else if layer
                .ffn
                .prepare_after_mixer(&cmd, &s.h, &s.delta, &s.hc, n)
            {
                Ahead::Normalized
            } else {
                layer.hc.combine(&cmd, &s.h, &s.delta, &s.hc, n);
                Ahead::Raw
            };
            trace!(li, "attention_out", &s.h, g.wide());
            // PLE edits H between layers 0 and 1, so that seam stays split.
            let next = self
                .layers
                .get(li + 1)
                .filter(|_| layer_fusion && li + 1 != 1)
                .map(|l| &l.hc);
            let qsa = matches!(layer.mixer, Mixer::Qsa(..));
            // A committing fold (q4b_fold_commit) also runs this layer's
            // status checks (q4x_layer_status's).
            let status = layer_fusion.then_some((qsa.then_some(&s.qsa.counts), &s.bad));
            ahead = layer
                .ffn
                .encode_ffn_site(&cmd, &s.h, &s.hc, &s.moe, n, ffn_ahead, next, status)?;
            trace!(li, "ffn_out", &s.h, g.wide());
            // Scratch flags are overwritten by the next layer; accumulate
            // them now, rather than inspecting only layer 47 on the host.
            // With layer fusion the FFN site ran this layer's status checks.
            if layer_fusion {
                continue;
            }
            cmd.dispatch(
                "q4x_status",
                &[&s.moe.invalid, &s.bad],
                &[n as u32, 0, 4],
                [n.div_ceil(256), 1, 1],
                256,
            );
            cmd.dispatch(
                "vis_finite",
                &[&s.h, &s.bad],
                &[(n * g.wide()) as u32],
                [(n * g.wide()).div_ceil(256), 1, 1],
                256,
            );
        }
        if !outputs.is_empty() {
            if self.is_mlx() {
                // Selected rows are independent sequence completions, even
                // when the preceding body was a ragged prefill matrix.
                cmd = cmd.with_independent_rows(true);
            }
            debug_assert!(!cmd.bf16_residual());
            let m = outputs.len();
            cmd.dispatch(
                "q4x_select_rows",
                &[&s.h, &s.output_rows, &s.selected_h],
                &[g.wide() as u32, m as u32],
                [(m * g.wide()).div_ceil(256), 1, 1],
                256,
            );
            self.output_hc.encode(&cmd, &s.selected_h, &s.hc, m);
            if self.is_mlx() {
                // hc.gate and hc.low are dead once the output HC's up/mix ran.
                super::super::affine::project_head(
                    &cmd,
                    &self.head,
                    &s.hc.mixed,
                    &s.logits,
                    m,
                    (&s.hc.gate, &s.hc.low),
                );
            } else {
                crate::projection::project(&cmd, &[(&self.head, &s.logits)], &s.hc.mixed, m);
            }
            cmd.dispatch(
                "vis_finite",
                &[&s.logits, &s.bad],
                &[(m * VOCAB) as u32],
                [(m * VOCAB).div_ceil(256), 1, 1],
                256,
            );
            if plans.is_some_and(|p| p.iter().any(|p| matches!(p[0], 1 | 2))) {
                cmd.dispatch(
                    "q4x_sample_rows",
                    &[&s.logits, &s.plans, &s.sampled, &s.pipe_ids],
                    &[VOCAB as u32, pipe.is_some() as u32],
                    [m, 1, 1],
                    1024,
                );
            }
        }
        if pipe.is_some() {
            let done = cmd.submit()?;
            for (slot, len) in self.slots.iter_mut().zip(next) {
                slot.length = len;
            }
            return Ok(Step::Submitted(done));
        }
        let submitted = trace_started.map(|t| t.elapsed());
        // Only measured slow storage justifies competing with the GPU for
        // memory bandwidth. The read-ahead does not change admission, token
        // history, arithmetic or the live staging buffer.
        let lookahead =
            matches!(&self.ple_table, ple::Table::Paged(table) if table.should_prefetch());
        #[cfg(test)]
        let lookahead = (lookahead && ADAPTIVE_PLE_FOR_TEST.with(|v| v.get()))
            || PLE_LOOKAHEAD_FOR_TEST.with(|v| v.get());
        if lookahead && let ple::Table::Paged(table) = &mut self.ple_table {
            self.last_gpu_seconds = cmd.finish_with_host_work(|gpu_done| {
                let mut ids = Vec::new();
                for pending in &self.pending {
                    let start = next[pending.slot];
                    if start <= pending.offset || start >= pending.tokens.len() {
                        continue;
                    }
                    let count = (start - pending.offset)
                        .min(pending.tokens.len() - start)
                        .min(super::super::ple_paged::LOOKAHEAD_ROWS - ids.len() / 16);
                    if count == 0 {
                        break;
                    }
                    match super::super::ple_paged::prompt_lookahead(&pending.tokens, start, count) {
                        Ok(rows) => ids.extend(rows),
                        Err(_) => return, // demand staging retains authoritative validation
                    }
                }
                // Speculative I/O failure never fails a completed request or
                // admits partial bytes. A needed row is read/validated again
                // by stage(), which propagates its actual error to the caller.
                let _ = table.prefetch(&ids, gpu_done);
            })?;
        } else {
            self.last_gpu_seconds = cmd.finish()?;
        }
        let finished = trace_started.map(|t| t.elapsed());
        let status = unsafe { s.bad.read_u32(1)[0] };
        if status != 0 {
            return Err(MetalError::Device(format!(
                "Flash Next invalid GPU walk (status {status}); state poisoned, reload required"
            )));
        }
        let (logits, ids) = match plans {
            None => (
                unsafe { s.logits.read_f32(0, outputs.len() * VOCAB) },
                Vec::new(),
            ),
            Some(plans) => {
                // Only host rows pay the [vocab] readback; device rows come
                // back as one u32 each.
                let mut logits = Vec::new();
                for (i, plan) in plans.iter().enumerate() {
                    if !matches!(plan[0], 1 | 2) {
                        logits.extend(unsafe { s.logits.read_f32(i * VOCAB, VOCAB) });
                    }
                }
                (logits, unsafe { s.sampled.read_u32(plans.len()) })
            }
        };
        for (slot, len) in self.slots.iter_mut().zip(next) {
            slot.length = len;
        }
        self.poisoned = false;
        if let (Some(started), Some(planned), Some(staged), Some(submitted), Some(finished)) =
            (trace_started, planned, staged, submitted, finished)
        {
            tracing::info!(
                rows = n,
                output_rows = outputs.len(),
                min_position = rows.iter().map(|r| r.2).min().unwrap_or(0),
                max_position = rows.iter().map(|r| r.2).max().unwrap_or(0),
                spans = ?projection_rows,
                planning_ms = planned.as_secs_f64() * 1000.,
                ple_ms = (staged - planned).as_secs_f64() * 1000.,
                encode_ms = (submitted - staged).as_secs_f64() * 1000.,
                submit_wait_ms = (finished - submitted).as_secs_f64() * 1000.,
                gpu_ms = self.last_gpu_seconds * 1000.,
                readout_ms = (started.elapsed() - finished).as_secs_f64() * 1000.,
                "Flash Next prefill execution"
            );
        }
        Ok(Step::Done(logits, ids))
    }
}

/// What an execution hands back: a completed walk's host logits and picks,
/// or (decode pipe) a committed walk whose verification is the pipe's job.
pub(super) enum Step {
    Done(Vec<f32>, Vec<u32>),
    Submitted(Completion),
}
impl Step {
    fn done(self) -> (Vec<f32>, Vec<u32>) {
        match self {
            Step::Done(logits, ids) => (logits, ids),
            Step::Submitted(_) => unreachable!("only pipe ticks are submitted"),
        }
    }
}
