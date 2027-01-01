//! One pass: per-slot row runs through the 40 blocks.
//!
//! A pass is a list of segments - a slot's next rows (a prompt chunk, or one
//! decode row) continuing exactly where the slot stands. Per block: the mixer
//! read (+ the MoE shortcut read from the same pre-mixer streams), the mixer
//! (GDP or sparse MQA), its write, the FFN read, the FFN (dense or latent
//! MoE), its write; then the final read and the head over the wanted rows.
//!
//! The sparse MQA attends every key of a row while its position is under the
//! indexer's top-k (2048): prompt rows in dense causal groups, lone rows over
//! their 0..pos range. Past that the indexer scores every earlier key and the
//! row attends its top 2048.

use paddock_models::mistral5 as m5;

use super::load::HEAD_ROWS;
use super::{FfnKind, GpuMistral5, Mixer, Moe, Scratch, kv};
use crate::gpu::M5Runs;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::qwen4exp::{DensePlane, DenseStage};
use cudarc::driver::CudaSlice;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Logits {
    None,
    Last,
    All,
}

pub(crate) struct Seg<'a> {
    pub slot: usize,
    pub ids: &'a [u32],
    pub want: Logits,
    /// a speculative verify run: every row's GDP / conv state lands in the
    /// stash, the run stays open until the slot is synced (spec.rs)
    pub stash: bool,
    /// the token after the run's last row when already known (a prompt
    /// chunk that is not the prompt's last) - the MTP head warms that row
    /// in the same pass instead of holding it pending
    pub next: Option<u32>,
    /// a prefix checkpoint to capture: the GDP state after row `.0` of the
    /// run into checkpoint `.1` (prefix.rs)
    pub cap: Option<(usize, u32)>,
}

impl<'a> Seg<'a> {
    pub(crate) fn new(slot: usize, ids: &'a [u32], want: Logits) -> Self {
        Self {
            slot,
            ids,
            want,
            stash: false,
            next: None,
            cap: None,
        }
    }
}

/// Where a pass's wanted rows go: their logits to a host callback
/// `(segment, row, logits)`, or their greedy picks (device argmax, lowest id
/// on ties) appended in wanted order.
pub(crate) enum Out<'o> {
    Logits(&'o mut dyn FnMut(usize, usize, &[f32])),
    Picks(&'o mut Vec<u32>),
    /// every wanted row sampled on the device by its plan (wanted order) -
    /// the shared `pd_sample_rows` family: greedy, temperature-categorical,
    /// and the truncation modes (top-k / top-p / min-p) fully in-kernel; a
    /// `Host` plan's row comes back whole
    Sampled(
        &'o [crate::generator::RowSample],
        &'o mut crate::generator::SampledStep,
    ),
}

/// Pack per-row sampling plans into the device param words (the shared
/// `pd_sample_rows` codes: 1 greedy, 2 temperature-categorical, 5 / 6
/// truncation - 5 when top-k fits the 64-wide head the device selects).
pub(crate) fn pack_plans(plans: &[crate::generator::RowSample]) -> (Vec<u32>, Option<Vec<u32>>) {
    use crate::generator::RowSample;
    use crate::sampler::DevicePlan;
    let mut par = vec![0u32; plans.len() * 4];
    let mut tpar = vec![0u32; plans.len() * 4];
    let mut trunc = false;
    for (i, p) in plans.iter().enumerate() {
        match p {
            RowSample::Device(DevicePlan::Greedy) => par[i * 4 + 2] = 1,
            RowSample::Device(DevicePlan::Categorical { inv_t, u }) => {
                par[i * 4] = inv_t.to_bits();
                par[i * 4 + 1] = u.to_bits();
                par[i * 4 + 2] = 2;
            }
            RowSample::Device(DevicePlan::TruncCat {
                inv_t,
                u,
                k,
                top_p,
                min_p,
            }) => {
                par[i * 4] = inv_t.to_bits();
                par[i * 4 + 1] = u.to_bits();
                par[i * 4 + 2] = if (1..=64).contains(k) { 5 } else { 6 };
                tpar[i * 4] = *k;
                tpar[i * 4 + 1] = top_p.to_bits();
                tpar[i * 4 + 2] = min_p.to_bits();
                trunc = true;
            }
            // Hole / Host / the rejection-sampling verify rows: mode 0 (the
            // callers decline the RS plans before a pass)
            _ => {}
        }
    }
    (par, trunc.then_some(tpar))
}

/// One run of a pass at an explicit position (the main passes' runs start at
/// the slot's length, the MTP head's at its own rows).
pub(crate) struct RunSpec<'a> {
    pub slot: usize,
    pub pos0: usize,
    pub ids: &'a [u32],
    pub want: Logits,
    pub stash: bool,
    pub cap: Option<(usize, u32)>,
}

/// Score bytes a block of sparse rows may take.
const SCORE_BUDGET: usize = 256 << 20;

/// The pass's host-side tables.
pub(crate) struct Pass {
    pub(crate) n: usize,
    ids: Vec<u32>,
    row_sp: Vec<u32>,
    pos: Vec<usize>,
    run_of: Vec<u32>,
    run_first: Vec<u32>,
    run_len: Vec<u32>,
    run_slot: Vec<u32>,
    /// dense causal groups (first row << 8 | rows)
    groups: Vec<u32>,
    /// rows under the top-k attending 0..pos alone (mode B, no list)
    singles: Vec<u32>,
    /// rows past the top-k (indexer + mode B over the list)
    sparse: Vec<u32>,
    /// (pass row, segment, row in it) of every wanted row
    pub(crate) wanted: Vec<(usize, usize, usize)>,
    /// per run: its stash row base, u32::MAX for none
    run_stash: Vec<u32>,
    any_stash: bool,
    /// per run: its prefix capture (row << 12 | checkpoint), u32::MAX for none
    run_cap: Vec<u32>,
    any_cap: bool,
}

/// Gates only (`PADDOCK_M5_PROBE` = the highest block to probe): report the
/// first row of a plane holding a non-finite value after each op.
fn probe(
    e: &crate::gpu::GpuExecutor,
    bi: usize,
    what: &str,
    buf: &cudarc::driver::CudaSlice<f32>,
    rows: usize,
    width: usize,
) {
    static UPTO: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let Some(upto) = *UPTO.get_or_init(|| {
        paddock_models::dev_var_os!("PADDOCK_M5_PROBE").and_then(|v| v.to_str()?.parse().ok())
    }) else {
        return;
    };
    if bi > upto {
        return;
    }
    let Ok(h) = e.m5_to_host(buf, rows * width) else {
        return;
    };
    let bad: Vec<usize> = (0..rows)
        .filter(|r| h[r * width..(r + 1) * width].iter().any(|v| !v.is_finite()))
        .collect();
    let amax = h
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |a, v| a.max(v.abs()));
    eprintln!(
        "probe block {bi} {what}: {} bad rows (first {:?}), |max| {amax:.3e}",
        bad.len(),
        bad.first()
    );
}

impl GpuMistral5 {
    fn plan_pass(&mut self, segs: &[Seg<'_>]) -> Result<Pass, GpuModelError> {
        let runs: Vec<RunSpec<'_>> = segs
            .iter()
            .map(|s| RunSpec {
                slot: s.slot,
                pos0: self.kv.lens.get(s.slot).copied().unwrap_or(0),
                ids: s.ids,
                want: s.want,
                stash: s.stash,
                cap: s.cap,
            })
            .collect();
        self.plan_at(&runs)
    }

    /// The pass tables for `runs`, each at its own start position; stashed
    /// runs take consecutive stash rows from 0.
    pub(crate) fn plan_at(&mut self, runs: &[RunSpec<'_>]) -> Result<Pass, GpuModelError> {
        let n: usize = runs.iter().map(|s| s.ids.len()).sum();
        if n == 0 || n > self.scratch.rows {
            return Err(GpuModelError::Config(format!(
                "mistral5: a pass of {n} rows (max {})",
                self.scratch.rows
            )));
        }
        let mut p = Pass {
            n,
            ids: Vec::with_capacity(n),
            row_sp: Vec::with_capacity(n),
            pos: Vec::with_capacity(n),
            run_of: Vec::with_capacity(n),
            run_first: Vec::new(),
            run_len: Vec::new(),
            run_slot: Vec::new(),
            groups: Vec::new(),
            singles: Vec::new(),
            sparse: Vec::new(),
            wanted: Vec::new(),
            run_stash: Vec::new(),
            any_stash: false,
            run_cap: Vec::new(),
            any_cap: false,
        };
        let mut seen = vec![false; self.kv.slots];
        let mut stash_at = 0u32;
        for (si, s) in runs.iter().enumerate() {
            if s.slot >= self.kv.slots || std::mem::replace(&mut seen[s.slot], true) {
                return Err(GpuModelError::Config(format!(
                    "mistral5: slot {} twice or past {} slots",
                    s.slot, self.kv.slots
                )));
            }
            let len = s.ids.len();
            if len == 0 {
                continue;
            }
            let pos0 = s.pos0;
            if pos0 + len > self.max_ctx {
                return Err(GpuModelError::Config(format!(
                    "mistral5: slot {} at {pos0} + {len} rows past the {}-token context",
                    s.slot, self.max_ctx
                )));
            }
            self.ensure_rows(s.slot, pos0 + len)?;
            let run = p.run_first.len() as u32;
            let first = p.ids.len();
            p.run_first.push(first as u32);
            p.run_len.push(len as u32);
            p.run_slot.push(s.slot as u32);
            if s.stash {
                if stash_at as usize + len > self.kv.stash_rows {
                    return Err(GpuModelError::Config(format!(
                        "mistral5: verify rows past the {} stash rows",
                        self.kv.stash_rows
                    )));
                }
                p.run_stash.push(stash_at);
                stash_at += len as u32;
                p.any_stash = true;
            } else {
                p.run_stash.push(u32::MAX);
            }
            match s.cap {
                Some((row, idx)) if row < len => {
                    p.run_cap.push(((row as u32) << 12) | idx);
                    p.any_cap = true;
                }
                _ => p.run_cap.push(u32::MAX),
            }
            for (t, &id) in s.ids.iter().enumerate() {
                let pos = pos0 + t;
                p.ids.push(id);
                p.row_sp.push(((s.slot as u32) << 24) | pos as u32);
                p.pos.push(pos);
                p.run_of.push(((t as u32) << 16) | run);
            }
            match s.want {
                Logits::None => {}
                Logits::Last => p.wanted.push((first + len - 1, si, len - 1)),
                Logits::All => p.wanted.extend((0..len).map(|r| (first + r, si, r))),
            }
            // attention work: under the top-k a run's rows attend densely
            let dense_end = (0..len).take_while(|&t| pos0 + t < m5::IDX_TOPK).count();
            if len == 1 {
                if dense_end == 1 {
                    p.singles.push(first as u32);
                }
            } else {
                let mut t = 0;
                while t < dense_end {
                    let k = (dense_end - t).min(4);
                    p.groups.push((((first + t) as u32) << 8) | k as u32);
                    t += k;
                }
            }
            p.sparse
                .extend((dense_end..len).map(|t| (first + t) as u32));
        }
        if p.run_first.len() > 0xffff {
            return Err(GpuModelError::Config(
                "mistral5: too many runs in a pass".into(),
            ));
        }
        Ok(p)
    }

    pub(crate) fn upload_pass(&mut self, p: &Pass) -> Result<(), GpuModelError> {
        let e = &self.exec;
        let s = &mut self.scratch;
        e.m5_htod_at(&p.ids, &mut s.ids, 0)?;
        e.m5_htod_at(&p.row_sp, &mut s.row_sp, 0)?;
        e.m5_htod_at(&p.run_of, &mut s.run_of, 0)?;
        e.m5_htod_at(&p.run_first, &mut s.run_first, 0)?;
        e.m5_htod_at(&p.run_len, &mut s.run_len, 0)?;
        e.m5_htod_at(&p.run_slot, &mut s.run_slot, 0)?;
        if !p.groups.is_empty() {
            e.m5_htod_at(&p.groups, &mut s.groups, 0)?;
        }
        if !p.singles.is_empty() {
            e.m5_htod_at(&p.singles, &mut s.singles, 0)?;
        }
        if !p.sparse.is_empty() {
            e.m5_htod_at(&p.sparse, &mut s.sparse, 0)?;
        }
        if p.any_stash {
            e.m5_htod_at(&p.run_stash, &mut s.run_stash, 0)?;
        }
        if p.any_cap {
            e.m5_htod_at(&p.run_cap, &mut s.run_cap, 0)?;
        }
        Ok(())
    }

    /// Run `segs` through the model; every wanted row's logits go to
    /// `each(segment, row, logits)`.
    pub(crate) fn forward_segs(
        &mut self,
        segs: &[Seg<'_>],
        each: &mut dyn FnMut(usize, usize, &[f32]),
    ) -> Result<(), GpuModelError> {
        self.forward_segs_out(segs, &mut Out::Logits(each))
    }

    /// [`Self::forward_segs`] with the wanted rows going to `out`. A warm
    /// MTP head then takes the pass's final hiddens (mtp.rs).
    pub(crate) fn forward_segs_out(
        &mut self,
        segs: &[Seg<'_>],
        out: &mut Out<'_>,
    ) -> Result<(), GpuModelError> {
        // a prompt pass takes the Q8_0 planes' prefill rungs (the mmq tile
        // past 64 rows) where a decode tick or a verify keeps the int8 decode
        // class; the MTP head's warm-up over the prompt rides the same pass
        self.stage.prefill = segs.iter().any(|s| !s.stash && s.ids.len() > 1);
        let r = self.forward_segs_pass(segs, out);
        self.stage.prefill = false;
        r
    }

    fn forward_segs_pass(
        &mut self,
        segs: &[Seg<'_>],
        out: &mut Out<'_>,
    ) -> Result<(), GpuModelError> {
        let p = self.plan_pass(segs)?;
        self.upload_pass(&p)?;
        let n = p.n;
        let w = m5::WIDTH;
        let e = self.exec.clone();
        let e = &*e;
        e.m5_embed(
            &self.embed,
            &self.scratch.ids,
            &mut self.scratch.streams,
            n,
            w,
        )?;
        if !self.overlay.is_empty() {
            self.apply_overlay(segs)?;
        }
        for bi in 0..self.blocks.len() {
            self.block(bi, &p)?;
            if let Some(t) = self.trace.as_mut() {
                t.push(e.m5_to_host(&self.scratch.streams, n * 3 * w)?);
            }
        }
        // the final read and the head over the wanted rows
        let s = &mut self.scratch;
        e.m5_wide_read(
            &s.streams,
            (&self.readout.logit, &self.readout.norm, &mut s.xn),
            None,
            n,
            w,
            m5::EPS,
        )?;
        for (ci, chunk) in p.wanted.chunks(HEAD_ROWS).enumerate() {
            let base = ci * HEAD_ROWS;
            for (j, &(row, _, _)) in chunk.iter().enumerate() {
                e.copy_region(&s.xn, row * w, &mut s.head_in, j * w, w)?;
            }
            self.head
                .matmul(e, &s.head_in, &mut s.head_out, chunk.len(), &mut self.stage)?;
            match out {
                Out::Logits(each) => {
                    let host = e.to_host_len(&s.head_out, chunk.len() * m5::VOCAB)?;
                    for (j, &(_, si, r)) in chunk.iter().enumerate() {
                        each(si, r, &host[j * m5::VOCAB..(j + 1) * m5::VOCAB]);
                    }
                }
                Out::Picks(ids) => {
                    e.argmax_rows(&s.head_out, &mut s.picks, chunk.len(), m5::VOCAB)?;
                    ids.extend(e.m5_to_host(&s.picks, chunk.len())?);
                }
                Out::Sampled(plans, step) => {
                    let k = chunk.len();
                    let cp = &plans[base..base + k];
                    let (par, tpar) = pack_plans(cp);
                    e.m5_htod_at(&par, &mut s.d_par, 0)?;
                    e.sample_rows_at(&s.head_out, &s.d_par, 0, &mut s.picks, 0, k, m5::VOCAB)?;
                    if let Some(t) = tpar {
                        e.m5_htod_at(&t, &mut s.d_tpar, 0)?;
                        e.sample_rows_t_at(
                            &s.head_out,
                            &s.d_par,
                            0,
                            &s.d_tpar,
                            0,
                            &mut s.picks,
                            0,
                            k,
                            m5::VOCAB,
                        )?;
                        e.sample_rows_p_at(
                            &s.head_out,
                            &s.d_par,
                            0,
                            &s.d_tpar,
                            0,
                            &mut s.picks,
                            0,
                            k,
                            m5::VOCAB,
                        )?;
                    }
                    step.ids.extend(e.m5_to_host(&s.picks, k)?);
                    for (j, pl) in cp.iter().enumerate() {
                        if matches!(pl, crate::generator::RowSample::Host) {
                            let host = e.to_host_len(&s.head_out, k * m5::VOCAB)?;
                            step.host_rows.push((
                                base + j,
                                host[j * m5::VOCAB..(j + 1) * m5::VOCAB].to_vec(),
                            ));
                        }
                    }
                }
            }
        }
        for sg in segs {
            self.kv.lens[sg.slot] += sg.ids.len();
        }
        self.mtp_after_pass(segs, &p)
    }

    fn block(&mut self, bi: usize, p: &Pass) -> Result<(), GpuModelError> {
        let n = p.n;
        let w = m5::WIDTH;
        let e = self.exec.clone();
        let e = &*e;
        let blk = &self.blocks[bi];
        let s = &mut self.scratch;
        // reads from the pre-mixer streams: the mixer's, and the MoE shortcut's
        let shortcut = blk.ffn.as_ref().and_then(|f| match &f.kind {
            FfnKind::Moe(m) => m.shortcut.as_ref(),
            _ => None,
        });
        e.m5_wide_read(
            &s.streams,
            (&blk.read.logit, &blk.read.norm, &mut s.xn),
            shortcut.map(|r| (&r.logit, &r.norm, &mut s.xs)),
            n,
            w,
            m5::EPS,
        )?;
        probe(e, bi, "mixer read", &s.xn, n, w);
        match &blk.mixer {
            Mixer::Gdp(g) => {
                let ch = m5::GDP_CHANNELS;
                // beta / decay either land after z in the same rows (fused
                // into qkvz) or in their own plane
                let fused = g.bd.is_none();
                let stride = ch + m5::GDP_OUT + if fused { 96 } else { 0 };
                let pf = narrow(e, &self.stage, &s.xn, &mut s.x16, n, w)?;
                mm(
                    e,
                    &g.qkvz,
                    (&s.xn, pf.then_some(&s.x16)),
                    &mut s.proj,
                    n,
                    &mut self.stage,
                    &mut s.ks_part,
                )?;
                if let Some(bd) = &g.bd {
                    mm(
                        e,
                        bd,
                        (&s.xn, pf.then_some(&s.x16)),
                        &mut s.bd,
                        n,
                        &mut self.stage,
                        &mut s.ks_part,
                    )?;
                    probe(e, bi, "gdp bd", &s.bd, n, 96);
                }
                probe(e, bi, "gdp proj", &s.proj, n, stride);
                let runs = M5Runs {
                    run_of: &s.run_of,
                    first: &s.run_first,
                    len: &s.run_len,
                    slot: &s.run_slot,
                    n_runs: p.run_first.len(),
                    max_len: p.run_len.iter().copied().max().unwrap_or(0) as usize,
                    stash: p.any_stash.then_some(&s.run_stash),
                    cap: p.any_cap.then_some(&s.run_cap),
                };
                e.m5_gdp_conv(
                    &s.proj,
                    stride,
                    &g.conv,
                    &mut self.kv.conv[g.at],
                    &runs,
                    &mut s.conv,
                    n,
                    ch,
                    self.kv.conv_stash.get_mut(g.at),
                    self.prefix.as_mut().map(|px| &mut px.ck.1[g.at]),
                )?;
                probe(e, bi, "gdp conv", &s.conv, n, ch);
                let bd_at = ch + m5::GDP_OUT;
                let pr = if fused {
                    (
                        &s.proj,
                        stride,
                        bd_at,
                        bd_at + m5::GDP_HEADS * m5::GDP_UPDATES,
                    )
                } else {
                    (&s.bd, 96, 0, m5::GDP_HEADS * m5::GDP_UPDATES)
                };
                e.m5_gdp_prep(
                    &mut s.conv,
                    pr,
                    (&g.a, g.a_direct),
                    &g.dt_bias,
                    &mut s.beta,
                    &mut s.g,
                    n,
                    ch,
                )?;
                probe(e, bi, "gdp prep", &s.conv, n, ch);
                probe(e, bi, "gdp beta", &s.beta, n, 72);
                probe(e, bi, "gdp g", &s.g, n, 24);
                e.m5_gdp_recur(
                    &s.conv,
                    ch,
                    &s.beta,
                    &s.g,
                    &mut self.kv.gdp[g.at],
                    &runs,
                    &mut s.o,
                    self.kv.gdp_stash.get_mut(g.at),
                    self.prefix.as_mut().map(|px| &mut px.ck.0[g.at]),
                )?;
                probe(e, bi, "gdp o", &s.o, n, m5::GDP_OUT);
                e.m5_gdp_gnorm(&s.o, (&s.proj, stride, ch), &g.o_norm, &mut s.y, n, m5::EPS)?;
                probe(e, bi, "gdp y", &s.y, n, m5::GDP_OUT);
                let pf = narrow(e, &self.stage, &s.y, &mut s.x16, n, m5::GDP_OUT)?;
                mm(
                    e,
                    &g.wo,
                    (&s.y, pf.then_some(&s.x16)),
                    &mut s.upd,
                    n,
                    &mut self.stage,
                    &mut s.ks_part,
                )?;
                probe(e, bi, "gdp out", &s.upd, n, w);
            }
            Mixer::Mqa(q) => mqa_mixer(e, q, s, &mut self.kv, &mut self.stage, p, bi)?,
        }
        e.m5_wide_write(
            &mut s.streams,
            &s.upd,
            None,
            &blk.write.write,
            &blk.write.retention,
            n,
            w,
            m5::MAX_FORGET,
        )?;
        let Some(ffn) = &blk.ffn else {
            return Ok(());
        };
        e.m5_wide_read(
            &s.streams,
            (&ffn.read.logit, &ffn.read.norm, &mut s.xf),
            None,
            n,
            w,
            m5::EPS,
        )?;
        probe(e, bi, "ffn read", &s.xf, n, w);
        match &ffn.kind {
            FfnKind::Dense(d) => {
                let (w1, w2) = &**d;
                mm(
                    e,
                    w1,
                    (&s.xf, None),
                    &mut s.ff,
                    n,
                    &mut self.stage,
                    &mut s.ks_part,
                )?;
                probe(e, bi, "ffn w1", &s.ff, n, m5::DENSE_FF);
                e.m5_act_inplace(&mut s.ff, n * m5::DENSE_FF, m5::CLAMP, false)?;
                mm(
                    e,
                    w2,
                    (&s.ff, None),
                    &mut s.upd,
                    n,
                    &mut self.stage,
                    &mut s.ks_part,
                )?;
                probe(e, bi, "ffn w2", &s.upd, n, w);
            }
            FfnKind::Moe(m) => moe_ffn(e, m, s, &mut self.stage, n, self.moe_tc)?,
        }
        let extra = matches!(ffn.kind, FfnKind::Moe(_)).then_some(&s.upd2);
        e.m5_wide_write(
            &mut s.streams,
            &s.upd,
            extra,
            &ffn.write.write,
            &ffn.write.retention,
            n,
            w,
            m5::MAX_FORGET,
        )?;
        Ok(())
    }
}

/// The sparse MQA mixer over the pass's rows: q|k|v, the paged fp8 K / V and
/// indexer-key stores, the indexer + top-k for rows past the top-k, the
/// attention (dense groups, lone rows, sparse rows) and wo into `s.upd`.
/// Reads the mixer read in `s.xn`. Shared by the trunk's 8 MQA layers and
/// the MTP head's.
pub(crate) fn mqa_mixer(
    e: &crate::gpu::GpuExecutor,
    q: &super::Mqa,
    s: &mut Scratch,
    kv: &mut kv::Kv,
    stage: &mut DenseStage,
    p: &Pass,
    bi: usize,
) -> Result<(), GpuModelError> {
    let w = m5::WIDTH;
    let n = p.n;
    let hd = m5::HEADS * m5::HEAD_DIM;
    let stride = hd + 2 * m5::HEAD_DIM;
    let bps = kv.blocks_per_slot;
    mm(
        e,
        &q.qkv,
        (&s.xn, None),
        &mut s.proj,
        n,
        stage,
        &mut s.ks_part,
    )?;
    e.m5_kv_store(
        &s.proj,
        stride,
        hd,
        hd + m5::HEAD_DIM,
        &s.row_sp,
        &kv.bt,
        bps,
        (&mut kv.kv[q.at], 0),
        n,
    )?;
    let pf = narrow(e, stage, &s.xn, &mut s.x16, n, w)?;
    mm(
        e,
        &q.idx_wk,
        (&s.xn, pf.then_some(&s.x16)),
        &mut s.ik,
        n,
        stage,
        &mut s.ks_part,
    )?;
    e.m5_layernorm(
        &s.ik,
        &q.idx_k_norm.0,
        &q.idx_k_norm.1,
        &mut s.ikn,
        n,
        m5::IDX_DIM,
        m5::IDX_EPS,
    )?;
    e.m5_idx_store(
        &s.ikn,
        &s.row_sp,
        &kv.bt,
        bps,
        (&mut kv.idx_codes[q.at], 0),
        (&mut kv.idx_scales[q.at], 0),
        n,
    )?;
    if !p.sparse.is_empty() {
        e.m5_layernorm(
            &s.xn,
            &q.idx_q_norm.0,
            &q.idx_q_norm.1,
            &mut s.qn,
            n,
            w,
            m5::IDX_EPS,
        )?;
        mm(
            e,
            &q.idx_wq,
            (&s.qn, None),
            &mut s.iq,
            n,
            stage,
            &mut s.ks_part,
        )?;
        // x16 still holds the narrowed mixer read (the k path's)
        mm(
            e,
            &q.idx_wproj,
            (&s.xn, pf.then_some(&s.x16)),
            &mut s.iw,
            n,
            stage,
            &mut s.ks_part,
        )?;
        let wscale = 1.0 / ((m5::IDX_HEADS * m5::IDX_DIM) as f32).sqrt();
        e.m5_idx_query(
            &s.iq,
            (&s.iw, m5::IDX_HEADS, 0),
            &mut s.q8,
            &mut s.wq,
            n,
            wscale,
        )?;
        sparse_topk(self_kv_parts(kv, q.at), e, s, p, bps)?;
    }
    let scale = 1.0 / (m5::HEAD_DIM as f32).sqrt();
    if !p.groups.is_empty() {
        e.m5_mqa(
            (&s.proj, stride),
            (&s.groups, p.groups.len()),
            (&s.sparse, 0),
            &s.row_sp,
            None,
            (&kv.bt, bps),
            (&kv.kv[q.at], 0),
            &mut s.att,
            scale,
            None,
        )?;
    }
    if !p.singles.is_empty() {
        e.m5_mqa(
            (&s.proj, stride),
            (&s.groups, 0),
            (&s.singles, p.singles.len()),
            &s.row_sp,
            None,
            (&kv.bt, bps),
            (&kv.kv[q.at], 0),
            &mut s.att,
            scale,
            Some(&mut s.mqa_part),
        )?;
    }
    if !p.sparse.is_empty() {
        e.m5_mqa(
            (&s.proj, stride),
            (&s.groups, 0),
            (&s.sparse, p.sparse.len()),
            &s.row_sp,
            Some((&s.topk, m5::IDX_TOPK, &s.count)),
            (&kv.bt, bps),
            (&kv.kv[q.at], 0),
            &mut s.att,
            scale,
            Some(&mut s.mqa_part),
        )?;
    }
    probe(e, bi, "mqa att", &s.att, n, m5::HEADS * m5::HEAD_DIM);
    mm(
        e,
        &q.wo,
        (&s.att, None),
        &mut s.upd,
        n,
        stage,
        &mut s.ks_part,
    )?;
    probe(e, bi, "mqa out", &s.upd, n, w);
    Ok(())
}

/// Narrow `n` rows of `x` (`k` wide) to bf16 into `x16` when the pass is wide
/// enough for the prefill pair (slot 756); whether it did. The rows are bf16
/// numbers already (every bf16 plane reads a read, a norm or the gated
/// output, all landed in bf16), and the plain tile narrows them the same way
/// in its main loop - so the pair is bit-identical to the tile it replaces.
fn narrow(
    e: &crate::gpu::GpuExecutor,
    stage: &DenseStage,
    x: &CudaSlice<f32>,
    x16: &mut CudaSlice<half::bf16>,
    n: usize,
    k: usize,
) -> Result<bool, GpuModelError> {
    let on = n >= 128 && !stage.row_exact && e.has_bf16_gemm_pf();
    if on {
        e.convert_f32_bf16(x, x16, n * k)?;
    }
    Ok(on)
}

/// `y = W x` over `n` rows: a bf16 plane the prefill pair elects runs it over
/// the narrowed rows, everything else its own class's ladder.
///
/// MXFP8 planes at 2..=16 rows (decode ticks of a batch, a spec round's
/// verify) take the block-scale tensor cores over e4m3 activations (per-32
/// E8M0, the release's own activation class): the K-split MMA where its
/// partials fit `part`, the TMA tile otherwise (the draft head). The batched
/// GEMV re-read every activation row from L2 for every output row - 82 GB/s
/// at 8 rows, against the 1-row GEMV's 220.
/// One-row MXFP8 calls quantize their activations too (the release's class:
/// W8A8, `qdynamic_act` e4m3 per 32 - what the prefill and verify rows
/// already did; the f32-activation GEMV made a decode tick another numerical
/// class). Measured -4% on a plain c1 tick (the quantize launch a plane); the
/// dev switch `PADDOCK_M5_A16_ROW1` keeps the GEMV for A/B. A fused
/// quantizing GEMV is the follow-up.
fn a8_row1() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_M5_A16_ROW1").is_none())
}

pub(crate) fn mm(
    e: &crate::gpu::GpuExecutor,
    plane: &DensePlane,
    x: (&CudaSlice<f32>, Option<&CudaSlice<half::bf16>>),
    y: &mut CudaSlice<f32>,
    n: usize,
    stage: &mut DenseStage,
    part: &mut CudaSlice<f32>,
) -> Result<(), GpuModelError> {
    if let (DensePlane::Bf16(w), Some(x16)) = (plane, x.1)
        && e.bf16_pf_elect(w.dims[1], n)
    {
        return Ok(e.bf16_gemm_pf(w, None, x16, y, n)?);
    }
    if let DensePlane::Mxf8 {
        plane: mx,
        in_dim,
        out_dim,
    } = plane
        && (n >= 2 || a8_row1())
        && n <= 16
        && !stage.row_exact
        && e.has_f8_gemm_mma_ks()
    {
        e.quantize_e4m3(x.0, &mut stage.xq8, &mut stage.xs8, n * in_dim)?;
        if 8 * out_dim * n <= part.len() {
            e.f8_gemm_mma_ks(mx, &stage.xq8, &stage.xs8, part, y, *in_dim, *out_dim, n)?;
        } else {
            e.f8_gemm_w8(mx, 0, &stage.xq8, &stage.xs8, y, *in_dim, *out_dim, n)?;
        }
        return Ok(());
    }
    Ok(plane.matmul(e, x.0, y, n, stage)?)
}

/// A latent MoE FFN over the pass's `n` rows: the router and the latent
/// down projection read the shortcut, the routed experts run grouped by
/// expert (block-scale tensor cores, or the CUDA-core arms for A/B), the
/// weighted sum's RMSNorm and up projection land in `upd`; the shared expert
/// reads the FFN read and lands in `upd2`.
pub(crate) fn moe_ffn(
    e: &crate::gpu::GpuExecutor,
    m: &Moe,
    s: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    tc: bool,
) -> Result<(), GpuModelError> {
    let pairs = n * m5::TOP_K;
    let pf = narrow(e, stage, &s.xs, &mut s.x16, n, m5::WIDTH)?;
    mm(
        e,
        &m.gate,
        (&s.xs, pf.then_some(&s.x16)),
        &mut s.logits,
        n,
        stage,
        &mut s.ks_part,
    )?;
    // a small pass plans its routing in one block (slot 1155); a prompt pass
    // routes, groups and tiles in three launches
    let planned = e.m5_moe_plan(
        &s.logits,
        &m.bias,
        &mut s.eids,
        &mut s.ewts,
        n,
        m5::EXPERTS,
        m5::TOP_K,
        m5::ROUTED_SCALE,
        (&mut s.off, &mut s.list, &mut s.active, &mut s.n_active),
        (&mut s.tiles, &mut s.n_tiles),
    )?;
    if !planned {
        e.m5_route(
            &s.logits,
            &m.bias,
            &mut s.eids,
            &mut s.ewts,
            n,
            m5::EXPERTS,
            m5::TOP_K,
            m5::ROUTED_SCALE,
        )?;
    }
    mm(
        e,
        &m.down,
        (&s.xs, pf.then_some(&s.x16)),
        &mut s.lat,
        n,
        stage,
        &mut s.ks_part,
    )?;
    if !planned {
        e.m5_moe_sort(
            &s.eids,
            pairs,
            m5::EXPERTS,
            &mut s.off,
            &mut s.list,
            &mut s.active,
            &mut s.n_active,
        )?;
    }
    let ex = &m.experts;
    if tc {
        e.m5_mxf8_quant(&s.lat, &mut s.lat8, &mut s.lat8s, n * m5::LATENT)?;
        if !planned {
            e.m5_moe_tiles(&s.off, &s.active, &s.n_active, &mut s.tiles, &mut s.n_tiles)?;
        }
        let max_tiles = (pairs.div_ceil(64) + pairs.min(m5::EXPERTS)).min(s.tiles.len());
        let sort = (&s.list, &s.off, &s.tiles, &s.n_tiles);
        e.m5_moe_tc(
            true,
            (&ex.w1, &ex.s1),
            (&s.lat8, &s.lat8s),
            sort,
            max_tiles,
            (&mut s.hq, &mut s.hs),
            &mut s.ey,
            m5::TOP_K,
            m5::CLAMP,
        )?;
        // w2 reads the codes w1 landed; its own code planes go unused
        let sort = (&s.list, &s.off, &s.tiles, &s.n_tiles);
        e.m5_moe_tc(
            false,
            (&ex.w2, &ex.s2),
            (&s.hq, &s.hs),
            sort,
            max_tiles,
            (&mut s.lat8, &mut s.lat8s),
            &mut s.ey,
            m5::TOP_K,
            m5::CLAMP,
        )?;
    } else {
        // the CUDA-core arms: MXFP8 values dequantized in f32 planes
        if s.h.as_ref().is_none_or(|h| h.len() < pairs * m5::EXPERT_FF) {
            s.h = Some(e.alloc(s.rows * m5::TOP_K * m5::EXPERT_FF)?);
        }
        let h = s.h.as_mut().expect("allocated above");
        e.m5_mxf8_rows(&mut s.lat, n * m5::LATENT)?;
        let max_active = pairs.min(m5::EXPERTS);
        let sort = (&s.list, &s.off, &s.active, &s.n_active);
        e.m5_moe_up(
            &s.lat,
            sort,
            max_active,
            (&ex.w1, &ex.s1),
            h,
            m5::TOP_K,
            m5::CLAMP,
        )?;
        e.m5_mxf8_rows(h, pairs * m5::EXPERT_FF)?;
        let sort = (&s.list, &s.off, &s.active, &s.n_active);
        e.m5_moe_down(h, sort, max_active, (&ex.w2, &ex.s2), &mut s.ey)?;
    }
    e.m5_moe_combine(&s.ey, &s.ewts, &mut s.lat_out, n, m5::TOP_K, m5::LATENT)?;
    e.m5_rmsnorm(
        &s.lat_out,
        &m.routed_norm,
        &mut s.lat_n,
        n,
        m5::LATENT,
        m5::EPS,
    )?;
    let pf = narrow(e, stage, &s.lat_n, &mut s.x16, n, m5::LATENT)?;
    mm(
        e,
        &m.up,
        (&s.lat_n, pf.then_some(&s.x16)),
        &mut s.upd,
        n,
        stage,
        &mut s.ks_part,
    )?;
    if let Some((w1, w2)) = &m.shared {
        mm(e, w1, (&s.xf, None), &mut s.ff, n, stage, &mut s.ks_part)?;
        e.m5_act_inplace(&mut s.ff, n * m5::EXPERT_FF, m5::CLAMP, false)?;
        mm(e, w2, (&s.ff, None), &mut s.upd2, n, stage, &mut s.ks_part)?;
    }
    Ok(())
}

/// The MQA layer's indexer key store.
struct IdxParts<'a> {
    codes: &'a cudarc::driver::CudaSlice<u8>,
    scales: &'a cudarc::driver::CudaSlice<f32>,
    bt: &'a cudarc::driver::CudaSlice<u32>,
}

fn self_kv_parts(kv: &kv::Kv, at: usize) -> IdxParts<'_> {
    IdxParts {
        codes: &kv.idx_codes[at],
        scales: &kv.idx_scales[at],
        bt: &kv.bt,
    }
}

/// Indexer scores + top-k for the pass's rows past the top-k, in blocks of
/// rows whose score plane fits the budget.
fn sparse_topk(
    ix: IdxParts<'_>,
    e: &crate::gpu::GpuExecutor,
    s: &mut super::Scratch,
    p: &Pass,
    bps: usize,
) -> Result<(), GpuModelError> {
    let lmax = p
        .sparse
        .iter()
        .map(|&r| p.pos[r as usize] + 1)
        .max()
        .unwrap_or(0);
    let per = (SCORE_BUDGET / (lmax * 4)).clamp(8, 256);
    let want = per * lmax;
    if s.scores.as_ref().is_none_or(|sc| sc.len() < want) {
        s.scores = Some(e.alloc(want)?);
    }
    for block in p.sparse.chunks(per) {
        // groups of consecutive rows of one slot, at most 8 a group; score
        // rows land in block order
        let mut groups = Vec::new();
        let mut gout = Vec::new();
        let mut i = 0;
        while i < block.len() {
            let r0 = block[i] as usize;
            let slot = p.row_sp[r0] >> 24;
            let mut k = 1;
            while i + k < block.len()
                && k < 8
                && block[i + k] as usize == r0 + k
                && p.row_sp[r0 + k] >> 24 == slot
            {
                k += 1;
            }
            groups.push(((r0 as u32) << 8) | k as u32);
            gout.push(i as u32);
            i += k;
        }
        e.m5_htod_at(&groups, &mut s.sgroups, 0)?;
        e.m5_htod_at(&gout, &mut s.gout, 0)?;
        e.m5_htod_at(block, &mut s.head_rows, 0)?;
        let sc = s.scores.as_mut().expect("allocated above");
        e.m5_idx_scores(
            &s.q8,
            &s.wq,
            &s.row_sp,
            ix.bt,
            bps,
            (ix.codes, 0),
            (ix.scales, 0),
            sc,
            lmax,
            (&s.sgroups, &s.gout),
            groups.len(),
        )?;
        e.m5_topk(
            sc,
            lmax,
            &s.row_sp,
            &s.head_rows,
            &mut s.topk,
            &mut s.count,
            block.len(),
            m5::IDX_TOPK,
        )?;
    }
    Ok(())
}
