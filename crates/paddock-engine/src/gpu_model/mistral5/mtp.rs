//! The MTP head's passes: warming its rows behind the trunk, and the draft
//! chain of a spec round (bookkeeping in spec.rs).
//!
//! One MTP pass is a list of per-slot runs at the head's own positions (a
//! row a trunk position): `x = mtp_linear([rmsnorm(embed(next token)) |
//! rmsnorm(trunk hidden)])`, the MQA layer over the plain residual (its rows
//! at KV layer 8, on the trunk's block table), the latent MoE (router and
//! latent reading the pre-attention x, the shared expert the FFN norm),
//! `mtp_norm`. The run's hiddens are
//! staged in `scratch.mh` by the caller; the normed outputs land in
//! `scratch.mout` - the next depth's hiddens, and what the trunk's head
//! scores for a draft.

use paddock_models::mistral5 as m5;

use super::forward::{Logits, Pass, RunSpec, Seg, mm, moe_ffn, mqa_mixer};
use super::spec::{PH_MAX, VRun};
use super::{GpuMistral5, Mtp};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::qwen4exp::DensePlane;

/// One run of an MTP pass.
pub(crate) struct MtpRun {
    pub slot: usize,
    pub pos0: usize,
    pub toks: Vec<u32>,
}

impl GpuMistral5 {
    /// The MTP pass over `runs`, their hiddens staged in `scratch.mh` in run
    /// order; outputs in `scratch.mout`.
    fn mtp_pass(&mut self, runs: &[MtpRun]) -> Result<(), GpuModelError> {
        let specs: Vec<RunSpec<'_>> = runs
            .iter()
            .map(|r| RunSpec {
                slot: r.slot,
                pos0: r.pos0,
                ids: &r.toks,
                want: Logits::None,
                stash: false,
                cap: None,
            })
            .collect();
        let p: Pass = self.plan_at(&specs)?;
        self.upload_pass(&p)?;
        let n = p.n;
        let w = m5::WIDTH;
        let e = self.exec.clone();
        let e = &*e;
        let Self {
            mtp,
            scratch: s,
            kv,
            stage,
            embed,
            moe_tc,
            ..
        } = self;
        let mtp: &Mtp = mtp
            .as_deref()
            .ok_or_else(|| GpuModelError::Unsupported("mistral5: no MTP head".into()))?;
        e.m5_mtp_in(
            embed,
            &s.ids,
            &s.mh,
            &mtp.norm_e,
            &mtp.norm_h,
            &mut s.mx6,
            n,
            m5::EPS,
        )?;
        mm(
            e,
            &mtp.linear,
            (&s.mx6, None),
            &mut s.mx,
            n,
            stage,
            &mut s.ks_part,
        )?;
        // every consumer of x rounds it to bf16 (the reference's x dtype)
        e.m5_rmsnorm(&s.mx, &mtp.attn_norm, &mut s.xn, n, w, m5::EPS)?;
        mqa_mixer(e, &mtp.mqa, s, kv, stage, &p, usize::MAX)?;
        e.m5_add3(&s.mx, Some(&s.upd), None, &mut s.mres, n * w)?;
        e.m5_rmsnorm(&s.mres, &mtp.ffn_norm, &mut s.xf, n, w, m5::EPS)?;
        e.m5_rmsnorm(&s.mx, &mtp.shortcut_norm, &mut s.xs, n, w, m5::EPS)?;
        moe_ffn(e, &mtp.moe, s, stage, n, *moe_tc)?;
        // mtp_norm(bf16((routed + shared) + res))
        e.m5_add3(&s.upd, Some(&s.upd2), Some(&s.mres), &mut s.mx, n * w)?;
        e.m5_rmsnorm(&s.mx, &mtp.out_norm, &mut s.mout, n, w, m5::EPS)?;
        Ok(())
    }

    /// After a trunk pass (the final hiddens in `scratch.xn`): warm the MTP
    /// rows of every warm slot whose next token is now known, hold the rest
    /// pending; a verify run's rows wait whole for the slot's sync.
    pub(crate) fn mtp_after_pass(
        &mut self,
        segs: &[Seg<'_>],
        p: &Pass,
    ) -> Result<(), GpuModelError> {
        if self.mtp.is_none() || !self.spec.armed {
            return Ok(());
        }
        let w = m5::WIDTH;
        let e = self.exec.clone();
        let e = &*e;
        let mut runs = Vec::new();
        // (slot, pass row) of each row whose hidden turns pending
        let mut hold = Vec::new();
        let mut first = 0;
        let mut stash_at = 0;
        let mut mh = 0;
        for sg in segs {
            let len = sg.ids.len();
            let row0 = first;
            first += len;
            let stash = stash_at;
            if sg.stash {
                stash_at += len;
            }
            if len == 0 {
                continue;
            }
            let hint = self.spec.hint;
            let st = &mut self.spec.slots[sg.slot];
            if !st.warm {
                continue;
            }
            if !hint {
                // the scheduler stopped warming: the head falls behind for good
                st.warm = false;
                continue;
            }
            let lens = self.kv.lens[sg.slot];
            let phid = self.spec.phid.as_ref().expect("armed");
            let pbase = sg.slot * PH_MAX * w;
            if sg.stash {
                // a verify run: its hiddens follow the pending ones until sync
                if st.pend + len > PH_MAX {
                    st.warm = false;
                    continue;
                }
                let phid = self.spec.phid.as_mut().expect("armed");
                e.copy_region(
                    &self.scratch.xn,
                    row0 * w,
                    phid,
                    pbase + st.pend * w,
                    len * w,
                )?;
                st.run = Some(VRun {
                    pos0: lens - len,
                    len,
                    pend0: st.pend,
                    stash,
                    toks: sg.ids.to_vec(),
                });
                continue;
            }
            // pending rows + this run's rows, every one with a known next token
            let pend = st.pend;
            let warm_rows = len - usize::from(sg.next.is_none());
            let mut toks = std::mem::take(&mut st.ptok);
            if pend > 0 {
                toks.push(sg.ids[0]);
            }
            toks.extend_from_slice(&sg.ids[1..]);
            if let Some(nx) = sg.next {
                toks.push(nx);
            }
            let count = pend + warm_rows;
            if count > 0 {
                e.copy_region(phid, pbase, &mut self.scratch.mh, mh * w, pend * w)?;
                e.copy_region(
                    &self.scratch.xn,
                    row0 * w,
                    &mut self.scratch.mh,
                    (mh + pend) * w,
                    warm_rows * w,
                )?;
                runs.push(MtpRun {
                    slot: sg.slot,
                    pos0: lens - len - pend,
                    toks,
                });
                mh += count;
            }
            if sg.next.is_none() {
                hold.push((sg.slot, row0 + len - 1));
            }
            let st = &mut self.spec.slots[sg.slot];
            st.pend = usize::from(sg.next.is_none());
        }
        // the held hiddens replace the pending ones (read into mh above)
        for &(slot, row) in &hold {
            let phid = self.spec.phid.as_mut().expect("armed");
            e.copy_region(&self.scratch.xn, row * w, phid, slot * PH_MAX * w, w)?;
        }
        let _ = p;
        if !runs.is_empty() {
            self.mtp_pass(&runs)?;
        }
        Ok(())
    }

    /// Score `rows` hiddens staged in `scratch.head_in` with the draft head
    /// over its vocab prefix (`Spec::draft_vocab`): the GGUF lane's NVFP4
    /// copy, the release's own bf16 head; their greedy picks and log p(top1).
    fn draft_picks(&mut self, rows: usize) -> Result<(Vec<u32>, Vec<f32>), GpuModelError> {
        let e = self.exec.clone();
        let e = &*e;
        let dv = self.spec.draft_vocab;
        let s = &mut self.scratch;
        let n = match (&self.head, self.mtp.as_deref()) {
            // the NVFP4 draft head on the lm-head GEMVs (the batched twin
            // streams the plane once for every slot's row)
            (
                _,
                Some(Mtp {
                    draft_nv4: Some(nv),
                    ..
                }),
            ) if nv4_drafts() => {
                if rows == 1 {
                    e.nvf4_gemv(nv, &s.head_in, &mut s.head_out, None)?;
                } else {
                    e.nvf4_gemv_batch(nv, &s.head_in, &mut s.head_out, None, rows)?;
                }
                nv.out_dim
            }
            (DensePlane::Bf16(w), _) if dv < m5::VOCAB => {
                e.bf16_gemm_rows(w, 0, dv, &s.head_in, &mut s.head_out, rows)?;
                dv
            }
            (head, _) => {
                head.matmul(e, &s.head_in, &mut s.head_out, rows, &mut self.stage)?;
                m5::VOCAB
            }
        };
        // the split pick (same tie rule as argmax_rows), plus the log-sum-exp
        if e.m5_top2(
            &s.head_out,
            &mut s.picks,
            &mut s.alt,
            &mut s.stats,
            &mut s.top2_part,
            rows,
            n,
        )? {
            let ids = e.m5_to_host(&s.picks, rows)?;
            let st = e.m5_to_host(&s.stats, rows * 4)?;
            return Ok((ids, (0..rows).map(|r| st[r * 4]).collect()));
        }
        if e.has_argmax_top2_rows() {
            // same pick as argmax_rows (same tie rule), plus the log-sum-exp
            e.argmax_top2_rows(
                &s.head_out,
                &mut s.picks,
                &mut s.alt,
                &mut s.stats,
                u32::MAX,
                None,
                rows,
                n,
            )?;
            let ids = e.m5_to_host(&s.picks, rows)?;
            let st = e.m5_to_host(&s.stats, rows * 4)?;
            return Ok((ids, (0..rows).map(|r| st[r * 4]).collect()));
        }
        e.argmax_rows(&s.head_out, &mut s.picks, rows, n)?;
        Ok((e.m5_to_host(&s.picks, rows)?, vec![0.0; rows]))
    }

    /// Drafts for `pendings[i] = (slot, pending token)` (each slot synced),
    /// at most `k` each: the first MTP pass warms each slot's pending rows
    /// with the pending token and drafts from the last; deeper drafts chain
    /// on the head's own output. Cold slots get none.
    pub(crate) fn draft_for(
        &mut self,
        pendings: &[(usize, u32)],
        k: usize,
    ) -> Result<Vec<Vec<u32>>, GpuModelError> {
        let mut out = vec![Vec::new(); pendings.len()];
        let k = k.min(m5::MTP_DEPTH);
        if self.mtp.is_none() || !self.spec.armed || k == 0 {
            return Ok(out);
        }
        let w = m5::WIDTH;
        let e = self.exec.clone();
        let e = &*e;
        let mut runs = Vec::new();
        let mut which = Vec::new();
        let mut mh = 0;
        for (i, &(slot, tok)) in pendings.iter().enumerate() {
            let Some(st) = self.spec.slots.get(slot) else {
                continue;
            };
            let lens = self.kv.lens[slot];
            if !st.warm || st.run.is_some() || st.pend == 0 || lens + k + 1 > self.max_ctx {
                continue;
            }
            let pend = st.pend;
            let mut toks = st.ptok.clone();
            toks.push(tok);
            let phid = self.spec.phid.as_ref().expect("armed");
            e.copy_region(
                phid,
                slot * PH_MAX * w,
                &mut self.scratch.mh,
                mh * w,
                pend * w,
            )?;
            mh += pend;
            runs.push(MtpRun {
                slot,
                pos0: lens - pend,
                toks,
            });
            which.push(i);
        }
        if runs.is_empty() {
            return Ok(out);
        }
        self.mtp_pass(&runs)?;
        for &(slot, _) in which.iter().map(|&i| &pendings[i]) {
            let st = &mut self.spec.slots[slot];
            st.pend = 0;
            st.ptok.clear();
        }
        // depth 1 drafts from each run's last row
        let mut last = Vec::with_capacity(runs.len());
        let mut at = 0;
        for r in &runs {
            at += r.toks.len();
            last.push(at - 1);
        }
        let tau = self.spec.tau;
        let mut conf = vec![Vec::new(); pendings.len()];
        // the chain's keep chance so far, per entry of `which`
        let mut pi = vec![1.0f32; which.len()];
        // the entries still drafting (indices into `which`), aligned with `last`
        let mut alive: Vec<usize> = (0..which.len()).collect();
        for depth in 0..k {
            for (j, &row) in last.iter().enumerate() {
                e.copy_region(
                    &self.scratch.mout,
                    row * w,
                    &mut self.scratch.head_in,
                    j * w,
                    w,
                )?;
            }
            let (picks, lp) = self.draft_picks(last.len())?;
            let mut keep = Vec::with_capacity(alive.len());
            for (j, &a) in alive.iter().enumerate() {
                let i = which[a];
                pi[a] *= lp[j].exp();
                conf[i].push(lp[j]);
                // a draft the verify would likely drop costs its row and the
                // routed experts it pulls in: the chain ends before it
                if pi[a] >= tau {
                    out[i].push(picks[j]);
                    keep.push(j);
                }
            }
            if depth + 1 == k || keep.is_empty() {
                break;
            }
            // the next depth: (draft, the head's output) at the next position
            let mut next = Vec::with_capacity(keep.len());
            for (n, &j) in keep.iter().enumerate() {
                e.copy_region(
                    &self.scratch.mout,
                    last[j] * w,
                    &mut self.scratch.mh,
                    n * w,
                    w,
                )?;
                let slot = pendings[which[alive[j]]].0;
                next.push(MtpRun {
                    slot,
                    pos0: self.kv.lens[slot] + depth,
                    toks: vec![picks[j]],
                });
            }
            alive = keep.iter().map(|&j| alive[j]).collect();
            self.mtp_pass(&next)?;
            last = (0..next.len()).collect();
        }
        self.spec.last_conf = conf;
        Ok(out)
    }

    /// Gates: prefill `ids` (at most one pass) on `slot` with the head warm,
    /// then the head's greedy pick over every row it warmed (row i: token
    /// i + 1, trunk hidden i) - its teacher-forced depth-1 predictions.
    pub fn mtp_teacher_forced(
        &mut self,
        slot: usize,
        ids: &[u32],
    ) -> Result<Vec<u32>, GpuModelError> {
        if ids.len() > self.scratch.rows || ids.len() < 2 {
            return Err(GpuModelError::Config(
                "mistral5: a teacher-forced MTP pass takes 2..=one chunk".into(),
            ));
        }
        self.prefill_slots(&[(slot, ids)])?;
        if !self.spec.slots.get(slot).is_some_and(|s| s.warm) {
            return Err(GpuModelError::Unsupported(
                "mistral5: the MTP head is not warm".into(),
            ));
        }
        // the prefill's MTP pass left rows 0..n-1 of its outputs in mout
        let n = ids.len() - 1;
        let w = m5::WIDTH;
        let e = self.exec.clone();
        let mut out = Vec::with_capacity(n);
        let mut r0 = 0;
        while r0 < n {
            let k = (n - r0).min(super::load::HEAD_ROWS);
            e.copy_region(
                &self.scratch.mout,
                r0 * w,
                &mut self.scratch.head_in,
                0,
                k * w,
            )?;
            out.extend(self.draft_picks(k)?.0);
            r0 += k;
        }
        Ok(out)
    }

    /// Gates: the head alone over given trunk hiddens (`hidden` = rows of
    /// 3072, row i paired with token `ids[i + 1]`), on `slot` from position
    /// 0; its greedy pick a row.
    pub fn mtp_teacher_forced_hidden(
        &mut self,
        slot: usize,
        ids: &[u32],
        hidden: &[f32],
    ) -> Result<Vec<u32>, GpuModelError> {
        let n = ids.len() - 1;
        let w = m5::WIDTH;
        if n > self.scratch.rows || hidden.len() < n * w {
            return Err(GpuModelError::Config(
                "mistral5: teacher-forced rows past one pass".into(),
            ));
        }
        self.kv.reset_slot(&self.exec, slot)?;
        self.spec_reset_slot(slot, false);
        let e = self.exec.clone();
        e.m5_htod_at(&hidden[..n * w], &mut self.scratch.mh, 0)?;
        self.mtp_pass(&[MtpRun {
            slot,
            pos0: 0,
            toks: ids[1..].to_vec(),
        }])?;
        let mut out = Vec::with_capacity(n);
        let mut r0 = 0;
        while r0 < n {
            let k = (n - r0).min(super::load::HEAD_ROWS);
            e.copy_region(
                &self.scratch.mout,
                r0 * w,
                &mut self.scratch.head_in,
                0,
                k * w,
            )?;
            out.extend(self.draft_picks(k)?.0);
            r0 += k;
        }
        Ok(out)
    }

    /// Gates: the MTP pass's planes left in scratch after
    /// [`Self::mtp_teacher_forced_hidden`] over `n` rows - (name, rows x width).
    pub fn mtp_planes(
        &self,
        n: usize,
    ) -> Result<Vec<(&'static str, usize, Vec<f32>)>, GpuModelError> {
        let w = m5::WIDTH;
        let e = &self.exec;
        let s = &self.scratch;
        Ok(vec![
            ("in", 2 * w, e.m5_to_host(&s.mx6, n * 2 * w)?),
            ("xn", w, e.m5_to_host(&s.xn, n * w)?),
            ("res", w, e.m5_to_host(&s.mres, n * w)?),
            ("xf", w, e.m5_to_host(&s.xf, n * w)?),
            ("xs", w, e.m5_to_host(&s.xs, n * w)?),
            ("f", w, {
                let r = e.m5_to_host(&s.upd, n * w)?;
                let sh = e.m5_to_host(&s.upd2, n * w)?;
                r.iter().zip(&sh).map(|(a, b)| a + b).collect()
            }),
            ("out", w, e.m5_to_host(&s.mout, n * w)?),
        ])
    }
}

/// Drafts over the NVFP4 head (default); `PADDOCK_M5_DRAFT_MX8` reads the
/// GGUF export's own Q8_0 head instead (A/B).
fn nv4_drafts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_M5_DRAFT_MX8").is_none())
}
