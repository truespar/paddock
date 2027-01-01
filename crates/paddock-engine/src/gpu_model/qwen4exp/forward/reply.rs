//! A folding round's GDN commits, outside the walk that folds them.
//!
//! A held verify round leaves each slot's kept rows as a carry the next
//! verify walk replays (`Verify::carry`). Whoever else needs the state first
//! advances the arena over them here: a settle over all of a slot's rows, a
//! reply checkpoint over the ones up to its boundary. The state rounds to its
//! class after every row, so a commit split in two is the commit - the arena
//! can stop on a checkpoint's boundary, be filed from there, and the rest of
//! the round stays pending for the next walk's fold.
//!
//! That is what makes a round's reply checkpoints cheap. They were rebuilt a
//! slot at a time off a copy of the pre-round state, two launches and five
//! copies a layer, through a staging record: ~55 launches and ~180 copies a
//! round at 32 streams. Here every due slot's layers advance in one launch
//! (slot 1189) and their records go from the arena to their pages in one
//! batched copy.

use super::spec::{Verify, gdn_plane};
use super::*;
use crate::kv_pool::BlockId;

/// u64 words of one slot-1189 job.
const JOB_WORDS: usize = 6;

/// The commit's job table: one entry a GDN layer of every slot.
pub(super) fn job_words(slots: usize, n_layer: usize) -> usize {
    JOB_WORDS * slots * n_layer
}

impl Qwen4ExpGpu {
    /// Advance each `(slot, rows)` of `due` over the first `rows` rows of its
    /// carry and leave the others pending: one launch for every layer of
    /// every slot, or slot 1087 a layer at a time on a pack without it.
    fn gdn_advance(&mut self, due: &[(usize, u32)]) -> Result<(), GpuModelError> {
        let Self {
            exec: e,
            cfg: c,
            recur,
            sc,
            verify,
            ..
        } = self;
        let Some(vf) = verify.as_mut().filter(|v| v.fold) else {
            return Ok(());
        };
        let due: Vec<(usize, u32, u32)> = due
            .iter()
            .filter(|d| d.1 > 0)
            .map(|&(s, n)| {
                let (off, len) = vf.carry[s];
                assert!(n <= len, "slot {s}: {n} rows of a {len}-row carry");
                (s, off, n)
            })
            .collect();
        if due.is_empty() {
            return Ok(());
        }
        let (hv, kd) = (c.gdn_v_heads, c.gdn_k_dim);
        if vf.jobs_ok {
            use cudarc::driver::DevicePtr;
            let (kdim, vdim) = ((hv * kd) as u64, (hv * c.gdn_v_dim) as u64);
            let st = super::st_words(hv * kd * c.gdn_v_dim) as u64;
            let mut jobs: Vec<u64> = Vec::with_capacity(job_words(due.len(), c.n_layer));
            for (li, state) in recur.iter().enumerate().take(c.n_layer) {
                let (Some(state), true) = (state.as_ref(), vf.cap_k[li].is_some()) else {
                    continue;
                };
                let at = |p: &CudaSlice<f32>| p.device_ptr(&e.stream).0;
                let (k, v) = (at(gdn_plane(&vf.cap_k, li)), at(gdn_plane(&vf.cap_v, li)));
                let (g, b) = (at(gdn_plane(&vf.cap_g, li)), at(gdn_plane(&vf.cap_b, li)));
                let s0 = at(state);
                for &(s, off, n) in &due {
                    let off = off as u64;
                    jobs.extend([
                        k + 4 * off * kdim,
                        v + 4 * off * vdim,
                        g + 4 * off * hv as u64,
                        b + 4 * off * hv as u64,
                        s0 + 4 * s as u64 * st,
                        n as u64,
                    ]);
                }
            }
            e.gdn_commit_jobs(&mut vf.jobs, &jobs, hv, kd)?;
        } else {
            let col = |f: fn(&(usize, u32, u32)) -> u32| due.iter().map(f).collect::<Vec<u32>>();
            e.upload_u32(&col(|d| d.0 as u32), &mut vf.s_slot)?;
            e.upload_u32(&col(|d| d.1), &mut vf.s_coff)?;
            e.upload_u32(&col(|d| d.2), &mut vf.s_clen)?;
            for (li, state) in recur.iter_mut().enumerate().take(c.n_layer) {
                let (Some(state), true) = (state.as_mut(), vf.cap_q[li].is_some()) else {
                    continue;
                };
                let carry = [
                    gdn_plane(&vf.cap_q, li),
                    gdn_plane(&vf.cap_k, li),
                    gdn_plane(&vf.cap_v, li),
                    gdn_plane(&vf.cap_g, li),
                    gdn_plane(&vf.cap_b, li),
                ];
                let walked = e.gated_delta_recurrent_runs_slots_hold_carry(
                    carry,
                    carry,
                    state,
                    &mut sc.d_dattn,
                    (&vf.s_zero, &vf.s_zero, &vf.s_slot),
                    &vf.s_coff,
                    &vf.s_clen,
                    None,
                    due.len(),
                    hv,
                    kd,
                )?;
                if !walked {
                    return Err(GpuModelError::Unsupported(
                        "verify: the GDN settle declined after its probe".into(),
                    ));
                }
            }
        }
        for &(s, off, n) in &due {
            let left = vf.carry[s].1 - n;
            vf.carry[s] = if left == 0 { (0, 0) } else { (off + n, left) };
        }
        Ok(())
    }

    /// Advance the state of every slot `pick` names over its pending rows.
    /// The other slots' carries stay: their rows sit in the capture planes,
    /// which only the next verify walk rewrites, and it settles or folds what
    /// it finds there (`gdn_fold_begin`).
    pub(super) fn gdn_settle_where(
        &mut self,
        pick: impl Fn(usize) -> bool,
    ) -> Result<(), GpuModelError> {
        // on the band they leave it, and no commit is pending (gdn_band.rs)
        if self.band_settle(&pick)? {
            return Ok(());
        }
        let due: Vec<(usize, u32)> = match self.verify.as_ref().filter(|v| v.fold) {
            Some(vf) => (0..vf.carry.len())
                .filter(|&s| vf.carry[s].1 > 0 && pick(s))
                .map(|s| (s, vf.carry[s].1))
                .collect(),
            None => return Ok(()),
        };
        self.gdn_advance(&due)
    }

    /// Every slot's pending commit: the readers of the whole arena.
    pub(super) fn gdn_settle(&mut self) -> Result<(), GpuModelError> {
        self.gdn_settle_where(|_| true)
    }

    /// One slot's pending commit: a walk of that slot, a reply checkpoint, a
    /// prefix publish. The other slots' stay for the round about to fold them.
    pub(super) fn gdn_settle_slot(&mut self, slot: usize) -> Result<(), GpuModelError> {
        self.gdn_settle_where(|s| s == slot)
    }

    /// Forget `slot`'s pending commit: its state was just replaced whole (a
    /// reset, a prefix resume).
    pub(super) fn gdn_drop_carry(&mut self, slot: usize) {
        if let Some(vf) = self.verify.as_mut() {
            vf.carry[slot] = (0, 0);
        }
    }

    /// The reply checkpoints a folding round reached, `due` = (run, the
    /// boundary in it): each slot's arena state advanced to its boundary, the
    /// record filed from there. The conv window at the boundary is the last
    /// k-1 rows of [pre-round window ; the round's conv inputs], and the PLE
    /// ring the live one with the places of the positions past the boundary
    /// taken from the pre-round copy (a chunk never exceeds the ring, so
    /// each of them held a position before the round).
    pub(super) fn reply_file_round(&mut self, due: &[(Run, usize)]) -> Result<(), GpuModelError> {
        let steps: Vec<(usize, u32)> = due
            .iter()
            .map(|(r, cut)| (r.slot, (cut - r.row0) as u32))
            .collect();
        self.gdn_advance(&steps)?;
        let mut descs: Vec<u64> = Vec::new();
        let mut filling: Vec<BlockId> = Vec::new();
        for (r, cut) in due {
            let (slot, cut) = (r.slot, *cut);
            let tokens: Vec<u32> = self.stream[slot][2..2 + cut]
                .iter()
                .map(|&t| t as u32)
                .collect();
            // the radix's keys: a picture's rows stand under theirs
            let tokens = multimodal::keyed(self.mm[slot].as_deref(), &tokens).into_owned();
            let Some(idx) = self
                .prefix
                .as_mut()
                .and_then(|pc| pc.reserve_ckpt(&mut self.pages))
            else {
                continue;
            };
            // the reply's pages up to the boundary under the radix, then the
            // checkpoint on the node that ends there
            if let Err(err) = self.prefix_publish(slot, &tokens, cut, false) {
                self.recycle_reserved(&[(cut, idx)]);
                return Err(err);
            }
            let pc = self.prefix.as_mut().expect("reserved from it");
            if !pc.attach_reply(&tokens, cut, idx, &mut self.pages) {
                continue;
            }
            // under pressure this reservation may have evicted a checkpoint
            // filed a moment ago and taken its pages: one batched copy must
            // not write a page twice, so what is queued goes first
            let ck = pc.ckpt_pages(&self.pages, idx).to_vec();
            if ck.iter().any(|p| filling.contains(p)) {
                pc.run_descs(&self.exec, &descs)?;
                descs.clear();
                filling.clear();
            }
            filling.extend_from_slice(&ck);
            self.reply_record(r, cut, &ck, &mut descs);
            self.reply_filed(slot, &tokens, cut, idx);
        }
        match self.prefix.as_mut() {
            Some(pc) => pc.run_descs(&self.exec, &descs),
            None => Ok(()),
        }
    }

    /// The copies that file run `r`'s record at `cut` into pages `ck`, in the
    /// record's order: a layer's recurrence and its window, then the ring.
    fn reply_record(&self, r: &Run, cut: usize, ck: &[BlockId], descs: &mut Vec<u64>) {
        use cudarc::driver::DevicePtr;
        let (e, c) = (&self.exec, &self.cfg);
        let vf: &Verify = self.verify.as_ref().expect("a round just ran");
        let pc = self.prefix.as_ref().expect("reserved from it");
        let at = |p: &CudaSlice<f32>, w: usize| p.device_ptr(&e.stream).0 + 4 * w as u64;
        let st = super::st_words(c.gdn_v_heads * c.gdn_k_dim * c.gdn_v_dim);
        let (qr, km1) = (c.gdn_qkv_rows(), c.gdn_conv - 1);
        let n = cut - r.row0;
        let keep_old = km1.saturating_sub(n);
        let take_new = km1 - keep_old;
        let mut off = 0u64;
        let mut put = |from: u64, words: usize| {
            pc.push_part(ck, off, from, 4 * words as u64, descs);
            off += 4 * words as u64;
        };
        for li in 0..c.n_layer {
            let Some(state) = self.recur[li].as_ref() else {
                continue;
            };
            put(at(state, r.slot * st), st);
            if keep_old > 0 {
                let w = (r.slot * km1 + n) * qr;
                put(at(gdn_plane(&vf.sh_win, li), w), keep_old * qr);
            }
            let w = (r.off + n - take_new) * qr;
            put(at(gdn_plane(&vf.cap_qkv, li), w), take_new * qr);
        }
        if let (Some(ring), Some(sh)) = (self.ple_win.as_ref(), vf.sh_ring.as_ref()) {
            let hw = c.hc_width();
            let wrows = (c.ple_conv - 1) * PLE_DILATION;
            for i in 0..wrows {
                let old = (cut..r.row0 + r.len).any(|q| q % wrows == i);
                let w = (r.slot * wrows + i) * hw;
                put(at(if old { sh } else { ring }, w), hw);
            }
        }
    }
}
