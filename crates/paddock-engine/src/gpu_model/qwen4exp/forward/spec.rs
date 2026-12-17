//! Speculative verify for Flash-Next: one ragged walk over every live slot's
//! `[pending, drafts..]`, a pick per row, and an exact commit of the accepted
//! prefix. Two rounds share all of that and differ only in where a pick comes
//! from - `argmax_rows` for a pure-greedy cohort (`verify_round`), or
//! `sample_rows` with the service's pre-drawn per-row plans when any slot
//! samples (`verify_round_plans`, which is what lets temperature > 0
//! speculate at all).
//!
//! The walk is the prefill wave's (`Phase::PrefillRuns`, each chunk a run that
//! continues its slot) with the head over every row. It advances the carried
//! state through all of a chunk's rows - all but the GDN recurrence, which it
//! holds (below) - so a rejecting round puts back what the rejected rows
//! changed:
//! - GDN layers on the band (gdn_band.rs): nothing. Their rows are in a ring
//!   by position, and the next walk writes over those the round gave back.
//! - GDN recurrence without it: the walk reads it and leaves it as it was (slot 1080),
//!   and the commit advances every slot over the rows it kept in one launch a
//!   layer, from the q/k/v/g/beta the walk captured (`verify_advance`). The
//!   recurrence is token-serial, so that is the state an accepted-length walk
//!   leaves. Without slot 1080 (or with `PADDOCK_Q4X_VERIFY_SAVE`) the walk
//!   advances it and a rejecting round restores the copy taken before the
//!   walk, then re-advances it over the accepted rows.
//! - GDN conv window, likewise: rebuilt as the last k-1 rows of [pre-round
//!   window ; accepted conv-input rows].
//! - PLE conv ring: the ring slots the rejected positions overwrote come back
//!   from the pre-round copy. A chunk never exceeds the ring, so no accepted
//!   position shares a slot with a rejected one.
//! - PLE n-gram stream: truncated.
//! - attention KV: nothing - cells past the accept are rewritten before any
//!   read, the argument every paged lane makes.
//!
//! A round that reaches a reply checkpoint boundary (`reply_cut`) takes the
//! checkpoint a decode tick takes there (`reply_after_spec`), at the exact
//! closing row: when the round ends on the boundary the committed state is
//! the checkpoint's, and when it runs past it the state at the boundary is
//! rebuilt from the same planes a rollback reads (`reply_snapshot_mid`). The
//! band gives a GDN layer's off its rows in either case.
//!
//! Rows are decode-exact on the GGUF lane (`verify_exact_on`): every
//! row-count-sensitive op that lane runs - its `Kq` planes and attention -
//! takes the decode tick's own reduction for that row, and the replay
//! re-advances the recurrence through the tick's kernel too, so a spec stream
//! is the greedy stream bit for bit rather than to the last ulp (a near-tie
//! does not survive the last ulp - measured on real text, 2026-09-14).
//!
//! NOT on Flash-Next's safetensors MX/NVFP4 export: its bf16 hyper-connection
//! planes pick kernels by row count (the down is fused with its silu at one row
//! and segmented above it, for one), and `row_exact` does not reach them (it
//! reaches the dense planes, and holds the W4A4 experts to the tick's class up
//! to `moe_layer::VERIFY_BAND_ROWS`). Measured 2026-09-30: no verify row's
//! logits bit-identical to the tick's (0.014 off on the first row), so a greedy
//! spec stream parts from plain decode at a near tie - different numerics of
//! the same model, not a wrong answer. The target is batch-invariant
//! decode-band kernels (one reduction order per row at every width);
//! `verify_rows_carry_the_decode_logits` is the gate that says so. Qwen4's
//! safetensors lanes are there: in a verify walk of any width every dense plane
//! computes a row as the one-row tick's kernel does (`DenseStage::exact_rows`),
//! so a verify row is that tick's - with NVFP4 experts in walks of up to
//! `VERIFY_BAND_ROWS` rows (`gpu_qwen4_verify_exact`).
//!
//! Why hold-and-advance and not per-row state snapshots inside the walk (an
//! intermediate-state cache, as serving stacks keep for mamba layers): the
//! state is 2 MiB a slot a GDN layer and every byte of it crosses DRAM. Per-row
//! snapshots write it once per verify row; the old save-and-replay copied it
//! (read + write) every round and the walk wrote it back; holding it costs
//! one read in the walk and one read + write in the commit, whatever the
//! round accepted. At 8 slots x 2 rows that took the round's state traffic
//! from ~12.5 ms (copies 7.1, walk 4.8, rollbacks 0.5) to the walk's reads
//! and the commit's pass. A round that runs past a reply checkpoint boundary
//! still copies the pre-round state of that slot first, for the checkpoint
//! there (`reply_snapshot_mid`, at most once per `reply_ckpt_every` of
//! reply). The band does without all of it.

use super::*;
use crate::gpu::GpuError;

/// Widest chunk (pending token + drafts) a round verifies: the 9-row PLE ring.
pub(crate) const VERIFY_MAX_CHUNK: usize = 9;

/// The reply checkpoint boundary a round reaches when it commits `c` rows
/// from position `row0`: the multiple of `every` (`reply_ckpt_every`, a whole
/// number of pages) in `row0 + 1 ..= row0 + c`, if there is one. A round
/// commits under a page (`VERIFY_MAX_CHUNK`), so there is one at most.
fn reply_cut(row0: usize, c: usize, every: usize) -> Option<usize> {
    const { assert!(VERIFY_MAX_CHUNK <= BLOCK_TOKENS) };
    let cut = (row0 + c) / every * every;
    (cut > row0).then_some(cut)
}

/// The copy's allowance, in logits: how much further below a row's best than
/// its sampler reaches the output head's copy is asked for ids
/// ([`copy_margin`]), for the copy's own error. A measured rate, not a bound:
/// of 8192 recorded rows of replies and agent requests, at temperature 1, top-k
/// 20 and top-p 0.95, one lost the last token of its nucleus, 1.2 % of its
/// draw. An id below the nucleus went unread, and it is the whole top-k's mass
/// that says where a nucleus ends.
const COPY_SCREEN_ERROR: f32 = 2.0;
/// The widest margin the copy takes, in whole logits (`head_pick`: 127 bins of
/// a quarter logit).
const COPY_MARGIN_MAX: f32 = 31.0;

/// How far below a row's best the output head's copy is asked for its ids, in
/// whole logits (`GpuExecutor::head_pick`): as far as the row's sampler reaches
/// (`Sampler::head_reach`), and [`COPY_SCREEN_ERROR`] for the copy's own
/// error. None where that is no margin the copy takes - a reach with no end
/// (top-p 1, whatever the min-p), past [`COPY_MARGIN_MAX`] or no number: the
/// round's rows then come off their logits (`pd_topk_rows`' heads).
fn copy_margin(reach: f32) -> Option<u8> {
    let m = (reach + COPY_SCREEN_ERROR).ceil();
    (m <= COPY_MARGIN_MAX).then(|| m.max(COPY_SCREEN_ERROR) as u8)
}

/// Verify rows agree with the decode tick bit for bit - the default.
/// `PADDOCK_Q38FN_VERIFY_EXACT=0` keeps the batched kernel classes (A/B only).
pub(crate) fn verify_exact_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("PADDOCK_Q38FN_VERIFY_EXACT").as_deref() != Ok("0"))
}

/// One GDN row staged at offset 0, for the row-exact walk and its replay: the
/// decode recurrence entry takes a slot vector and reads its operands from row
/// 0, and the walk's own planes must stay whole for the capture.
pub(crate) struct VerifyRows {
    pub(crate) q: CudaSlice<f32>,
    pub(crate) k: CudaSlice<f32>,
    pub(crate) v: CudaSlice<f32>,
    pub(crate) g: CudaSlice<f32>,
    pub(crate) b: CudaSlice<f32>,
    pub(crate) z: CudaSlice<f32>,
    pub(crate) core: CudaSlice<f32>,
    /// the un-normed recurrence output when the fused norm declines
    pub(crate) attn: CudaSlice<f32>,
    pub(crate) slot: CudaSlice<u32>,
    /// one-run table for the replay's runs walk (slot 599)
    pub(crate) run_off: CudaSlice<u32>,
    pub(crate) run_len: CudaSlice<u32>,
    /// The walk holds the GDN state (slot 1080) and the commit advances it
    /// (`verify_advance`) - no per-round copy of it. Probed once at build.
    pub(crate) hold: bool,
}

pub(crate) struct Verify {
    /// Set for the verify walk only: device_walk captures the GDN inputs and
    /// runs the head over every row.
    pub(crate) active: bool,
    rows_cap: usize,
    pub(crate) logits: CudaSlice<f32>,
    picks: CudaSlice<u32>,
    /// Per-row sampler planes for the DEVICE-SAMPLED round (`verify_round`
    /// with plans): `[rows, 4]` each, the same words the dense tick packs -
    /// `samp_par` = {inv_t bits, u bits, mode, pad} and `samp_tpar` =
    /// {k, top_p bits, min_p bits, pad} for the truncation modes. Allocated
    /// with the rest of the round's planes rather than per round: 4 u32 a row
    /// against a `[rows, vocab]` logits plane is nothing, and a round that
    /// allocates cannot be the hot path.
    samp_par: CudaSlice<u32>,
    samp_tpar: CudaSlice<u32>,
    /// The head-sampled round's plane (`verify_open_heads`): a row's device
    /// top-`SPEC_HEAD_K` as (id, raw logit bits) pairs, `[rows, 2K]`.
    head: CudaSlice<u32>,
    /// Its walk's margins, a row each, where the output head's copy may find
    /// them (`DensePlane::best`): empty for every other round.
    margins: Vec<u8>,
    /// They came so: `logits` holds none of the open round's rows
    /// (`round_logits`).
    picked: bool,
    /// the rounds that came so, and those of them with a row the copy could
    /// not tell
    off_copy: (u64, u64),
    // per GDN layer, [rows_cap, width]: what a rejecting commit replays
    cap_q: Vec<Option<CudaSlice<f32>>>,
    cap_k: Vec<Option<CudaSlice<f32>>>,
    cap_v: Vec<Option<CudaSlice<f32>>>,
    cap_g: Vec<Option<CudaSlice<f32>>>,
    cap_b: Vec<Option<CudaSlice<f32>>>,
    cap_qkv: Vec<Option<CudaSlice<f32>>>,
    // pre-round carried state, per slot region
    sh_state: Vec<Option<CudaSlice<f32>>>,
    sh_win: Vec<Option<CudaSlice<f32>>>,
    sh_ring: Option<CudaSlice<f32>>,
    /// the batched save / rollback copies' descriptors (`Copies`)
    desc: CudaSlice<u64>,
    /// The walk's captures, every GDN layer's in one list staged before the
    /// walk (`stage_captures`): layer `li`'s copies are the `CAP_COPIES`
    /// descriptors from `cap_at[li]` on, for a walk of `cap_rows` rows.
    cap_desc: CudaSlice<u64>,
    cap_at: Vec<Option<usize>>,
    cap_rows: Option<usize>,
    /// one layer's recurrence re-advanced to a reply checkpoint boundary
    /// inside the round, for the checkpoint there (`reply_snapshot_mid`)
    snap_state: CudaSlice<f32>,
    /// the held round's commit table: slot, first capture row, rows kept
    /// (with the fold: the walk's carry table, run by run)
    c_slot: CudaSlice<u32>,
    c_off: CudaSlice<u32>,
    c_len: CudaSlice<u32>,
    pub(crate) rows: VerifyRows,
    /// The commit folded into the next walk (slot 1087): a held round leaves
    /// each slot's kept rows as a carry - `carry[slot]` = (first capture row,
    /// rows) in the `cap_*` planes - and the next verify walk replays them
    /// before its own rows, so the state crosses DRAM once a round instead of
    /// in a walk read plus a commit pass. Every other reader of the state
    /// settles first (`gdn_settle`). The walk captures into `cap_*` after
    /// swapping them with `prev_*`, where the carries it replays then sit.
    pub(crate) fold: bool,
    pub(crate) carry: Vec<(u32, u32)>,
    prev_q: Vec<Option<CudaSlice<f32>>>,
    prev_k: Vec<Option<CudaSlice<f32>>>,
    prev_v: Vec<Option<CudaSlice<f32>>>,
    prev_g: Vec<Option<CudaSlice<f32>>>,
    prev_b: Vec<Option<CudaSlice<f32>>>,
    /// the settle's tables: slots, their carries, and the zero row counts
    s_slot: CudaSlice<u32>,
    s_coff: CudaSlice<u32>,
    s_clen: CudaSlice<u32>,
    s_zero: CudaSlice<u32>,
}

/// One GDN layer's view of the round's carries for the verify walk (slot
/// 1087): the planes the previous round captured and the walk's run-ordered
/// carry table.
pub(crate) struct GdnCarry<'a> {
    pub(crate) planes: [&'a CudaSlice<f32>; 5],
    pub(crate) c_off: &'a CudaSlice<u32>,
    pub(crate) c_len: &'a CudaSlice<u32>,
}

/// `PADDOCK_Q4X_NO_GDN_FOLD` keeps the separate commit (A/B).
fn gdn_fold_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_NO_GDN_FOLD").is_none())
}

impl Verify {
    fn new(
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        slots: usize,
        max_tokens: usize,
        // the GDN layers walk on the band: nothing of them to save or replay
        band: bool,
    ) -> Result<Self, GpuModelError> {
        let rows = (slots * VERIFY_MAX_CHUNK).min(max_tokens);
        let hv = c.gdn_v_heads;
        let (kdim, vdim, qr) = (hv * c.gdn_k_dim, hv * c.gdn_v_dim, c.gdn_qkv_rows());
        // a slot's state in plane words (the state class stores it)
        let st = super::st_words(hv * c.gdn_k_dim * c.gdn_v_dim);
        let wl = (c.gdn_conv - 1) * qr;
        let per = |len: usize, gdn: bool| -> Result<Option<CudaSlice<f32>>, GpuError> {
            if gdn {
                e.alloc(len).map(Some)
            } else {
                Ok(None)
            }
        };
        let mut v = Verify {
            active: false,
            rows_cap: rows,
            logits: e.alloc(rows * c.vocab)?,
            picks: e.alloc_u32(rows)?,
            samp_par: e.alloc_u32(rows * 4)?,
            samp_tpar: e.alloc_u32(rows * 4)?,
            head: e.alloc_u32(rows * 2 * crate::sampler::SPEC_HEAD_K)?,
            margins: Vec::new(),
            picked: false,
            off_copy: (0, 0),
            cap_q: Vec::with_capacity(c.n_layer),
            cap_k: Vec::with_capacity(c.n_layer),
            cap_v: Vec::with_capacity(c.n_layer),
            cap_g: Vec::with_capacity(c.n_layer),
            cap_b: Vec::with_capacity(c.n_layer),
            cap_qkv: Vec::with_capacity(c.n_layer),
            sh_state: Vec::with_capacity(c.n_layer),
            sh_win: Vec::with_capacity(c.n_layer),
            sh_ring: if c.ple_layers.is_empty() {
                None
            } else {
                Some(e.alloc(slots * (c.ple_conv - 1) * PLE_DILATION * c.hc_width())?)
            },
            // per slot: state + window a layer, the ring, a rollback's ring rows
            desc: e.alloc_u64(3 * slots * (2 * c.n_layer + VERIFY_MAX_CHUNK + 1))?,
            cap_desc: e.alloc_u64(3 * CAP_COPIES * c.n_layer)?,
            cap_at: vec![None; c.n_layer],
            cap_rows: None,
            snap_state: e.alloc(if band { 1 } else { st })?,
            c_slot: e.alloc_u32(slots)?,
            c_off: e.alloc_u32(slots)?,
            c_len: e.alloc_u32(slots)?,
            rows: VerifyRows {
                q: e.alloc(kdim)?,
                k: e.alloc(kdim)?,
                v: e.alloc(vdim)?,
                g: e.alloc(hv)?,
                b: e.alloc(hv)?,
                z: e.alloc(c.gdn_z_rows())?,
                core: e.alloc(vdim)?,
                attn: e.alloc(kdim.max(vdim))?,
                slot: e.alloc_u32(1)?,
                run_off: e.alloc_u32(1)?,
                run_len: e.alloc_u32(1)?,
                // the walk's held form (with its norm) and the commit's
                // replay form must both run, or neither is taken
                hold: !band
                    && verify_exact_on()
                    && std::env::var_os("PADDOCK_Q4X_VERIFY_SAVE").is_none()
                    && e.runs_slots_hold_ok(true, hv, c.gdn_k_dim)
                    && e.runs_slots_hold_ok(false, hv, c.gdn_k_dim),
            },
            fold: false,
            carry: vec![(0, 0); slots],
            prev_q: Vec::with_capacity(c.n_layer),
            prev_k: Vec::with_capacity(c.n_layer),
            prev_v: Vec::with_capacity(c.n_layer),
            prev_g: Vec::with_capacity(c.n_layer),
            prev_b: Vec::with_capacity(c.n_layer),
            s_slot: e.alloc_u32(slots)?,
            s_coff: e.alloc_u32(slots)?,
            s_clen: e.alloc_u32(slots)?,
            s_zero: e.alloc_u32(slots)?,
        };
        v.fold = v.rows.hold && gdn_fold_enabled() && e.runs_slots_carry_ok(hv, c.gdn_k_dim);
        e.upload_u32(&vec![0u32; slots], &mut v.s_zero)?;
        for li in 0..c.n_layer {
            let g = c.blocks[li] == Qwen4ExpBlock::Gdn && !band;
            v.cap_q.push(per(rows * kdim, g)?);
            v.cap_k.push(per(rows * kdim, g)?);
            v.cap_v.push(per(rows * vdim, g)?);
            v.cap_g.push(per(rows * hv, g)?);
            v.cap_b.push(per(rows * hv, g)?);
            v.cap_qkv.push(per(rows * qr, g)?);
            v.sh_state.push(per(slots * st, g)?);
            v.sh_win.push(per(slots * wl, g)?);
            let f = g && v.fold;
            v.prev_q.push(per(rows * kdim, f)?);
            v.prev_k.push(per(rows * kdim, f)?);
            v.prev_v.push(per(rows * vdim, f)?);
            v.prev_g.push(per(rows * hv, f)?);
            v.prev_b.push(per(rows * hv, f)?);
        }
        Ok(v)
    }

    /// What GDN layer `li` of the verify walk takes: the one-row staging and,
    /// when folding, the layer's carry view (`GdnCarry`).
    pub(crate) fn walk_parts(&mut self, li: usize) -> (&mut VerifyRows, Option<GdnCarry<'_>>) {
        let carry = (self.fold && self.prev_q[li].is_some()).then(|| GdnCarry {
            planes: [
                gdn_plane(&self.prev_q, li),
                gdn_plane(&self.prev_k, li),
                gdn_plane(&self.prev_v, li),
                gdn_plane(&self.prev_g, li),
                gdn_plane(&self.prev_b, li),
            ],
            c_off: &self.c_off,
            c_len: &self.c_len,
        });
        (&mut self.rows, carry)
    }

    /// The best of a head-sampled round's rows `x`, off the output head's copy
    /// where it has one. `Ok(false)`: the walk's logits are wanted, by this
    /// round or any other.
    pub(crate) fn read_best(
        &mut self,
        e: &GpuExecutor,
        lm_head: &DensePlane,
        x: &CudaSlice<f32>,
        vocab: usize,
        stage: &mut DenseStage,
    ) -> Result<bool, GpuModelError> {
        self.picked = !self.margins.is_empty()
            && lm_head.best(e, x, vocab, &self.margins, &mut self.head, stage)?;
        Ok(self.picked)
    }

    /// Stage the captures of a verify walk over `n` rows: every GDN layer's
    /// copies into one descriptor list, uploaded once, so a layer's capture
    /// is one launch of the batched copy instead of six memcpys (on GB10 the
    /// six, with the gaps between them, held the GPU ~16 us a layer - 0.5 ms
    /// of a one-slot round). Called after `gdn_fold_begin`, which decides
    /// which planes this walk captures into. Without the batched copy, or
    /// for a span off its 16-byte grid, the captures stay per copy. The
    /// launch takes its planes by address, so each span is held to both of
    /// its planes here, as `copy_region` held it.
    pub(crate) fn stage_captures(
        &mut self,
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        sc: &Scratch,
        n: usize,
    ) -> Result<(), GpuModelError> {
        use cudarc::driver::{DevicePtr, DevicePtrMut};
        self.cap_rows = None;
        if !e.has_batched_copy() {
            return Ok(());
        }
        let hv = c.gdn_v_heads;
        let (kdim, vdim, qr) = (hv * c.gdn_k_dim, hv * c.gdn_v_dim, c.gdn_qkv_rows());
        let widths = [kdim, kdim, vdim, hv, hv, qr];
        if widths.iter().any(|&w| !(n * w).is_multiple_of(4)) {
            return Ok(());
        }
        let srcs = [&sc.d_dq, &sc.d_dk, &sc.d_dv, &sc.d_g, &sc.d_beta, &sc.d_qkv];
        let mut d: Vec<u64> = Vec::with_capacity(3 * CAP_COPIES * c.n_layer);
        for li in 0..c.n_layer {
            self.cap_at[li] = None;
            if self.cap_q[li].is_none() {
                continue;
            }
            self.cap_at[li] = Some(d.len() / 3);
            let dsts = [
                &mut self.cap_q,
                &mut self.cap_k,
                &mut self.cap_v,
                &mut self.cap_g,
                &mut self.cap_b,
                &mut self.cap_qkv,
            ];
            for ((src, dst), w) in srcs.iter().zip(dsts).zip(widths) {
                let dst = gdn_plane_mut(dst, li);
                if n * w > src.len().min(dst.len()) {
                    return Err(GpuError::Driver(format!(
                        "a verify walk of {n} rows captures {} words of layer {li}, its planes \
                         hold {} and {}",
                        n * w,
                        src.len(),
                        dst.len()
                    ))
                    .into());
                }
                let (sp, _g1) = src.device_ptr(&e.stream);
                let (dp, _g2) = dst.device_ptr_mut(&e.stream);
                d.extend([sp, dp, 4 * (n * w) as u64]);
            }
        }
        if d.is_empty() {
            return Ok(());
        }
        {
            let mut v = self.cap_desc.slice_mut(0..d.len());
            e.htod(&d, &mut v)?;
        }
        self.cap_rows = Some(n);
        Ok(())
    }

    /// The walk is over: what `stage_captures` staged no longer applies.
    pub(crate) fn unstage_captures(&mut self) {
        self.cap_rows = None;
    }

    /// Called by device_walk right after GDN layer `li` of a verify walk.
    pub(crate) fn capture_gdn(
        &mut self,
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        sc: &Scratch,
        li: usize,
        n: usize,
    ) -> Result<(), GpuModelError> {
        if let (Some(rows), Some(at)) = (self.cap_rows, self.cap_at[li])
            && rows == n
        {
            let v = self.cap_desc.slice(3 * at..3 * (at + CAP_COPIES));
            e.batched_copy(&v, CAP_COPIES)?;
            return Ok(());
        }
        let hv = c.gdn_v_heads;
        let (kdim, vdim, qr) = (hv * c.gdn_k_dim, hv * c.gdn_v_dim, c.gdn_qkv_rows());
        e.copy_region(&sc.d_dq, 0, gdn_plane_mut(&mut self.cap_q, li), 0, n * kdim)?;
        e.copy_region(&sc.d_dk, 0, gdn_plane_mut(&mut self.cap_k, li), 0, n * kdim)?;
        e.copy_region(&sc.d_dv, 0, gdn_plane_mut(&mut self.cap_v, li), 0, n * vdim)?;
        e.copy_region(&sc.d_g, 0, gdn_plane_mut(&mut self.cap_g, li), 0, n * hv)?;
        e.copy_region(&sc.d_beta, 0, gdn_plane_mut(&mut self.cap_b, li), 0, n * hv)?;
        e.copy_region(
            &sc.d_qkv,
            0,
            gdn_plane_mut(&mut self.cap_qkv, li),
            0,
            n * qr,
        )?;
        Ok(())
    }
}

/// The copies a GDN layer's capture makes: q, k, v, g, beta and qkv.
const CAP_COPIES: usize = 6;

/// A per-layer plane that exists on GDN layers only.
fn gdn_plane(v: &[Option<CudaSlice<f32>>], li: usize) -> &CudaSlice<f32> {
    v[li].as_ref().expect("GDN layer verify plane")
}

fn gdn_plane_mut(v: &mut [Option<CudaSlice<f32>>], li: usize) -> &mut CudaSlice<f32> {
    v[li].as_mut().expect("GDN layer verify plane")
}

/// Device copies gathered into one launch of the pack's batched copy, or
/// issued one by one where it has none (and for a span off the 16-byte grid
/// the batched copy moves). The launch runs them in any order: one list's
/// regions must not overlap. A round's save and rollback were one
/// `copy_region` per slot per layer - ~270 launches at 8 slots, 0.9 ms of
/// the round in launch gaps alone.
struct Copies {
    descs: Option<Vec<u64>>,
}

impl Copies {
    fn new(e: &GpuExecutor) -> Self {
        Self {
            descs: e.has_batched_copy().then(Vec::new),
        }
    }

    fn add(
        &mut self,
        e: &GpuExecutor,
        src: &CudaSlice<f32>,
        so: usize,
        dst: &mut CudaSlice<f32>,
        dof: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        use cudarc::driver::{DevicePtr, DevicePtrMut};
        match self.descs.as_mut() {
            Some(d) if (so | dof | n).is_multiple_of(4) => {
                let (sp, _g1) = src.device_ptr(&e.stream);
                let (dp, _g2) = dst.device_ptr_mut(&e.stream);
                d.extend([sp + 4 * so as u64, dp + 4 * dof as u64, 4 * n as u64]);
                Ok(())
            }
            _ => e.copy_region(src, so, dst, dof, n),
        }
    }

    fn run(self, e: &GpuExecutor, scratch: &mut CudaSlice<u64>) -> Result<(), GpuError> {
        match self.descs {
            Some(d) => e.batched_copy_upload(scratch, &d),
            None => Ok(()),
        }
    }
}

impl Qwen4ExpGpu {
    /// The greedy verify round (`Generator::forward_spec_batch`): returns the
    /// flat per-row picks, with every slot committed to its accepted prefix.
    /// `Ok(None)` declines (a chunk wider than the ring, or past the rows the
    /// planes hold).
    pub(super) fn verify_round(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<u32>>, GpuModelError> {
        self.verify_round_impl(reqs, None)
    }

    /// The DEVICE-SAMPLED verify round (`Generator::forward_spec_batch_plans`).
    ///
    /// Same walk, same commit; the only difference is where a row's pick comes
    /// from - `sample_rows` with the service's pre-drawn per-row plan instead
    /// of `argmax_rows`. That is what lets a sampling request speculate at
    /// all: the greedy round demands `is_pure_greedy()`, so before this existed
    /// every temperature > 0 serve declined here (the Generator default is
    /// `Ok(None)`) and fell back to the dense tick. Measured on the standing
    /// aiperf scenarios, which all send temperature 0.7: 0 tokens drafted, and
    /// the attached head's 2.74 GiB came out of the headroom the MoE expert
    /// cache sizes from - it cost 2-3% and bought nothing (2026-09-17).
    ///
    /// **Why it stays exact.** The head drafts greedily (`mtp_draft` argmaxes),
    /// so a chunk's drafts are a deterministic function of the accepted
    /// prefix. For deterministic drafts, "sample every verify row with that
    /// row's own plan, accept while the sample equals the next draft, and emit
    /// the first mismatching row's sample" draws from exactly the target
    /// distribution - the standard rejection-sampling argument with q a point
    /// mass, and the same rule the dense tick would have drawn with the same
    /// uniform. The accept walk below is unchanged and re-derives the prefix
    /// from these picks, so the committed state cannot disagree with the
    /// tokens the service streams.
    ///
    /// Rejection-sampling plans (`RsVerify`/`RsTrunc`) are declined: the row
    /// sampler skips them (mode 0) and their resolve kernel is the drafter's
    /// own K-candidate machinery, which this family does not record. They
    /// cannot reach us today (the service only draws them for backends that
    /// answer `supports_spec_rs*`), and declining beats leaving a pick plane
    /// untouched.
    ///
    /// Still greedy-only: the mixed tick (`forward_mixed_spec_plans`, a
    /// prefill chunk riding with spec rows). Without it a mixed tick takes the
    /// dense route, which costs a round rather than correctness.
    pub(super) fn verify_round_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: &[crate::sampler::DevicePlan],
    ) -> Result<Option<Vec<u32>>, GpuModelError> {
        self.verify_round_impl(reqs, Some(plans))
    }

    fn verify_round_impl(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: Option<&[crate::sampler::DevicePlan]>,
    ) -> Result<Option<Vec<u32>>, GpuModelError> {
        let timing = std::env::var_os("PADDOCK_Q38FN_TIMING").is_some();
        let t0 = std::time::Instant::now();
        let Some(runs) = self.verify_walk(reqs, plans, Vec::new())? else {
            return Ok(None);
        };
        let total: usize = runs.iter().map(|r| r.len).sum();
        let picks: Vec<u32> = {
            let Self {
                exec,
                verify,
                cfg,
                stop,
                ..
            } = self;
            let vf: &mut Verify = verify.as_mut().expect("built");
            // the reasoning rows' stops masked before either pick
            stop.launch(
                exec,
                &mut vf.logits,
                0,
                cfg.vocab,
                &(0..total).collect::<Vec<_>>(),
            )?;
            match plans {
                None => exec.argmax_rows(&vf.logits, &mut vf.picks, total, cfg.vocab)?,
                Some(plans) => {
                    // The dense tick's packer is the one place the modes are
                    // spelled, and a verify row is an ordinary sampled row -
                    // so the two paths cannot drift apart on what a plan means.
                    let rows: Vec<crate::generator::RowSample> = plans
                        .iter()
                        .map(|&p| crate::generator::RowSample::Device(p))
                        .collect();
                    let (par, tpar) = Self::pack_samp_par(&rows);
                    {
                        let mut v = vf
                            .samp_par
                            .try_slice_mut(0..total * 4)
                            .ok_or_else(|| GpuError::Driver("verify samp_par slice".into()))?;
                        exec.stream
                            .memcpy_htod(&par, &mut v)
                            .map_err(crate::gpu::from_driver)?;
                    }
                    if let Some(t) = &tpar {
                        let mut v = vf
                            .samp_tpar
                            .try_slice_mut(0..total * 4)
                            .ok_or_else(|| GpuError::Driver("verify samp_tpar slice".into()))?;
                        exec.stream
                            .memcpy_htod(t, &mut v)
                            .map_err(crate::gpu::from_driver)?;
                    }
                    exec.sample_rows(&vf.logits, &vf.samp_par, &mut vf.picks, total, cfg.vocab)?;
                    if tpar.is_some() {
                        exec.sample_rows_t(
                            &vf.logits,
                            &vf.samp_par,
                            &vf.samp_tpar,
                            &mut vf.picks,
                            total,
                            cfg.vocab,
                        )?;
                        exec.sample_rows_p(
                            &vf.logits,
                            &vf.samp_par,
                            &vf.samp_tpar,
                            &mut vf.picks,
                            total,
                            cfg.vocab,
                        )?;
                    }
                    // Engagement witness (the bisect-trap law): a path that
                    // silently never runs is what this whole lane just cost a
                    // session to find. Once per process, naming the modes.
                    static ENGAGED: std::sync::Once = std::sync::Once::new();
                    ENGAGED.call_once(|| {
                        eprintln!(
                            "[q4x-spec-plans] device-sampled verify engaged: {total} rows{}",
                            if tpar.is_some() {
                                " (truncation rows present)"
                            } else {
                                ""
                            }
                        );
                    });
                }
            }
            let view = vf
                .picks
                .try_slice(0..total)
                .ok_or_else(|| GpuError::Driver("verify picks view".into()))?;
            let picks = exec
                .stream
                .clone_dtoh(&view)
                .map_err(crate::gpu::from_driver)?;
            stop.read(exec)?;
            picks
        };
        let d_walk = t0.elapsed();
        // the service's accept walk, re-derived so the state commit can never
        // disagree with the tokens it streams - cut where a reasoning row's
        // mask stops holding, as the service's walk cuts it
        let counts: Vec<usize> = runs
            .iter()
            .zip(reqs)
            .map(|(r, (_, _, chunk))| {
                let mut a = 0usize;
                while a + 1 < chunk.len() && chunk[a + 1] == picks[r.off + a] {
                    a += 1;
                }
                a.min(self.stop.cut(r.off, &picks[r.off..r.off + chunk.len()])) + 1
            })
            .collect();
        self.verify_commit(&runs, &counts)?;
        if timing {
            self.exec.synchronize()?;
            eprintln!(
                "[spec-verify] rows {total} committed {} | walk+picks {:7.2} ms commit {:7.2} ms",
                counts.iter().sum::<usize>(),
                d_walk.as_secs_f64() * 1e3,
                (t0.elapsed() - d_walk).as_secs_f64() * 1e3
            );
        }
        Ok(Some(picks))
    }

    /// The HOST-SAMPLED verify round, phase 1 (`Generator::forward_spec_verify`):
    /// the same walk, then the raw row logits ([rows, vocab], request order)
    /// at the front of `rows` (the service's buffer, kept from round to round)
    /// for the service to sample - each row through the slot's own sampler
    /// and, for a constrained slot, through its grammar machine. That is the
    /// round every tool-carrying request speculates through (a constraint
    /// keeps a slot out of the greedy and device rounds, whose acceptance
    /// resolves where no machine can sit); without it every one of them
    /// declined here into the service's cooldown and decoded dense - Claude
    /// Code's requests all carry tools (measured on its replayed requests:
    /// the MTP head bought 25.1 vs 25.0 tok/s). The round stays open until
    /// [`Self::verify_close`] commits what the service accepted. `Ok(false)`
    /// declines, with `rows` untouched.
    pub(super) fn verify_open(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        rows: &mut Vec<f32>,
    ) -> Result<bool, GpuModelError> {
        if self.spec_open.take().is_some() {
            // the service closes every round it opens; one left open means
            // its commit never came - refuse rather than walk on top of it
            return Err(GpuModelError::Unsupported(
                "verify: the previous sampled round was never committed".into(),
            ));
        }
        let Some(runs) = self.verify_walk(reqs, None, Vec::new())? else {
            return Ok(false);
        };
        let total: usize = runs.iter().map(|r| r.len).sum();
        self.turn_while_walking()?;
        self.exec.to_host_len_into(
            &self.verify.as_ref().expect("built").logits,
            total * self.cfg.vocab,
            rows,
        )?;
        self.spec_open = Some(runs);
        static ENGAGED: std::sync::Once = std::sync::Once::new();
        ENGAGED.call_once(|| {
            eprintln!("[q4x-spec-sampled] host-sampled verify engaged: {total} rows");
        });
        Ok(true)
    }

    /// [`Self::verify_open`] with each row's device head instead of the row
    /// (`Generator::forward_spec_verify_heads`): the same walk, then pack
    /// slot 434 selects every row's top `SPEC_HEAD_K` in place and only
    /// those come back - (id, raw logit) pairs, `[rows, K]` in request
    /// order, where the rows round reads 993 KB a row back and walks each on
    /// one core with the GPU idle. Where the output head has its
    /// copy in two bits the walk makes no logits at all: the copy finds the
    /// ids within `reach[i]` logits of the best of request i's rows, and more
    /// for its own error, and those are read (`DensePlane::best`) - where
    /// every request's reach is a margin the copy takes (`copy_margin`). A
    /// round with one that is not makes its logits, and so does a round with a
    /// row that the copy cannot tell, behind it. A row is still there whole
    /// for [`Self::verify_row`] until the commit.
    pub(super) fn verify_open_heads(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        reach: &[f32],
        heads: &mut Vec<(u32, f32)>,
    ) -> Result<bool, GpuModelError> {
        const K: usize = crate::sampler::SPEC_HEAD_K;
        if self.spec_open.take().is_some() {
            return Err(GpuModelError::Unsupported(
                "verify: the previous sampled round was never committed".into(),
            ));
        }
        if reach.len() != reqs.len() {
            return Err(GpuModelError::Unsupported(format!(
                "verify: {} reaches for {} requests",
                reach.len(),
                reqs.len()
            )));
        }
        let margins = match reach
            .iter()
            .map(|&far| copy_margin(far))
            .collect::<Option<Vec<_>>>()
        {
            Some(m) => reqs
                .iter()
                .zip(m)
                .flat_map(|(r, m)| std::iter::repeat_n(m, r.2.len()))
                .collect(),
            None => Vec::new(),
        };
        let Some(runs) = self.verify_walk(reqs, None, margins)? else {
            return Ok(false);
        };
        let total: usize = runs.iter().map(|r| r.len).sum();
        let mut raw = self.read_heads(total)?;
        let vf = self.verify.as_mut().expect("built");
        if vf.picked {
            // (a row it cannot tell: `GpuExecutor::head_pick`)
            let rows = raw.as_chunks::<{ 2 * K }>().0;
            let untold = rows.iter().any(|row| row[0] == u32::MAX);
            vf.off_copy.0 += 1;
            vf.off_copy.1 += u64::from(untold);
            if vf.off_copy.0.is_multiple_of(1024) {
                let (rounds, untold) = vf.off_copy;
                tracing::debug!(
                    "[head-pick] {untold} of {rounds} rounds off the output head's copy had a row \
                     it could not tell"
                );
            }
            // one such row is as dear as all: the logits after all, and every
            // row's best off them
            if untold {
                self.round_logits(total)?;
                raw = self.read_heads(total)?;
            }
        }
        heads.clear();
        heads.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|p| (p[0], f32::from_bits(p[1]))),
        );
        self.spec_open = Some(runs);
        static ENGAGED: std::sync::Once = std::sync::Once::new();
        ENGAGED.call_once(|| {
            eprintln!("[q4x-spec-sampled] head-sampled verify engaged: {total} rows");
        });
        Ok(true)
    }

    /// The best `SPEC_HEAD_K` of each of the round's `total` rows, `[rows,
    /// 2K]`: as its walk read them off the output head's copy, or off its
    /// logits.
    fn read_heads(&mut self, total: usize) -> Result<Vec<u32>, GpuModelError> {
        const K: usize = crate::sampler::SPEC_HEAD_K;
        let Self {
            exec, verify, cfg, ..
        } = self;
        let vf: &mut Verify = verify.as_mut().expect("built");
        if !vf.picked {
            // every row a head row (mode 4): the kernel reads the mode word only
            let par: Vec<u32> = (0..total).flat_map(|_| [0, 0, 4, 0]).collect();
            {
                let mut v = vf
                    .samp_par
                    .try_slice_mut(0..total * 4)
                    .ok_or_else(|| GpuError::Driver("verify samp_par slice".into()))?;
                exec.stream
                    .memcpy_htod(&par, &mut v)
                    .map_err(crate::gpu::from_driver)?;
            }
            exec.topk_rows(&vf.logits, &vf.samp_par, &mut vf.head, total, cfg.vocab, K)?;
        }
        self.turn_while_walking()?;
        let head = &self.verify.as_ref().expect("built").head;
        Ok(self.exec.to_host_u32_len(head, total * 2 * K)?)
    }

    /// The logits of a round whose walk made none ([`DensePlane::best`]), off
    /// the inputs it left in this lane's scratch: nothing walks on it before
    /// the commit.
    fn round_logits(&mut self, total: usize) -> Result<(), GpuModelError> {
        let Self {
            exec,
            verify,
            lm_head,
            sc,
            stage,
            ..
        } = self;
        let vf: &mut Verify = verify.as_mut().expect("built");
        if std::mem::take(&mut vf.picked) {
            lm_head.matmul(exec, &sc.d_bi, &mut vf.logits, total, stage)?;
        }
        Ok(())
    }

    /// Row `row` of the open head-sampled round, whole, into `out`. Of a round
    /// without its logits the first such row makes every row's.
    pub(super) fn verify_row(
        &mut self,
        row: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), GpuModelError> {
        let total: usize = match &self.spec_open {
            Some(runs) => runs.iter().map(|r| r.len).sum(),
            None => {
                return Err(GpuModelError::Unsupported(
                    "verify_row: no open sampled round".into(),
                ));
            }
        };
        if row >= total {
            return Err(GpuModelError::Unsupported(format!(
                "verify_row: row {row} of a {total}-row round"
            )));
        }
        self.round_logits(total)?;
        let v = self.cfg.vocab;
        let logits = &self.verify.as_ref().expect("built").logits;
        self.exec.to_host_range_into(logits, row * v, v, out)?;
        Ok(())
    }

    /// The host-sampled round, phase 2 (`Generator::spec_commit`): commit
    /// `committed[i]` rows of request i of the open round - the accepted
    /// drafts plus the row whose sample replaced the first mismatch.
    pub(super) fn verify_close(&mut self, committed: &[u32]) -> Result<(), GpuModelError> {
        let runs = self.spec_open.take().ok_or_else(|| {
            GpuModelError::Unsupported("spec_commit without an open verify round".into())
        })?;
        if committed.len() != runs.len() {
            return Err(GpuModelError::Unsupported(format!(
                "spec_commit: {} counts for {} requests",
                committed.len(),
                runs.len()
            )));
        }
        let counts: Vec<usize> = committed.iter().map(|&c| c as usize).collect();
        for (r, &c) in runs.iter().zip(&counts) {
            if c == 0 || c > r.len {
                return Err(GpuModelError::Unsupported(format!(
                    "spec_commit: slot {} commits {c} of {} rows",
                    r.slot, r.len
                )));
            }
        }
        self.verify_commit(&runs, &counts)
    }

    /// Preflight, save the slots' carried state, and walk the ragged chunks
    /// as one `PrefillRuns` walk that captures each row's logits and the GDN
    /// inputs a rollback replays. `Ok(None)` declines (nothing touched).
    fn verify_walk(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: Option<&[crate::sampler::DevicePlan]>,
        margins: Vec<u8>,
    ) -> Result<Option<Vec<Run>>, GpuModelError> {
        if reqs.is_empty() {
            return Ok(None);
        }
        let total: usize = reqs.iter().map(|r| r.2.len()).sum();
        let mut seen = vec![false; self.slots];
        for (slot, pos, chunk) in reqs {
            let (slot, pos) = (*slot, *pos);
            if slot >= self.slots || seen[slot] {
                return Err(GpuModelError::Unsupported(format!(
                    "verify: slot {slot} out of range or repeated"
                )));
            }
            seen[slot] = true;
            if pos == 0 || self.pos[slot] != pos || self.stream[slot].len() != pos + 2 {
                return Err(GpuModelError::Unsupported(format!(
                    "verify: slot {slot}: scheduler says position {pos}, model is at {} \
                     (stream {})",
                    self.pos[slot],
                    self.stream[slot].len()
                )));
            }
            if chunk.is_empty()
                || chunk.len() > VERIFY_MAX_CHUNK
                || pos + chunk.len() > self.max_tokens
            {
                return Ok(None);
            }
        }
        // Plans preflight, before the state copies: one plan per verify row in
        // request order (the service's flat layout), and every mode this round
        // will spell has to have a kernel in the loaded pack. A pack without
        // the truncation samplers is a decline, not an error - the round falls
        // back to the dense tick and the serve keeps going.
        if let Some(plans) = plans {
            if plans.len() != total {
                return Err(GpuModelError::Unsupported(format!(
                    "verify: {} plans for {total} verify rows",
                    plans.len()
                )));
            }
            if !self.exec.has_sample_rows() {
                return Ok(None);
            }
            let mut trunc = false;
            for p in plans {
                match p {
                    crate::sampler::DevicePlan::Greedy
                    | crate::sampler::DevicePlan::Categorical { .. } => {}
                    crate::sampler::DevicePlan::TruncCat { .. } => trunc = true,
                    // see the doc comment: mode-0 rows would keep whatever the
                    // pick plane held
                    crate::sampler::DevicePlan::RsVerify { .. }
                    | crate::sampler::DevicePlan::RsTrunc { .. } => return Ok(None),
                }
            }
            if trunc && !(self.exec.has_sample_rows_t() && self.exec.has_sample_rows_p()) {
                return Ok(None);
            }
        }
        if self.verify.is_none() {
            let band = self.band.is_some();
            let v = Verify::new(&self.exec, &self.cfg, self.slots, self.max_tokens, band)?;
            self.verify = Some(Box::new(v));
        }
        if total > self.verify.as_ref().expect("built").rows_cap {
            return Ok(None);
        }
        self.verify_save(&reqs.iter().map(|r| r.0).collect::<Vec<_>>())?;
        let mut runs = Vec::with_capacity(reqs.len());
        let mut ids = Vec::with_capacity(total);
        for (slot, pos, chunk) in reqs {
            self.stream[*slot].extend(chunk.iter().map(|&t| t as i64));
            runs.push(Run {
                slot: *slot,
                off: ids.len(),
                len: chunk.len(),
                row0: *pos,
            });
            ids.extend_from_slice(chunk);
        }
        self.cur_slots = runs
            .iter()
            .flat_map(|r| std::iter::repeat_n(r.slot, r.len))
            .collect();
        self.stage_inputs_runs_ids(&ids, &runs, 0)?;
        self.cur_runs = runs.clone();
        self.walk_qsa = self.qsa_for_runs(&runs);
        self.gdn_fold_begin(&runs)?;
        if let Some(b) = self.band.as_mut() {
            b.stage(
                &self.exec,
                runs.iter().map(|r| (r.slot, r.off, r.len, r.row0)),
            )?;
        }
        let vf = self.verify.as_mut().expect("built");
        vf.stage_captures(&self.exec, &self.cfg, &self.sc, total)?;
        vf.margins = margins;
        vf.active = true;
        let walked = self.device_walk(total, Phase::PrefillRuns);
        let vf = self.verify.as_mut().expect("built");
        vf.active = false;
        vf.unstage_captures();
        self.cur_runs.clear();
        walked?;
        Ok(Some(runs))
    }

    /// Commit `counts[i]` rows of verify run i: the drafter catches up on
    /// them, a held round advances every slot's recurrence over them, and a
    /// run that did not keep every row rolls the rest of its carried state
    /// back to the state after them.
    fn verify_commit(&mut self, runs: &[Run], counts: &[usize]) -> Result<(), GpuModelError> {
        for (r, &c) in runs.iter().zip(counts) {
            self.mtp_note_verify(r.slot, r.off, r.row0, c)?;
        }
        if self.verify.as_ref().is_some_and(|v| v.rows.hold) {
            // a reply checkpoint inside the round is rebuilt from the
            // pre-round state, which the advance below moves on
            let every = self.reply_ckpt_every();
            for (r, &c) in runs.iter().zip(counts) {
                if self.reply_track[r.slot]
                    && reply_cut(r.row0, c, every).is_some_and(|cut| cut != r.row0 + c)
                {
                    self.save_gdn_state(r.slot)?;
                }
            }
            if self.verify.as_ref().is_some_and(|v| v.fold) {
                // the next walk replays them (`gdn_fold_begin`), or the next
                // other reader of the state settles them (`gdn_settle`)
                let vf = self.verify.as_mut().expect("built");
                for (r, &c) in runs.iter().zip(counts) {
                    vf.carry[r.slot] = (r.off as u32, c as u32);
                }
            } else {
                self.verify_advance(runs, counts)?;
            }
        }
        let mut cp = Copies::new(&self.exec);
        for (r, &c) in runs.iter().zip(counts) {
            if c < r.len {
                self.verify_rollback(r.slot, r.off, r.row0, c, r.len, &mut cp)?;
            }
            self.pos[r.slot] = r.row0 + c;
        }
        cp.run(&self.exec, &mut self.verify.as_mut().expect("built").desc)?;
        self.mtp_flush()?;
        self.reply_after_spec(runs, counts)
    }

    /// Before a folding verify walk: settle the carries of slots this round
    /// does not walk (their rows sit in `cap_*`, which the walk is about to
    /// reuse), move the rest to `prev_*` by swapping the plane sets, and stage
    /// the walk's run-ordered carry table.
    fn gdn_fold_begin(&mut self, runs: &[Run]) -> Result<(), GpuModelError> {
        if !self.verify.as_ref().is_some_and(|v| v.fold) {
            return Ok(());
        }
        let mut walking = vec![false; self.slots];
        for r in runs {
            walking[r.slot] = true;
        }
        self.gdn_settle_where(|s| !walking[s])?;
        let vf = self.verify.as_mut().expect("built");
        std::mem::swap(&mut vf.cap_q, &mut vf.prev_q);
        std::mem::swap(&mut vf.cap_k, &mut vf.prev_k);
        std::mem::swap(&mut vf.cap_v, &mut vf.prev_v);
        std::mem::swap(&mut vf.cap_g, &mut vf.prev_g);
        std::mem::swap(&mut vf.cap_b, &mut vf.prev_b);
        let offs: Vec<u32> = runs.iter().map(|r| vf.carry[r.slot].0).collect();
        let lens: Vec<u32> = runs.iter().map(|r| vf.carry[r.slot].1).collect();
        for r in runs {
            vf.carry[r.slot] = (0, 0);
        }
        self.exec.upload_u32(&offs, &mut vf.c_off)?;
        self.exec.upload_u32(&lens, &mut vf.c_len)?;
        Ok(())
    }

    /// Advance every slot with a pending carry over its kept rows (slot 1087
    /// with no rows of its own: the commit the fold deferred). Every reader
    /// of the GDN state other than the verify walk calls this first.
    pub(super) fn gdn_settle(&mut self) -> Result<(), GpuModelError> {
        self.gdn_settle_where(|_| true)
    }

    /// `gdn_settle` for one slot: the per-slot readers (a reply checkpoint, a
    /// prefix publish or resume, a slot reset), which must not land the
    /// other slots' carries a verify round is about to fold.
    pub(super) fn gdn_settle_slot(&mut self, slot: usize) -> Result<(), GpuModelError> {
        self.gdn_settle_where(|s| s == slot)
    }

    fn gdn_settle_where(&mut self, pick: impl Fn(usize) -> bool) -> Result<(), GpuModelError> {
        if self.band_settle(&pick)? {
            return Ok(());
        }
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
        let due: Vec<usize> = (0..vf.carry.len())
            .filter(|&s| vf.carry[s].1 > 0 && pick(s))
            .collect();
        if due.is_empty() {
            return Ok(());
        }
        let slots: Vec<u32> = due.iter().map(|&s| s as u32).collect();
        let offs: Vec<u32> = due.iter().map(|&s| vf.carry[s].0).collect();
        let lens: Vec<u32> = due.iter().map(|&s| vf.carry[s].1).collect();
        e.upload_u32(&slots, &mut vf.s_slot)?;
        e.upload_u32(&offs, &mut vf.s_coff)?;
        e.upload_u32(&lens, &mut vf.s_clen)?;
        for (li, state) in recur.iter_mut().enumerate().take(c.n_layer) {
            let Some(state) = state.as_mut() else {
                continue;
            };
            if vf.cap_q[li].is_none() {
                continue;
            }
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
                c.gdn_v_heads,
                c.gdn_k_dim,
            )?;
            if !walked {
                return Err(GpuModelError::Unsupported(
                    "verify: the GDN settle declined after its probe".into(),
                ));
            }
        }
        for &s in &due {
            vf.carry[s] = (0, 0);
        }
        Ok(())
    }

    /// The held round's GDN commit: every run's slot advanced over the
    /// `counts[i]` rows it kept, from the pre-round state the walk left in the
    /// arena - one slot 599 launch a layer for all the round's runs, the
    /// rollback replay's form (no norm, only the state is kept), off the
    /// capture planes. Those rows are the walk's own and slot 1080 carried
    /// the state through them as slot 599 does, so this is the state the
    /// store-form walk plus a rollback leaves, bit for bit.
    fn verify_advance(&mut self, runs: &[Run], counts: &[usize]) -> Result<(), GpuModelError> {
        let Self {
            exec: e,
            cfg: c,
            recur,
            sc,
            verify,
            ..
        } = self;
        let vf: &mut Verify = verify.as_mut().expect("built");
        let slots: Vec<u32> = runs.iter().map(|r| r.slot as u32).collect();
        let offs: Vec<u32> = runs.iter().map(|r| r.off as u32).collect();
        let lens: Vec<u32> = counts.iter().map(|&n| n as u32).collect();
        e.upload_u32(&slots, &mut vf.c_slot)?;
        e.upload_u32(&offs, &mut vf.c_off)?;
        e.upload_u32(&lens, &mut vf.c_len)?;
        for (li, state) in recur.iter_mut().enumerate().take(c.n_layer) {
            let Some(state) = state.as_mut() else {
                continue;
            };
            if vf.cap_q[li].is_none() {
                continue;
            }
            let walked = e.gated_delta_recurrent_runs_slots(
                gdn_plane(&vf.cap_q, li),
                gdn_plane(&vf.cap_k, li),
                gdn_plane(&vf.cap_v, li),
                gdn_plane(&vf.cap_g, li),
                gdn_plane(&vf.cap_b, li),
                state,
                &mut sc.d_dattn,
                &vf.c_off,
                &vf.c_len,
                &vf.c_slot,
                None,
                runs.len(),
                c.gdn_v_heads,
                c.gdn_k_dim,
            )?;
            if !walked {
                // the build probed this form; a decline now is a pack bug
                return Err(GpuModelError::Unsupported(
                    "verify: the held commit's replay declined after its probe".into(),
                ));
            }
        }
        Ok(())
    }

    /// A round committed `counts[i]` rows of run i: the reply checkpoint a
    /// decode tick takes at every boundary it reaches, for the boundary this
    /// round reached (`reply_cut`). When the round ends on the boundary the
    /// committed state is the checkpoint's; when it runs past it, the state
    /// at the boundary is rebuilt from the round's own planes. Without this a
    /// speculating reply checkpointed only on its non-spec ticks - with MTP
    /// on, next to never - and the next turn re-prefilled the whole reply.
    fn reply_after_spec(&mut self, runs: &[Run], counts: &[usize]) -> Result<(), GpuModelError> {
        let every = self.reply_ckpt_every();
        for (r, &c) in runs.iter().zip(counts) {
            self.qsa_dense_guard(r.slot);
            if !self.reply_track[r.slot] {
                continue;
            }
            let Some(cut) = reply_cut(r.row0, c, every) else {
                continue;
            };
            if cut == r.row0 + c {
                self.reply_snapshot(r.slot)?;
            } else {
                self.reply_snapshot_mid(r, cut)?;
            }
        }
        Ok(())
    }

    /// The reply checkpoint at `cut`, a boundary run `r` committed
    /// `cut - r.row0` rows into and then passed. On the band each GDN layer's
    /// state there is one launch off its rows (`GdnBand::leave_into`), also
    /// for a run that ends at `cut`. Without it the state is rebuilt
    /// in the prefix cache's staging blob from what the round keeps for a
    /// rollback, and committed into a reserved checkpoint's pages: each GDN
    /// recurrence is the pre-round copy re-advanced over those rows through
    /// the rollback's decode-exact replay, each conv window the last k-1 rows
    /// of [pre-round window ; those rows' conv inputs], and the PLE ring the
    /// live one with the slots of the positions past `cut` taken back from
    /// the pre-round copy (a chunk never exceeds the ring, so every such slot
    /// held a position before the round). The live state is not touched.
    pub(super) fn reply_snapshot_mid(&mut self, r: &Run, cut: usize) -> Result<(), GpuModelError> {
        let (slot, pos0) = (r.slot, r.row0);
        if self.stream[slot].len() < cut + 2 {
            self.reply_track[slot] = false;
            return Ok(());
        }
        {
            let Self {
                exec: e,
                cfg: c,
                layers,
                recur,
                gdn_win,
                band,
                ple_win,
                sc,
                verify,
                prefix,
                lane_swapped,
                ..
            } = self;
            let Some(pc) = prefix.as_mut() else {
                return Ok(());
            };
            let mut sink = pc.ckpt_sink();
            let ord = match band.as_mut() {
                Some(b) => {
                    let run = (usize::from(*lane_swapped), slot, cut);
                    b.leave_into(e, c, layers, recur, gdn_win, run, &mut sink)?
                }
                None => {
                    let vf = verify.as_mut().expect("a round just ran");
                    replay_into(e, c, sc, vf, r, cut - pos0, &mut sink)?
                }
            };
            if let Some(ring) = ple_win.as_ref() {
                let hw = c.hc_width();
                let wrows = (c.ple_conv - 1) * PLE_DILATION;
                let pbase = slot * wrows * hw;
                let po = sink.ple_off(0, ord);
                e.copy_region(ring, pbase, &mut *sink.pool, po, wrows * hw)?;
                let sh = verify.as_ref().and_then(|v| v.sh_ring.as_ref());
                for q in cut..pos0 + r.len {
                    let ri = q % wrows;
                    let sh = sh.expect("a round just ran");
                    e.copy_region(sh, pbase + ri * hw, &mut *sink.pool, po + ri * hw, hw)?;
                }
            }
        }
        let tokens: Vec<u32> = self.stream[slot][2..2 + cut]
            .iter()
            .map(|&t| t as u32)
            .collect();
        // the radix's keys, as `reply_snapshot` hands its own on: the attach
        // and `reply_filed` below walk the radix by these tokens, and a
        // picture's rows stand under their keys there (`prefix_publish`
        // keys what it is given; they do not)
        let tokens = multimodal::keyed(self.mm[slot].as_deref(), &tokens).into_owned();
        let Some(pc) = self.prefix.as_mut() else {
            return Ok(());
        };
        let Some(idx) = pc.reserve_ckpt(&mut self.pages) else {
            return Ok(());
        };
        if let Err(err) = pc.commit_record(&self.exec, &self.pages, idx) {
            pc.recycle_ckpt(idx, &mut self.pages);
            return Err(err);
        }
        // the reply's pages up to the cut under the radix, then the
        // checkpoint on the node that ends there
        if let Err(err) = self.prefix_publish(slot, &tokens, cut, false) {
            self.recycle_reserved(&[(cut, idx)]);
            return Err(err);
        }
        let pc = self.prefix.as_mut().expect("checked above");
        if pc.attach_reply(&tokens, cut, idx, &mut self.pages) {
            self.reply_filed(slot, &tokens, cut, idx);
        }
        Ok(())
    }

    /// Copy `slot`'s GDN recurrence state into the pre-round planes.
    fn save_gdn_state(&mut self, slot: usize) -> Result<(), GpuModelError> {
        let Self {
            exec: e,
            cfg: c,
            recur,
            verify,
            ..
        } = self;
        let vf: &mut Verify = verify.as_mut().expect("built");
        let st = super::st_words(c.gdn_v_heads * c.gdn_k_dim * c.gdn_v_dim);
        for (s, d) in recur.iter().zip(vf.sh_state.iter_mut()).take(c.n_layer) {
            if let (Some(s), Some(d)) = (s.as_ref(), d.as_mut()) {
                e.copy_region(s, slot * st, d, slot * st, st)?;
            }
        }
        Ok(())
    }

    /// Copy the slots' carried state before a verify walk moves it - all but
    /// the GDN recurrence when the walk holds it - in one batched copy.
    fn verify_save(&mut self, slots: &[usize]) -> Result<(), GpuModelError> {
        let Self {
            exec: e,
            cfg: c,
            recur,
            gdn_win,
            ple_win,
            verify,
            ..
        } = self;
        let vf: &mut Verify = verify.as_mut().expect("built");
        let st = super::st_words(c.gdn_v_heads * c.gdn_k_dim * c.gdn_v_dim);
        let wl = (c.gdn_conv - 1) * c.gdn_qkv_rows();
        let pl = (c.ple_conv - 1) * PLE_DILATION * c.hc_width();
        let mut cp = Copies::new(e);
        for &slot in slots {
            for li in 0..c.n_layer {
                if !vf.rows.hold
                    && let (Some(s), Some(d)) = (recur[li].as_ref(), vf.sh_state[li].as_mut())
                {
                    cp.add(e, s, slot * st, d, slot * st, st)?;
                }
                if let (Some(s), Some(d)) = (gdn_win[li].as_ref(), vf.sh_win[li].as_mut()) {
                    cp.add(e, s, slot * wl, d, slot * wl, wl)?;
                }
            }
            if let (Some(s), Some(d)) = (ple_win.as_ref(), vf.sh_ring.as_mut()) {
                cp.add(e, s, slot * pl, d, slot * pl, pl)?;
            }
        }
        cp.run(e, &mut vf.desc)?;
        Ok(())
    }

    /// Put `slot` back to the state after `acc` of the `len` rows it walked
    /// from `pos` (run rows at `off` of the capture planes). A held round's
    /// recurrence is already there (`verify_advance`); the window and ring
    /// copies go on `cp`, run once for every rolled-back slot.
    #[allow(clippy::too_many_arguments)]
    fn verify_rollback(
        &mut self,
        slot: usize,
        off: usize,
        pos: usize,
        acc: usize,
        len: usize,
        cp: &mut Copies,
    ) -> Result<(), GpuModelError> {
        let Self {
            exec: e,
            cfg: c,
            recur,
            gdn_win,
            ple_win,
            sc,
            verify,
            stream,
            band,
            ..
        } = self;
        let vf: &mut Verify = verify.as_mut().expect("built");
        let (hv, kd) = (c.gdn_v_heads, c.gdn_k_dim);
        let (kdim, vdim) = (hv * kd, hv * c.gdn_v_dim);
        let st = super::st_words(hv * kd * c.gdn_v_dim);
        let (qr, km1) = (c.gdn_qkv_rows(), c.gdn_conv - 1);
        let wl = km1 * qr;
        // pre-round rows the window keeps, and accepted rows it takes
        let keep_old = km1.saturating_sub(acc);
        let take_new = km1 - keep_old;
        // (the band's rows stay where they are: the next walk writes over those
        // the round gave back)
        let replayed = if band.is_some() { 0 } else { c.n_layer };
        for li in 0..replayed {
            let (Some(state), Some(win)) = (recur[li].as_mut(), gdn_win[li].as_mut()) else {
                continue;
            };
            let plane = |v| gdn_plane(v, li);
            // a held round's recurrence is already there (`verify_advance`)
            if !vf.rows.hold {
                e.copy_region(plane(&vf.sh_state), slot * st, state, slot * st, st)?;
                if verify_exact_on() {
                    // the walk advanced each row through the decode tick's entry,
                    // so the replay does too: the state left is the one `acc`
                    // decode ticks leave, bit for bit
                    e.upload_u32(&[slot as u32], &mut vf.rows.slot)?;
                    e.upload_u32(&[off as u32], &mut vf.rows.run_off)?;
                    e.upload_u32(&[acc as u32], &mut vf.rows.run_len)?;
                    // one launch over the accepted rows, straight off the capture
                    // planes (slot 599, no norm: only the state is kept); the
                    // per-row replay below is its fallback
                    let walked = e.gated_delta_recurrent_runs_slots(
                        gdn_plane(&vf.cap_q, li),
                        gdn_plane(&vf.cap_k, li),
                        gdn_plane(&vf.cap_v, li),
                        gdn_plane(&vf.cap_g, li),
                        gdn_plane(&vf.cap_b, li),
                        state,
                        &mut sc.d_dattn,
                        &vf.rows.run_off,
                        &vf.rows.run_len,
                        &vf.rows.slot,
                        None,
                        1,
                        hv,
                        kd,
                    )?;
                    for t in 0..if walked { 0 } else { acc } {
                        let rw = &mut vf.rows;
                        e.copy_region(
                            gdn_plane(&vf.cap_q, li),
                            (off + t) * kdim,
                            &mut rw.q,
                            0,
                            kdim,
                        )?;
                        e.copy_region(
                            gdn_plane(&vf.cap_k, li),
                            (off + t) * kdim,
                            &mut rw.k,
                            0,
                            kdim,
                        )?;
                        e.copy_region(
                            gdn_plane(&vf.cap_v, li),
                            (off + t) * vdim,
                            &mut rw.v,
                            0,
                            vdim,
                        )?;
                        e.copy_region(gdn_plane(&vf.cap_g, li), (off + t) * hv, &mut rw.g, 0, hv)?;
                        e.copy_region(gdn_plane(&vf.cap_b, li), (off + t) * hv, &mut rw.b, 0, hv)?;
                        e.gated_delta_recurrent_slots(
                            &rw.q,
                            &rw.k,
                            &rw.v,
                            &rw.g,
                            &rw.b,
                            &rw.slot,
                            state,
                            &mut rw.attn,
                            1,
                            hv,
                            kd,
                        )?;
                    }
                } else {
                    e.copy_region(plane(&vf.cap_q), off * kdim, &mut sc.d_dq, 0, acc * kdim)?;
                    e.copy_region(plane(&vf.cap_k), off * kdim, &mut sc.d_dk, 0, acc * kdim)?;
                    e.copy_region(plane(&vf.cap_v), off * vdim, &mut sc.d_dv, 0, acc * vdim)?;
                    e.copy_region(plane(&vf.cap_g), off * hv, &mut sc.d_g, 0, acc * hv)?;
                    e.copy_region(plane(&vf.cap_b), off * hv, &mut sc.d_beta, 0, acc * hv)?;
                    e.gated_delta_recurrent_at(
                        &sc.d_dq,
                        &sc.d_dk,
                        &sc.d_dv,
                        &sc.d_g,
                        &sc.d_beta,
                        state,
                        slot * hv * kd * kd,
                        &mut sc.d_dattn,
                        acc,
                        hv,
                        kd,
                    )?;
                }
            }
            // the window straight from the pre-round copy and the capture -
            // neither is the live window, so the rows land in place
            if keep_old > 0 {
                cp.add(
                    e,
                    plane(&vf.sh_win),
                    slot * wl + acc * qr,
                    win,
                    slot * wl,
                    keep_old * qr,
                )?;
            }
            cp.add(
                e,
                plane(&vf.cap_qkv),
                (off + acc - take_new) * qr,
                win,
                slot * wl + keep_old * qr,
                take_new * qr,
            )?;
        }
        if let (Some(ring), Some(sh)) = (ple_win.as_mut(), vf.sh_ring.as_ref()) {
            let hw = c.hc_width();
            let wrows = (c.ple_conv - 1) * PLE_DILATION;
            let pbase = slot * wrows * hw;
            for q in pos + acc..pos + len {
                let ri = q % wrows;
                cp.add(e, sh, pbase + ri * hw, ring, pbase + ri * hw, hw)?;
            }
        }
        stream[slot].truncate(2 + pos + acc);
        Ok(())
    }
}

/// Run `r`'s GDN layers at the state after its first `n` rows, rebuilt into
/// `sink`'s record from what a round without the band keeps for a rollback:
/// each recurrence is the pre-round copy re-advanced over those rows through
/// the rollback's decode-exact replay, each conv window the last k-1 rows of
/// [pre-round window ; those rows' conv inputs]. How many layers there were.
fn replay_into(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    vf: &mut Verify,
    r: &Run,
    n: usize,
    sink: &mut super::super::prefix::CkptSink<'_>,
) -> Result<usize, GpuModelError> {
    let (slot, off) = (r.slot, r.off);
    let (hv, kd) = (c.gdn_v_heads, c.gdn_k_dim);
    let (kdim, vdim) = (hv * kd, hv * c.gdn_v_dim);
    let st = super::st_words(hv * kd * c.gdn_v_dim);
    let (qr, km1) = (c.gdn_qkv_rows(), c.gdn_conv - 1);
    let wl = km1 * qr;
    let keep_old = km1.saturating_sub(n);
    let take_new = km1 - keep_old;
    if verify_exact_on() {
        // the replay's one-run table: this run's first n rows, onto
        // the scratch plane's only slot
        e.upload_u32(&[0], &mut vf.rows.slot)?;
        e.upload_u32(&[off as u32], &mut vf.rows.run_off)?;
        e.upload_u32(&[n as u32], &mut vf.rows.run_len)?;
    }
    let mut ord = 0usize;
    for li in 0..c.n_layer {
        if vf.sh_state[li].is_none() {
            continue;
        }
        e.copy_region(
            gdn_plane(&vf.sh_state, li),
            slot * st,
            &mut vf.snap_state,
            0,
            st,
        )?;
        if verify_exact_on() {
            let walked = e.gated_delta_recurrent_runs_slots(
                gdn_plane(&vf.cap_q, li),
                gdn_plane(&vf.cap_k, li),
                gdn_plane(&vf.cap_v, li),
                gdn_plane(&vf.cap_g, li),
                gdn_plane(&vf.cap_b, li),
                &mut vf.snap_state,
                &mut sc.d_dattn,
                &vf.rows.run_off,
                &vf.rows.run_len,
                &vf.rows.slot,
                None,
                1,
                hv,
                kd,
            )?;
            for t in 0..if walked { 0 } else { n } {
                let rw = &mut vf.rows;
                let row = off + t;
                e.copy_region(gdn_plane(&vf.cap_q, li), row * kdim, &mut rw.q, 0, kdim)?;
                e.copy_region(gdn_plane(&vf.cap_k, li), row * kdim, &mut rw.k, 0, kdim)?;
                e.copy_region(gdn_plane(&vf.cap_v, li), row * vdim, &mut rw.v, 0, vdim)?;
                e.copy_region(gdn_plane(&vf.cap_g, li), row * hv, &mut rw.g, 0, hv)?;
                e.copy_region(gdn_plane(&vf.cap_b, li), row * hv, &mut rw.b, 0, hv)?;
                e.gated_delta_recurrent_slots(
                    &rw.q,
                    &rw.k,
                    &rw.v,
                    &rw.g,
                    &rw.b,
                    &rw.slot,
                    &mut vf.snap_state,
                    &mut rw.attn,
                    1,
                    hv,
                    kd,
                )?;
            }
        } else {
            let plane = |v| gdn_plane(v, li);
            e.copy_region(plane(&vf.cap_q), off * kdim, &mut sc.d_dq, 0, n * kdim)?;
            e.copy_region(plane(&vf.cap_k), off * kdim, &mut sc.d_dk, 0, n * kdim)?;
            e.copy_region(plane(&vf.cap_v), off * vdim, &mut sc.d_dv, 0, n * vdim)?;
            e.copy_region(plane(&vf.cap_g), off * hv, &mut sc.d_g, 0, n * hv)?;
            e.copy_region(plane(&vf.cap_b), off * hv, &mut sc.d_beta, 0, n * hv)?;
            e.gated_delta_recurrent_at(
                &sc.d_dq,
                &sc.d_dk,
                &sc.d_dv,
                &sc.d_g,
                &sc.d_beta,
                &mut vf.snap_state,
                0,
                &mut sc.d_dattn,
                n,
                hv,
                kd,
            )?;
        }
        let so = sink.state_off(0, ord);
        e.copy_region(&vf.snap_state, 0, &mut *sink.pool, so, st)?;
        let wo = sink.win_off(0, ord);
        for j in 0..keep_old {
            e.copy_region(
                gdn_plane(&vf.sh_win, li),
                slot * wl + (n + j) * qr,
                &mut *sink.pool,
                wo + j * qr,
                qr,
            )?;
        }
        e.copy_region(
            gdn_plane(&vf.cap_qkv, li),
            (off + n - take_new) * qr,
            &mut *sink.pool,
            wo + keep_old * qr,
            take_new * qr,
        )?;
        ord += 1;
    }
    Ok(ord)
}

/// A verify walk's GDN rows through the decode tick's own recurrence entry,
/// one row per call in run order, so each row's state update and gated norm
/// land exactly where the tick that decodes that token lands. The runs walk
/// plus the separate norm agree with it only to the last ulp (12 of 6144
/// elements at 1.5e-8 on layer 0, exactness probe 2026-09-14), and a near-tie
/// does not survive that. The conv, the split and the gates before it are
/// already row-invariant. One launch for every row where the pack carries
/// slot 599 (the slots kernel's per-token body over the runs); the per-row
/// calls - 8 launches a row a layer - are the fallback.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_gdn_rows(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::GdnW,
    sc: &mut Scratch,
    state: &mut CudaSlice<f32>,
    vr: &mut VerifyRows,
    carry: Option<GdnCarry<'_>>,
    runs: &[Run],
) -> Result<(), GpuModelError> {
    let (hv, kd, vd) = (c.gdn_v_heads, c.gdn_k_dim, c.gdn_v_dim);
    if let Some(cv) = carry.filter(|_| vr.hold) {
        // the held walk with the previous round's commit folded in (slot 1087)
        let walked = e.gated_delta_recurrent_runs_slots_hold_carry(
            [&sc.d_dq, &sc.d_dk, &sc.d_dv, &sc.d_g, &sc.d_beta],
            cv.planes,
            state,
            &mut sc.d_core,
            (&sc.d_run_off, &sc.d_run_len, &sc.d_run_slot),
            cv.c_off,
            cv.c_len,
            Some((&sc.d_zg, &w.norm.buf, c.eps)),
            runs.len(),
            hv,
            kd,
        )?;
        if !walked {
            return Err(GpuModelError::Unsupported(
                "verify: the folded GDN walk declined after its probe".into(),
            ));
        }
        return Ok(());
    }
    if vr.hold {
        // slot 599's rows with the state left as it was: the commit advances
        // it over the rows each slot keeps (`verify_advance`)
        let walked = e.gated_delta_recurrent_runs_slots_hold(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_g,
            &sc.d_beta,
            state,
            &mut sc.d_core,
            &sc.d_run_off,
            &sc.d_run_len,
            &sc.d_run_slot,
            Some((&sc.d_zg, &w.norm.buf, c.eps)),
            runs.len(),
            hv,
            kd,
        )?;
        if !walked {
            // probed at build: a decline now is a pack bug, and the per-row
            // calls below would move the state the commit advances again
            return Err(GpuModelError::Unsupported(
                "verify: the held GDN walk declined after its probe".into(),
            ));
        }
        return Ok(());
    }
    // One launch for every run's rows where the pack carries slot 599 - the
    // DecodeBatch arm's slots_gn body token for token over the walk's own
    // staged planes and run tables. It declines exactly where slots_gn does,
    // and then the per-row calls below take the tick's fallback too.
    if e.gated_delta_recurrent_runs_slots(
        &sc.d_dq,
        &sc.d_dk,
        &sc.d_dv,
        &sc.d_g,
        &sc.d_beta,
        state,
        &mut sc.d_core,
        &sc.d_run_off,
        &sc.d_run_len,
        &sc.d_run_slot,
        Some((&sc.d_zg, &w.norm.buf, c.eps)),
        runs.len(),
        hv,
        kd,
    )? {
        return Ok(());
    }
    let (kdim, vdim, zr) = (hv * kd, hv * vd, c.gdn_z_rows());
    for r in runs {
        e.upload_u32(&[r.slot as u32], &mut vr.slot)?;
        for t in 0..r.len {
            let row = r.off + t;
            e.copy_region(&sc.d_dq, row * kdim, &mut vr.q, 0, kdim)?;
            e.copy_region(&sc.d_dk, row * kdim, &mut vr.k, 0, kdim)?;
            e.copy_region(&sc.d_dv, row * vdim, &mut vr.v, 0, vdim)?;
            e.copy_region(&sc.d_g, row * hv, &mut vr.g, 0, hv)?;
            e.copy_region(&sc.d_beta, row * hv, &mut vr.b, 0, hv)?;
            e.copy_region(&sc.d_zg, row * zr, &mut vr.z, 0, zr)?;
            // the DecodeBatch arm's calls at n = 1, fallback included
            let done = e.gated_delta_recurrent_slots_gn(
                &vr.q,
                &vr.k,
                &vr.v,
                &vr.g,
                &vr.b,
                &vr.slot,
                state,
                &mut vr.core,
                &vr.z,
                &w.norm.buf,
                None,
                c.eps,
                1,
                hv,
                kd,
            )?;
            if !done {
                e.gated_delta_recurrent_slots(
                    &vr.q,
                    &vr.k,
                    &vr.v,
                    &vr.g,
                    &vr.b,
                    &vr.slot,
                    state,
                    &mut vr.attn,
                    1,
                    hv,
                    kd,
                )?;
                e.q4x_gdn_gated_norm(
                    &vr.attn,
                    &vr.z,
                    &w.norm.buf,
                    &mut vr.core,
                    None,
                    hv,
                    vd,
                    c.eps,
                )?;
            }
            e.copy_region(&vr.core, 0, &mut sc.d_core, row * vdim, vdim)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::copy_margin;

    /// A reach the copy cannot take - one with no end, past the copy's widest
    /// margin, no number - is no margin: the round makes its logits.
    #[test]
    fn a_margin_is_a_reach_the_copy_takes() {
        assert_eq!(copy_margin(0.7 * 400f32.ln()), Some(7));
        assert_eq!(copy_margin(0.0), Some(2));
        assert_eq!(copy_margin(f32::NEG_INFINITY), Some(2));
        assert_eq!(copy_margin(29.0), Some(31));
        assert_eq!(copy_margin(29.5), None);
        assert_eq!(copy_margin(f32::INFINITY), None);
        assert_eq!(copy_margin(f32::NAN), None);
    }
}
