//! Chunked prefill for Flash-Next: the scheduler's MIXED tick.
//!
//! Before this the lane served admissions through the classic blocking
//! prefill (`forward_prefill_batch`): every live stream froze until the whole
//! admitted wave had walked. Now a prompt is queued at `prefill_begin` and
//! advanced a budgeted span per tick in the SAME walk as the live decode rows
//! (Sarathi-Serve's stall-free batching; one weight stream per tick, which on
//! a 512-routed-expert model is most of a tick's cost).
//!
//! The decode rows (one token each for distinct slots, at their own
//! positions) run as their OWN decode tick - the batched decode walk, its
//! captured graph and all - and the prompt spans then walk alone: the
//! single-slot walk for one span, else the prefill wave's
//! (`Phase::PrefillRuns`, each span a run continuing its prompt's carried
//! state from its cursor, the `row0` arms a prefix-cache resume uses). So a
//! stream's tokens are the decode tick's bits whether or not a prompt is
//! being admitted beside it, and the prompt rows walk as on an idle tick
//! (their hc state in f16). The price is the band's weights streaming a
//! second time - one decode tick per mixed tick. In ONE walk (the decode
//! rows leading, `walk_lead` sending their carried-state ops and attention
//! to the decode entries; `PADDOCK_Q4X_BAND_FUSED=1`) the band's dense and
//! MoE planes ran at the walk's width, another arithmetic class: up to ~3
//! logits off the tick, and a rider's greedy stream parted from its own at a
//! near-tie. Either way decode logits sit at `d_out` rows `[0, nd)`, then one
//! row per span.
//!
//! Span geometry: FIFO over the queue under the tick's row budget, a span
//! never past its walk's bound (`piece_bound`: the single-slot walk's pieces,
//! so both walk a prompt alike). A span that starts on a page boundary takes
//! its prompt's checkpoint cuts (`prefix::ckpt_cuts`: the last two page
//! boundaries and the back-off one) IN the walk (`walk_cuts`): alone, the
//! single-slot walk exactly as `prefill_from` takes them - an idle server's
//! lone prompt runs the walk it always did, from where an exact re-send can
//! start it again (`walk_origin`: the resume point, or a checkpoint filed at
//! the walk boundary it starts on) - and beside other spans, a runs walk
//! whose GDN layers walk each run on the single-sequence lane (gdn_runs.rs),
//! while staging blobs last. No walk of one prompt repeats a packed walk, so
//! a packed walk's cuts attach as resume points of their own. A span that
//! cannot take its cuts inside stops at the next one, so the carried state
//! can be snapshotted there.
//!
//! Which prompts share a walk: a head that finishes in it shares it only
//! with prompts that finish in it too - a burst of short prompts streams its
//! first tokens after one walk instead of one walk each - since another
//! prompt's rows would hold the head's first token back a whole walk for no
//! first token of their own; a head whose rest crosses a walk boundary walks
//! to its end alone first (`head_finishes_alone`). A head that does not
//! finish takes the walk to its boundary and the prompts behind it take the
//! rows it leaves.
//!
//! The row budget comes from the scheduler, which is also where the
//! long-context tick pacer (crate::pacing) sizes it; `prefill_queue` and
//! `prefill_tick_cap` are its view.

use super::{Phase, Qwen4ExpGpu, Run};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::prefix_cache::BLOCK_TOKENS;

/// Fewest rows a second prompt's span brings into a walk on a pack without
/// the runs walk's own GDN lane (see `mixed_walk_rest`).
const RUNS_MIN_ROWS: usize = 1024;

/// A tick's fixed cost in prompt rows: the walk's weight stream, the decode
/// tick beside it and the host's share, over a prompt row's own cost - about
/// 0.2 s against 0.19 ms a row for Qwen4-35B-A3B Q8_0 on GB10. Sizes the
/// walks a burst of short prompts finishes in (`finisher_rows`).
const TICK_FIXED_ROWS: usize = 1024;

/// One prompt queued for chunked prefill.
pub(super) struct ChunkedPrefill {
    slot: usize,
    tokens: Vec<u32>,
    /// next row to walk; starts at the prefix-cache resume point
    cursor: usize,
    /// to be dropped once the span in flight is done with it
    /// (`prefill_give_up`)
    given_up: bool,
}

/// One prompt's span in a walk.
#[derive(Clone, Copy)]
pub(super) struct Span {
    slot: usize,
    from: usize,
    to: usize,
    /// the walk row its first token sits at
    off: usize,
    /// its row in `d_out` (the head's one row per run)
    out_row: usize,
    /// it finishes its prompt
    finishes: bool,
    /// its end is a checkpoint cut (snapshot there)
    at_cut: bool,
    /// it takes the cuts strictly inside it IN the walk (`span_end`)
    inwalk: bool,
}

/// A walked mixed tick, between the walk and its commit: `d_out` rows
/// `[0, nd)` hold the decode rows' logits and each finishing span's logits
/// sit at its `out_row`. Read what you need, then `mixed_commit`.
#[derive(Default)]
pub(super) struct MixedWalk {
    pub nd: usize,
    spans: Vec<Span>,
    /// in-walk checkpoints the walk wrote: (slot, cut, checkpoint index)
    reserved: Vec<(usize, usize, u32)>,
    /// several spans shared the walk: their cuts attach as a packed walk's
    /// (`PrefixCache::attach_shared`), not as a walk a re-send repeats
    packed: bool,
    /// prompts this tick finished in a walk of their own ahead of the mixed
    /// one (`head_through_cuts`), already committed: (slot, last logits,
    /// prompt rows)
    pub early: Vec<(usize, Vec<f32>, usize)>,
}

impl MixedWalk {
    /// The walk carries a span of `slot`'s prompt.
    pub(super) fn touches(&self, slot: usize) -> bool {
        self.spans.iter().any(|s| s.slot == slot)
    }

    /// The prompt rows the walk carries.
    pub(super) fn prompt_rows(&self) -> usize {
        self.spans.iter().map(|s| s.to - s.from).sum()
    }

    /// (slot, `d_out` row, prompt rows) per span that finished its prompt.
    pub(super) fn finishers<'a>(
        &'a self,
        g: &'a Qwen4ExpGpu,
    ) -> impl Iterator<Item = (usize, usize, usize)> + 'a {
        self.spans.iter().filter(|s| s.finishes).map(move |s| {
            let len = g
                .chunked
                .iter()
                .find(|c| c.slot == s.slot)
                .map_or(s.to, |c| c.tokens.len());
            (s.slot, s.out_row, len)
        })
    }
}

impl Qwen4ExpGpu {
    /// Chunked prefill is served once the pack carries the runs recurrence
    /// the mixed walk's prompt spans need. `PADDOCK_Q38FN_NO_CHUNKED=1` keeps
    /// the classic blocking wave (A/B).
    pub(super) fn chunked_supported(&self) -> bool {
        super::super::chunked_prefill_enabled() && self.exec.has_gated_delta_recurrent_runs()
    }

    /// Queue `tokens` for chunked prefill on `slot`. The admission prologue
    /// runs now - the prefix-cache consult restores the slot's carried state
    /// to the resume point (or the slot is reset), the drafter and the
    /// n-gram stream are primed - so a tick only has to move rows.
    pub(super) fn prefill_begin_impl(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
    ) -> Result<(), GpuModelError> {
        self.prefill_begin_planned(slot, tokens, None)
    }

    /// [`Self::prefill_begin_impl`] for a prompt that may carry pictures:
    /// `plan` resumes it on its radix keys and rides the slot until the
    /// prompt is in (each span's picture rows are spliced as it walks).
    pub(super) fn prefill_begin_planned(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        plan: Option<std::sync::Arc<super::multimodal::MmPlan>>,
    ) -> Result<(), GpuModelError> {
        if slot >= self.slots {
            return Err(GpuModelError::Unsupported(format!(
                "slot {slot} but this instance carries {}",
                self.slots
            )));
        }
        let n = tokens.len();
        if n == 0 || n > self.max_tokens {
            return Err(GpuModelError::Unsupported(format!(
                "prompt of {n} tokens; this lane is sized for 1..={}",
                self.max_tokens
            )));
        }
        // a queued entry for this slot is STALE (the scheduler keeps one
        // prompt per live slot - a duplicate means the old request died and
        // the slot was reused): evict it rather than wedge the slot
        self.chunked.retain(|c| c.slot != slot);
        if self.chunked.len() >= crate::service::max_chunks_inflight() {
            return Err(GpuModelError::Unsupported(
                "chunked prefill queue is full".into(),
            ));
        }
        let keys = super::multimodal::keyed(plan.as_deref(), &tokens).into_owned();
        let start = self.prefix_resume(slot, &keys)?;
        if start == 0 {
            self.reset_slot(slot)?;
        }
        self.mtp_begin(slot, start, plan.is_none().then_some(&tokens[..]))?;
        self.mm[slot] = plan;
        self.stream[slot] = vec![self.cfg.bos_id as i64; 2];
        self.stream[slot].extend(tokens.iter().map(|&i| i as i64));
        self.pos[slot] = start;
        self.chunked.push(ChunkedPrefill {
            slot,
            tokens,
            cursor: start,
            given_up: false,
        });
        Ok(())
    }

    /// Drop slot `slot`'s queued prompt (the client hung up). Nothing is in
    /// flight between ticks here, so this never has to defer; the slot's
    /// carried state is reset or restored by its next admission.
    pub(super) fn prefill_abort_impl(&mut self, slot: usize) -> bool {
        let n = self.chunked.len();
        self.chunked.retain(|c| c.slot != slot);
        if self.chunked.len() == n {
            return false;
        }
        self.mtp_clear(slot);
        self.mm[slot] = None;
        true
    }

    /// The service asked for slot `slot`'s prompt to be dropped while a span
    /// in flight walks it, and will ask again: no span goes on with it before
    /// that (`next_walk_unwaited`).
    pub(super) fn prefill_give_up(&mut self, slot: usize) {
        for c in self.chunked.iter_mut().filter(|c| c.slot == slot) {
            c.given_up = true;
        }
    }

    /// `Generator::prefill_queue`: FIFO, each prompt from its cursor.
    pub(super) fn prefill_queue_impl(&self) -> Vec<(usize, usize, usize)> {
        self.chunked
            .iter()
            .map(|c| (c.slot, c.cursor, c.tokens.len() - c.cursor))
            .collect()
    }

    /// `Generator::prefill_tick_cap`: the prompt rows one tick takes. With
    /// decode rows aboard, the lane's elected span (`chunk_rows`): each rider
    /// waits the whole tick for its token. With none, the whole walk - an
    /// idle tick has no one to stall, and a burst or a lone prompt walks as
    /// the wave and the single-slot walk always did.
    pub(super) fn prefill_tick_cap_impl(&self, decode_rows: usize) -> usize {
        // a walk carries at most walk_rows rows (the scratch's size); with
        // a context longer than that, the riderless tick walks it in pieces.
        // The decode rows take walk rows only when they ride IN the walk -
        // apart (the default), the prompt keeps the whole walk; taking theirs
        // stopped every span a few rows short of its walk boundary, and the
        // stub then made the next tick a runs walk
        let band_rows = if super::super::mixed_band_fused() {
            decode_rows
        } else {
            0
        };
        let room = self.walk_rows.saturating_sub(band_rows);
        if decode_rows == 0 {
            room
        } else {
            room.min(super::super::chunk_rows(self.cfg.qwen4, self.walk_rows))
        }
    }

    /// Which in-walk cuts this tick's walk can take: (a single-span walk's,
    /// a runs walk's). Both need the cache and the recurrence lane that
    /// stops at a cut row (`prefill_from`'s condition), with the decode rows
    /// walking apart; a runs walk also needs its own GDN lane (slots 1077 /
    /// 1078, gdn_runs.rs).
    fn inwalk_caps(&self, nd: usize) -> (bool, bool) {
        let one = self.prefix.is_some()
            && super::super::inwalk_ckpt_enabled()
            && self.exec.has_gated_delta_recurrent_pn()
            && super::super::gdn_pn_enabled()
            && (nd == 0 || !super::super::mixed_band_fused());
        (one, one && super::gdn_runs::cuts_ok(&self.exec, &self.cfg))
    }

    /// Whether a prompt walk takes the rows of a page together, so that a
    /// row's bits hang on which of them the walk holds: a narrow (f16) GDN
    /// state settles at every page's end, and a walk over halves
    /// ([`super::Halves`]) takes the recurrence sixteen rows at a time in
    /// either class of the state.
    fn walks_by_pages(&self) -> bool {
        crate::gpu::GpuExecutor::dn_state_esz() == 2 || self.sc.halves.is_some()
    }

    /// Where `slot`'s span may end this tick, and whether it takes its cuts
    /// in the walk: at most `room` rows past its cursor, never past its
    /// walk's bound (`piece_bound`: the single-slot walk splits there, so
    /// both walk a long prompt in the same pieces), and - unless `inwalk`
    /// lets it take the cuts strictly inside it in the walk (from a page
    /// boundary, at most `blobs` of them: where a re-send starts the walk
    /// again, `walk_origin`) - never past its next checkpoint cut. With the
    /// cache on, a span the room ends early ends on a page boundary, so the
    /// span after it can take its cuts in the walk too. Returns (end, the end
    /// is a cut, cuts taken inside). Where a walk takes the rows of a page
    /// together it ends there with the cache off too: a prompt's bits do not
    /// depend on how the room cut it then (`walks_by_pages`).
    fn span_end(&self, qi: usize, room: usize, inwalk: bool, blobs: usize) -> (usize, bool, usize) {
        let c = &self.chunked[qi];
        let len = c.tokens.len();
        let bound = self.piece_bound(c.cursor);
        let mut to = (c.cursor + room).min(len).min(bound);
        if (self.prefix.is_some() || self.walks_by_pages()) && to < len && to < bound {
            let paged = to / BLOCK_TOKENS * BLOCK_TOKENS;
            if paged > c.cursor {
                to = paged;
            }
        }
        let cuts: Vec<usize> = if self.prefix.is_some() {
            super::super::prefix::ckpt_cuts(len)
                .into_iter()
                .filter(|&x| x > c.cursor && x < len)
                .collect()
        } else {
            Vec::new()
        };
        let inside = cuts.iter().filter(|&&x| x < to).count();
        if inwalk && c.cursor.is_multiple_of(BLOCK_TOKENS) && inside <= blobs {
            return (to, cuts.contains(&to), inside);
        }
        match cuts.iter().copied().min() {
            Some(ct) if ct <= to => (ct, true, 0),
            _ => (to, false, 0),
        }
    }

    /// Reserve a checkpoint for each of the `qi`th prompt's cuts strictly
    /// inside `(from, to)`: (cut, index), ascending. A cut the pool has no
    /// room for is not taken.
    fn reserve_cuts(&mut self, qi: usize, from: usize, to: usize) -> Vec<(usize, u32)> {
        let len = self.chunked[qi].tokens.len();
        let mut out = Vec::new();
        if let Some(pc) = self.prefix.as_mut() {
            for c in super::super::prefix::ckpt_cuts(len) {
                if c > from
                    && c < to
                    && let Some(idx) = pc.reserve_ckpt(&mut self.pages)
                {
                    out.push((c, idx));
                }
            }
        }
        out
    }

    /// Walk one mixed tick: `decodes` (slot, token, position) plus up to
    /// `budget` prompt rows, FIFO. Leaves the logits in `d_out` (see
    /// [`MixedWalk`]); the caller reads them and then calls
    /// [`Self::mixed_commit`].
    pub(super) fn mixed_walk(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
    ) -> Result<MixedWalk, GpuModelError> {
        let nd = decodes.len();
        let mut seen = vec![false; self.slots];
        for &(sl, _, p) in decodes {
            if sl >= self.slots {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} but this instance carries {}",
                    self.slots
                )));
            }
            if std::mem::replace(&mut seen[sl], true) {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} appears twice in one mixed tick"
                )));
            }
            if self.chunked.iter().any(|c| c.slot == sl) {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} decodes while its prompt is still queued"
                )));
            }
            // checked rather than trusted, as in `forward_batch`: a wrong-
            // position KV read gives plausible text no gate would catch
            if self.pos[sl] == 0 || self.pos[sl] != p as usize || self.pos[sl] >= self.max_tokens {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl}: scheduler says position {p}, model is at {} (max {})",
                    self.pos[sl], self.max_tokens
                )));
            }
        }
        let (early, room) = self.mixed_walk_early(nd, budget)?;
        let mut w = self.mixed_walk_rest(decodes, room)?;
        w.early = early;
        Ok(w)
    }

    /// A mixed tick's first part: the queue's head finishing inside the tick
    /// walks alone first when the runs walk would stop it short (see
    /// `head_finishes_alone`). Its finish (slot, last logits, prompt rows),
    /// and the prompt rows left for the rest of the tick.
    pub(super) fn mixed_walk_early(
        &mut self,
        nd: usize,
        budget: usize,
    ) -> Result<(Vec<(usize, Vec<f32>, usize)>, usize), GpuModelError> {
        let room = budget.min(self.prefill_tick_cap_impl(nd));
        if !self.head_finishes_alone(nd, room) {
            return Ok((Vec::new(), room));
        }
        let (slot, logits, _) = self.finish_head_alone()?;
        // and the tick ends there: its first token streams now, not after a
        // runs walk of the prompts behind it (or their own lone walks - a
        // burst of short prompts each finishing alone in one tick all
        // streamed at its end) - the riders take their decode rows (a decode
        // tick), the queue its rows next tick
        Ok((vec![(slot, logits, self.pos[slot])], 0))
    }

    /// Whether a walk of the queue's next prompts, up to `budget` rows and
    /// with no decode rows, is launched without a wait of the host's: no
    /// picture to encode ahead of it, no head that walks alone first, no
    /// prompt that the service is about to drop. False with nothing queued.
    pub(super) fn next_walk_unwaited(&self, budget: usize) -> bool {
        let room = budget.min(self.prefill_tick_cap_impl(0));
        !self.chunked.is_empty()
            && self
                .chunked
                .iter()
                .all(|c| !c.given_up && self.mm[c.slot].is_none())
            && !self.head_finishes_alone(0, room)
    }

    /// Whether the queue's head can finish inside this tick's `room` but not
    /// in the tick's walk: on a pack whose runs walk takes no cuts in the
    /// walk, its rest crosses a checkpoint cut (each would end the span: a
    /// prompt's tail cuts cost it a tick each, ~1.3 s of 1024-row ticks
    /// before its first token). Alone, `walk_bounded` takes the cuts inside
    /// its walk as the single-slot lane does, so the head's first token
    /// streams this tick for one more weight stream. Not for a lone prompt on
    /// an idle tick, whose own walk already takes its cuts. (A rest that fits
    /// the room from a page boundary fits its walk too, `piece_bound`: the
    /// room is never more than a walk.)
    fn head_finishes_alone(&self, nd: usize, room: usize) -> bool {
        if nd == 0 && self.chunked.len() <= 1 {
            return false;
        }
        // in-walk cuts ride the pn recurrence (prefill_from's condition)
        if self.prefix.is_some()
            && !(super::super::inwalk_ckpt_enabled()
                && self.exec.has_gated_delta_recurrent_pn()
                && super::super::gdn_pn_enabled())
        {
            return false;
        }
        let Some(c) = self.chunked.first() else {
            return false;
        };
        let len = c.tokens.len();
        // from a page boundary: where a re-send starts the walk again
        if !c.cursor.is_multiple_of(BLOCK_TOKENS) || len - c.cursor > room {
            return false;
        }
        self.prefix.is_some()
            && !self.inwalk_caps(nd).1
            && super::super::prefix::ckpt_cuts(len)
                .iter()
                .any(|&ct| ct > c.cursor && ct < len)
    }

    /// Walk the queue's head to its end alone (`walk_bounded`, the cuts taken
    /// in its walks) and retire it: (slot, last logits, rows walked).
    fn finish_head_alone(&mut self) -> Result<(usize, Vec<f32>, usize), GpuModelError> {
        let (slot, from) = (self.chunked[0].slot, self.chunked[0].cursor);
        self.ensure_pictures(slot, from)?;
        let ids = std::mem::take(&mut self.chunked[0].tokens);
        let n = ids.len();
        let mut reserved: Vec<(usize, u32)> = Vec::new();
        if let Some(pc) = self.prefix.as_mut() {
            for c in super::super::prefix::ckpt_cuts(n) {
                if c > from
                    && c < n
                    && let Some(idx) = pc.reserve_ckpt(&mut self.pages)
                {
                    reserved.push((c, idx));
                }
            }
        }
        let walked = self.walk_bounded(slot, &ids, from, n, &mut reserved);
        let res = match walked {
            Ok(logits) => (|| {
                self.pos[slot] = n;
                self.prefix_publish(slot, &ids, n, false)?;
                self.attach_cuts(slot, &ids, &reserved);
                self.reply_track_admit(slot);
                self.drop_pictures(slot);
                Ok::<_, GpuModelError>(logits)
            })(),
            Err(e) => {
                self.recycle_reserved(&reserved);
                Err(e)
            }
        };
        self.chunked[0].tokens = ids;
        let logits = res?;
        self.chunked[0].cursor = n;
        self.chunked.retain(|c| c.cursor < c.tokens.len());
        self.mtp_flush()?;
        Ok((slot, logits, n - from))
    }

    /// [`Self::mixed_walk`] after its early finishers: the decode rows and up
    /// to `room` prompt rows, FIFO.
    ///
    /// A head that finishes here shares its walk only with prompts that
    /// finish in it too (a burst of short prompts in one walk, each taking
    /// its cuts inside it): another prompt's rows would hold the head's first
    /// token back a walk's time for no first token of their own. A head that
    /// does not finish takes the walk up to its boundary, and the rows it
    /// leaves go to the prompts behind it.
    pub(super) fn mixed_walk_rest(
        &mut self,
        decodes: &[(usize, u32, u32)],
        room: usize,
    ) -> Result<MixedWalk, GpuModelError> {
        let nd = decodes.len();
        let (one, many) = self.inwalk_caps(nd);
        let mut blobs = self.prefix.as_ref().map_or(0, |p| p.stage_blobs());
        // rows a finishing head's walk packs at most (`finisher_rows`)
        let mut finisher_rows: Option<usize> = None;
        let mut spans: Vec<Span> = Vec::new();
        let mut off = nd;
        let mut left = room;
        for qi in 0..self.chunked.len() {
            if left == 0 {
                break;
            }
            // without the runs walk's own GDN lane a second span made the
            // walk a runs walk whose per-run GDN arms ran ~15% slower over
            // the same rows (4095 rows: 986 vs 860 ms on GB10) and took no
            // cuts inside: a sliver of the next prompt walks in its own
            // ticks, and a head taking its cuts inside walks alone
            if let Some(h) = spans.first()
                && !many
                && (h.inwalk || left < RUNS_MIN_ROWS)
            {
                break;
            }
            let may = if spans.is_empty() { one } else { many };
            let (to, at_cut, inside) = self.span_end(qi, left, may, blobs);
            let c = &self.chunked[qi];
            let finishes = to == c.tokens.len();
            // a sliver under a page behind another span waits for a tick
            // with room: ending off a page would part rows that the prompt's
            // own walk takes together (the head walks one regardless, so a
            // prompt always moves)
            if !spans.is_empty()
                && !finishes
                && self.walks_by_pages()
                && !to.is_multiple_of(BLOCK_TOKENS)
            {
                break;
            }
            if let Some(h) = spans.first().filter(|h| h.finishes) {
                if !finishes {
                    break;
                }
                if finisher_rows.is_none() {
                    finisher_rows = Some(self.finisher_rows(h.to - h.from));
                }
                if room - left + (to - c.cursor) > finisher_rows.unwrap_or(usize::MAX) {
                    break;
                }
            }
            let len = to - c.cursor;
            spans.push(Span {
                slot: c.slot,
                from: c.cursor,
                to,
                off,
                out_row: nd + spans.len(),
                finishes,
                at_cut,
                inwalk: inside > 0,
            });
            blobs -= inside;
            off += len;
            left -= len;
            // a span that ran out of budget ends the tick's prompt rows (the
            // loop's head check); one that stopped at a cut, at its walk's
            // bound or at its end leaves the rest to the next prompt
        }
        // a queued picture prompt's tower runs ahead of its first span
        for s in &spans {
            self.ensure_pictures(s.slot, s.from)?;
        }
        tracing::debug!(
            nd,
            room,
            spans = ?spans
                .iter()
                .map(|s| (s.slot, s.from, s.to, s.finishes, s.inwalk))
                .collect::<Vec<_>>(),
            "qwen4exp mixed tick"
        );
        if spans.is_empty() {
            // no prompt rows this tick (the scheduler can park finished
            // prompts in its chunking set a tick longer): the decode tick,
            // captured graph and all
            if nd > 0 {
                let rows: Vec<(usize, u32)> = decodes.iter().map(|&(s, t, _)| (s, t)).collect();
                self.decode_batch_walk(&rows)?;
            }
            return Ok(MixedWalk {
                nd,
                spans,
                reserved: Vec::new(),
                packed: false,
                early: Vec::new(),
            });
        }
        if nd == 0 && spans.len() == 1 {
            return self.mixed_walk_single(spans[0]);
        }
        if nd > 0 && !super::super::mixed_band_fused() {
            return self.mixed_walk_band_apart(decodes, spans);
        }
        self.mixed_walk_runs(decodes, spans, off)
    }

    /// The decode rows as their own decode tick (exactly what this tick runs
    /// without an admission beside it), their logits parked in `d_band`;
    /// then the spans' walk; then `d_out` laid out as one walk leaves it -
    /// decode rows, one row per span.
    fn mixed_walk_band_apart(
        &mut self,
        decodes: &[(usize, u32, u32)],
        mut spans: Vec<Span>,
    ) -> Result<MixedWalk, GpuModelError> {
        let (nd, ns, vocab) = (decodes.len(), spans.len(), self.cfg.vocab);
        let rows: Vec<(usize, u32)> = decodes.iter().map(|&(s, t, _)| (s, t)).collect();
        // positions advance here; a failure in the spans' walk below fails
        // the tick's every slot (the service's mixed-tick error path)
        let t0 = std::time::Instant::now();
        self.decode_batch_walk(&rows)?;
        tracing::debug!(
            nd,
            ms = t0.elapsed().as_secs_f64() * 1e3,
            "qwen4exp mixed band"
        );
        self.exec
            .copy_region(&self.sc.d_out, 0, &mut self.sc.d_band, 0, nd * vocab)?;
        for s in &mut spans {
            s.off -= nd;
            s.out_row -= nd;
        }
        let mut w = if ns == 1 {
            self.mixed_walk_single(spans[0])?
        } else {
            let rows = spans.iter().map(|s| s.to - s.from).sum();
            self.mixed_walk_runs(&[], spans, rows)?
        };
        // [band | spans] through d_band and back: the spans' rows land after
        // the band's, as the readers (`finishers`, the samplers) expect
        self.exec.copy_region(
            &self.sc.d_out,
            0,
            &mut self.sc.d_band,
            nd * vocab,
            ns * vocab,
        )?;
        self.exec
            .copy_region(&self.sc.d_band, 0, &mut self.sc.d_out, 0, (nd + ns) * vocab)?;
        for s in &mut w.spans {
            s.out_row += nd;
        }
        w.nd = nd;
        Ok(w)
    }

    /// The runs walk over `rows` rows: `decodes` first (length-1 runs at
    /// their slots' positions), then the prompt spans at their offsets; the
    /// spans that take their cuts inside the walk write them into staging
    /// blobs (walk rows, `gdn_runs::stage_cuts`), committed into their
    /// checkpoints' pages right after the walk.
    fn mixed_walk_runs(
        &mut self,
        decodes: &[(usize, u32, u32)],
        spans: Vec<Span>,
        off: usize,
    ) -> Result<MixedWalk, GpuModelError> {
        // the walk moves the state planes of its own slots (gdn_band.rs)
        let walking: Vec<usize> = decodes
            .iter()
            .map(|d| d.0)
            .chain(spans.iter().map(|s| s.slot))
            .collect();
        self.gdn_settle_for(&walking)?;
        let nd = decodes.len();
        let mut reserved: Vec<(usize, usize, u32)> = Vec::new();
        for s in spans.iter().filter(|s| s.inwalk) {
            let qi = self.queue_index(s.slot);
            for (c, idx) in self.reserve_cuts(qi, s.from, s.to) {
                reserved.push((s.slot, c, idx));
            }
        }
        // each cut at its walk row, into its staging blob (blob order)
        self.walk_cuts = reserved
            .iter()
            .enumerate()
            .map(|(blob, &(slot, c, _))| {
                let s = spans
                    .iter()
                    .find(|s| s.slot == slot)
                    .expect("span of the cut");
                (s.off + (c - s.from), blob as u32)
            })
            .collect();
        self.walk_ckpts = reserved.iter().map(|&(_, _, idx)| idx).collect();
        // the runs walk: decode rows first (length-1 runs at their slots'
        // positions), then the prompt spans
        let mut runs: Vec<Run> = Vec::with_capacity(nd + spans.len());
        let mut ids: Vec<u32> = Vec::with_capacity(off);
        for (i, &(sl, t, _)) in decodes.iter().enumerate() {
            runs.push(Run {
                slot: sl,
                off: i,
                len: 1,
                row0: self.pos[sl],
            });
            ids.push(t);
            // the n-gram hash reads the row's own token off its stream
            self.stream[sl].push(t as i64);
        }
        for s in &spans {
            runs.push(Run {
                slot: s.slot,
                off: s.off,
                len: s.to - s.from,
                row0: s.from,
            });
            let c = &self.chunked[self.queue_index(s.slot)];
            ids.extend_from_slice(&c.tokens[s.from..s.to]);
        }
        let rows = off;
        let walked = self
            .stage_inputs_runs_ids(&ids, &runs, nd)
            .and_then(|_| {
                if self.walk_cuts.is_empty() {
                    return Ok(());
                }
                super::gdn_runs::stage_cuts(&self.exec, &mut self.sc, &runs[nd..], &self.walk_cuts)
            })
            .and_then(|_| {
                self.cur_slots = runs
                    .iter()
                    .flat_map(|r| std::iter::repeat_n(r.slot, r.len))
                    .collect();
                self.walk_qsa = self.qsa_for_runs(&runs);
                self.cur_runs = runs;
                self.walk_lead = nd;
                // each span's picture rows, at its offset
                self.walk_splice = spans
                    .iter()
                    .flat_map(|s| {
                        let mut sp =
                            super::multimodal::splices(self.mm[s.slot].as_deref(), s.from, s.to);
                        sp.iter_mut().for_each(|x| x.dst += s.off);
                        sp
                    })
                    .collect();
                self.walk_mid = nd == 0 && spans.iter().all(|s| !s.finishes);
                let w = self.device_walk(rows, Phase::PrefillRuns);
                self.walk_mid = false;
                self.walk_splice.clear();
                self.walk_lead = 0;
                self.cur_runs.clear();
                w
            });
        self.walk_cuts.clear();
        let walked = walked.and_then(|()| self.commit_walk_cuts());
        if let Err(e) = walked {
            // put the streams back: no position moved
            for &(sl, _, _) in decodes {
                self.stream[sl].pop();
            }
            self.walk_ckpts.clear();
            self.recycle_reserved(&reserved.iter().map(|&(_, c, i)| (c, i)).collect::<Vec<_>>());
            return Err(e);
        }
        let rows_dec: Vec<(usize, u32)> = decodes.iter().map(|&(s, t, _)| (s, t)).collect();
        for &(sl, _) in &rows_dec {
            self.pos[sl] += 1;
        }
        // before any prompt seeds the drafter: a head pass rewrites `d_h`
        // from row 0, where the decode rows' streams sit
        self.mtp_note_rows(&rows_dec)?;
        self.reply_after_rows(&rows_dec)?;
        Ok(MixedWalk {
            nd,
            spans,
            reserved,
            packed: true,
            early: Vec::new(),
        })
    }

    /// Gather the next tick's PLE rows while this tick's walk runs - the
    /// host waits on it next (`ple_prefetch`). The guess is the next tick's
    /// likeliest walk: the head's next span alone, of the `room` rows this
    /// tick could take and no further than its walk boundary (`span_end`),
    /// from where this tick leaves it, or the first prompt this tick did not
    /// touch when every span here finishes. A wrong guess costs host time
    /// the wait holds anyway; the walk then gathers its own rows.
    pub(super) fn prefetch_next_walk(&mut self, w: &MixedWalk, room: usize) {
        if paddock_models::dev_var_os!("PADDOCK_Q4X_NO_PLE_PREFETCH").is_some() {
            return;
        }
        let next = w
            .spans
            .iter()
            .find(|s| !s.finishes)
            .map(|s| (s.slot, s.to))
            .or_else(|| {
                self.chunked
                    .iter()
                    .find(|c| !w.spans.iter().any(|s| s.slot == c.slot))
                    .map(|c| (c.slot, c.cursor))
            });
        let Some((slot, from)) = next else {
            return;
        };
        let Some(c) = self.chunked.iter().find(|c| c.slot == slot) else {
            return;
        };
        let mut to = c.tokens.len().min(self.piece_bound(from));
        if from + room < to {
            to = (from + room) / BLOCK_TOKENS * BLOCK_TOKENS;
        }
        if to > from
            && let Err(e) = self.ple_prefetch(&[(slot, 2 + from, to - from)])
        {
            tracing::debug!("qwen4exp PLE prefetch: {e}");
        }
    }

    /// Rows the walk a finishing head of `head` rows shares with the
    /// prompts behind it that finish in it too. Every prompt in it streams
    /// its first token when the walk ends, so a bigger walk saves the tick's
    /// fixed cost once for each prompt behind it and holds its own prompts
    /// back by its rows. With equal prompts and a fixed cost of D rows a walk,
    /// the walks minimizing the summed first-token times shrink by about D
    /// rows each down to one prompt (batch sizing on a single machine with a
    /// setup cost), so a queue of Q finisher rows takes a first walk of about
    /// sqrt(2 Q D): seven 870-row prompts walk as four, two and one, three as
    /// two and one - every one of them in a walk of its own, or all three in
    /// one, left the mean first-token time higher.
    fn finisher_rows(&self, head: usize) -> usize {
        // `PADDOCK_Q4X_WALK_PACK=all` (gates): every finisher that fits packs
        if paddock_models::dev_var_os!("PADDOCK_Q4X_WALK_PACK").is_some() {
            return usize::MAX;
        }
        let mut q = 0;
        for c in &self.chunked {
            let left = c.tokens.len() - c.cursor;
            if left > self.walk_rows {
                break;
            }
            q += left;
        }
        let first = ((2 * q.max(head) * TICK_FIXED_ROWS) as f64).sqrt() as usize;
        first.max(head)
    }

    /// The queue index of `slot`'s prompt.
    fn queue_index(&self, slot: usize) -> usize {
        self.chunked
            .iter()
            .position(|c| c.slot == slot)
            .expect("span of a queued prompt")
    }

    /// The single-slot walk (`Phase::Prefill`) over one span, continuing the
    /// slot's carried state from the span's first row; a span that takes its
    /// cuts inside (`span_end`) writes them in the walk, from where an exact
    /// re-send can start the walk again (`walk_origin`).
    fn mixed_walk_single(&mut self, s: Span) -> Result<MixedWalk, GpuModelError> {
        let qi = self.queue_index(s.slot);
        let reserved = if s.inwalk {
            self.reserve_cuts(qi, s.from, s.to)
        } else {
            Vec::new()
        };
        // each cut into its staging blob, committed into its checkpoint's
        // pages right after the walk
        self.walk_cuts = reserved
            .iter()
            .enumerate()
            .map(|(blob, &(c, _))| (c - s.from, blob as u32))
            .collect();
        self.walk_ckpts = reserved.iter().map(|&(_, idx)| idx).collect();
        let ids = std::mem::take(&mut self.chunked[qi].tokens);
        let walked = if reserved.is_empty() {
            Ok(())
        } else {
            self.walk_origin(s.slot, &ids, s.from)
        }
        .and_then(|()| self.walk_span_dev(s.slot, &ids, s.from, s.to, s.finishes));
        self.chunked[qi].tokens = ids;
        self.walk_cuts.clear();
        let walked = walked.and_then(|()| self.commit_walk_cuts());
        if let Err(e) = walked {
            self.walk_ckpts.clear();
            self.recycle_reserved(&reserved);
            return Err(e);
        }
        Ok(MixedWalk {
            nd: 0,
            spans: vec![Span {
                off: 0,
                out_row: 0,
                ..s
            }],
            reserved: reserved.iter().map(|&(c, i)| (s.slot, c, i)).collect(),
            packed: false,
            early: Vec::new(),
        })
    }

    /// Commit a walked tick once its logits have been read: feed the
    /// drafter the prompts' rows, file each span's pages and checkpoints,
    /// advance the cursors and retire the finished prompts, then drain the
    /// drafter's stash (its head passes reuse the walk's scratch).
    pub(super) fn mixed_commit(&mut self, w: MixedWalk) -> Result<(), GpuModelError> {
        for s in &w.spans {
            let qi = self.queue_index(s.slot);
            let mine: Vec<(usize, u32)> = w
                .reserved
                .iter()
                .filter(|r| r.0 == s.slot)
                .map(|&(_, c, i)| (c, i))
                .collect();
            let ids = std::mem::take(&mut self.chunked[qi].tokens);
            let res = (|| {
                self.mtp_seed(s.slot, s.off, s.from, s.to, &ids)?;
                self.pos[s.slot] = s.to;
                if s.finishes {
                    self.prefix_publish(s.slot, &ids, s.to, false)?;
                } else if s.at_cut {
                    self.prefix_cut(s.slot, &ids, s.to)?;
                } else if !mine.is_empty() {
                    // the pages up to the span's end, under its cuts
                    self.prefix_publish(s.slot, &ids, s.to, false)?;
                }
                if w.packed {
                    self.attach_packed_cuts(s.slot, &ids, &mine);
                } else {
                    self.attach_cuts(s.slot, &ids, &mine);
                }
                if s.finishes {
                    self.reply_track_admit(s.slot);
                    self.drop_pictures(s.slot);
                }
                Ok::<(), GpuModelError>(())
            })();
            self.chunked[qi].tokens = ids;
            self.chunked[qi].cursor = s.to;
            res?;
        }
        self.chunked.retain(|c| c.cursor < c.tokens.len());
        self.mtp_flush()
    }

    /// [`Self::attach_cuts`] for a walk that packed several prompts: no
    /// walk of the prompt alone repeats it, so its cuts attach as resume
    /// points of their own (`PrefixCache::attach_shared`).
    fn attach_packed_cuts(&mut self, slot: usize, ids: &[u32], reserved: &[(usize, u32)]) {
        let ids = super::multimodal::keyed(self.mm[slot].as_deref(), ids);
        if let Some(pc) = self.prefix.as_mut() {
            for &(c, idx) in reserved {
                pc.attach_shared(&ids, c, idx, &mut self.pages);
            }
        }
    }
}
