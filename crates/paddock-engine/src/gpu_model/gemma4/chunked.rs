//! The chunked-prefill queue and the tick rules every mixed path shares
//! (split mixed tick, fused unified tick, spec-in-mixed round).
//!
//! A prompt that fits the tick runs WHOLE through the coalesced batch pass -
//! the whole-prompt ticks every gemma4 election was measured on. A prompt
//! LONGER than the scheduler's per-tick budget advances a bounded span per
//! tick instead (Sarathi-Serve's intra-prompt chunking, what vLLM's
//! max_num_batched_tokens and SGLang's chunked_prefill_size do): its global
//! KV and SWA window ring persist in the slot between ticks exactly as they
//! do between a pass's own PF_ROWS chunks, so a span boundary changes when
//! rows run, never what they compute. Before this every path took the head
//! prompt whole, and a 150K-token prompt was one tick: every live stream
//! waited for all of it, and no per-tick budget - the scheduler's tick pacer
//! (crate::pacing) included - could bound it.

use crate::gpu::GpuError;

use super::scratch::PF_ROWS;

/// Mixed/unified tick prefill budget. DECOUPLED from PF_ROWS: 4096-row
/// chunks amortize weights for long single prompts, but a 4096-row TICK
/// doubles first-token granularity (measured: c32 TTFT p50 3063 -> 5718 ms)
/// - and every live decode stream advances only one token per tick, so tick
///   size is also the decode CADENCE under load. ~2048 rows (~500 ms) is the
///   measured c8 sweet spot; PADDOCK_G4_TICK_ROWS overrides for shaping
///   experiments (floor 1088: chunks at or under 1024 rows fall off the
///   mmq-pipe rung).
///   The widest row count one serving tick can present to the layer walk:
///   a mixed tick's prefill budget plus every slot's verify rows. Consumers
///   that must record a whole tick (the DFlash feature taps) size themselves
///   off this - a band that can't hold the tick leaves a hole in the drafter's
///   ring, which is worse than not drafting.
pub(crate) fn tick_row_cap(slots: usize, k1: usize) -> usize {
    mixed_tick_rows() + slots * (k1 + 1) + 64
}

pub(crate) fn mixed_tick_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("PADDOCK_G4_TICK_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| (1088..=PF_ROWS).contains(&n))
            .unwrap_or(2048.min(PF_ROWS))
    })
}

/// The widest walk a prompt may take in a tick NO decode row rides: up to
/// the scratch ceiling. A 2048-row tick is the decode cadence and the burst
/// TTFT grain ([`mixed_tick_rows`]), but with nothing decoding a spanning head
/// prompt walks alone anyway, and wider walks read every weight plane fewer
/// times and decode the W4A16 planes once per walk, not per 2048 rows (GB10,
/// Muse Glimmer 1.5 NVFP4: TTFT 8K 3.73 -> 3.39 s, 32K 15.6 -> 14.1 s at
/// 8192). PADDOCK_G4_LONE_ROWS overrides for A/B (2048 = the old walk).
pub(crate) fn lone_walk_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_G4_LONE_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| (mixed_tick_rows()..=PF_ROWS).contains(&n))
            .unwrap_or(PF_ROWS)
    })
}

/// The token-tile grain of a tick's GEMMs: every W4A16 and W4A4 tile at
/// prefill widths walks 128 rows, so a tick of 1843 prompt rows plus 83
/// verify rows runs 16 token tiles, the last six-sixteenths empty - the same
/// MMA work as 2048 rows.
const TILE_ROWS: usize = 128;

/// Tile fill on (kill PADDOCK_G4_NO_TILE_FILL): a tick with rows riding it
/// tops its last token tile up from the queue - see [`GpuGemma4::chunk_pick`].
fn tile_fill_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_TILE_FILL").is_none())
}

/// A queued chunked prefill.
pub(crate) struct ChunkedPrefill {
    pub slot: usize,
    pub tokens: Vec<u32>,
    /// Prefix-resume point, once the admission prologue ran (see
    /// `chunk_prologue`). The prologue runs
    /// when the prompt is first picked, NOT at prefill_begin: a burst that
    /// shares a prefix resumes off whatever its siblings have landed by
    /// then (gemma4 has no in-flight prefix dedupe in the scheduler).
    pub start: Option<usize>,
    /// Next row to compute (meaningful once `start` is set).
    pub cursor: usize,
}

/// One prompt's rows in a mixed tick: `tokens[from..to]` on `slot`.
pub(crate) struct PfShare {
    pub slot: usize,
    pub tokens: Vec<u32>,
    /// prefix-resume point - the checkpoint cut at finish is measured from it
    pub start: usize,
    pub from: usize,
    pub to: usize,
}

impl PfShare {
    /// This share completes its prompt (its last row gets the logits).
    pub(crate) fn finishes(&self) -> bool {
        self.to == self.tokens.len()
    }
}

impl super::GpuGemma4 {
    /// The prompt rows a tick may walk with `decode_rows` riding it. Any
    /// decode row keeps the mixed width - a tick's length is its cadence.
    /// With none, a head prompt longer than one mixed tick takes up to
    /// [`lone_walk_rows`] of itself; `chunk_pick` walks a spanning head
    /// alone, so a wide tick is always one prompt's run and never a pack of
    /// short prompts whose first tokens would wait on it. A head that fits
    /// gets its own length (one tick, no tail chunk), which keeps the pack
    /// rule from adding anyone after it.
    pub(crate) fn prompt_tick_rows(&self, decode_rows: usize) -> usize {
        let mixed = mixed_tick_rows();
        let head = self
            .chunked
            .first()
            .map_or(0, |c| c.tokens.len().saturating_sub(c.cursor));
        if decode_rows > 0 || head <= mixed {
            return mixed;
        }
        head.min(lone_walk_rows()).min(self.pf_rows).max(mixed)
    }

    /// The admission prologue of queued prompt `qi` - fresh-sequence clear,
    /// prefix adopt, global-row backing for the whole prompt - once, the
    /// first time it is picked. Fallible (the pool can run dry); a failed
    /// prologue leaves `start` unset, so the retry runs it from scratch.
    fn chunk_prologue(&mut self, qi: usize) -> Result<(), GpuError> {
        if self.chunked[qi].start.is_some() {
            return Ok(());
        }
        let slot = self.chunked[qi].slot;
        assert!(
            slot < self.n_slots,
            "slot {slot} >= enabled {}",
            self.n_slots
        );
        // borrow the tokens out of the queue for the radix walk
        let toks = std::mem::take(&mut self.chunked[qi].tokens);
        self.gpool_clear_slot(slot);
        let res = self.prefix_resume(slot, &toks).and_then(|start| {
            self.ensure_global_rows(&[slot as u32], &[(toks.len() - 1) as u32])
                .map(|_| start)
        });
        let c = &mut self.chunked[qi];
        c.tokens = toks;
        let start = res?;
        c.start = Some(start);
        c.cursor = start;
        Ok(())
    }

    /// This tick's prefill shares, FIFO, PEEKED - nothing commits until the
    /// pass succeeds ([`Self::chunk_commit`]; a destructive take once lost
    /// queue entries on PoolExhausted and wedged the serve).
    ///
    /// - A prompt whose uncached rows fit `budget` (the scheduler's per-tick
    ///   token budget) runs whole, and prompts after the first join only
    ///   whole, within `cap` rows counted at their FULL length - the rules
    ///   every path already had. Full length, not uncached rows, also keeps
    ///   the pick independent of which prologues have run, which is what
    ///   makes [`Self::prefill_prepare_impl`] exact.
    /// - A head prompt whose uncached rows exceed `budget` runs `cap` rows
    ///   from its cursor, alone in its tick, until it finishes. The test is
    ///   on the prompt's uncached length, not on what is left of it, so a
    ///   prompt that started spanning keeps spanning while `budget` stands:
    ///   its last tick is no fatter than the others.
    /// - Rows ride the tick and a DFlash drafter is fed
    ///   ([`Self::dflash_tap_rows`]): `budget` is at most what its taps hold
    ///   beside them. They are sized for the mixed width ([`tick_row_cap`]),
    ///   and nothing of a wider tick that streams ride reaches the ring: every
    ///   slot in it went a window's worth of tokens without drafts.
    ///
    /// - Tile fill (`riders` = the rows riding the tick ahead of the prompt
    ///   rows, `None` = no fill): the tick's GEMMs walk 128-row token tiles,
    ///   so rows up to the next tile boundary cost no MMA work. A spanning
    ///   head ends its chunk on a boundary (rounding down, never below one
    ///   tile), and otherwise the first prompt that did not join whole takes
    ///   the rows left in the last tile - within `cap` - as a partial share
    ///   that finishes next tick. vLLM's token budget splits the next prompt
    ///   the same way. Rows still compute what they would whole (see the
    ///   module note), so only when they run moves. A fill prompt whose
    ///   prologue fails is simply left for a later tick.
    ///
    /// Runs the admission prologue of every prompt it picks.
    pub(crate) fn chunk_pick(
        &mut self,
        budget: usize,
        cap: usize,
        riders: Option<usize>,
    ) -> Result<Vec<PfShare>, GpuError> {
        let cap = cap.max(1);
        let budget = match (riders, self.dflash_tap_rows()) {
            (Some(r), Some(taps)) if r > 0 => budget.min(taps.saturating_sub(r)),
            _ => budget,
        };
        let riders = riders.filter(|_| tile_fill_on());
        let mut shares = Vec::new();
        let mut used = 0usize;
        // the prompt rows this tick walks (uncached, from each cursor)
        let mut walked = 0usize;
        let mut stop = None;
        for qi in 0..self.chunked.len() {
            let next = self.chunked[qi].tokens.len();
            if qi > 0 && used + next > cap {
                stop = Some(qi);
                break;
            }
            self.chunk_prologue(qi)?;
            let c = &self.chunked[qi];
            let start = c.start.expect("prologue ran");
            let (from, len) = (c.cursor, c.tokens.len());
            let spans = qi == 0 && len - start > budget;
            let mut to = if spans { (from + cap).min(len) } else { len };
            if spans
                && to < len
                && let Some(r) = riders
            {
                let over = (to - from + r) % TILE_ROWS;
                if to - from > over + TILE_ROWS {
                    to -= over;
                }
            }
            shares.push(PfShare {
                slot: c.slot,
                tokens: c.tokens.clone(),
                start,
                from,
                to,
            });
            used += next;
            walked += to - from;
            if spans {
                return Ok(shares);
            }
        }
        let (Some(r), Some(qi)) = (riders, stop) else {
            return Ok(shares);
        };
        let room = (TILE_ROWS - (walked + r) % TILE_ROWS) % TILE_ROWS;
        let room = room.min(cap.saturating_sub(walked));
        if room == 0 || self.chunk_prologue(qi).is_err() {
            return Ok(shares);
        }
        let c = &self.chunked[qi];
        let (start, from, len) = (c.start.expect("prologue ran"), c.cursor, c.tokens.len());
        if from < len {
            shares.push(PfShare {
                slot: c.slot,
                tokens: c.tokens.clone(),
                start,
                from,
                to: (from + room).min(len),
            });
        }
        Ok(shares)
    }

    /// Commit a tick's shares once its pass has succeeded: finished prompts
    /// leave the queue, a spanning head keeps its advanced cursor. Shares are
    /// a queue prefix in order, and only the last can be unfinished.
    pub(crate) fn chunk_commit(&mut self, shares: &[PfShare]) {
        let n_fin = shares.iter().take_while(|s| s.finishes()).count();
        debug_assert!(n_fin + 1 >= shares.len(), "only the last share spans");
        if let Some(sh) = shares.get(n_fin) {
            debug_assert_eq!(self.chunked[n_fin].slot, sh.slot);
            self.chunked[n_fin].cursor = sh.to;
        }
        self.chunked.drain(..n_fin);
    }

    /// `Generator::prefill_abort`: drop slot `slot`'s queued prefill (the
    /// client hung up) - a spanning prompt would otherwise keep the tick busy
    /// until it finished. Refused (false) while a spec-in-mixed round is in
    /// flight, whose shares index the queue; the scheduler retries next tick.
    /// The slot's pool blocks return through `release_inactive_slots`, and
    /// its next admission runs a fresh prologue.
    pub(crate) fn prefill_abort_impl(&mut self, slot: usize) -> bool {
        if self.mix_inflight.is_some() {
            return false;
        }
        let n = self.chunked.len();
        self.chunked.retain(|c| c.slot != slot);
        self.chunked.len() != n
    }

    /// `Generator::prefill_prepare`: run the admission prologue of every
    /// prompt a tick under `budget` will pick (the default tick cap), so the
    /// queue view prices them at their real depth. A tick given a smaller
    /// budget picks a prefix of these (the rules are monotone in both
    /// numbers), so nothing a tick runs was left unresolved.
    pub(crate) fn prefill_prepare_impl(&mut self, budget: usize) -> Result<(), GpuError> {
        self.chunk_pick(budget, budget.clamp(1, mixed_tick_rows()), None)
            .map(|_| ())
    }

    /// `Generator::prefill_queue`: the resolved prompts, from their cursor.
    /// One whose prologue has not run is left out - its depth is unknown
    /// until its prefix match, and no tick runs it before
    /// [`Self::prefill_prepare_impl`] (or the tick itself) resolves it.
    pub(crate) fn prefill_queue_impl(&self) -> Vec<(usize, usize, usize)> {
        self.chunked
            .iter()
            .filter(|c| c.start.is_some())
            .map(|c| (c.slot, c.cursor, c.tokens.len() - c.cursor))
            .collect()
    }
}
