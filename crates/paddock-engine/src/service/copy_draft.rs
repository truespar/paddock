//! Copy drafts: verify chunks drafted from the slot's own context.
//!
//! An agent's reply quotes what it read - the file it is editing, a tool's
//! output, a plan from three turns back - and inside a quote the next tokens
//! are known without running a head: they are the tokens that followed the
//! same text the last time. The slot's n-gram index (`NgramDraft`, fed on
//! every commit) finds them without the model: a hash lookup and a backwards
//! compare of at most 32 tokens (`copy_span`). A slot's first round indexes
//! its prompt, one map insert a token: on GB10 3 ms for a prompt of 100,000
//! tokens, 6 to 7 for one of 200,000. Of what Qwen4 wrote in six recorded runs
//! of opencode on one TypeScript repository a fifth (14 to 28 % a run) stands
//! word for word in its context, in runs of 24 characters or more -
//! reasoning that quotes the code it read, tool calls that quote paths and old
//! strings - and short ones, 31 characters at the median.
//!
//! Per round, after the model drafter has proposed, a slot takes a copy in
//! place of its drafts when
//! - the copy has evidence: its occurrence agrees with the stream's suffix
//!   for at least `COPY_MATCH_MIN` tokens (`CopySpan::matched`);
//! - it agrees with the drafter where both speak: the head's drafts are a
//!   prefix of the copy, so a copy only lengthens what the head proposed (a
//!   slot the head did not draft - cold, or a backend without a head - takes
//!   the copy on its evidence alone);
//! - the round has rows for it: copies stay inside the backend's exact band
//!   (`Generator::spec_exact_rows`), the per-slot ceiling (`serve_spec_max_k`)
//!   and the context. They fill a round to the backend's cost knee
//!   (`Generator::spec_row_knee`): past it the round pays a step on top of its
//!   rows' own cost, which a row or two do not earn back, and copies on short
//!   evidence may not. They go past it where the head's own drafts have taken
//!   the round there already, or where copies on long evidence
//!   (`KNEE_EVIDENCE`) fill several rows there (`KNEE_ROWS`). A live request's
//!   copy takes free rows before a background one's, then the one with the
//!   longest evidence, and a copy is cut to the rows left.
//!
//! Every stream waits for the round's rows, so a copy slows the streams beside
//! it by what its own rows take.
//!
//! Acceptance needs nothing new. A copy is a deterministic draft, so drawing
//! each row with the slot's own sampler and accepting while the draw equals
//! the draft is still exact rejection sampling, greedy rows still commit the
//! greedy stream, and a constrained slot's walk still steps its machine pick
//! by pick. What a copied chunk must not do is move the model drafter's depth
//! ladder (`Slot::k_now`): its accept run says how good the copy was, not the
//! head - [`Slot::book_round`] keeps the two apart.
//!
//! Copies ride under the default policy alone (`spec = "on"`): a pinned draft
//! length stays the pinned one, and the closed loop learns from rounds of the
//! lengths it picked. In a development build `PADDOCK_SPEC_COPY=0|1` overrides
//! the backend's election (`Generator::spec_copy_drafts`), for an A/B.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::Slot;
use super::spec_budget::{serve_spec_max_k, serve_spec_max_rows};
use crate::generator::Generator;
use crate::spec::{COPY_MATCH_MAX, COPY_MATCH_MIN, CopySpan};
use crate::spec_policy::{RoundTally, SpecPolicy};

/// Evidence, in tokens, for which a round goes past its cost knee: the
/// stream has quoted the passage for as far back as `copy_span` measures.
/// On a recorded agent request and a rewrite of a file (GB10, Qwen4, 1 to 8
/// streams) the copies with this much behind them kept 99.8 % of their drafts
/// (2834 chunks). With every stream at the rewrite, letting them past the knee
/// gave 201 tok/s in all in place of 179 at four streams, and 189 in place of
/// 173 at eight, the time in which the prompts are read included.
const KNEE_EVIDENCE: usize = COPY_MATCH_MAX;

/// Rows past its cost knee that a round must fill to cross it. The first of
/// them pays the knee's step, and every stream of the round waits for it: on
/// GB10 a verify round of 4 slots of Qwen4 takes 49 ms at the knee's 16 rows,
/// 58 at 17 and 64 at 22 (`gpu_qwen4_verify_exact`'s cost leg). Each such row
/// adds one token to the 14 or 15 that a round keeps at the knee (two of 4
/// streams quoting, one of 8). Reckoned so, with the times of served rounds, a
/// round gives fewer tokens a second in all up to three rows past the knee
/// than at it, about as many at four and more from five on. Served, with two
/// or three of 4 streams quoting, two of 6 or one to three of 8, this bound
/// gave 5 to 23 % more in all than a knee that no copy passes, and the streams
/// beside the quotes went 19 to 40 % slower.
const KNEE_ROWS: usize = 5;

/// The serve's copy-draft policy, fixed at serve start.
pub(super) struct CopyDrafts {
    on: bool,
}

/// What lengthened a verify chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Copied {
    /// the copy's evidence (`CopySpan::matched`)
    matched: usize,
    /// the model drafter's own drafts, ahead of the copied ones
    head: usize,
}

/// Per verify chunk, the copy it carries, or None for a chunk of model drafts.
pub(super) type CopyMarks = Vec<Option<Copied>>;

impl CopyDrafts {
    pub(super) fn elect(generator: &dyn Generator, policy: SpecPolicy) -> Self {
        let elected = match paddock_models::dev_var!("PADDOCK_SPEC_COPY").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            Ok(v) => {
                tracing::warn!("PADDOCK_SPEC_COPY={v:?} is neither 0 nor 1: the backend elects");
                generator.spec_copy_drafts()
            }
            Err(_) => generator.spec_copy_drafts(),
        };
        let on = elected && policy == SpecPolicy::Ladder;
        if on {
            tracing::info!("serve: copy drafts on (evidence floor {COPY_MATCH_MIN} tokens)");
        }
        Self { on }
    }

    /// Lengthen `reqs`' chunks (slot, position, [pending, drafts..]) with
    /// copies where the rules above allow, and mark which chunks carry one.
    pub(super) fn lengthen(
        &self,
        generator: &dyn Generator,
        slots: &mut [Option<Slot>],
        reqs: &mut [(usize, usize, Vec<u32>)],
    ) -> CopyMarks {
        let mut marks = vec![None; reqs.len()];
        if !self.on {
            return marks;
        }
        let mut used: usize = reqs.iter().map(|r| r.2.len()).sum();
        let cap = generator
            .spec_exact_rows()
            .map_or(serve_spec_max_rows(), |r| r.min(serve_spec_max_rows()));
        let knee = generator.spec_row_knee().map_or(cap, |k| k.min(cap));
        let ctx = generator.max_context();
        let mut cands: Vec<(usize, CopySpan)> = Vec::new();
        for (i, (k, pos, chunk)) in reqs.iter().enumerate() {
            let Some(slot) = slots[*k].as_mut() else {
                continue;
            };
            // a picture slot's positions run past its token history, which no
            // token-replay draft bridges (the greedy round's own guard)
            if slot.pos as usize > slot.history.len() {
                continue;
            }
            let Some(mut span) = slot.draft.copy_span(serve_spec_max_k()) else {
                continue;
            };
            let drafts = &chunk[1..];
            let agrees = span.tokens.starts_with(drafts);
            // a chunk past the context is a declined round - and a declined
            // round pauses speculation for 256 ticks
            span.tokens.truncate(ctx.saturating_sub(pos + 1));
            let why = if !agrees {
                &CENSUS.disagree
            } else if span.tokens.len() <= drafts.len() {
                &CENSUS.no_gain
            } else {
                cands.push((i, span));
                continue;
            };
            why.fetch_add(1, Relaxed);
        }
        // live requests first, then the longest evidence; the sort is stable,
        // so ties keep slot order
        cands.sort_by_key(|(i, span)| {
            let background = slots[reqs[*i].0].as_ref().is_some_and(|s| s.background);
            (background, std::cmp::Reverse(span.matched))
        });
        // the knee's step is the round's: it is paid already, or once for
        // enough rows of long quotes, or not at all
        let long: usize = cands
            .iter()
            .filter(|(_, span)| span.matched >= KNEE_EVIDENCE)
            .map(|(i, span)| span.tokens.len() + 1 - reqs[*i].2.len())
            .sum();
        let crosses = used > knee || (used + long).min(cap) >= knee + KNEE_ROWS;
        let room = if crosses { cap } else { knee };
        for (i, span) in cands {
            let chunk = &mut reqs[i].2;
            let have = chunk.len() - 1;
            let take = (span.tokens.len() - have).min(room.saturating_sub(used));
            if take == 0 {
                let why = if room < cap {
                    &CENSUS.at_knee
                } else {
                    &CENSUS.no_room
                };
                why.fetch_add(1, Relaxed);
                continue;
            }
            chunk.extend_from_slice(&span.tokens[have..have + take]);
            used += take;
            marks[i] = Some(Copied {
                matched: span.matched,
                head: have,
            });
        }
        marks
    }
}

impl Slot {
    /// Book a verified chunk of this slot that accepted `a` of its drafts:
    /// model drafts into the depth ladder and the drafter's census, a chunk
    /// that a copy lengthened (`copy`) into the copies' - its run says how good
    /// the copy was, and would move the ladder and skew that census. The tick's
    /// tally is the drafter's too (a drafter that drafts nothing is warned of
    /// by it), so it takes the head's own drafts of such a chunk.
    pub(super) fn book_round(
        &mut self,
        tick: &mut RoundTally,
        chunk_len: usize,
        a: usize,
        copy: Option<Copied>,
        generator: &dyn Generator,
    ) {
        let Some(Copied { matched, head }) = copy else {
            self.climb_k(chunk_len, a, generator);
            self.spec_round(tick, chunk_len - 1, a);
            return;
        };
        self.spec_drafted += (chunk_len - 1) as u32;
        self.spec_accepted += a as u32;
        tick.book(head, a.min(head));
        CENSUS.book(chunk_len - 1, a, matched);
    }
}

/// How the copies fare, for tuning the floor: per evidence bucket the chunks,
/// drafts and accepted drafts, the per-position acceptance, and why candidate
/// copies were passed over. One debug line every 200 copied chunks.
struct Census {
    chunks: [AtomicU64; BUCKETS],
    drafted: [AtomicU64; BUCKETS],
    accepted: [AtomicU64; BUCKETS],
    reached: [AtomicU64; POSITIONS],
    hit: [AtomicU64; POSITIONS],
    disagree: AtomicU64,
    no_gain: AtomicU64,
    no_room: AtomicU64,
    at_knee: AtomicU64,
}

const BUCKETS: usize = 3;
/// Lower bounds of the evidence buckets, in matched tokens.
const BUCKET_FLOOR: [usize; BUCKETS] = [COPY_MATCH_MIN, 16, COPY_MATCH_MAX];
const POSITIONS: usize = 8;

static CENSUS: Census = Census {
    chunks: [const { AtomicU64::new(0) }; BUCKETS],
    drafted: [const { AtomicU64::new(0) }; BUCKETS],
    accepted: [const { AtomicU64::new(0) }; BUCKETS],
    reached: [const { AtomicU64::new(0) }; POSITIONS],
    hit: [const { AtomicU64::new(0) }; POSITIONS],
    disagree: AtomicU64::new(0),
    no_gain: AtomicU64::new(0),
    no_room: AtomicU64::new(0),
    at_knee: AtomicU64::new(0),
};

impl Census {
    fn book(&self, drafted: usize, accepted: usize, matched: usize) {
        let b = BUCKET_FLOOR
            .iter()
            .rposition(|&f| matched >= f)
            .unwrap_or(0);
        self.drafted[b].fetch_add(drafted as u64, Relaxed);
        self.accepted[b].fetch_add(accepted as u64, Relaxed);
        for i in 0..drafted.min(POSITIONS) {
            self.reached[i].fetch_add(1, Relaxed);
            if i < accepted {
                self.hit[i].fetch_add(1, Relaxed);
            }
        }
        self.chunks[b].fetch_add(1, Relaxed);
        let total: u64 = self.chunks.iter().map(|c| c.load(Relaxed)).sum();
        if total.is_multiple_of(200) {
            self.report(total);
        }
    }

    fn report(&self, total: u64) {
        let mut buckets = String::new();
        for (b, floor) in BUCKET_FLOOR.iter().enumerate() {
            let (c, d, a) = (
                self.chunks[b].load(Relaxed),
                self.drafted[b].load(Relaxed),
                self.accepted[b].load(Relaxed),
            );
            if c > 0 {
                buckets.push_str(&format!(
                    " | >={}: {c} chunks, {:.2} drafted, {:.2} accepted",
                    floor,
                    d as f64 / c as f64,
                    a as f64 / c as f64
                ));
            }
        }
        let mut curve = String::new();
        for i in 0..POSITIONS {
            let n = self.reached[i].load(Relaxed);
            if n == 0 {
                break;
            }
            if i > 0 {
                curve.push('/');
            }
            curve.push_str(&format!(
                "{:.2}",
                self.hit[i].load(Relaxed) as f64 / n as f64
            ));
        }
        tracing::debug!(
            "[spec-copy] {total} copied chunks{buckets} | per position {curve} | passed over: \
             {} disagreeing, {} no longer than the head's, {} no rows left, {} held at the knee",
            self.disagree.load(Relaxed),
            self.no_gain.load(Relaxed),
            self.no_room.load(Relaxed),
            self.at_knee.load(Relaxed),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::scheduler_tests::{heard, request};
    use super::super::{ShutdownCtl, run_batched};
    use super::*;
    use crate::generator::GenError;
    use crate::metrics::EngineMetrics;
    use crate::sampler::{DevicePlan, SamplingParams};

    /// A backend that states a band, a knee and a context, and runs nothing.
    struct Rows {
        exact: Option<usize>,
        knee: Option<usize>,
        ctx: usize,
    }

    impl Generator for Rows {
        fn reset(&mut self) {}
        fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
            panic!("no inference")
        }
        fn vocab(&self) -> usize {
            2
        }
        fn max_context(&self) -> usize {
            self.ctx
        }
        fn spec_exact_rows(&self) -> Option<usize> {
            self.exact
        }
        fn spec_row_knee(&self) -> Option<usize> {
            self.knee
        }
        fn spec_copy_drafts(&self) -> bool {
            true
        }
    }

    const BAND: usize = 20;
    const KNEE: usize = 6;

    fn backend() -> Rows {
        Rows {
            exact: Some(BAND),
            knee: Some(KNEE),
            ctx: usize::MAX,
        }
    }

    /// The counts below are the default ceilings': a copy of 7 tokens a slot
    /// at most, 32 rows a round.
    fn policy() -> CopyDrafts {
        assert_eq!(
            (serve_spec_max_k(), serve_spec_max_rows()),
            (7, 32),
            "PADDOCK_SPEC_MAX_K or PADDOCK_SPEC_MAX_ROWS is set: these counts are the defaults'"
        );
        CopyDrafts { on: true }
    }

    /// A stream `m` tokens into quoting a passage it holds: the passage, one
    /// other token, the passage's first `m` tokens again. `copy_span` finds
    /// `m` tokens of evidence there (32 at most) and continues with the
    /// passage from its token `m` on: `100 + m`, `101 + m`, ..
    fn quoting(m: u32) -> Vec<u32> {
        let mut h: Vec<u32> = (100..180).collect();
        h.push(7);
        h.extend(100..100 + m);
        h
    }

    /// A slot that holds `history`, its last token pending.
    fn slot(history: &[u32]) -> Option<Slot> {
        let (req, _events) = request(history.to_vec(), 64, false);
        let mut slot = Slot::new(req, Arc::new(EngineMetrics::default()));
        for &t in history {
            slot.draft.push(t);
        }
        slot.pos = history.len() as u32 - 1;
        Some(slot)
    }

    /// One chunk a slot in slot order, as the rounds build them: the pending
    /// token, then `drafts[k]`.
    fn round(slots: &[Option<Slot>], drafts: &[&[u32]]) -> Vec<(usize, usize, Vec<u32>)> {
        slots
            .iter()
            .zip(drafts)
            .enumerate()
            .map(|(k, (slot, drafts))| {
                let slot = slot.as_ref().expect("a slot");
                let mut chunk = vec![*slot.history.last().expect("a history")];
                chunk.extend_from_slice(drafts);
                (k, slot.pos as usize, chunk)
            })
            .collect()
    }

    fn lens(reqs: &[(usize, usize, Vec<u32>)]) -> Vec<usize> {
        reqs.iter().map(|r| r.2.len()).collect()
    }

    fn copied(matched: usize, head: usize) -> Option<Copied> {
        Some(Copied { matched, head })
    }

    #[test]
    fn a_copy_needs_eight_tokens_of_evidence() {
        let (copies, g) = (policy(), backend());
        let mut slots = vec![slot(&quoting(7)), slot(&quoting(8))];
        let mut reqs = round(&slots, &[&[], &[]]);
        let marks = copies.lengthen(&g, &mut slots, &mut reqs);
        assert_eq!(marks, [None, copied(8, 0)]);
        assert_eq!(reqs[0].2, [106]);
        // the round is at its knee after four rows of the copy: 1 + 1 + 4
        assert_eq!(reqs[1].2, [107, 108, 109, 110, 111]);
    }

    #[test]
    fn a_copy_only_lengthens_what_the_head_drafted() {
        let (copies, g) = (policy(), backend());
        let whole: Vec<u32> = (108..115).collect();
        let cases: [(&[u32], Option<Copied>, usize); 3] = [
            // a prefix of the copy: lengthened to the knee
            (&[108, 109], copied(8, 2), KNEE),
            // the head says otherwise at its second draft: left alone
            (&[108, 999], None, 3),
            // the head drafted the copy's seven tokens itself: nothing to add
            (whole.as_slice(), None, 8),
        ];
        for (drafts, mark, len) in cases {
            let mut slots = vec![slot(&quoting(8))];
            let mut reqs = round(&slots, &[drafts]);
            let marks = copies.lengthen(&g, &mut slots, &mut reqs);
            assert_eq!((marks[0], reqs[0].2.len()), (mark, len), "{drafts:?}");
            assert_eq!(
                &reqs[0].2[1..=drafts.len()],
                drafts,
                "the head's drafts stay"
            );
        }
        let mut slots = vec![slot(&quoting(8))];
        let mut reqs = round(&slots, &[&[108, 109]]);
        copies.lengthen(&g, &mut slots, &mut reqs);
        assert_eq!(reqs[0].2, [107, 108, 109, 110, 111, 112]);
    }

    /// A stream that repeats nothing.
    fn writing() -> Vec<u32> {
        (1000..1040).collect()
    }

    /// `n` drafts of a slot's own, which no copy lengthens.
    fn own(n: u32) -> Vec<u32> {
        (1..=n).collect()
    }

    #[test]
    fn a_round_crosses_the_knee_for_long_evidence_and_several_rows() {
        let (copies, g) = (policy(), backend());
        // two copies of 7, by their evidence: both whole, or what the knee
        // leaves
        for (m, len) in [(32, [8, 8]), (40, [8, 8]), (31, [5, 1])] {
            let mut slots = vec![slot(&quoting(m)), slot(&quoting(m))];
            let mut reqs = round(&slots, &[&[], &[]]);
            copies.lengthen(&g, &mut slots, &mut reqs);
            assert_eq!(lens(&reqs), len, "{m} tokens into the quote");
        }
        // one copy of 7 beside a slot of `n` rows: n + 2 rows past the knee,
        // and its step is paid for five
        for (n, len) in [(1, 5), (2, 4), (3, 8), (5, 8)] {
            let mut slots = vec![slot(&writing()), slot(&quoting(32))];
            let mut reqs = round(&slots, &[&own(n - 1), &[]]);
            copies.lengthen(&g, &mut slots, &mut reqs);
            assert_eq!(lens(&reqs), [n as usize, len], "beside {n} rows");
        }
    }

    /// What counts is the rows the copies add: not the head's own drafts in
    /// them, nor what the band or the context cuts off.
    #[test]
    fn only_rows_a_copy_would_add_take_a_round_past_the_knee() {
        let copies = policy();
        // five rows on the head's two, beside two: four past the knee
        let mut slots = vec![slot(&writing()), slot(&quoting(32))];
        let mut reqs = round(&slots, &[&own(1), &[132, 133]]);
        copies.lengthen(&backend(), &mut slots, &mut reqs);
        assert_eq!(lens(&reqs), [2, 4]);
        // a band that ends four rows past the knee
        let g = Rows {
            exact: Some(KNEE + 4),
            ..backend()
        };
        let mut slots = vec![slot(&quoting(32)), slot(&quoting(32))];
        let mut reqs = round(&slots, &[&[], &[]]);
        copies.lengthen(&g, &mut slots, &mut reqs);
        assert_eq!(lens(&reqs), [5, 1]);
        // the second stream has one position left
        let g = Rows {
            ctx: quoting(40).len() + 1,
            ..backend()
        };
        let mut slots = vec![slot(&quoting(32)), slot(&quoting(40))];
        let mut reqs = round(&slots, &[&[], &[]]);
        copies.lengthen(&g, &mut slots, &mut reqs);
        assert_eq!(lens(&reqs), [5, 1]);
    }

    #[test]
    fn a_round_past_the_knee_has_paid_its_step() {
        let (copies, g) = (policy(), backend());
        // short evidence gets no row in a round that stands at the knee; past
        // it the rows the band has left, and none where it is full
        for (n, mark, len) in [
            (5, None, 1),
            (8, copied(8, 0), 8),
            (13, copied(8, 0), 7),
            (19, None, 1),
        ] {
            let mut slots = vec![slot(&writing()), slot(&quoting(8))];
            let mut reqs = round(&slots, &[&own(n - 1), &[]]);
            assert_eq!(copies.lengthen(&g, &mut slots, &mut reqs), [None, mark]);
            assert_eq!(lens(&reqs), [n as usize, len]);
        }
    }

    #[test]
    fn the_longest_evidence_takes_rows_first() {
        let (copies, g) = (policy(), backend());
        // in slot order the first copy would take the four rows to the knee
        let mut slots = vec![slot(&quoting(8)), slot(&quoting(32))];
        let mut reqs = round(&slots, &[&[], &[]]);
        assert_eq!(
            copies.lengthen(&g, &mut slots, &mut reqs),
            [None, copied(32, 0)]
        );
        assert_eq!(lens(&reqs), [1, 5]);
        // a second long quote takes the round past it: the first copy has
        // the three rows that are left of the band
        slots.push(slot(&quoting(32)));
        let mut reqs = round(&slots, &[&[], &[], &[]]);
        copies.lengthen(&g, &mut slots, &mut reqs);
        assert_eq!(lens(&reqs), [4, 8, 8]);
        assert_eq!(lens(&reqs).iter().sum::<usize>(), BAND);
    }

    #[test]
    fn a_live_requests_copy_takes_rows_before_a_background_one() {
        let (copies, g) = (policy(), backend());
        // by evidence alone the first would take the four rows to the knee
        let mut slots = vec![slot(&quoting(32)), slot(&quoting(8))];
        slots[0].as_mut().expect("a slot").background = true;
        let mut reqs = round(&slots, &[&[], &[]]);
        copies.lengthen(&g, &mut slots, &mut reqs);
        assert_eq!(lens(&reqs), [1, 5]);
        // beside four rows the background quote takes the round past the
        // knee, and the live one goes along
        slots.push(slot(&writing()));
        let mut reqs = round(&slots, &[&[], &[], &own(3)]);
        copies.lengthen(&g, &mut slots, &mut reqs);
        assert_eq!(lens(&reqs), [8, 8, 4]);
    }

    #[test]
    fn copies_ride_under_the_default_policy_alone() {
        let g = backend();
        assert!(CopyDrafts::elect(&g, SpecPolicy::Ladder).on);
        for policy in [SpecPolicy::Off, SpecPolicy::Auto, SpecPolicy::Fixed(3)] {
            assert!(!CopyDrafts::elect(&g, policy).on, "{policy}");
        }
    }

    #[test]
    fn a_copy_stays_inside_the_context() {
        let copies = policy();
        let history = quoting(32);
        let pos = history.len() - 1;
        for (room, mark, len) in [(3, copied(32, 0), 4), (0, None, 1)] {
            let g = Rows {
                ctx: pos + 1 + room,
                ..backend()
            };
            let mut slots = vec![slot(&history)];
            let mut reqs = round(&slots, &[&[]]);
            assert_eq!(copies.lengthen(&g, &mut slots, &mut reqs), [mark]);
            assert_eq!(lens(&reqs), [len], "{room} positions left");
        }
    }

    #[test]
    fn the_rounds_row_budget_bounds_copies_without_a_band_or_in_a_wider_one() {
        let copies = policy();
        for exact in [None, Some(40)] {
            let g = Rows {
                exact,
                knee: None,
                ctx: usize::MAX,
            };
            let mut slots: Vec<_> = (0..5).map(|_| slot(&quoting(8))).collect();
            let mut reqs = round(&slots, &[&[], &[], &[], &[], &[]]);
            copies.lengthen(&g, &mut slots, &mut reqs);
            assert_eq!(lens(&reqs), [8, 8, 8, 7, 1], "a band of {exact:?}");
        }
    }

    #[test]
    fn a_knee_past_the_band_does_not_widen_it() {
        let copies = policy();
        let g = Rows {
            exact: Some(KNEE - 2),
            ..backend()
        };
        let mut slots = vec![slot(&quoting(32))];
        let mut reqs = round(&slots, &[&[]]);
        copies.lengthen(&g, &mut slots, &mut reqs);
        assert_eq!(lens(&reqs), [KNEE - 2]);
    }

    #[test]
    fn nothing_is_copied_where_the_policy_is_off_or_the_slot_holds_a_picture() {
        let g = backend();
        let mut slots = vec![slot(&quoting(32))];
        let mut reqs = round(&slots, &[&[]]);
        let off = CopyDrafts { on: false };
        assert_eq!(off.lengthen(&g, &mut slots, &mut reqs), [None]);
        assert_eq!(lens(&reqs), [1]);
        // a picture slot's positions run past its token history
        let copies = policy();
        let held = slots[0].as_mut().expect("a slot");
        held.pos = held.history.len() as u32 + 5;
        let mut reqs = round(&slots, &[&[]]);
        assert_eq!(copies.lengthen(&g, &mut slots, &mut reqs), [None]);
        assert_eq!(lens(&reqs), [1]);
    }

    #[test]
    fn a_copied_chunk_leaves_the_depth_ladder_where_it_was() {
        let g = backend();
        let mut slot = slot(&quoting(8)).expect("a slot");
        let mut tick = RoundTally::default();
        assert_eq!(slot.k_now, 2);
        // two drafts of the head's and five copied, every one accepted: the
        // request counts them all, the tick's tally the head's, and the ladder
        // does not move
        slot.book_round(&mut tick, 8, 7, copied(8, 2), &g);
        assert_eq!(slot.k_now, 2);
        assert_eq!((slot.spec_drafted, slot.spec_accepted), (7, 7));
        assert_eq!((tick.drafted, tick.accepted), (2, 2));
        // a chunk that misses at once does not move it either
        slot.book_round(&mut tick, 8, 0, copied(8, 2), &g);
        assert_eq!(slot.k_now, 2);
        assert_eq!((slot.spec_drafted, slot.spec_accepted), (14, 7));
        assert_eq!((tick.drafted, tick.accepted), (4, 2));
        // the head's own two drafts, both accepted: the ladder doubles
        slot.book_round(&mut tick, 3, 2, None, &g);
        assert_eq!(slot.k_now, 4);
        assert_eq!((slot.spec_drafted, slot.spec_accepted), (16, 9));
        assert_eq!((tick.drafted, tick.accepted), (6, 4));
    }

    /// A model that quotes the passage it read: behind `t` comes
    /// `t % PASSAGE + 1`. Its head drafts nothing and its rounds are two
    /// drafts deep, so a wider chunk is a copy's. It notes the widest chunk of
    /// each kind of round.
    #[derive(Default)]
    struct Quoter {
        /// greedy, sampled on the device, sampled by the service
        widest: [usize; 3],
    }

    const PASSAGE: u32 = 40;

    fn next(t: u32) -> u32 {
        t % PASSAGE + 1
    }

    /// Logits that leave a sampler nothing but what comes behind `t`.
    fn row(t: u32) -> Vec<f32> {
        let mut l = vec![0.; PASSAGE as usize + 1];
        l[next(t) as usize] = 1e3;
        l
    }

    impl Quoter {
        /// Every row's pick of a round of this kind.
        fn verify(&mut self, kind: usize, reqs: &[(usize, usize, Vec<u32>)]) -> Vec<u32> {
            let widest = reqs.iter().map(|r| r.2.len()).max();
            self.widest[kind] = self.widest[kind].max(widest.unwrap_or(0));
            reqs.iter().flat_map(|r| &r.2).map(|&t| next(t)).collect()
        }
    }

    impl Generator for Quoter {
        fn reset(&mut self) {}
        fn vocab(&self) -> usize {
            PASSAGE as usize + 1
        }
        fn forward(&mut self, t: u32) -> Result<Vec<f32>, GenError> {
            Ok(row(t))
        }
        fn forward_batch(&mut self, tokens: &[u32], _: &[u32]) -> Result<Vec<f32>, GenError> {
            Ok(tokens.iter().flat_map(|&t| row(t)).collect())
        }
        fn forward_prefill_batch(
            &mut self,
            items: &[(usize, Vec<u32>)],
        ) -> Result<Vec<Vec<f32>>, GenError> {
            Ok(items.iter().map(|(_, p)| row(p[p.len() - 1])).collect())
        }
        fn spec_capable(&self) -> bool {
            true
        }
        fn spec_depth_cap(&self) -> Option<usize> {
            Some(2)
        }
        fn spec_copy_drafts(&self) -> bool {
            true
        }
        fn spec_ensure_warm(&mut self, _: usize, _: &[u32], _: u32) -> Result<bool, GenError> {
            Ok(true)
        }
        fn spec_draft_batch(
            &mut self,
            pendings: &[(usize, u32)],
            _: usize,
        ) -> Result<Option<Vec<Vec<u32>>>, GenError> {
            Ok(Some(vec![Vec::new(); pendings.len()]))
        }
        fn forward_spec_batch(
            &mut self,
            reqs: &[(usize, usize, Vec<u32>)],
        ) -> Result<Option<Vec<u32>>, GenError> {
            Ok(Some(self.verify(0, reqs)))
        }
        fn forward_spec_batch_plans(
            &mut self,
            reqs: &[(usize, usize, Vec<u32>)],
            _: &[DevicePlan],
        ) -> Result<Option<Vec<u32>>, GenError> {
            Ok(Some(self.verify(1, reqs)))
        }
        fn forward_spec_verify(
            &mut self,
            reqs: &[(usize, usize, Vec<u32>)],
        ) -> Result<Option<Vec<f32>>, GenError> {
            self.verify(2, reqs);
            Ok(Some(
                reqs.iter()
                    .flat_map(|r| &r.2)
                    .flat_map(|&t| row(t))
                    .collect(),
            ))
        }
    }

    /// A reply that quotes its prompt is verified eight rows at a time, seven
    /// of them copied, in each of the service's three speculative rounds.
    #[test]
    fn every_kind_of_round_takes_copies() {
        let _ = policy(); // (the default ceilings)
        let sampled = |top_p| SamplingParams {
            temperature: 1.0,
            top_p,
            ..SamplingParams::default()
        };
        let samplers = [SamplingParams::default(), sampled(1.0), sampled(0.9)];
        for (kind, sampler) in samplers.into_iter().enumerate() {
            let mut g = Quoter::default();
            let vocab = g.vocab();
            let (send, requests) = std::sync::mpsc::channel();
            let prompt = (1..=PASSAGE).chain(1..=10).collect();
            let (mut req, mut events) = request(prompt, 60, false);
            req.sampler = sampler;
            send.send(req).unwrap();
            drop(send);
            run_batched(
                &mut g,
                &requests,
                2,
                vocab,
                &Arc::new(EngineMetrics::default()),
                &ShutdownCtl::new(),
                None,
            );
            let quote = std::iter::successors(Some(11), |&t| Some(next(t)));
            let quote: Vec<u32> = quote.take(60).collect();
            assert_eq!(heard(&mut events), (quote, false), "kind {kind}");
            let mut widest = [0; 3];
            widest[kind] = 8;
            assert_eq!(g.widest, widest, "greedy, on the device, by the service");
        }
    }
}
