//! The decode lane's scheduling (`Generator::supports_span_lane`).
//!
//! A mixed tick walks the decoding rows and then the prompt span, so while
//! prompts arrive each decoding stream gets a token per span, or a round's
//! where all of them are sampled on the device. With a decode lane the loop
//! launches the span without waiting for it and keeps running its ordinary
//! decode ticks - host-sampled rows, constraints and stop masks included -
//! which the backend serves beside the span. A turn of the loop finishes the
//! span once its walk is done, or at once when no decoding row is left to tick
//! beside it, and launches the next one - unless the backend did so itself
//! while it waited for a round (`Generator::unified_span_live`): then a turn
//! takes the finished prompts alone. The mixed tick stands down while a span is
//! in flight; the plain decode path - its speculative rounds
//! included - runs beside it, though not all the time where the backend says
//! so (`Generator::span_stands_aside`): the decoding rows stand aside while
//! the span has the device to itself, up to a limit (`Aside`), unless the span
//! walks only background prompts beside a live reply (`aside_for`).

use super::*;
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Who has the device while a prompt span is in flight: the span, alone, until
/// the decoding rows have stood for `alone`; then a round runs beside it, and
/// the span is alone again.
///
/// On GB10 the memory bounds both lanes, so that side by side one loses what
/// the other gains. But the prompt takes longer, its reply joins the rounds
/// that much later, and until then the rounds are narrow, where a token costs
/// more.
pub(super) struct Aside {
    alone: Duration,
    /// since when the rows have stood
    since: Option<Instant>,
}

/// The longest wait for the span at a time: in between the loop takes in the
/// requests that came, for the next span.
const ASIDE_TURN: Duration = Duration::from_millis(5);

impl Aside {
    /// 0: a round beside every span, all the time.
    pub(super) fn new(alone: Duration) -> Self {
        Self { alone, since: None }
    }

    /// 100 ms where the backend's lanes stand aside
    /// (`Generator::span_stands_aside`), else none. In a development build
    /// `PADDOCK_SPAN_ALONE_MS` sets it on any backend (0: none).
    pub(super) fn elect(generator: &dyn Generator) -> Self {
        let stands = generator.span_stands_aside();
        let ms = paddock_models::dev_var!("PADDOCK_SPAN_ALONE_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if stands { 100 } else { 0 });
        Self::new(Duration::from_millis(ms))
    }

    /// A span is in flight: do the decoding rows stand aside this turn? Waits
    /// for the span if so, a moment.
    pub(super) fn stands(&mut self, generator: &dyn Generator) -> bool {
        if self.since.get_or_insert_with(Instant::now).elapsed() >= self.alone {
            self.since = None;
            return false;
        }
        let turn = Instant::now();
        while !generator.unified_span_done() && turn.elapsed() < ASIDE_TURN {
            std::thread::sleep(Duration::from_micros(50));
        }
        true
    }

    /// No span is in flight: the rounds go on.
    pub(super) fn over(&mut self) {
        self.since = None;
    }
}

/// Whether the decoding rows stand aside for the span in flight at all: not
/// where every prompt it may walk is background work (`GenRequest::background`)
/// and a live reply decodes. A live reply goes before the batch queue's
/// prompts, as it does where they would start (`hold_bg`).
pub(super) fn aside_for(slots: &[Option<Slot>], chunking: &HashSet<usize>) -> bool {
    let live = |s: &Slot| !s.background;
    let walks_live = chunking
        .iter()
        .any(|&k| slots[k].as_ref().is_some_and(live));
    let decodes_live = slots
        .iter()
        .enumerate()
        .any(|(k, s)| s.as_ref().is_some_and(|s| s.prefilled && live(s)) && !chunking.contains(&k));
    walks_live || !decodes_live
}

/// A prefilled slot outside the chunk queue: a row the lane can tick.
pub(super) fn lane_rows(slots: &[Option<Slot>], chunking: &HashSet<usize>) -> bool {
    slots
        .iter()
        .enumerate()
        .any(|(k, s)| s.as_ref().is_some_and(|s| s.prefilled) && !chunking.contains(&k))
}

/// Launch the queue's next span beside the lane. True when one is in flight;
/// false when nothing was launched, or the launch failed and its slots were
/// handled here (the caller ends the turn).
pub(super) fn launch(
    generator: &mut dyn Generator,
    slots: &mut [Option<Slot>],
    chunking: &mut HashSet<usize>,
    mm_encoding: &mut HashSet<usize>,
    mix_deferred: &mut Vec<DeferredFinish>,
    preempted: &mut Vec<Slot>,
    pool_stats: bool,
    metrics: &EngineMetrics,
) -> Result<bool, ()> {
    // the decode rows walk apart, so the span takes a whole tick's rows
    match generator.unified_span_launch(mixed_tick_budget(0), &[]) {
        Ok(launched) => Ok(launched),
        Err(GenError::PoolExhausted) => {
            preempt_or_fail(
                generator,
                slots,
                preempted,
                chunking,
                mix_deferred,
                pool_stats,
                metrics,
            );
            Err(())
        }
        Err(e) => {
            tracing::warn!("serve: unified_span_launch failed: {e}");
            fail_all(generator, slots, chunking, mm_encoding, mix_deferred, &e);
            Err(())
        }
    }
}

/// Finish the span in flight: each prompt it finished takes its first token.
pub(super) fn finish(
    generator: &mut dyn Generator,
    slots: &mut [Option<Slot>],
    chunking: &mut HashSet<usize>,
    mm_encoding: &mut HashSet<usize>,
    mix_deferred: &mut Vec<DeferredFinish>,
    preempted: &mut Vec<Slot>,
    pool_stats: bool,
    metrics: &EngineMetrics,
) {
    match generator.unified_span_finish() {
        Ok(finished) => {
            for (k, fin, rows) in finished {
                match fin {
                    FinishSample::Logits(logits) => {
                        finish_prefill(generator, slots, k, logits, rows as u32, metrics)
                    }
                    // launched without finisher plans, a span samples nothing:
                    // a backend that did broke the contract
                    FinishSample::Sampled(_) => {
                        tracing::error!("serve: decode lane: slot {k} finished sampled, unplanned");
                        if let Some(s) = slots[k].take() {
                            let e = GenError::Backend("span finished without a plan".into());
                            let _ = s.events.send(TokenEvent::Error(EngineError::from_gen(&e)));
                        }
                    }
                }
                chunking.remove(&k);
            }
        }
        Err(GenError::PoolExhausted) => {
            preempt_or_fail(
                generator,
                slots,
                preempted,
                chunking,
                mix_deferred,
                pool_stats,
                metrics,
            );
        }
        Err(e) => {
            tracing::warn!("serve: unified_span_finish failed: {e}");
            fail_all(generator, slots, chunking, mm_encoding, mix_deferred, &e);
        }
    }
}
