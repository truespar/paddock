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
//! included - runs beside it.

use super::*;
use std::collections::HashSet;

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
