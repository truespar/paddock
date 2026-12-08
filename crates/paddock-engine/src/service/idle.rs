//! What the scheduler does around idle: going idle, each idle wake (every
//! 250 ms with nothing in flight), and leaving.

use std::time::Instant;

use super::{MODEL_MEM_REFRESH, refresh_model_mem};
use crate::generator::Generator;
use crate::metrics::EngineMetrics;
use crate::pacing::Pacers;
use crate::spec_policy::SpecController;
use crate::tick_calibration::Saver;

/// The batched scheduler just went idle: save what the busy stretch learned
/// and hand back what the finished requests freed - once, not every wake.
pub(super) fn enter(
    calib: &mut Saver,
    pacers: &Pacers,
    spec: &SpecController,
    generator: &mut dyn Generator,
    metrics: &EngineMetrics,
) {
    calib.tick(true, pacers, spec);
    generator.release_idle_memory();
    // and the ledger with it: it refreshes on busy passes only, so an
    // idle server would keep publishing its last busy reading
    refresh_model_mem(generator, metrics, &mut None, MODEL_MEM_REFRESH);
}

/// Keep the device warm, save what the last busy stretch learned, and pump
/// the KV tier: idle is when the durability plan writes the sessions that
/// just went quiet to disk - pumped only on busy passes, a server that went
/// idle kept them RAM-only until the next request or shutdown.
pub(super) fn wake(
    calib: &mut Saver,
    pacers: &Pacers,
    spec: &SpecController,
    generator: &mut dyn Generator,
    quiet: Instant,
) {
    // Device upkeep first (`quiet` is when the scheduler went idle): it is
    // what keeps the next request's first pass from paying a wake stall
    // (Generator::idle_upkeep).
    generator.idle_upkeep(quiet.elapsed());
    calib.tick(true, pacers, spec);
    generator.tier_pump();
}

/// When the serial or diffusion request loop went quiet, for
/// `Generator::idle_upkeep` (the batched scheduler times `wake` itself).
#[derive(Default)]
pub(super) struct Quiet(Option<Instant>);

impl Quiet {
    /// A request arrived: the quiet stretch is over.
    pub(super) fn end<T>(&mut self, req: T) -> T {
        self.0 = None;
        req
    }

    /// An empty 250 ms receive: device upkeep, timed from the first one.
    pub(super) fn upkeep(&mut self, generator: &mut dyn Generator) {
        let since = *self.0.get_or_insert_with(Instant::now);
        generator.idle_upkeep(since.elapsed());
    }
}

/// Leaving the scheduler on a shutdown request: the KV tier gets its last
/// chance to keep what only the GPU holds (`Generator::tier_flush_at_exit`).
pub(super) fn leave(generator: &mut dyn Generator, live: usize) {
    tracing::info!("engine: shutdown requested - leaving the scheduler ({live} live)");
    generator.tier_flush_at_exit();
}
