//! Idle upkeep for a resident model. Two macOS behaviors tax the first pass
//! after a quiet stretch:
//! - Apple silicon parks an idle GPU after about a second; the first command
//!   buffer afterwards stalls for a time that grows with the gap and with the
//!   resident footprint. Measured on the M5 Max with Qwen4 35B (32 GB
//!   resident): a 76-token prefill takes 72 ms back to back, 470 ms after 3 s
//!   idle - every request that arrives after a pause paid that in its TTFT.
//! - Residency-set memory of an idle process can be unwired unless the set's
//!   residency is requested again.
//! The fix is the cheap one: a one-thread kernel and a residency renewal now
//! and then while idle (`touch`, `renew_residency`). When to call them is the
//! serving layer's decision (a bounded window after the last request, so an
//! idle laptop still lets the GPU park). The phenomenon and the remedy were
//! studied from oMLX's keep-warm (engine_pool `_touch_gpu`) and MLX's
//! residency refresh; this implementation is ours.
use super::*;
use std::time::{Duration, Instant};

/// Touch at most this often: the GPU parks after about a second (a 1.5 s
/// gap already shows the stall starting; 1 to 2 s of upkeep measured clean).
const EVERY: Duration = Duration::from_secs(1);
/// Keep warm for this long after the scheduler went quiet, then let the GPU
/// park: covers the pauses of an agent's tool calls and a person's reading
/// between turns, while an idle laptop with a resident model still reaches
/// its idle power state. A request after that pays one wake stall.
const WINDOW: Duration = Duration::from_secs(300);

#[derive(Default)]
pub(super) struct State {
    counter: Option<Buffer>,
    last: Option<Instant>,
}

impl MetalDevice {
    /// Serving-layer upkeep (Generator::idle_upkeep): called on every idle
    /// wake with the time since the scheduler went quiet. Touches the GPU and
    /// renews residency at most every `EVERY`, only within `WINDOW`. Failures
    /// are logged, never raised: upkeep must not fail an idle server.
    pub fn idle_upkeep(&self, quiet: Duration) {
        if quiet > WINDOW || !self.healthy() {
            return;
        }
        let mut state = self.upkeep.lock().unwrap_or_else(|e| e.into_inner());
        if state.last.is_some_and(|t| t.elapsed() < EVERY) {
            return;
        }
        state.last = Some(Instant::now());
        if state.counter.is_none() {
            match self.alloc(16) {
                Ok(buffer) => state.counter = Some(buffer),
                Err(error) => {
                    tracing::debug!(%error, "Metal idle upkeep: no counter buffer");
                    return;
                }
            }
        }
        if let Some(counter) = &state.counter
            && let Err(error) = self.touch(counter)
        {
            tracing::debug!(%error, "Metal idle upkeep: touch failed");
        }
        self.renew_residency();
    }

    /// Run one trivial kernel and wait for it (about 0.1 ms on an awake GPU).
    /// `counter` is any 4-byte-or-larger buffer the caller owns; its first
    /// word is incremented.
    pub(crate) fn touch(&self, counter: &Buffer) -> Result<()> {
        let cmd = self.begin()?;
        cmd.dispatch("paddock_touch", &[counter], &[0u32], [1, 1, 1], 1);
        cmd.finish().map(|_| ())
    }

    /// Ask again for residency of every fixed-resident allocation.
    pub(crate) fn renew_residency(&self) {
        if let Some(set) = &self.residency {
            set.renew();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One touch per `EVERY`, none past `WINDOW`, and the kernel really ran.
    #[test]
    fn idle_upkeep_touches_at_most_once_per_period_inside_the_window() {
        let d = MetalDevice::new(Some(8 << 20)).unwrap();
        let touches = |d: &MetalDevice| {
            let state = d.upkeep.lock().unwrap();
            state
                .counter
                .as_ref()
                .map_or(0, |c| unsafe { c.read_u32(1)[0] })
        };
        d.idle_upkeep(WINDOW + Duration::from_secs(1));
        assert_eq!(touches(&d), 0, "past the window: the GPU may park");
        d.idle_upkeep(Duration::ZERO);
        d.idle_upkeep(Duration::from_millis(250));
        assert_eq!(touches(&d), 1, "rate-limited to one touch per period");
        d.upkeep.lock().unwrap().last = Some(Instant::now() - EVERY);
        d.idle_upkeep(Duration::from_secs(2));
        assert_eq!(touches(&d), 2);
    }
}
