//! Verify walks as CUDA graphs. A decode tick replays its capture; a verify
//! walk launched its ~1,000 kernels one by one, which on an RTX PRO 6000 cost
//! a round 3 to 5 ms the GPU spent waiting for the next launch.
//!
//! The walk's kernels take the slots, positions, runs and carries from tables
//! staged before it, so a capture is good for every round of its shape
//! (`Shape`), whatever slots it holds. What a round does around its walk - the
//! saves, the commit, the rollbacks - stays eager.

use super::*;

/// What a captured walk bakes in.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    rows: usize,
    runs: usize,
    /// a run longer than the PLE conv's dilation, whose ring steps in windows
    /// (`ple_layer::ring_windows`; which run it is does not matter to them)
    long: bool,
    qsa: bool,
}

struct Seen {
    shape: Shape,
    walks: u32,
    used: u64,
    graph: Option<Q4xSendGraph>,
    /// its capture failed: this shape stays eager
    refused: bool,
}

/// The captured walks, the least recently used leaving first.
#[derive(Default)]
pub(super) struct VerifyGraphs {
    seen: Vec<Seen>,
    clock: u64,
}

/// Shapes remembered at once. A serve of 32 streams walks a shape for every
/// number of them that is decoding, at two depths, and arrivals keep moving
/// that number: with 24 a fifth of the rounds beside long prompts ran eagerly
/// behind an eviction (2 ms) and one in twenty waited for a capture.
const SHAPES: usize = 96;
/// A shape is captured behind this walk of it. The ones up to it run eagerly,
/// which also sizes the pack's scratch: nothing can be allocated inside a
/// capture.
const CAPTURE_AT: u32 = 2;
/// Device memory a capture leaves alone. One takes 5 MB on a card.
const CAPTURE_ROOM: usize = 512 << 20;

impl VerifyGraphs {
    /// The shape's entry, walked once more; the least recently used one makes
    /// room for a new shape.
    fn walked(&mut self, e: &GpuExecutor, shape: Shape) -> Result<usize, GpuModelError> {
        self.clock += 1;
        let i = match self.seen.iter().position(|s| s.shape == shape) {
            Some(i) => i,
            None => {
                if self.seen.len() == SHAPES {
                    let old = (0..SHAPES).min_by_key(|&i| self.seen[i].used);
                    // its last replay may still be running
                    e.synchronize()?;
                    self.seen.swap_remove(old.expect("a full list"));
                }
                self.seen.push(Seen {
                    shape,
                    walks: 0,
                    used: 0,
                    graph: None,
                    refused: false,
                });
                self.seen.len() - 1
            }
        };
        let s = &mut self.seen[i];
        s.walks += 1;
        s.used = self.clock;
        Ok(i)
    }
}

impl Qwen4ExpGpu {
    /// The staged verify walk over `runs`: a replay of its shape's capture,
    /// or the walk itself.
    pub(super) fn verify_walk_run(&mut self, runs: &[Run]) -> Result<(), GpuModelError> {
        let n: usize = runs.iter().map(|r| r.len).sum();
        let Some(shape) = self.verify_shape(runs, n) else {
            return self.device_walk(n, Phase::PrefillRuns);
        };
        let i = self.verify_graphs.walked(&self.exec, shape)?;
        let Some(g) = &self.verify_graphs.seen[i].graph else {
            self.device_walk(n, Phase::PrefillRuns)?;
            let seen = &self.verify_graphs.seen[i];
            if seen.walks >= CAPTURE_AT && !seen.refused {
                self.verify_capture(i, n);
            }
            return Ok(());
        };
        // a replayed walk leaves the f32 state, as a replayed tick does
        self.sc.h16 = false;
        let failed = |e| crate::gpu::GpuError::Driver(format!("verify graph replay: {e}"));
        Ok(g.launch().map_err(failed)?)
    }

    /// Record shape `i`'s walk of `n` rows for its next round, while the card
    /// runs the one just launched: 14 to 32 ms of host work, most of it the
    /// instantiation, that an idle card used to wait out. A graph only saves
    /// launches, so one that cannot be had is no error.
    fn verify_capture(&mut self, i: usize, n: usize) {
        let room =
            cudarc::driver::result::mem_get_info().is_ok_and(|(free, _)| free > CAPTURE_ROOM);
        let graph = if room {
            self.capture_walk(n, Phase::PrefillRuns)
                .unwrap_or_else(|e| {
                    tracing::warn!("qwen4exp: a verify walk of {n} rows stays eager: {e}");
                    None
                })
        } else {
            None
        };
        let seen = &mut self.verify_graphs.seen[i];
        seen.refused = graph.is_none();
        seen.graph = graph;
    }

    /// The shape this walk is captured under; `None` where something in it
    /// still depends on the host (a pack without the one-launch forms, a
    /// spliced picture, rows past the decode attention's).
    fn verify_shape(&self, runs: &[Run], n: usize) -> Option<Shape> {
        let vf = self.verify.as_ref()?;
        let fits = self.graph_capture
            && n <= VERIFY_DECODE_ROWS
            && self.walk_splice.is_empty()
            && vf.host_free(n)
            && gdn_runs::conv_one_launch(&self.exec, runs);
        fits.then(|| Shape {
            rows: n,
            runs: runs.len(),
            long: runs.iter().any(|r| r.len > PLE_DILATION),
            qsa: self.walk_qsa,
        })
    }

    /// Record a walk as a graph, without running it. The capture ends even if
    /// the walk failed: a stream left in capture mode fails every launch after
    /// it with an error about something else.
    pub(super) fn capture_walk(
        &mut self,
        n: usize,
        phase: Phase,
    ) -> Result<Option<Q4xSendGraph>, GpuModelError> {
        self.exec
            .stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| crate::gpu::GpuError::Driver(format!("begin_capture: {e}")))?;
        let walked = self.device_walk(n, phase);
        let graph = crate::gpu::end_capture_no_flags(&self.exec.stream)
            .map_err(|e| crate::gpu::GpuError::Driver(format!("end_capture: {e}")));
        walked?;
        Ok(graph?.map(Q4xSendGraph))
    }
}
