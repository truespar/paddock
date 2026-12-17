//! The decode lane: plain decode ticks beside a prompt span.
//!
//! A mixed tick walks the decoding rows and then the prompt span, so while
//! long prompts arrive every decoding sequence gets one token a span, or one
//! speculative round where all of them are sampled on the device (a reply with
//! tools is not). With the lane the service launches the span without waiting
//! for it (`span_launch`), keeps ticking the decoding slots on a stream of
//! their own, and finishes the span once its walk is done (`span_finish`). The
//! memory paces both walks: side by side each is slower than by itself, and
//! what the decoding sequences gain while a prompt is being read, the
//! prompt pays for. So the service holds the rounds back while a span walks and
//! runs one beside it now and then (`Generator::span_stands_aside`).
//!
//! The two walks write disjoint slots of the per-slot state - KV pages, GDN
//! recurrence and conv windows, PLE rings, index caches - and everything else
//! a walk writes the lane has its own copy of: the walk scratch, the dense
//! staging, the PLE plane, the device block table, the prefix cache's
//! descriptor plane and the captured tick graphs. `with_lane` swaps them in.
//! The pack's bf16 K-split partials are the lane's own as well: its streams
//! take planes of their own (`GpuExecutor::bf16ks_own_planes`), where they
//! would otherwise share the process plane with the span.
//!
//! The span walks on a stream of its own too (`span_swap`): the main lane's
//! planes, an executor forked at the span's priority. The decode lane's
//! blocks win dispatch over the span's (`LanePrio::Decode`), so a round's
//! launches do not stand in line behind a span's. The lane's side stream has
//! the lane's priority: the walk waits for what it forks there. The main
//! stream keeps the greatest priority it has in every other family, and
//! outside a flight nothing runs on the span's.
//!
//! The two lanes' blocks share the SMs as well as the memory (the pack's
//! `lanes.cuh`). Over half the SMs a decode round's launches that the
//! memory paces still get most of their bytes a second, so beside a span
//! those of them that ask take that many (`lane_sms`) and leave the span's
//! products the rest; and the span's stream says after how many tasks a
//! block of a launch that asks gives its SM back (`SPAN_STAY`).
//!
//! Three waits order what is left. The span starts behind everything the
//! main lane queued (`start`). The lane waits for everything queued before
//! the span's first kernel (`lane_fence`, at its first device walk): the
//! settled GDN carries of the slots it ticks, a restore whose checkpoint
//! pages a lane tick taking pages could steal, a snapshot published at the
//! span's start that an admission on the lane may resume from. The span's
//! finish waits for the walk (`done`) and for the lane's latest work
//! (`tail`): the drafter's head passes, whose planes the finish's seeding
//! uses.
//!
//! The host stands still while a round's walk runs, most of the round. Where it
//! draws the round's tokens itself (`verify_open`, `verify_open_heads`) it
//! watches the span meanwhile: one that ends in that time is landed there and
//! the next one launched, rather than at the round's end (`span_turn`). It asks
//! without a pause, so its thread is busy as long as the walk runs.
//!
//! A span's launch can hold it too. A walk of more launches and copies than the
//! driver queues for one stream goes on at the device's pace once that queue is
//! full, and no round begins until the last of them is queued.
//!
//! While a span is in flight the main lane belongs to it. Every other call
//! that reaches the device runs on the lane - the plain tick, its stop
//! pressure, a speculative round (the drafter's head passes, the verify walk
//! and its commit), prompt admission, slot release - and the rest settles the
//! span first (`settle_flight`): its results wait for the service's next
//! `span_finish`. A round wider than the lane's planes settles it too
//! (`lane_round`). The verify round's own planes are one set: whichever lane
//! walks a round has them, and the span's finish orders the two.
//!
//! Load builds the lane for Qwen4 on GB10, where every layer's experts are in
//! NVFP4 (`lane_on`); in a development build `PADDOCK_Q4X_LANE=0` declines it,
//! for an A/B.

use super::*;
use crate::generator::FinishSample;
use crate::gpu::from_driver;
use cudarc::driver::{CudaEvent, DriverError, result, sys};
use std::time::{Duration, Instant};

/// Whether load builds the decode lane: for Qwen4 on GB10, the model and the
/// one board it was measured on, where every layer's experts are in NVFP4 -
/// what its gate (`tests/gpu_qwen4_lane.rs`) and its measurements cover; the
/// walks over other experts use planes of which there is one set. Not in the
/// f16 dense class either, whose warp-MMA tile sums its slices on a plane that
/// the process has one of. (A board that runs that class's tcgen05 tiles, cc
/// 10.0, would have to keep them off their K-split beside a lane: its slices
/// wait for one another across blocks, gemm/f16_dense.cuh.) In a development
/// build `PADDOCK_Q4X_LANE=0` declines it (an A/B).
pub(super) fn lane_on(exec: &GpuExecutor, cfg: &Qwen4ExpConfig, layers: &[Qwen4ExpLayer]) -> bool {
    use super::super::{DenseClass, dense_class_from_env};
    let nvf4 = |l: &Qwen4ExpLayer| matches!(l.moe.seats, ExpertSeats::Nvf4 { .. });
    // measured on GB10 only; other boards keep no lane until measured
    exec.compute_capability() == (12, 1)
        && cfg.qwen4
        && layers.iter().all(nvf4)
        && dense_class_from_env() != DenseClass::F16
        && paddock_models::dev_var!("PADDOCK_Q4X_LANE").as_deref() != Ok("0")
}

/// The SMs that a decode round's launches take beside a span where the memory
/// paces them: half the device's `sms`, which on GB10 (24 of 48) bring most
/// of the bytes that all of them do (lanes.cuh). In a development build
/// `PADDOCK_Q4X_LANE_SMS` sets another count for an A/B (0: all).
fn lane_sms(sms: usize) -> usize {
    paddock_models::dev_var!("PADDOCK_Q4X_LANE_SMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(sms / 2)
}

/// The tasks after which a block of a span's long launches - the mixes, the
/// experts, the attention, the dense planes in s8 - leaves its SM (0: not before
/// the launch is done).
/// The linear attention's have one task each, a head's whole run, and stay.
const SPAN_STAY: usize = 1;

/// Which lane's blocks win dispatch while a span is in flight
/// (`PADDOCK_Q4X_LANE_PRIO`, an A/B switch): the decode lane's (the
/// default), neither's (`equal`: both at the greatest priority, their blocks
/// interleave), or the span's (`spans`: the split the main stream and a
/// plain fork give).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LanePrio {
    Decode,
    Equal,
    Spans,
}

fn lane_prio() -> LanePrio {
    static P: std::sync::OnceLock<LanePrio> = std::sync::OnceLock::new();
    *P.get_or_init(
        || match paddock_models::dev_var!("PADDOCK_Q4X_LANE_PRIO").as_deref() {
            Ok("equal") => LanePrio::Equal,
            Ok("spans") => LanePrio::Spans,
            _ => LanePrio::Decode,
        },
    )
}

/// Non-blocking: nothing is left to wait for at `e`. Also where the device has
/// failed: whoever reads the results then hears of it.
fn over(e: &CudaEvent) -> bool {
    const NOT_YET: DriverError = DriverError(sys::cudaError_enum::CUDA_ERROR_NOT_READY);
    // SAFETY: a live event; the query has no side effects
    let now = unsafe { result::event::query(e.cu_event()) };
    now != Err(NOT_YET)
}

/// The rows a lane walk carries: a plain tick's one a slot, the drafter's
/// drain pass over a full stash, and a verify round - two rows a slot at the
/// widths that draft one deep, and at least the band whose rows keep the
/// tick's numerics (`moe_layer::VERIFY_BAND_ROWS`), which also holds the
/// narrow widths' deeper drafts and copy chunks. A wider round settles the
/// span and walks on the main lane (`lane_round`).
fn lane_rows(slots: usize) -> usize {
    (2 * slots)
        .max(mtp::STASH_CAP)
        .max(moe_layer::VERIFY_BAND_ROWS)
}

/// The lane's walk state - or, while `with_lane` runs, the main lane's.
pub(super) struct DecodeLane {
    exec: Arc<GpuExecutor>,
    sc: Scratch,
    stage: DenseStage,
    ple_raw: CudaSlice<u8>,
    ple_stage: Vec<u8>,
    ple_pre: Option<ple::PlePrefetch>,
    walk_rows: usize,
    batch_graphs: Vec<[Option<Q4xSendGraph>; 2]>,
    decode_graph: [Option<Q4xSendGraph>; 2],
    /// the lane's device block table and prefix descriptor plane, made once
    /// the pool and the cache exist (`bind`)
    d_tab: Option<CudaSlice<u32>>,
    descs: Option<CudaSlice<u64>>,
    /// the executor a span walks on, at the span's priority (`span_swap`)
    span: Arc<GpuExecutor>,
    /// recorded on the main lane at a span's launch: the span's stream waits
    /// for it
    start: CudaEvent,
    /// recorded on the span's stream before its walk: the lane's work waits
    /// for it
    fence: CudaEvent,
    /// a span is launched from inside a round (`span_turn`): what the round
    /// has on the lane's stream goes ahead of the fence, whose wait is `owed`
    /// until the round has read it
    turning: bool,
    owed: bool,
    /// recorded on the lane after its latest work: the main lane waits for it
    /// at a span's finish
    tail: CudaEvent,
    /// recorded on the lane behind a round's walk, which the host waits for
    /// (`turn_while_walking`)
    walked: CudaEvent,
    /// recorded on the span's stream after its walk: the main lane waits for
    /// it at the span's finish
    done: CudaEvent,
    census: Census,
}

/// A prompt span between its launch and its finish.
pub(super) struct SpanFlight {
    w: chunked::MixedWalk,
    /// the rows it was launched for, at most
    budget: usize,
    /// launched from inside a round (`span_turn`)
    turned: bool,
    /// the launch's start, and the host time it took
    t0: Instant,
    launch: Duration,
    /// decode-lane calls beside it
    calls: u32,
}

impl SpanFlight {
    /// Nothing in flight, on a lane whose round goes on (`span_turn`).
    fn landed(budget: usize) -> Self {
        SpanFlight {
            w: chunked::MixedWalk::default(),
            budget,
            turned: true,
            t0: Instant::now(),
            launch: Duration::ZERO,
            calls: 0,
        }
    }
}

/// What the finished spans carried and cost, logged every `LOG_EVERY`.
#[derive(Default)]
struct Census {
    spans: u64,
    /// those launched from inside a round
    turned: u64,
    rows: u64,
    /// host time in the launches
    launch: Duration,
    /// launch to finish
    flight: Duration,
    /// the finishes' waits for the walk
    wait: Duration,
    /// decode-lane calls beside the spans
    calls: u64,
}

const LOG_EVERY: u64 = 16;

impl DecodeLane {
    /// The lane for a `slots`-wide instance: a stream forked off `exec` and
    /// walk planes for `lane_rows` rows. Built before the KV pool plans, so
    /// the pool's grant sees it; `bind` completes it. None on a pack that
    /// cannot give the lane's streams K-split planes of their own.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        exec: &Arc<GpuExecutor>,
        cfg: &Qwen4ExpConfig,
        layers: &[Qwen4ExpLayer],
        slots: usize,
        max_tokens: usize,
        kq_lanes: bool,
        q8_experts: bool,
        nvf4_experts: bool,
        ple_row_bytes: usize,
    ) -> Result<Option<Self>, GpuModelError> {
        if !exec.has_bf16ks_lane() {
            tracing::warn!(
                "qwen4exp: this pack cannot give a decode lane its own bf16 K-split plane \
                 (slot 1178), and one shared with the span would mix their partials - no \
                 decode lane"
            );
            return Ok(None);
        }
        let before = exec.process_mem_used();
        let prio = lane_prio();
        let lane = Arc::new(exec.fork_stream_at(prio != LanePrio::Spans)?);
        let span = Arc::new(exec.fork_stream_at(prio != LanePrio::Decode)?);
        let rows = lane_rows(slots).min(max_tokens);
        let mut sc = Scratch::new(
            &lane,
            cfg,
            rows,
            max_tokens,
            slots,
            kq_lanes,
            q8_experts,
            nvf4_experts,
        )?;
        hcaux_init(&lane, cfg, layers, &mut sc)?;
        let stage = dense_stage(&lane, cfg, rows, kq_lanes)?;
        let ple_raw = lane.alloc_u8((ple_row_bytes * rows * cfg.ple_heads()).max(1))?;
        let event = |e: &GpuExecutor| e.stream.record_event(None).map_err(from_driver);
        let (start, fence, done) = (event(exec)?, event(&span)?, event(&span)?);
        let (tail, walked) = (event(&lane)?, event(&lane)?);
        let me = Self {
            exec: lane,
            sc,
            stage,
            ple_raw,
            ple_stage: Vec::new(),
            ple_pre: None,
            walk_rows: rows,
            batch_graphs: (0..=slots).map(|_| [None, None]).collect(),
            decode_graph: [None, None],
            d_tab: None,
            descs: None,
            span,
            start,
            fence,
            turning: false,
            owed: false,
            tail,
            walked,
            done,
            census: Census::default(),
        };
        // last: from here the lane owns the planes and the shares, and its
        // drop gives them back - a failed take's drop too
        me.exec.bf16ks_own_planes(true)?;
        if !me.exec.has_lane_share() {
            tracing::warn!(
                "qwen4exp decode lane: the pack keeps no shares of the SMs (slot 1180): the \
                 two lanes take the device as it comes"
            );
        }
        me.exec.lane_share(lane_sms(me.exec.sm_count()), 0, true)?;
        me.span.lane_share(0, SPAN_STAY, false)?;
        let mib = match (before, me.exec.process_mem_used()) {
            (Some(a), Some(b)) => format!("{} MiB", b.saturating_sub(a) >> 20),
            _ => "size unknown".into(),
        };
        tracing::info!(
            "qwen4exp: decode lane forked ({rows} rows a walk; {mib} that the KV pool goes \
             without; {prio:?} wins dispatch)"
        );
        Ok(Some(me))
    }

    /// The lane's room for the reads of the output head's copy, once the head
    /// has one (`DensePlane::best`).
    pub(super) fn seat_best(&mut self, lm_head: &DensePlane) -> Result<(), GpuModelError> {
        self.stage.best = lm_head.best_room(&self.exec)?;
        Ok(())
    }

    /// The lane's own block table and descriptor plane, once the pool and the
    /// prefix cache exist.
    pub(super) fn bind(
        &mut self,
        pages: &super::super::pages::KvPages,
        prefix: Option<&super::super::prefix::PrefixCache>,
    ) -> Result<(), GpuModelError> {
        self.d_tab = Some(pages.table_twin(&self.exec)?);
        self.descs = prefix.map(|p| p.descs_twin(&self.exec)).transpose()?;
        // the twins' uploads ride the lane; nothing may read them before
        self.exec.synchronize()?;
        Ok(())
    }

    /// The lane given back before it has served, where the KV pool needs the
    /// memory its planes take: they are free when this returns.
    pub(super) fn give_up(self: Box<Self>) -> Result<(), GpuModelError> {
        let exec = self.exec.clone();
        drop(self);
        exec.synchronize()?; // the frees ride the lane's own stream
        Ok(())
    }
}

impl Drop for DecodeLane {
    /// The lane's K-split planes go before its streams do - a later stream
    /// may reuse a handle - once nothing on the lane can still write them;
    /// the graphs that name them drop with the lane.
    fn drop(&mut self) {
        for e in [&self.exec, &self.span] {
            if let Err(e) = e.synchronize() {
                tracing::warn!("qwen4exp decode lane: drain at drop failed: {e}");
            }
        }
        // (the streams' handles may be another's later)
        for (e, side) in [(&self.exec, true), (&self.span, false)] {
            if let Err(e) = e.lane_share(0, 0, side) {
                tracing::warn!(
                    "qwen4exp decode lane: giving back its share of the SMs failed: {e}"
                );
            }
        }
        if let Err(e) = self.exec.bf16ks_own_planes(false) {
            tracing::warn!("qwen4exp decode lane: freeing its K-split planes failed: {e}");
        }
    }
}

impl Drop for Qwen4ExpGpu {
    /// A span may still walk on its stream, and a round on the lane's: both
    /// read and write the model's planes - the weights, the walk scratch, the
    /// KV pool - which go back to the device's pool as the fields drop, ahead
    /// of the lane. So the three streams drain first, however a panic left
    /// them swapped, and the lane takes its own planes back for its drop.
    fn drop(&mut self) {
        let Some(l) = self.lane.as_deref() else {
            return;
        };
        for e in [&self.exec, &l.exec, &l.span] {
            if let Err(e) = e.synchronize() {
                tracing::warn!("qwen4exp decode lane: drain at the model's drop failed: {e}");
            }
        }
        if self.lane_swapped {
            self.lane_swap();
            self.lane_swapped = false;
        }
    }
}

impl Qwen4ExpGpu {
    /// Run `f` on the decode lane: the lane's stream and planes are swapped in
    /// for its duration, so every launch, upload, capture and replay inside
    /// lands there. Re-entrant (a nested call runs in the swapped frame); a
    /// no-op without a lane.
    pub(super) fn with_lane<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        if self.lane_swapped || self.lane.is_none() {
            return f(self);
        }
        self.lane_swap();
        self.lane_swapped = true;
        let r = f(self);
        if let Some(l) = self.lane.as_deref_mut() {
            let owed = std::mem::take(&mut l.owed);
            let s = &self.exec.stream;
            let paid = if owed { s.wait(&l.fence) } else { Ok(()) };
            if let Err(e) = paid.and_then(|()| l.tail.record(s)) {
                // no fence to hand the main lane, or none taken from it:
                // settle here instead
                tracing::warn!("qwen4exp decode lane: no fence ({e}); synchronizing");
                for e in [&self.exec, &l.exec, &l.span] {
                    if let Err(e) = e.synchronize() {
                        tracing::warn!("qwen4exp decode lane: synchronize failed: {e}");
                    }
                }
            }
        }
        self.lane_swapped = false;
        self.lane_swap();
        r
    }

    /// `f` on the decode lane while a span is in flight, else here.
    pub(super) fn lane_if_flight<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        match self.flight.as_mut() {
            Some(fl) => {
                fl.calls += 1;
                self.with_lane(f)
            }
            None => f(self),
        }
    }

    /// A speculative round of `rows` verify rows: on the decode lane while a
    /// span is in flight and the lane's planes hold the walk, else here - a
    /// wider round settles the span first.
    pub(super) fn lane_round<T>(&mut self, rows: usize, f: impl FnOnce(&mut Self) -> T) -> T {
        if !self.lane_swapped
            && self.flight.is_some()
            && self.lane.as_ref().is_some_and(|l| rows > l.walk_rows)
        {
            self.settle_flight();
        }
        self.lane_if_flight(f)
    }

    fn lane_swap(&mut self) {
        let l = self.lane.as_deref_mut().expect("a lane to swap");
        std::mem::swap(&mut self.exec, &mut l.exec);
        std::mem::swap(&mut self.sc, &mut l.sc);
        std::mem::swap(&mut self.stage, &mut l.stage);
        std::mem::swap(&mut self.ple_raw, &mut l.ple_raw);
        std::mem::swap(&mut self.ple_stage, &mut l.ple_stage);
        std::mem::swap(&mut self.ple_pre, &mut l.ple_pre);
        std::mem::swap(&mut self.walk_rows, &mut l.walk_rows);
        std::mem::swap(&mut self.batch_graphs, &mut l.batch_graphs);
        std::mem::swap(&mut self.decode_graph, &mut l.decode_graph);
        if let Some(t) = l.d_tab.as_mut() {
            self.pages.swap_table(t);
        }
        if let (Some(d), Some(pc)) = (l.descs.as_mut(), self.prefix.as_mut()) {
            pc.swap_descs(d);
        }
    }

    /// The service may launch spans beside the lane.
    pub(super) fn span_lane_ready(&self) -> bool {
        self.lane.as_ref().is_some_and(|l| l.d_tab.is_some())
    }

    /// Launch the queue's next prompt span without waiting for it - the walk
    /// `forward_mixed` takes without decode rows - on the span's stream,
    /// behind all the main lane queued. A head that finishes alone walks
    /// first, synchronously; the span's first device walk then fences the
    /// decode lane (`lane_fence`) behind everything queued before it - the
    /// settled GDN carries, a snapshot published at the span's start, which
    /// an admission on the lane may resume from - and never behind the span
    /// itself. False (nothing launched) with nothing queued.
    pub(super) fn span_launch(&mut self, budget: usize) -> Result<bool, GpuModelError> {
        if self.flight.is_some() {
            return Err(GpuModelError::Unsupported(
                "a prompt span is already in flight".into(),
            ));
        }
        if !self.span_lane_ready() {
            return Err(GpuModelError::Unsupported(
                "no decode lane on this load".into(),
            ));
        }
        if self.chunked.is_empty() {
            return Ok(false);
        }
        let t0 = Instant::now();
        // the span's stream starts behind everything the main lane queued
        let l = self.lane.as_ref().expect("checked above");
        l.start.record(&self.exec.stream).map_err(from_driver)?;
        l.span.stream.wait(&l.start).map_err(from_driver)?;
        self.span_swap();
        let w = self.span_walk(budget);
        if w.is_err() {
            // nothing in flight for a finish to wait on: drain what the
            // failed launch queued before the main lane goes on
            if let Err(e) = self.exec.synchronize() {
                tracing::warn!("qwen4exp decode lane: draining a failed span launch: {e}");
            }
        }
        self.span_swap();
        self.flight = Some(SpanFlight {
            w: w?,
            budget,
            turned: self.lane.as_ref().is_some_and(|l| l.turning),
            t0,
            launch: t0.elapsed(),
            calls: 0,
        });
        Ok(true)
    }

    /// A round has its walk queued on the decode lane, and the host waits for
    /// it. If the span beside it ends first, it lands, and the next one is
    /// launched (`span_turn`).
    pub(super) fn turn_while_walking(&mut self) -> Result<(), GpuModelError> {
        if !self.lane_swapped {
            return Ok(());
        }
        let Some(l) = self.lane.as_ref() else {
            return Ok(());
        };
        l.walked.record(&self.exec.stream).map_err(from_driver)?;
        let walks = |m: &Self| m.lane.as_ref().is_some_and(|l| !over(&l.walked));
        // (polled: the driver waits for one event, not for the first of two,
        // and which of the two walks ends first decides what the host does.
        // This thread is held for as long as the round's walk takes.)
        while self.flight.as_ref().is_some_and(|f| f.w.prompt_rows() > 0) && walks(self) {
            if self.walk_done() {
                self.span_turn();
            }
            std::thread::yield_now();
        }
        Ok(())
    }

    /// From inside a round, whose walk is in flight: land the span beside it,
    /// whose own is done, and launch the next. Landing waits for the lane's
    /// work up to this round's walk (`tail`: the drafter's passes, which its
    /// seeding follows); with the walk itself it shares no plane, nor does
    /// the next span's launch. The round's commit must find the lane where
    /// its walk left its rows, so something stays in flight till then: the
    /// next span, or nothing under that name.
    fn span_turn(&mut self) {
        let budget = self.flight.as_ref().map_or(0, |f| f.budget);
        self.lane_swapped = false;
        self.lane_swap();
        self.lane_turning(true);
        let launched = match self.span_land() {
            Ok(()) if self.next_walk_unwaited(budget.min(self.span_room())) => {
                match self.span_launch(budget) {
                    Ok(launched) => launched,
                    // before any state moved: the service's own launch meets
                    // it again, and makes room
                    Err(GpuModelError::PoolExhausted) => false,
                    // the walk may have moved its slots' state: no launch may
                    // repeat it, and the service hears of it at the finish
                    Err(e) => {
                        self.flight_lost = Some(e);
                        false
                    }
                }
            }
            Ok(()) => false,
            Err(e) => {
                self.flight_lost = Some(e);
                false
            }
        };
        if !launched {
            self.flight = Some(SpanFlight::landed(budget));
            if let Err(e) = self.lane_fence() {
                tracing::warn!("qwen4exp decode lane: no fence ({e}); synchronizing");
                if let Err(e) = self.exec.synchronize() {
                    tracing::warn!("qwen4exp decode lane: synchronize failed: {e}");
                }
            }
        }
        self.lane_turning(false);
        self.lane_swap();
        self.lane_swapped = true;
    }

    fn lane_turning(&mut self, on: bool) {
        if let Some(l) = self.lane.as_deref_mut() {
            l.turning = on;
        }
    }

    /// `span_launch`'s walk, on the span's stream: an early finisher, the
    /// span's device walk and the decode lane's fence before it, then the
    /// `done` the finish waits for.
    ///
    /// The span is a whole walk wide (`span_rows`): the decode lane wins
    /// dispatch, a kernel in flight runs out, but the long ones of a walk
    /// give an SM back with every task (`SPAN_STAY`).
    fn span_walk(&mut self, budget: usize) -> Result<chunked::MixedWalk, GpuModelError> {
        let (early, room) = self.mixed_walk_early(0, budget.min(self.span_room()))?;
        self.lane_fence_due = true;
        let w = self.mixed_walk_rest(&[], room);
        // no device walk ran (an early finish took the tick): fence behind it
        let fenced = if self.lane_fence_due {
            self.lane_fence()
        } else {
            Ok(())
        };
        self.lane_fence_due = false;
        let mut w = w?;
        fenced?;
        w.early = early;
        // nothing waits on the walk here: gather the next one's PLE rows
        self.prefetch_next_walk(&w, budget.min(self.span_room()));
        let l = self.lane.as_ref().expect("a lane");
        l.done.record(&self.exec.stream).map_err(from_driver)?;
        Ok(w)
    }

    /// The rows a span takes at most.
    fn span_room(&self) -> usize {
        super::super::span_rows(self.cfg.qwen4, self.walk_rows)
    }

    /// Swap the span's executor in for its launch (and back): the walk's
    /// launches, uploads and the events it records land on the span's
    /// stream; its planes stay the main lane's.
    fn span_swap(&mut self) {
        let l = self.lane.as_deref_mut().expect("a lane to swap");
        std::mem::swap(&mut self.exec, &mut l.span);
    }

    /// Fence the decode lane behind everything the main lane queued so far -
    /// from inside a round once the round has been read (`with_lane`).
    pub(super) fn lane_fence(&mut self) -> Result<(), GpuModelError> {
        self.lane_fence_due = false;
        let Some(l) = self.lane.as_deref_mut() else {
            return Ok(());
        };
        l.fence.record(&self.exec.stream).map_err(from_driver)?;
        l.owed = l.turning;
        if !l.turning {
            l.exec.stream.wait(&l.fence).map_err(from_driver)?;
        }
        Ok(())
    }

    /// Non-blocking: there is something to finish - prompts of a span that
    /// landed, or the walk of the one in flight is done - or no span at all.
    pub(super) fn span_done(&self) -> bool {
        !self.flight_settled.is_empty() || self.walk_done()
    }

    /// Non-blocking: no span in flight, or its walk is done.
    fn walk_done(&self) -> bool {
        self.flight.is_none() || self.lane.as_ref().is_none_or(|l| over(&l.done))
    }

    /// A span is in flight: the last one launched, by whomever.
    pub(super) fn span_live(&self) -> bool {
        self.flight.is_some()
    }

    /// The finished prompts, as `forward_mixed_sampled` returns them: those of
    /// spans that landed earlier (`span_turn`, `settle_flight`), and of the
    /// span in flight once its walk is done, or with none of the former:
    /// waiting for it. Where one of those failed to land, its error.
    pub(super) fn span_finish(
        &mut self,
    ) -> Result<Vec<(usize, FinishSample, usize)>, GpuModelError> {
        if let Some(e) = self.flight_lost.take() {
            return Err(e);
        }
        let landed = if self.flight_settled.is_empty() || self.walk_done() {
            self.span_land()
        } else {
            Ok(())
        };
        let finished = std::mem::take(&mut self.flight_settled);
        landed.map(|()| finished)
    }

    /// Complete the span in flight: wait for the lane's latest work, read the
    /// finished prompts' last logits (waiting for the walk) into
    /// `flight_settled`, commit the walk.
    fn span_land(&mut self) -> Result<(), GpuModelError> {
        let Some(SpanFlight {
            mut w,
            turned,
            t0,
            launch,
            calls,
            ..
        }) = self.flight.take()
        else {
            return Ok(());
        };
        let waited = Instant::now();
        if let Some(l) = self.lane.as_ref() {
            // the walk on the span's stream, and the lane's latest work
            self.exec.stream.wait(&l.done).map_err(from_driver)?;
            self.exec.stream.wait(&l.tail).map_err(from_driver)?;
        }
        let fins: Vec<(usize, usize, usize)> = w.finishers(self).collect();
        self.flight_settled.extend(
            std::mem::take(&mut w.early)
                .into_iter()
                .map(|(slot, logits, rows)| (slot, FinishSample::Logits(logits), rows)),
        );
        for (slot, row, rows) in fins {
            let last = FinishSample::Logits(self.out_row(row)?);
            self.flight_settled.push((slot, last, rows));
        }
        let wait = waited.elapsed();
        let rows = w.prompt_rows();
        // after the reads: seeding the drafter reuses the walk's scratch
        self.mixed_commit(w)?;
        if rows > 0 {
            self.lane_census(rows, turned, launch, t0.elapsed(), wait, calls);
        }
        Ok(())
    }

    fn lane_census(
        &mut self,
        rows: usize,
        turned: bool,
        launch: Duration,
        flight: Duration,
        wait: Duration,
        calls: u32,
    ) {
        let Some(l) = self.lane.as_deref_mut() else {
            return;
        };
        let c = &mut l.census;
        c.spans += 1;
        c.turned += u64::from(turned);
        c.rows += rows as u64;
        c.launch += launch;
        c.flight += flight;
        c.wait += wait;
        c.calls += u64::from(calls);
        if c.spans.is_multiple_of(LOG_EVERY) {
            let n = c.spans as f64;
            let ms = |d: Duration| d.as_secs_f64() * 1e3 / n;
            tracing::debug!(
                "[lane] {} spans ({} launched within a round), {:.0} prompt rows each: launch \
                 {:.1} ms on the host, {:.0} ms in flight, the finish waited {:.1} ms, {:.1} \
                 lane calls beside",
                c.spans,
                c.turned,
                c.rows as f64 / n,
                ms(c.launch),
                ms(c.flight),
                ms(c.wait),
                c.calls as f64 / n
            );
        }
    }

    /// Finish a span in flight ahead of a call that needs the main lane or
    /// the span's slots; its finished prompts wait for the service's next
    /// `span_finish`. A failed finish leaves nothing in flight and loses the
    /// span's prompts: the service hears of it there.
    pub(super) fn settle_flight(&mut self) {
        if self.flight.is_none() {
            return;
        }
        if self.lane_swapped {
            // nothing on the lane settles: the span stays in flight
            tracing::error!("qwen4exp decode lane: a settle from inside the lane");
            return;
        }
        if let Err(e) = self.span_land() {
            self.flight_lost = Some(e);
        }
    }

    /// The span in flight walks `slot`'s prompt.
    pub(super) fn flight_holds(&self, slot: usize) -> bool {
        self.flight.as_ref().is_some_and(|f| f.w.touches(slot))
    }
}
