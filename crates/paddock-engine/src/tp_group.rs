//! A tensor-parallel rank group behind one [`Generator`].
//!
//! The scheduler above sees a single model. Every call that does work runs on
//! all ranks at once - rank 0 on the caller's thread, each other rank on a
//! thread of its own that owns its executor and its part of the model - and
//! rank 0's answer is the group's. That works because the ranks' sums carry
//! the same bits (`gpu/tp.rs`): from equal inputs each rank samples the same
//! tokens and walks the same rows, so nothing but the call is ever sent.
//!
//! Family-agnostic: a model takes part by loading its rank's weights and
//! calling `tp_reduce` where a sublayer lands.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use crate::generator::*;
use crate::gpu::{GpuExecutor, tp_link};

/// How long a waiting thread polls before it sleeps. A decode tick's calls
/// follow each other by tens of microseconds and a futex wake-up costs about
/// as much; between requests the ranks sleep.
const POLL: Duration = Duration::from_micros(200);

/// How long a rank whose call failed leaves its peers in theirs. A refusal
/// they share reaches them just as fast; a failure of its own leaves them in
/// a sum that will not come.
const GRACE: Duration = Duration::from_secs(2);

/// What a call came to on one rank: the kind of failure, which the ranks have
/// to share, and its text, which names one of them.
type Came = Option<(&'static str, String)>;
type Work = dyn Fn(&mut dyn Generator) -> Came + Sync;

fn outcome<T>(r: &Result<T, GenError>) -> Came {
    let e = r.as_ref().err()?;
    let kind = match e {
        GenError::PoolExhausted => "pool",
        GenError::OutOfMemory => "memory",
        GenError::Config(_) => "config",
        GenError::Backend(_) => "backend",
    };
    Some((kind, e.to_string()))
}

fn panicked() -> Came {
    Some(("panic", "it panicked".into()))
}

/// The hand-off between the caller and one rank's thread. `posted` counts the
/// calls, `done` those the rank has finished; `job` belongs to the caller
/// while they are equal and to the rank otherwise.
struct Seat {
    posted: AtomicU64,
    done: AtomicU64,
    /// calls rank 0 has come out of
    first_done: AtomicU64,
    quit: AtomicBool,
    job: std::cell::UnsafeCell<Option<(*const Work, Thread)>>,
    came_to: std::cell::UnsafeCell<Came>,
}

// SAFETY: `posted` / `done` pass the two cells back and forth (see above).
unsafe impl Send for Seat {}
unsafe impl Sync for Seat {}

/// Poll `ready` for a while, then sleep between looks; whoever makes it true
/// unparks this thread. False if `limit` ran out first.
fn wait_until(ready: impl Fn() -> bool, limit: Option<Duration>) -> bool {
    let t0 = Instant::now();
    while !ready() {
        let t = t0.elapsed();
        match limit {
            Some(l) if t >= l => return false,
            _ if t < POLL => std::hint::spin_loop(),
            Some(l) => std::thread::park_timeout(l - t),
            None => std::thread::park(),
        }
    }
    true
}

struct Peer {
    seat: Arc<Seat>,
    thread: Option<JoinHandle<()>>,
}

pub struct TpGroup {
    // before the peers: its model goes while their threads still run
    first: Box<dyn Generator>,
    peers: Vec<Peer>,
    exec: Arc<GpuExecutor>,
    /// Why the group can no longer answer.
    broken: Option<String>,
}

impl TpGroup {
    /// Load one model over the GPUs `ordinals`, rank by rank in that order.
    /// `load` runs once a rank, on the thread that keeps the part it returns.
    pub fn load<F>(ordinals: &[usize], pack: Option<&Path>, load: F) -> Result<Self, String>
    where
        F: Fn(Arc<GpuExecutor>) -> Result<Box<dyn Generator>, String> + Send + Sync + 'static,
    {
        let execs = ordinals
            .iter()
            .map(|&o| GpuExecutor::with_pack_rank(o, pack).map_err(|e| format!("GPU {o}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        tp_link(&execs.iter().collect::<Vec<_>>()).map_err(|e| e.to_string())?;
        let mut execs = execs.into_iter().map(Arc::new);
        let exec = execs.next().ok_or("no GPU given")?;
        let load = Arc::new(load);
        let (tell, told) = std::sync::mpsc::channel();
        let mut peers = Vec::new();
        for (i, e) in execs.enumerate() {
            let seat = Arc::new(Seat {
                posted: AtomicU64::new(0),
                done: AtomicU64::new(0),
                first_done: AtomicU64::new(0),
                quit: AtomicBool::new(false),
                job: None.into(),
                came_to: None.into(),
            });
            let (s, l, tell) = (seat.clone(), load.clone(), tell.clone());
            let thread = std::thread::Builder::new()
                .name(format!("tp-rank-{}", i + 1))
                .spawn(move || rank_thread(e, &*l, &s, tell))
                .map_err(|e| format!("tensor parallelism: no thread for a rank: {e}"))?;
            peers.push(Peer {
                seat,
                thread: Some(thread),
            });
        }
        drop(tell);
        let first = guarded_load(&exec, &*load);
        // hear every rank out, then report the first real failure: the others
        // only say that a peer stopped
        let mut fails: Vec<String> = told.iter().filter_map(Result::err).collect();
        let first = match first {
            Ok(g) if fails.is_empty() => g,
            Ok(_) => return Err(fails.remove(0)),
            Err(e) => {
                fails.insert(0, e);
                fails.sort_by_key(|f| f.contains("a peer rank stopped"));
                return Err(fails.remove(0));
            }
        };
        let group = Self {
            first,
            peers,
            exec,
            broken: None,
        };
        let same = |f: fn(&dyn Generator) -> usize| {
            let mine = f(&*group.first);
            group.ask(move |g| f(g) == mine)
        };
        if !same(|g| g.vocab()) || !same(|g| g.max_context()) {
            return Err("tensor parallelism: the ranks loaded different models".into());
        }
        Ok(group)
    }

    pub fn ranks(&self) -> usize {
        self.peers.len() + 1
    }

    fn post(&self, work: &(dyn Fn(&mut dyn Generator) -> Came + Sync + '_)) {
        // SAFETY: only the lifetime changes. `collect` runs before the borrow
        // behind `work` ends - both callers see to it, a panic of rank 0's
        // own included.
        let work: &'static Work = unsafe { std::mem::transmute(work) };
        let work: *const Work = work;
        for p in &self.peers {
            // SAFETY: the rank is idle (`posted == done`), the cell is ours.
            unsafe { *p.seat.job.get() = Some((work, std::thread::current())) };
            p.seat.posted.fetch_add(1, Ordering::Release);
            if let Some(t) = &p.thread {
                t.thread().unpark();
            }
        }
    }

    /// Wait for the peers' ends of the call. `failed`: rank 0's own came to
    /// nothing, so they are given [`GRACE`] and then released.
    fn collect(&self, failed: bool, mut each: impl FnMut(usize, Came)) {
        for (i, p) in self.peers.iter().enumerate() {
            let n = p.seat.posted.load(Ordering::Relaxed);
            p.seat.first_done.store(n, Ordering::Release);
            let done = || p.seat.done.load(Ordering::Acquire) == n;
            if failed && !wait_until(done, Some(GRACE)) {
                self.abandon();
            }
            wait_until(done, None);
            // SAFETY: the rank is done with the call, the cell is ours again.
            each(i + 1, unsafe { (*p.seat.came_to.get()).take() });
        }
    }

    /// Whether `f` holds on every other rank.
    fn ask(&self, f: impl Fn(&dyn Generator) -> bool + Sync) -> bool {
        let work = |g: &mut dyn Generator| (!f(g)).then(|| ("no", String::new()));
        self.post(&work);
        let mut all = true;
        self.collect(false, |_, c| all &= c.is_none());
        all
    }

    /// Run `f` on every rank; rank 0's result, with what `is` makes of it
    /// compared against the others'.
    fn run<R>(
        &mut self,
        f: impl Fn(&mut dyn Generator) -> R + Sync,
        is: impl Fn(&R) -> Came + Sync,
    ) -> R {
        let work = |g: &mut dyn Generator| is(&f(g));
        self.post(&work);
        let mine = catch_unwind(AssertUnwindSafe(|| f(&mut *self.first)));
        if mine.is_err() {
            // the peers may be waiting in a kernel for the rest of our walk
            self.abandon();
        }
        let want = mine.as_ref().map_or_else(|_| panicked(), &is);
        let mut odd = None;
        self.collect(want.is_some(), |rank, c| {
            if c.as_ref().map(|c| c.0) != want.as_ref().map(|c| c.0) {
                odd = Some((rank, c));
            }
        });
        if self.broken.is_none() {
            let link = self.exec.tp().map_or(Ok(()), |l| l.check());
            let say = |c: &Came| c.as_ref().map_or("fine".into(), |c| c.1.clone());
            let why = match (link, &odd) {
                // a peer's own words before "it did not answer"
                (_, Some((rank, c))) => Some(format!(
                    "tensor parallelism: the ranks disagree about a call - rank 0: {}; rank \
                     {rank}: {}",
                    say(&want),
                    say(c)
                )),
                (Err(e), None) => Some(e.to_string()),
                (Ok(()), None) => None,
            };
            if let Some(why) = why {
                tracing::error!("{why}");
                self.abandon();
                self.broken = Some(why);
            }
        }
        match mine {
            Ok(r) => r,
            Err(p) => std::panic::resume_unwind(p),
        }
    }

    fn abandon(&self) {
        if let Some(l) = self.exec.tp() {
            l.abandon();
        }
    }

    fn all<R>(&mut self, f: impl Fn(&mut dyn Generator) -> R + Sync) -> R {
        self.run(f, |_| None)
    }

    /// [`Self::all`] for a call that can fail. A group that lost a rank fails
    /// every one of them: what rank 0 has is not the model's answer.
    fn try_all<R>(
        &mut self,
        f: impl Fn(&mut dyn Generator) -> Result<R, GenError> + Sync,
    ) -> Result<R, GenError> {
        if self.broken.is_none() {
            let r = self.run(f, outcome);
            if self.broken.is_none() {
                return r;
            }
        }
        Err(GenError::Backend(self.broken.clone().unwrap_or_default()))
    }

    /// [`Self::try_all`] for a call that writes into the caller's buffer: the
    /// other ranks write into ones of their own.
    fn try_all_into<T: Send + Sync + Clone, R>(
        &mut self,
        out: &mut Vec<T>,
        f: impl Fn(&mut dyn Generator, &mut Vec<T>) -> Result<R, GenError> + Sync,
    ) -> Result<R, GenError> {
        let first = std::thread::current().id();
        let mine = std::sync::Mutex::new(std::mem::take(out));
        let r = self.try_all(|g| {
            if std::thread::current().id() == first {
                f(g, &mut mine.lock().unwrap_or_else(|e| e.into_inner()))
            } else {
                f(g, &mut Vec::new())
            }
        });
        *out = mine.into_inner().unwrap_or_else(|e| e.into_inner());
        r
    }
}

impl Drop for TpGroup {
    fn drop(&mut self) {
        for p in &mut self.peers {
            p.seat.quit.store(true, Ordering::Release);
            if let Some(t) = p.thread.take() {
                t.thread().unpark();
                let _ = t.join();
            }
        }
    }
}

type Loader = dyn Fn(Arc<GpuExecutor>) -> Result<Box<dyn Generator>, String> + Send + Sync;

/// Load a rank's part; a failure or a panic frees the ranks that wait on it.
fn guarded_load(exec: &Arc<GpuExecutor>, load: &Loader) -> Result<Box<dyn Generator>, String> {
    let r = catch_unwind(AssertUnwindSafe(|| load(exec.clone())))
        .unwrap_or_else(|_| Err("tensor parallelism: a rank panicked while loading".into()));
    if let (Err(_), Some(l)) = (&r, exec.tp()) {
        l.abandon();
    }
    r
}

fn rank_thread(
    exec: Arc<GpuExecutor>,
    load: &Loader,
    seat: &Seat,
    tell: std::sync::mpsc::Sender<Result<(), String>>,
) {
    let mut model = match guarded_load(&exec, load) {
        Ok(m) => m,
        Err(e) => {
            let _ = tell.send(Err(e));
            return;
        }
    };
    let _ = tell.send(Ok(()));
    drop(tell);
    let mut seen = 0u64;
    let mut failed = false;
    loop {
        let more =
            || seat.posted.load(Ordering::Acquire) != seen || seat.quit.load(Ordering::Acquire);
        let out = || more() || seat.first_done.load(Ordering::Acquire) >= seen;
        if std::mem::take(&mut failed)
            && !wait_until(out, Some(GRACE))
            && let Some(l) = exec.tp()
        {
            // rank 0 is still in the call this rank failed
            l.abandon();
        }
        wait_until(more, None);
        if seat.posted.load(Ordering::Acquire) == seen {
            return;
        }
        // SAFETY: posted and not done: the cells are this thread's, and the
        // caller keeps the work alive until `done` says so.
        let (work, caller) =
            unsafe { (*seat.job.get()).take() }.expect("a posted call has its job");
        let c = catch_unwind(AssertUnwindSafe(|| unsafe { (*work)(&mut *model) }));
        if c.is_err()
            && let Some(l) = exec.tp()
        {
            l.abandon();
        }
        let c = c.unwrap_or_else(|_| panicked());
        failed = c.is_some();
        // SAFETY: still this thread's cell.
        unsafe { *seat.came_to.get() = c };
        seen += 1;
        seat.done.store(seen, Ordering::Release);
        caller.unpark();
    }
}

/// Trait methods a group does not pass on; each keeps the trait's default.
#[cfg(test)]
const LEFT_OUT: &[&str] = &[
    // the KV tier restores pages when its IO completes, which is a different
    // tick on every rank; a group serves without one
    "tier_pump",
    "tier_flush_at_exit",
    "tier_prefix_loading",
    "tier_observe_prefill",
    "tier_stats",
    "tier_report",
    // advances whatever happens to be ready: likewise. `encode_step` does the
    // same work in step
    "encode_step_overlap",
    // the decode lane beside a prompt span runs the two walks on streams of
    // their own, and no rank has yet run its collectives on a lane's stream;
    // a group launches and finishes spans the blocking way until one has
    "supports_span_lane",
    "span_stands_aside",
    "unified_span_live",
    // each of these is a measurement of one card's verify rows - which
    // widths give the tick's bits, where a row gets dearer, whether copy
    // drafts pay - and a rank's rows sum across the group. A group drafts
    // with the model alone until its own rows are measured
    "spec_exact_rows",
    "spec_copy_drafts",
    "spec_row_knee",
];

impl TpGroup {
    /// Bytes rank 0 holds, over the group: the ranks' parts are alike.
    fn on_every_card(&self, bytes: Option<u64>) -> Option<u64> {
        Some(bytes? * (1 + self.peers.len()) as u64)
    }
}

impl Generator for TpGroup {
    // --- questions: rank 0 answers for the group ---

    fn vocab(&self) -> usize {
        self.first.vocab()
    }

    fn max_context(&self) -> usize {
        self.first.max_context()
    }

    fn spec_capable(&self) -> bool {
        self.first.spec_capable()
    }

    fn weights_mem_bytes(&self) -> Option<u64> {
        self.on_every_card(self.first.weights_mem_bytes())
    }

    fn kv_mem_bytes(&self) -> Option<u64> {
        self.on_every_card(self.first.kv_mem_bytes())
    }

    fn device_mem_used(&self) -> Option<u64> {
        self.on_every_card(self.first.device_mem_used())
    }

    fn supports_device_sampling(&self) -> bool {
        self.first.supports_device_sampling()
    }

    fn supports_decode_pipe(&self) -> bool {
        self.first.supports_decode_pipe()
    }

    fn spec_k_miss_floor(&self) -> Option<usize> {
        self.first.spec_k_miss_floor()
    }

    fn spec_depth_cap(&self) -> Option<usize> {
        self.first.spec_depth_cap()
    }

    fn spec_block_width(&self) -> Option<usize> {
        self.first.spec_block_width()
    }

    fn spec_fixed_draft_depth(&self) -> Option<usize> {
        self.first.spec_fixed_draft_depth()
    }

    fn spec_batch_draft_budget(&self, live: usize) -> Option<usize> {
        self.first.spec_batch_draft_budget(live)
    }

    fn spec_deferred(&self) -> bool {
        self.first.spec_deferred()
    }

    fn device_greedy_ngram_ok(&self) -> bool {
        self.first.device_greedy_ngram_ok()
    }

    fn supports_overlap(&self) -> bool {
        self.first.supports_overlap()
    }

    fn unified_span_done(&self) -> bool {
        self.first.unified_span_done()
    }

    fn canvas_width(&self) -> usize {
        self.first.canvas_width()
    }

    fn media_aligner(&self) -> Option<std::sync::Arc<dyn MediaAligner>> {
        self.first.media_aligner()
    }

    fn canvas_max_steps(&self) -> u32 {
        self.first.canvas_max_steps()
    }

    fn canvas_tick_max(&self) -> usize {
        self.first.canvas_tick_max()
    }

    fn canvas_pins(&self) -> bool {
        self.first.canvas_pins()
    }

    fn canvas_noise(&self, w: usize, seed: u64, offset: u32) -> Vec<u32> {
        self.first.canvas_noise(w, seed, offset)
    }

    fn canvas_result(&self, h: usize, label_ids: &[u32]) -> Result<CanvasReadOut, GenError> {
        self.first.canvas_result(h, label_ids)
    }

    fn spec_draft_conf(&self) -> Option<Vec<Vec<f32>>> {
        self.first.spec_draft_conf()
    }

    fn supports_spec_rs(&self) -> bool {
        self.first.supports_spec_rs()
    }

    fn supports_spec_rs_trunc(&self) -> bool {
        self.first.supports_spec_rs_trunc()
    }

    fn supports_host_head(&self) -> bool {
        self.first.supports_host_head()
    }

    fn supports_device_trunc(&self) -> bool {
        self.first.supports_device_trunc()
    }

    fn supports_stop_mask(&self) -> bool {
        self.first.supports_stop_mask()
    }

    fn spec_draft_per_slot_warm(&self) -> bool {
        self.first.spec_draft_per_slot_warm()
    }

    fn spec_draft_kv_space(&self) -> bool {
        self.first.spec_draft_kv_space()
    }

    fn spec_ring_owns_round(&self, live: usize) -> bool {
        self.first.spec_ring_owns_round(live)
    }

    fn spec_sampled_live_cap(&self) -> Option<usize> {
        self.first.spec_sampled_live_cap()
    }

    fn spec_live_cap(&self) -> usize {
        self.first.spec_live_cap()
    }

    fn supports_spec_strip(&self) -> bool {
        self.first.supports_spec_strip()
    }

    fn spec_armed_rounds(&self) -> bool {
        self.first.spec_armed_rounds()
    }

    fn supports_spec_heads(&self) -> bool {
        self.first.supports_spec_heads()
    }

    fn pool_free_blocks(&self) -> Option<usize> {
        self.first.pool_free_blocks()
    }

    fn pool_admission_blocks(&self) -> Option<usize> {
        self.first.pool_admission_blocks()
    }

    fn supports_chunked_prefill(&self) -> bool {
        self.first.supports_chunked_prefill()
    }

    fn steps_hole_rows(&self) -> bool {
        self.first.steps_hole_rows()
    }

    fn prefill_queue(&self) -> Vec<(usize, usize, usize)> {
        self.first.prefill_queue()
    }

    fn prefill_tick_cap(&self, decode_rows: usize) -> usize {
        self.first.prefill_tick_cap(decode_rows)
    }

    fn idle_admission_grace(&self, prompt: &[u32]) -> std::time::Duration {
        self.first.idle_admission_grace(prompt)
    }

    fn prefix_share_floor(&self) -> Option<usize> {
        self.first.prefix_share_floor()
    }

    fn mixed_spec_stop_masks(&self) -> bool {
        self.first.mixed_spec_stop_masks()
    }

    fn supports_mm_slots(&self) -> bool {
        self.first.supports_mm_slots()
    }

    fn prefill_scratch_fits(&self, rows: usize) -> bool {
        self.first.prefill_scratch_fits(rows)
    }

    fn supports_chunked_multimodal(&self) -> bool {
        self.first.supports_chunked_multimodal()
    }

    fn encoding_pending(&self) -> bool {
        self.first.encoding_pending()
    }

    fn vision_budget(&self) -> Option<VisionBudget> {
        self.first.vision_budget()
    }

    fn video_budget(&self) -> Option<VideoBudget> {
        self.first.video_budget()
    }

    // --- work: every rank does it ---

    fn reset(&mut self) {
        self.all(|g| g.reset())
    }

    fn forward(&mut self, token: u32) -> Result<Vec<f32>, GenError> {
        self.try_all(|g| g.forward(token))
    }

    fn enable_batch(&mut self, max_batch: usize) -> Result<usize, GenError> {
        self.try_all(|g| g.enable_batch(max_batch))
    }

    fn release_idle_memory(&mut self) {
        self.all(|g| g.release_idle_memory())
    }

    fn forward_batch(&mut self, tokens: &[u32], positions: &[u32]) -> Result<Vec<f32>, GenError> {
        self.try_all(|g| g.forward_batch(tokens, positions))
    }

    fn forward_batch_sampled(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> Result<SampledStep, GenError> {
        self.try_all(|g| g.forward_batch_sampled(tokens, positions, plans))
    }

    fn decode_pipe_begin(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> Result<(), GenError> {
        self.try_all(|g| g.decode_pipe_begin(tokens, positions, plans))
    }

    fn decode_pipe_next(&mut self, plans: &[RowSample]) -> Result<Vec<u32>, GenError> {
        self.try_all(|g| g.decode_pipe_next(plans))
    }

    fn decode_pipe_drain(&mut self) -> Result<Vec<u32>, GenError> {
        self.try_all(|g| g.decode_pipe_drain())
    }

    fn decode_pipe_begin_slots(
        &mut self,
        slots: &[u32],
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> Result<(), GenError> {
        self.try_all(|g| g.decode_pipe_begin_slots(slots, tokens, positions, plans))
    }

    fn unified_span_launch(
        &mut self,
        budget: usize,
        fin_plans: &[(usize, RowSample)],
    ) -> Result<bool, GenError> {
        self.try_all(|g| g.unified_span_launch(budget, fin_plans))
    }

    fn unified_span_finish(&mut self) -> Result<Vec<(usize, FinishSample, usize)>, GenError> {
        self.try_all(|g| g.unified_span_finish())
    }

    fn forward_prefill(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>, GenError> {
        self.try_all(|g| g.forward_prefill(slot, tokens))
    }

    fn forward_prefill_batch(
        &mut self,
        items: &[(usize, Vec<u32>)],
    ) -> Result<Vec<Vec<f32>>, GenError> {
        self.try_all(|g| g.forward_prefill_batch(items))
    }

    fn forward_prefill_stream(&mut self, tokens: &[u32]) -> Result<Vec<f32>, GenError> {
        self.try_all(|g| g.forward_prefill_stream(tokens))
    }

    fn forward_multimodal(
        &mut self,
        chunks: &[crate::service::MmChunk],
    ) -> Result<Option<(Vec<f32>, usize)>, GenError> {
        self.try_all(|g| g.forward_multimodal(chunks))
    }

    fn canvas_block(
        &mut self,
        base: usize,
        w: usize,
        temperature: Option<f32>,
        seed: u64,
    ) -> Result<(Vec<u32>, u32), GenError> {
        self.try_all(|g| g.canvas_block(base, w, temperature, seed))
    }

    fn canvas_commit(&mut self, base: usize, ids: &[u32]) -> Result<(), GenError> {
        self.try_all(|g| g.canvas_commit(base, ids))
    }

    fn canvas_read(
        &mut self,
        base: usize,
        canvas: &[u32],
        label_ids: &[u32],
    ) -> Result<CanvasReadOut, GenError> {
        self.try_all(|g| g.canvas_read(base, canvas, label_ids))
    }

    fn canvas_read_steps(
        &mut self,
        base: usize,
        canvas: &[u32],
        label_ids: &[u32],
        steps: u32,
        pinned: &[u32],
        seed: u64,
    ) -> Result<CanvasReadOut, GenError> {
        self.try_all(|g| g.canvas_read_steps(base, canvas, label_ids, steps, pinned, seed))
    }

    fn canvas_open(&mut self, w: usize) -> Result<usize, GenError> {
        self.try_all(|g| g.canvas_open(w))
    }

    fn canvas_set(&mut self, h: usize, ids: &[u32]) -> Result<(), GenError> {
        self.try_all(|g| g.canvas_set(h, ids))
    }

    fn canvas_pin(&mut self, h: usize, positions: &[u32], ids: &[u32]) -> Result<(), GenError> {
        self.try_all(|g| g.canvas_pin(h, positions, ids))
    }

    fn canvas_close(&mut self, h: usize) {
        self.all(|g| g.canvas_close(h))
    }

    fn canvas_tick(&mut self, ticks: &[CanvasTickReq]) -> Result<Vec<CanvasStatus>, GenError> {
        self.try_all(|g| g.canvas_tick(ticks))
    }

    fn canvas_commit_slot(
        &mut self,
        slot: usize,
        base: usize,
        ids: &[u32],
    ) -> Result<(), GenError> {
        self.try_all(|g| g.canvas_commit_slot(slot, base, ids))
    }

    fn forward_spec_batch(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<u32>>, GenError> {
        self.try_all(|g| g.forward_spec_batch(reqs))
    }

    fn spec_draft_batch(
        &mut self,
        pendings: &[(usize, u32)],
        k: usize,
    ) -> Result<Option<Vec<Vec<u32>>>, GenError> {
        self.try_all(|g| g.spec_draft_batch(pendings, k))
    }

    fn spec_draft_begin(
        &mut self,
        pendings: &[(usize, u32)],
        k: usize,
    ) -> Result<Option<(usize, Vec<bool>)>, GenError> {
        self.try_all(|g| g.spec_draft_begin(pendings, k))
    }

    fn spec_draft_fetch(&mut self) -> Result<Option<Vec<Vec<u32>>>, GenError> {
        self.try_all(|g| g.spec_draft_fetch())
    }

    fn set_stop_masks(&mut self, masks: Vec<Option<crate::sampler::StopMask>>) {
        self.all(|g| g.set_stop_masks(masks.clone()))
    }

    fn take_stop_pressure(&mut self) -> Vec<bool> {
        self.all(|g| g.take_stop_pressure())
    }

    fn spec_rs_stash(&mut self, draws: Vec<SpecRsDraw>) {
        self.all(|g| g.spec_rs_stash(draws.clone()))
    }

    fn spec_ensure_warm(
        &mut self,
        slot: usize,
        committed: &[u32],
        want_pos: u32,
    ) -> Result<bool, GenError> {
        self.try_all(|g| g.spec_ensure_warm(slot, committed, want_pos))
    }

    fn spec_warm_hint(&mut self, on: bool) {
        self.all(|g| g.spec_warm_hint(on))
    }

    fn spec_ring_warm(&mut self, slot: usize, want_pos: u32) -> Option<bool> {
        self.all(|g| g.spec_ring_warm(slot, want_pos))
    }

    fn spec_fuse_hint(&mut self, on: bool) {
        self.all(|g| g.spec_fuse_hint(on))
    }

    fn forward_spec_batch_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: &[crate::sampler::DevicePlan],
    ) -> Result<Option<Vec<u32>>, GenError> {
        self.try_all(|g| g.forward_spec_batch_plans(reqs, plans))
    }

    fn forward_spec_batch_strip(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: &[crate::sampler::DevicePlan],
    ) -> Result<Option<Vec<SpecAccepted>>, GenError> {
        self.try_all(|g| g.forward_spec_batch_strip(reqs, plans))
    }

    fn spec_pipe_arm(&mut self) -> bool {
        self.all(|g| g.spec_pipe_arm())
    }

    fn spec_pipe_round(&mut self, par: &[u32]) -> Result<(), GenError> {
        self.try_all(|g| g.spec_pipe_round(par))
    }

    fn spec_pipe_strip(&mut self, half: usize) -> Result<Vec<SpecAccepted>, GenError> {
        self.try_all(|g| g.spec_pipe_strip(half))
    }

    fn spec_pipe_ensure(&mut self, slots: &[u32], positions: &[u32]) -> Result<(), GenError> {
        self.try_all(|g| g.spec_pipe_ensure(slots, positions))
    }

    fn spec_pipe_drain(&mut self) -> Result<(), GenError> {
        self.try_all(|g| g.spec_pipe_drain())
    }

    fn forward_spec_verify(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<f32>>, GenError> {
        self.try_all(|g| g.forward_spec_verify(reqs))
    }

    fn forward_spec_verify_into(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        rows: &mut Vec<f32>,
    ) -> Result<bool, GenError> {
        self.try_all_into(rows, |g, out| g.forward_spec_verify_into(reqs, out))
    }

    fn forward_spec_verify_heads(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        reach: &[f32],
        heads: &mut Vec<(u32, f32)>,
    ) -> Result<bool, GenError> {
        self.try_all_into(heads, |g, out| {
            g.forward_spec_verify_heads(reqs, reach, out)
        })
    }

    fn spec_verify_row(&mut self, row: usize, out: &mut Vec<f32>) -> Result<(), GenError> {
        self.try_all_into(out, |g, out| g.spec_verify_row(row, out))
    }

    fn spec_commit(&mut self, committed: &[u32]) -> Result<(), GenError> {
        self.try_all(|g| g.spec_commit(committed))
    }

    fn reply_pin(&mut self, slot: usize) {
        self.all(|g| g.reply_pin(slot))
    }

    fn reply_pin_at(&mut self, slot: usize, history: &[u32], pos: u32) {
        self.all(|g| g.reply_pin_at(slot, history, pos))
    }

    fn anchor_at(&mut self, slot: usize, tokens: &[u32], upto: usize) {
        self.all(|g| g.anchor_at(slot, tokens, upto))
    }

    fn set_page_reader(&mut self, on: bool) {
        self.all(|g| g.set_page_reader(on))
    }

    fn take_prefill_reused(&mut self, slot: usize) -> usize {
        self.all(|g| g.take_prefill_reused(slot))
    }

    fn idle_upkeep(&mut self, quiet: std::time::Duration) {
        self.all(|g| g.idle_upkeep(quiet))
    }

    fn release_inactive_slots(&mut self, occupied: &[bool]) {
        self.all(|g| g.release_inactive_slots(occupied))
    }

    fn set_slot_background(&mut self, slot: usize, on: bool) {
        self.all(|g| g.set_slot_background(slot, on))
    }

    fn prefill_prepare(&mut self, budget: usize) -> Result<(), GenError> {
        self.try_all(|g| g.prefill_prepare(budget))
    }

    fn prefill_begin(&mut self, slot: usize, tokens: Vec<u32>) -> Result<(), GenError> {
        self.try_all(|g| g.prefill_begin(slot, tokens.clone()))
    }

    fn prefill_begin_hinted(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        hints: &[usize],
    ) -> Result<usize, GenError> {
        self.try_all(|g| g.prefill_begin_hinted(slot, tokens.clone(), hints))
    }

    fn prefill_abort(&mut self, slot: usize) -> bool {
        self.all(|g| g.prefill_abort(slot))
    }

    fn forward_mixed(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>, usize)>), GenError> {
        self.try_all(|g| g.forward_mixed(decodes, budget))
    }

    fn forward_mixed_sampled(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
        plans: &[RowSample],
        fin_plans: &[(usize, RowSample)],
    ) -> Result<(SampledStep, Vec<(usize, FinishSample, usize)>), GenError> {
        self.try_all(|g| g.forward_mixed_sampled(decodes, budget, plans, fin_plans))
    }

    fn forward_mixed_spec_plans(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        budget: usize,
        plans: &[crate::sampler::DevicePlan],
        fin_plans: &[(usize, RowSample)],
    ) -> Result<(Option<Vec<u32>>, Vec<(usize, FinishSample, usize)>), GenError> {
        self.try_all(|g| g.forward_mixed_spec_plans(reqs, budget, plans, fin_plans))
    }

    fn forward_mixed_spec_begin(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        budget: usize,
        plans: &[crate::sampler::DevicePlan],
        fin_plans: &[(usize, RowSample)],
    ) -> Result<bool, GenError> {
        self.try_all(|g| g.forward_mixed_spec_begin(reqs, budget, plans, fin_plans))
    }

    fn forward_mixed_spec_finish(
        &mut self,
    ) -> Result<(Option<Vec<u32>>, Vec<(usize, FinishSample, usize)>), GenError> {
        self.try_all(|g| g.forward_mixed_spec_finish())
    }

    fn forward_unified_sampled(
        &mut self,
        decodes: &[(usize, u32, u32)],
        budget: usize,
        plans: &[RowSample],
        fin_plans: &[(usize, RowSample)],
    ) -> Result<(SampledStep, Vec<(usize, FinishSample, usize)>), GenError> {
        self.try_all(|g| g.forward_unified_sampled(decodes, budget, plans, fin_plans))
    }

    fn forward_prefill_multimodal(
        &mut self,
        slot: usize,
        chunks: &[crate::service::MmChunk],
    ) -> Result<(Vec<f32>, usize), GenError> {
        self.try_all(|g| g.forward_prefill_multimodal(slot, chunks))
    }

    fn forward_prefill_multimodal_batch(
        &mut self,
        items: Vec<(usize, Vec<crate::service::MmChunk>)>,
    ) -> Vec<(usize, Result<(Vec<f32>, usize), GenError>)> {
        self.all(|g| g.forward_prefill_multimodal_batch(items.clone()))
    }

    fn prefill_begin_multimodal(
        &mut self,
        items: Vec<(usize, Vec<crate::service::MmChunk>)>,
    ) -> Vec<(usize, MmAdmit)> {
        self.all(|g| g.prefill_begin_multimodal(items.clone()))
    }

    fn encode_step(&mut self) -> Vec<(usize, MmAdmit)> {
        self.all(|g| g.encode_step())
    }
}

#[cfg(test)]
mod tests {
    use super::LEFT_OUT;

    /// The names of the `fn`s directly inside the block that opens at `head`.
    fn methods(src: &str, head: &str) -> Vec<String> {
        // a Windows checkout (core.autocrlf) hands include_str! \r\n endings,
        // and the block's end below is looked for as "\n}\n"
        let src = src.replace("\r\n", "\n");
        let body = &src[src.find(head).expect("the block is there")..];
        let end = body.find("\n}\n").expect("the block ends");
        body[..end]
            .lines()
            .filter_map(|l| l.strip_prefix("    fn "))
            .map(|l| l[..l.find(['(', '<']).expect("a signature")].to_owned())
            .collect()
    }

    /// A method the group forgets is not an error anywhere else: the trait
    /// has a default, and the group would quietly serve without the feature
    /// or - worse - run it on no rank at all.
    #[test]
    fn every_generator_method_is_passed_on_or_left_out_by_name() {
        let want = methods(include_str!("generator.rs"), "pub trait Generator");
        let have = methods(include_str!("tp_group.rs"), "impl Generator for TpGroup");
        assert!(want.len() > 100, "the trait was not read");
        let missing: Vec<_> = want
            .iter()
            .filter(|m| !have.contains(m) && !LEFT_OUT.contains(&m.as_str()))
            .collect();
        assert!(missing.is_empty(), "not passed on: {missing:?}");
        for m in LEFT_OUT {
            assert!(want.iter().any(|w| w == m), "{m} is not a trait method");
            assert!(!have.iter().any(|h| h == m), "{m} is passed on after all");
        }
    }
}
