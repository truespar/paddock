//! Tensor parallelism: the link that makes several executors, one a GPU,
//! the ranks of one model.
//!
//! One process, one thread a rank. Each rank holds a narrower model (its
//! share of the heads and feed-forward columns, `paddock_models::tp`) and
//! walks it exactly as a single card would; where a sublayer's output lands,
//! `tp_reduce` adds the ranks' parts. The sum has the same bits on every
//! rank, so whatever a rank decides from it - which experts, which blocks,
//! which token - all of them decide.
//!
//! What a family owes in return: every rank issues the same collectives with
//! the same sizes. A walk that is a function of its inputs does; one that
//! asks a clock, or how much memory is free, does not - `tp_agree_min` is for
//! the second.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, DeviceRepr, result, sys};
use paddock_kernels::abi::{TP_COUNTERS, TP_MAX_RANKS, TP_UNIT_F32, TpLinkRaw};
use paddock_models::tp::TpRank;

use super::error::{check, drv};
use super::{GpuError, GpuExecutor};

mod lanes;
pub use lanes::{PlanePart, TpDeal};

static TP_GPUS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();

/// The GPUs this process splits its model over, in rank order - armed once by
/// the runner, before any model loads. From then on a plain
/// [`GpuExecutor::with_pack`] refuses: a family that does not split must say
/// so, not serve from the first card while the rest sit idle.
pub fn set_tp_gpus(gpus: Vec<usize>) {
    if gpus.len() > 1 {
        let _ = TP_GPUS.set(gpus);
    }
}

/// [`set_tp_gpus`]'s list; empty on one GPU.
pub fn tp_gpus() -> &'static [usize] {
    TP_GPUS.get().map_or(&[], Vec::as_slice)
}

/// How a rank's part of a sum crosses. The bits agree on every rank either
/// way: a rank rounds its own part as it rounds the one it sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TpWire {
    /// Exact.
    F32 = 0,
    /// Half the bytes, for a walk that keeps its state in f16 between
    /// sublayers anyway.
    F16 = 1,
}

impl TpWire {
    /// Values one call moves; a wider reduction goes in pieces.
    const fn chunk(self) -> usize {
        match self {
            TpWire::F32 => FULL_UNITS * UNIT_BYTES / 4,
            TpWire::F16 => FULL_UNITS * UNIT_BYTES / 2,
        }
    }
}

/// `n` rows dealt out to `ranks` in order, each rank one run. The runs are
/// equal but for the last ones, so that a rank's rows, moved to the front of
/// their plane, never land on themselves.
pub fn tp_rows(n: usize, ranks: usize) -> Vec<std::ops::Range<usize>> {
    let each = n.div_ceil(ranks.max(1));
    (0..ranks)
        .map(|r| (r * each).min(n)..((r + 1) * each).min(n))
        .collect()
}

/// Units a source rank has in a slot, two a thread on the widest grid: those
/// that carry their call number, and the full ones large calls go in. The
/// receive buffers cost 32 MiB on two ranks however long a prompt walk is.
const UNITS: usize = TP_COUNTERS * 256 * 2;
const FULL_UNITS: usize = UNITS;
/// f32 values one gather moves, in numbered units.
const GATHER_F32: usize = UNITS * TP_UNIT_F32;
const UNIT_BYTES: usize = 16;
/// ... and what one source has in both slots of a receive buffer; a block's
/// flag is a unit past the full ones.
const RX_UNITS: usize = 2 * (UNITS + FULL_UNITS + TP_COUNTERS);
/// `PD_MAX_DEV`: devices past it share the pack's per-device launcher state.
const PACK_DEVICES: usize = 16;

/// How long a rank waits inside a kernel for a peer. Ranks run the same walk
/// on the same card, so real waits are microseconds; this has to outlast the
/// host work one rank may do alone (a graph capture, a page fault on the
/// embedding table), and still end when a peer is gone.
const PEER_WAIT_MS: u32 = 30_000;

/// Plain device memory a peer may write. Not from the stream-ordered pool:
/// peer access is granted a context's `cuMemAlloc` memory as a whole.
struct PeerMem {
    ptr: sys::CUdeviceptr,
    ctx: Arc<cudarc::driver::CudaContext>,
}

impl PeerMem {
    fn zeroed(ctx: &Arc<cudarc::driver::CudaContext>, bytes: usize) -> Result<Self, GpuError> {
        ctx.bind_to_thread().map_err(drv)?;
        // SAFETY: bytes > 0; the memory is owned by the value returned.
        let ptr = unsafe { result::malloc_sync(bytes) }.map_err(drv)?;
        let mem = Self {
            ptr,
            ctx: ctx.clone(),
        };
        // SAFETY: `ptr` spans `bytes`.
        unsafe { result::memset_d8_sync(ptr, 0, bytes) }.map_err(drv)?;
        Ok(mem)
    }
}

impl Drop for PeerMem {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        // SAFETY: allocated by `zeroed`, freed once.
        let _ = unsafe { result::free_sync(self.ptr) };
    }
}

/// `{failed call, stop request}` in host memory every device can reach.
struct Flags(*mut u32);

// SAFETY: two words, only ever read and written volatile.
unsafe impl Send for Flags {}
unsafe impl Sync for Flags {}

impl Flags {
    fn new() -> Result<Self, GpuError> {
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
        // SAFETY: eight bytes of pinned host memory, owned by the value.
        let p = unsafe { result::malloc_host(8, flags) }
            .map_err(drv)?
            .cast::<u32>();
        // SAFETY: just allocated, 8 bytes, 4-aligned.
        unsafe { p.write_bytes(0, 2) };
        Ok(Self(p))
    }
    fn failed_call(&self) -> u32 {
        // SAFETY: live for as long as self.
        unsafe { self.0.read_volatile() }
    }
    fn stop(&self) {
        // SAFETY: as above.
        unsafe { self.0.add(1).write_volatile(1) }
    }
}

impl Drop for Flags {
    fn drop(&mut self) {
        // SAFETY: allocated by `new`, freed once.
        let _ = unsafe { result::free_host(self.0.cast()) };
    }
}

/// What the ranks' threads share.
struct Shared {
    // every rank's receive buffer: a peer's kernels write into it, so none is
    // freed before the last rank lets go
    rx: Vec<PeerMem>,
    flags: Vec<Flags>,
    lanes: lanes::Shared,
    meet: Mutex<Meet>,
    met: Condvar,
    /// a rank gave the group up: whoever spins for a peer stops
    over: std::sync::atomic::AtomicBool,
}

#[derive(Default)]
struct Meet {
    round: u64,
    here: usize,
    least: u64,
    /// the last finished round's answer
    agreed: u64,
    lost: bool,
}

/// One rank's end of the group; its executor owns it.
pub struct TpLink {
    pub at: TpRank,
    raw: TpLinkRaw,
    _ctr: PeerMem,
    sender: lanes::Sender,
    shared: Arc<Shared>,
}

// SAFETY: the raw pointers address memory `shared` and `_ctr` keep alive.
unsafe impl Send for TpLink {}
unsafe impl Sync for TpLink {}

impl TpLink {
    /// Release every rank from whatever it waits for: a peer is gone. The
    /// group is over - nothing sums again on this link.
    pub fn abandon(&self) {
        for f in &self.shared.flags {
            f.stop();
        }
        self.shared
            .over
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.shared
            .meet
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lost = true;
        self.shared.met.notify_all();
    }

    /// Whether a collective on this rank gave up on a peer. Anything read
    /// back since is not an answer.
    pub fn check(&self) -> Result<(), GpuError> {
        match self.shared.flags[self.at.rank].failed_call() {
            0 => Ok(()),
            call => Err(GpuError::Driver(format!(
                "tensor parallelism: GPU rank {} waited for a peer that did not answer \
                 (collective {call}); the group cannot continue",
                self.at.rank
            ))),
        }
    }

    fn agree_min(&self, mine: u64) -> Result<u64, GpuError> {
        let lost = || GpuError::Driver("tensor parallelism: a peer rank stopped".into());
        let mut m = self.shared.meet.lock().unwrap_or_else(|e| e.into_inner());
        if m.lost {
            return Err(lost());
        }
        m.least = if m.here == 0 { mine } else { m.least.min(mine) };
        m.here += 1;
        if m.here == self.at.ranks {
            (m.here, m.agreed) = (0, m.least);
            m.round += 1;
            self.shared.met.notify_all();
            return Ok(m.agreed);
        }
        let round = m.round;
        while m.round == round {
            if m.lost {
                return Err(lost());
            }
            // loading a checkpoint keeps ranks minutes apart at most
            let (g, t) = self
                .shared
                .met
                .wait_timeout(m, Duration::from_secs(1800))
                .unwrap_or_else(|e| e.into_inner());
            m = g;
            if t.timed_out() && m.round == round {
                return Err(lost());
            }
        }
        Ok(m.agreed)
    }
}

/// Make `execs` the ranks of one group, in order. One group a process: a rank
/// holds its card while it waits, so of two groups over the same cards each
/// could wait for a rank queued behind the other. Refuses cards that cannot
/// reach each other's memory, and unlike ones: a rank's kernels are elected
/// by its die, and two elections round differently.
pub fn tp_link(execs: &[&GpuExecutor]) -> Result<(), GpuError> {
    let ranks = execs.len();
    if !(2..=TP_MAX_RANKS).contains(&ranks) {
        return Err(GpuError::Unsupported(format!(
            "tensor parallelism runs on 2 to {TP_MAX_RANKS} GPUs, not {ranks}"
        )));
    }
    let name = |e: &GpuExecutor| {
        let n = e.ctx.name().unwrap_or_else(|_| "GPU".into());
        format!("GPU {} ({n})", e.ctx.ordinal())
    };
    for (i, a) in execs.iter().enumerate() {
        if a.kernels.tp_reduce_f32.is_none() || a.kernels.tp_gather_f32.is_none() {
            return Err(GpuError::MissingOp("tp_reduce_f32"));
        }
        if (a.cc, a.sm_count) != (execs[0].cc, execs[0].sm_count) {
            return Err(GpuError::Unsupported(format!(
                "tensor parallelism needs GPUs of one kind: {} and {} differ",
                name(execs[0]),
                name(a)
            )));
        }
        if a.ctx.ordinal() >= PACK_DEVICES {
            return Err(GpuError::Unsupported(format!(
                "{}: the kernel pack tells {PACK_DEVICES} GPUs of a process apart; \
                 CUDA_VISIBLE_DEVICES can renumber the ones in use",
                name(a)
            )));
        }
        for b in &execs[..i] {
            if a.ctx.ordinal() == b.ctx.ordinal() {
                return Err(GpuError::Unsupported(format!(
                    "{} is listed twice",
                    name(a)
                )));
            }
        }
    }
    // each context lets every other write its memory
    for a in execs {
        for b in execs {
            if a.ctx.ordinal() == b.ctx.ordinal() {
                continue;
            }
            a.ctx.bind_to_thread().map_err(drv)?;
            let mut ok = 0;
            // SAFETY: plain driver calls on live devices and contexts.
            let rc = unsafe {
                let (da, db) = (
                    result::device::get(a.ctx.ordinal() as i32).map_err(drv)?,
                    result::device::get(b.ctx.ordinal() as i32).map_err(drv)?,
                );
                match sys::cuDeviceCanAccessPeer(&mut ok, da, db) {
                    sys::CUresult::CUDA_SUCCESS if ok != 0 => {
                        sys::cuCtxEnablePeerAccess(b.ctx.cu_ctx(), 0)
                    }
                    rc => rc,
                }
            };
            let enabled = matches!(
                rc,
                sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
            );
            if ok == 0 || !enabled {
                return Err(GpuError::Unsupported(format!(
                    "{} cannot reach {}'s memory over PCIe or NVLink ({rc:?}); a model split \
                     over GPUs needs peer access. `nvidia-smi topo -p2p w` shows what the \
                     driver allows",
                    name(a),
                    name(b)
                )));
            }
        }
    }
    let shared = Arc::new(Shared {
        rx: execs
            .iter()
            .map(|e| PeerMem::zeroed(&e.ctx, RX_UNITS * ranks * UNIT_BYTES))
            .collect::<Result<_, _>>()?,
        flags: execs
            .iter()
            .map(|_| Flags::new())
            .collect::<Result<_, _>>()?,
        lanes: lanes::Shared::new(execs)?,
        meet: Mutex::default(),
        met: Condvar::new(),
        over: Default::default(),
    });
    let mut rx = [std::ptr::null_mut(); TP_MAX_RANKS];
    for (to, m) in rx.iter_mut().zip(&shared.rx) {
        *to = m.ptr as *mut _;
    }
    for (rank, e) in execs.iter().enumerate() {
        let ctr = PeerMem::zeroed(&e.ctx, (TP_COUNTERS + 1) * 4)?;
        let link = TpLink {
            at: TpRank { rank, ranks },
            raw: TpLinkRaw {
                rx,
                ctr: ctr.ptr as *mut _,
                host: shared.flags[rank].0.cast(),
                units: UNITS as u32,
                full: FULL_UNITS as u32,
                rank: rank as u32,
                ranks: ranks as u32,
                spin_ms: PEER_WAIT_MS,
            },
            _ctr: ctr,
            sender: lanes::Sender::new(e, ranks)?,
            shared: shared.clone(),
        };
        if e.tp.set(link).is_err() {
            return Err(GpuError::Unsupported(format!(
                "{} is in a group already",
                name(e)
            )));
        }
    }
    Ok(())
}

impl GpuExecutor {
    /// This executor's place in a tensor-parallel group; `None` on its own.
    pub fn tp(&self) -> Option<&TpLink> {
        self.tp.get()
    }

    /// `y[..n]` = the sum of every rank's `y[..n]`, in place, in stream
    /// order. Nothing on an executor of its own.
    pub fn tp_reduce(
        &self,
        y: &mut CudaSlice<f32>,
        n: usize,
        wire: TpWire,
    ) -> Result<(), GpuError> {
        let Some(l) = self.tp() else {
            return if self.tp_beside {
                Err(GpuError::Unsupported(
                    "a side stream of a tensor-parallel rank cannot sum".into(),
                ))
            } else {
                Ok(())
            };
        };
        assert!(y.len() >= n, "tp_reduce: {n} of {} values", y.len());
        let f = self
            .kernels
            .tp_reduce_f32
            .ok_or(GpuError::MissingOp("tp_reduce_f32"))?;
        let (p, _g) = y.device_ptr_mut(&self.stream);
        for at in (0..n).step_by(wire.chunk()) {
            let q = (p + 4 * at as u64) as *mut core::ffi::c_void;
            let m = wire.chunk().min(n - at) as u32;
            // SAFETY: `m` values at `q` lie in `y`; the link's memory lives
            // as long as this executor.
            check(unsafe { f(&l.raw, q, q, m, wire as u32, self.stream_ptr()) })?;
        }
        Ok(())
    }

    /// `y [rows, w_0 + w_1 + ..]` = the ranks' parts `[rows, w_r]` side by
    /// side, on every rank.
    pub fn tp_gather(
        &self,
        part: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        widths: &[u32],
    ) -> Result<(), GpuError> {
        let l = self
            .tp()
            .ok_or_else(|| GpuError::Unsupported("tp_gather outside a group".into()))?;
        let f = self
            .kernels
            .tp_gather_f32
            .ok_or(GpuError::MissingOp("tp_gather_f32"))?;
        assert_eq!(widths.len(), l.at.ranks, "tp_gather: one width a rank");
        let (mine, most) = (
            widths[l.at.rank] as usize,
            widths.iter().copied().max().unwrap_or(0) as usize,
        );
        let total: usize = widths.iter().map(|&w| w as usize).sum();
        assert!(
            most > 0 && most <= GATHER_F32,
            "tp_gather: {most} values a row"
        );
        assert!(part.len() >= rows * mine && y.len() >= rows * total);
        let (p, _gp) = part.device_ptr(&self.stream);
        let (q, _gq) = y.device_ptr_mut(&self.stream);
        let step = GATHER_F32 / most;
        for at in (0..rows).step_by(step) {
            // SAFETY: the rows read and written lie in `part` and `y`.
            check(unsafe {
                f(
                    &l.raw,
                    (p + 4 * (at * mine) as u64) as *const _,
                    (q + 4 * (at * total) as u64) as *mut _,
                    step.min(rows - at) as u32,
                    widths.as_ptr(),
                    self.stream_ptr(),
                )
            })?;
        }
        Ok(())
    }

    /// `y [rows_me, width]` = the ranks' `x` over my `rows`, summed: the first
    /// half of [`Self::tp_reduce`], for what follows it row by row.
    pub fn tp_scatter(
        &self,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: &[std::ops::Range<usize>],
        width: usize,
        wire: TpWire,
    ) -> Result<(), GpuError> {
        let f = self.kernels.tp_scatter_f32;
        let f = f.ok_or(GpuError::MissingOp("tp_scatter_f32"))?;
        let (x_len, y_len) = (x.len(), y.len());
        let (p, _gp) = x.device_ptr(&self.stream);
        let (q, _gq) = y.device_ptr_mut(&self.stream);
        let (x, y) = ((p, x_len, true), (q, y_len, false));
        self.tp_runs(f, x, y, rows, width, wire)
    }

    /// `y [rows, width]` = every rank's `part` at its own `rows`: the second
    /// half, on every rank.
    pub fn tp_spread(
        &self,
        part: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: &[std::ops::Range<usize>],
        width: usize,
        wire: TpWire,
    ) -> Result<(), GpuError> {
        let f = self.kernels.tp_spread_f32;
        let f = f.ok_or(GpuError::MissingOp("tp_spread_f32"))?;
        let (x_len, y_len) = (part.len(), y.len());
        let (p, _gp) = part.device_ptr(&self.stream);
        let (q, _gq) = y.device_ptr_mut(&self.stream);
        let (x, y) = ((p, x_len, false), (q, y_len, true));
        self.tp_runs(f, x, y, rows, width, wire)
    }

    /// [`Self::tp_spread`] in place and bit for bit, whatever `T` is: `y`'s
    /// first rows are mine; on return every rank's rows are at their places.
    /// `spare` holds my rows meanwhile.
    pub fn tp_spread_within<T: DeviceRepr>(
        &self,
        y: &mut CudaSlice<T>,
        spare: &mut CudaSlice<f32>,
        rows: &[std::ops::Range<usize>],
        width: usize,
    ) -> Result<(), GpuError> {
        let f = self.kernels.tp_spread_f32;
        let f = f.ok_or(GpuError::MissingOp("tp_spread_f32"))?;
        let l = self
            .tp()
            .ok_or_else(|| GpuError::Unsupported("a row exchange outside a group".into()))?;
        let bytes = width * size_of::<T>();
        assert!(
            bytes.is_multiple_of(4),
            "tp_spread_within: whole words only"
        );
        let (width, words) = (bytes / 4, y.len() * size_of::<T>() / 4);
        let mine = rows[l.at.rank].len() * width;
        assert!(spare.len() >= mine && words >= mine);
        let (q, _gq) = y.device_ptr_mut(&self.stream);
        let (p, _gp) = spare.device_ptr_mut(&self.stream);
        // SAFETY: `mine` words lie in both, checked above, and the stream
        // orders the copy before the exchange that reads it.
        unsafe { result::memcpy_dtod_async(p, q, 4 * mine, self.stream.cu_stream()) }
            .map_err(drv)?;
        let (x, y) = ((p, mine, false), (q, words, true));
        self.tp_runs(f, x, y, rows, width, TpWire::F32)
    }

    /// Either half, a slot's worth of each rank's rows at a time. A plane is
    /// its address, its length in values, and whether it holds every rank's
    /// rows or only mine.
    fn tp_runs(
        &self,
        f: paddock_kernels::abi::TpRunsF32Fn,
        (p, x_len, x_all): (sys::CUdeviceptr, usize, bool),
        (q, y_len, y_all): (sys::CUdeviceptr, usize, bool),
        rows: &[std::ops::Range<usize>],
        width: usize,
        wire: TpWire,
    ) -> Result<(), GpuError> {
        let l = self
            .tp()
            .ok_or_else(|| GpuError::Unsupported("a row exchange outside a group".into()))?;
        assert_eq!(rows.len(), l.at.ranks, "tp_runs: one run of rows a rank");
        let chunk = wire.chunk();
        assert!(width > 0 && width <= chunk, "tp_runs: {width} a row");
        let mine = &rows[l.at.rank];
        let end = rows.iter().map(|r| r.end).max().unwrap_or(0) * width;
        let need = |all: bool| if all { end } else { mine.len() * width };
        assert!(x_len >= need(x_all) && y_len >= need(y_all));
        let most = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        let step = chunk / width;
        for from in (0..most).step_by(step) {
            // `at` counts from the plane's start; a plane of my rows alone is
            // handed over at the rows this pass moves
            let (mut at, mut len) = ([0u32; TP_MAX_RANKS], [0u32; TP_MAX_RANKS]);
            for (r, run) in rows.iter().enumerate() {
                at[r] = ((run.start + from.min(run.len())) * width) as u32;
                len[r] = (step.min(run.len().saturating_sub(from)) * width) as u32;
            }
            let own = |all: bool| if all { 0 } else { 4 * (from * width) as u64 };
            // SAFETY: the runs read and written lie in the two planes, checked
            // above; the link's memory lives as long as this executor.
            check(unsafe {
                f(
                    &l.raw,
                    (p + own(x_all)) as *const _,
                    (q + own(y_all)) as *mut _,
                    at.as_ptr(),
                    len.as_ptr(),
                    wire as u32,
                    self.stream_ptr(),
                )
            })?;
        }
        Ok(())
    }

    /// The least of the ranks' `mine`: a size taken from what is free on one
    /// card has to be the same on all of them. Every rank calls it, in the
    /// same order; `mine` itself on an executor of its own.
    pub fn tp_agree_min(&self, mine: u64) -> Result<u64, GpuError> {
        self.tp().map_or(Ok(mine), |l| l.agree_min(mine))
    }
}
