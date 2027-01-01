//! What a rank does row by row between two sublayers, done while the rows it
//! needs next, and those it has finished, cross.
//!
//! [`GpuExecutor::tp_scatter`] and [`GpuExecutor::tp_spread`] hold the card:
//! their kernels store over the link and wait on it, and nothing else runs.
//! Here the copy engines carry the rows, in f16, on a stream of their own. The
//! rows go in groups, and a group is folded, worked on and sent on while the
//! next is still on its way. Two RTX PRO 6000 Max-Q, 2048 rows of 2048 with a
//! hyper-connection mix between: 365 us in a row, 280 in two groups, 277 in
//! four.
//!
//! The bits are the f16 wire's: the same rounding, summed in rank order.
//!
//! A copy is announced by an event of the GPU that sends it, which the reader's
//! stream waits for. An event can be waited for once it is recorded, so the
//! ranks' threads meet here too: a rank that is ahead spins until its peer has
//! issued the copy it needs.
//!
//! A lane holds one exchange at a time. A rank's next sums leave after it has
//! landed every peer's last rows, and a peer sends its last rows after it has
//! folded all it was sent; the rows' lane the same, one step on.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use cudarc::driver::CudaEvent;

use super::super::landing::Stream;
use super::*;

/// What a lane holds of one source rank: 2048 rows of 2048 f16 values.
const LANE_BYTES: usize = 8 << 20;
/// Values a run starts at and counts a multiple of.
const VEC: usize = 8;
/// Copies a sender may be ahead of its slowest reader's thread.
const POSTS: u64 = 256;

#[derive(Clone, Copy)]
enum Lane {
    Sums = 0,
    Rows = 1,
}

/// The copies one rank has issued, in order, and how many each peer has taken.
pub(super) struct Posts {
    events: Vec<CudaEvent>,
    sent: AtomicU64,
    taken: Vec<AtomicU64>,
}

/// The group's lanes.
pub(super) struct Shared {
    // [lane][source rank] of LANE_BYTES on every rank's card
    inbox: Vec<PeerMem>,
    posts: Vec<Posts>,
}

impl Shared {
    pub(super) fn new(execs: &[&GpuExecutor]) -> Result<Self, GpuError> {
        let ranks = execs.len();
        let posts = |e: &&GpuExecutor| {
            Ok(Posts {
                events: (0..POSTS)
                    .map(|_| e.ctx.new_event(None).map_err(drv))
                    .collect::<Result<_, _>>()?,
                sent: AtomicU64::new(0),
                taken: (0..ranks).map(|_| AtomicU64::new(0)).collect(),
            })
        };
        Ok(Self {
            inbox: execs
                .iter()
                .map(|e| PeerMem::zeroed(&e.ctx, 2 * ranks * LANE_BYTES))
                .collect::<Result<_, _>>()?,
            posts: execs.iter().map(posts).collect::<Result<_, GpuError>>()?,
        })
    }

    fn at(&self, on: usize, lane: Lane, from: usize) -> u64 {
        let slot = lane as usize * self.posts.len() + from;
        self.inbox[on].ptr + (slot * LANE_BYTES) as u64
    }
}

/// One rank's sending side: the stream its copies run on, and what they read,
/// `[rank]` of LANE_BYTES - a peer's rows of the sums, and my finished rows.
pub(super) struct Sender {
    stream: Stream,
    out: PeerMem,
}

impl Sender {
    pub(super) fn new(e: &GpuExecutor, ranks: usize) -> Result<Self, GpuError> {
        Ok(Self {
            stream: e.new_side_stream()?,
            out: PeerMem::zeroed(&e.ctx, ranks * LANE_BYTES)?,
        })
    }
}

/// Rows `width` wide, dealt to the ranks and each rank's run in groups.
pub struct TpDeal {
    rows: Vec<std::ops::Range<usize>>,
    width: usize,
    groups: usize,
}

impl TpDeal {
    pub fn groups(&self) -> usize {
        self.groups
    }
    /// Rank `r`'s run of the rows.
    pub fn run(&self, r: usize) -> std::ops::Range<usize> {
        self.rows[r].clone()
    }
    /// Rank `r`'s rows of group `g`, counted from the start of its run.
    pub fn of(&self, r: usize, g: usize) -> std::ops::Range<usize> {
        tp_rows(self.rows[r].len(), self.groups)[g].clone()
    }
}

/// A plane from one of its values on, under a name of its own: what a pass
/// that reads its planes from their start is handed for a group of rows. It
/// frees nothing. For as long as the plane lives.
pub struct PlanePart<T: DeviceRepr>(std::mem::ManuallyDrop<CudaSlice<T>>);

impl<T: DeviceRepr> std::ops::Deref for PlanePart<T> {
    type Target = CudaSlice<T>;
    fn deref(&self) -> &CudaSlice<T> {
        &self.0
    }
}

impl<T: DeviceRepr> std::ops::DerefMut for PlanePart<T> {
    fn deref_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.0
    }
}

impl<T: DeviceRepr> Drop for PlanePart<T> {
    fn drop(&mut self) {
        // SAFETY: taken once, here. `leak` lets the name's stream handle go
        // and leaves the memory to the plane.
        let _ = unsafe { std::mem::ManuallyDrop::take(&mut self.0) }.leak();
    }
}

impl TpLink {
    /// Wait until `ready`, a peer's thread permitting.
    fn until(&self, ready: impl Fn() -> bool) -> Result<(), GpuError> {
        let mut spins = 0u32;
        let mut since = None;
        while !ready() {
            spins = spins.saturating_add(1);
            if spins < 4096 {
                std::hint::spin_loop();
                continue;
            }
            std::thread::yield_now();
            let t0 = *since.get_or_insert_with(Instant::now);
            let late = t0.elapsed() > Duration::from_millis(u64::from(PEER_WAIT_MS));
            if late || self.shared.over.load(Ordering::Relaxed) {
                return Err(GpuError::Driver(format!(
                    "tensor parallelism: GPU rank {} waited for a peer that did not answer; \
                     the group cannot continue",
                    self.at.rank
                )));
            }
        }
        Ok(())
    }

    /// Announce everything on the lanes' stream so far to every peer.
    fn post(&self) -> Result<(), GpuError> {
        let p = &self.shared.lanes.posts[self.at.rank];
        let k = p.sent.load(Ordering::Relaxed);
        for (r, t) in p.taken.iter().enumerate() {
            if r != self.at.rank {
                self.until(|| t.load(Ordering::Acquire) + POSTS > k)?;
            }
        }
        p.events[(k % POSTS) as usize]
            .record(&self.sender.stream)
            .map_err(drv)?;
        p.sent.store(k + 1, Ordering::Release);
        Ok(())
    }

    /// `stream` waits for the next copy of every peer.
    fn take(&self, stream: &Stream) -> Result<(), GpuError> {
        for (r, p) in self.shared.lanes.posts.iter().enumerate() {
            if r == self.at.rank {
                continue;
            }
            let mine = &p.taken[self.at.rank];
            let k = mine.load(Ordering::Relaxed);
            self.until(|| p.sent.load(Ordering::Acquire) > k)?;
            stream.wait(&p.events[(k % POSTS) as usize]).map_err(drv)?;
            mine.store(k + 1, Ordering::Release);
        }
        Ok(())
    }

    /// Every rank's part of a lane from its value `off` on, on my card.
    fn sources(&self, lane: Lane, off: impl Fn(usize) -> usize) -> [*const core::ffi::c_void; 8] {
        let mut from = [std::ptr::null(); TP_MAX_RANKS];
        for (r, p) in from.iter_mut().enumerate().take(self.at.ranks) {
            let at = self.shared.lanes.at(self.at.rank, lane, r);
            *p = (at + 2 * off(r) as u64) as *const _;
        }
        from
    }
}

impl GpuExecutor {
    /// `rows` for the calls below, or `None` where the pack or the lanes do
    /// not take them. Every rank gets the same answer.
    pub fn tp_deal(
        &self,
        rows: &[std::ops::Range<usize>],
        width: usize,
        groups: usize,
    ) -> Option<TpDeal> {
        let l = self.tp()?;
        let most = rows.iter().map(|r| r.len()).max()?;
        let ok = groups > 0
            && rows.len() == l.at.ranks
            && width.is_multiple_of(VEC)
            && most * width * 2 <= LANE_BYTES
            && self.kernels.tp_fold_f16.is_some()
            && self.kernels.tp_land_f16.is_some()
            && self.kernels.convert_f32_f16.is_some();
        ok.then(|| TpDeal {
            rows: rows.to_vec(),
            width,
            groups,
        })
    }

    /// `plane` from value `at` on.
    pub fn plane_part<T: DeviceRepr>(&self, plane: &mut CudaSlice<T>, at: usize) -> PlanePart<T> {
        let len = plane.len();
        assert!(at <= len, "plane_part");
        let (p, _g) = plane.device_ptr(&self.stream);
        let p = p + (at * size_of::<T>()) as u64;
        // SAFETY: inside `plane`; `PlanePart` never frees it.
        let part = unsafe { self.stream.upgrade_device_ptr::<T>(p, len - at) };
        PlanePart(std::mem::ManuallyDrop::new(part))
    }

    fn lanes(&self) -> Result<&TpLink, GpuError> {
        debug_assert!(!self.side_armed.load(Ordering::Relaxed), "lanes in a fork");
        self.tp()
            .ok_or_else(|| GpuError::Unsupported("a row exchange outside a group".into()))
    }

    /// `n` f32 values at `x` rounded into `out`, on stream `s`.
    fn lane_round(
        &self,
        x: sys::CUdeviceptr,
        out: sys::CUdeviceptr,
        n: usize,
        s: sys::CUstream,
    ) -> Result<(), GpuError> {
        if n == 0 {
            return Ok(());
        }
        let f = self.kernels.convert_f32_f16;
        let f = f.ok_or(GpuError::MissingOp("convert_f32_f16"))?;
        // SAFETY: the callers' ranges lie in their planes and in the lanes,
        // which `tp_deal` sized; the link keeps the lanes alive.
        check(unsafe { f(x as *const _, out as *mut _, n as u64, s.cast()) })
    }

    /// `n` f16 values of my card's `out` to `to` on a peer's, on the lanes'
    /// stream.
    fn lane_copy(
        &self,
        l: &TpLink,
        out: sys::CUdeviceptr,
        to: sys::CUdeviceptr,
        n: usize,
    ) -> Result<(), GpuError> {
        if n == 0 {
            return Ok(());
        }
        // SAFETY: as `lane_round`'s; peers' lanes are mapped into my context.
        unsafe { result::memcpy_dtod_async(to, out, 2 * n, l.sender.stream.cu_stream()) }
            .map_err(drv)
    }

    /// Send every peer its rows of my part `x [all rows, width]` of a sum. The
    /// copies read `x` until the rows have landed: a peer's last rows are the
    /// proof that it folded mine.
    pub fn tp_send_sums(&self, d: &TpDeal, x: &CudaSlice<f32>) -> Result<(), GpuError> {
        let l = self.lanes()?;
        let end = d.rows.iter().map(|r| r.end).max().unwrap_or(0);
        assert!(x.len() >= end * d.width, "tp_send_sums");
        let (p, _g) = x.device_ptr(&self.stream);
        let ready = self.stream.record_event(None).map_err(drv)?;
        l.sender.stream.wait(&ready).map_err(drv)?;
        let (me, w) = (l.at.rank, d.width);
        let out = |r: usize| l.sender.out.ptr + (r * LANE_BYTES) as u64;
        let peers = || d.rows.iter().enumerate().filter(|(r, _)| *r != me);
        for (r, run) in peers() {
            let x = p + 4 * (run.start * w) as u64;
            self.lane_round(x, out(r), run.len() * w, l.sender.stream.cu_stream())?;
        }
        for g in 0..d.groups {
            for (r, _) in peers() {
                let of = d.of(r, g);
                let off = 2 * (of.start * w) as u64;
                let to = l.shared.lanes.at(r, Lane::Sums, me) + off;
                self.lane_copy(l, out(r) + off, to, of.len() * w)?;
            }
            l.post()?;
        }
        Ok(())
    }

    /// My rows of group `g`, summed over the ranks, at their place in `part
    /// [my rows, width]`; `x` is what [`Self::tp_send_sums`] sent. Groups in
    /// order.
    pub fn tp_fold(
        &self,
        d: &TpDeal,
        g: usize,
        x: &CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let l = self.lanes()?;
        let f = self.kernels.tp_fold_f16;
        let f = f.ok_or(GpuError::MissingOp("tp_fold_f16"))?;
        l.take(&self.stream)?;
        let (me, of, w) = (l.at.rank, d.of(l.at.rank, g), d.width);
        assert!(part.len() >= of.end * w && x.len() >= d.rows[me].end * w);
        let from = l.sources(Lane::Sums, |_| of.start * w);
        let (p, _gp) = x.device_ptr(&self.stream);
        let (q, _gq) = part.device_ptr_mut(&self.stream);
        // SAFETY: the rows lie in both planes, checked above, and in the lane.
        check(unsafe {
            f(
                from.as_ptr(),
                (p + 4 * ((d.rows[me].start + of.start) * w) as u64) as *const _,
                (q + 4 * (of.start * w) as u64) as *mut _,
                me as u32,
                l.at.ranks as u32,
                (of.len() * w) as u32,
                self.stream.cu_stream().cast(),
            )
        })
    }

    /// Where my finished rows of group `g` go, in f16, for
    /// [`Self::tp_send_rows`].
    pub fn tp_rows_out(&self, d: &TpDeal, g: usize) -> Result<PlanePart<half::f16>, GpuError> {
        let l = self.lanes()?;
        let (of, w) = (d.of(l.at.rank, g), d.width);
        let p = l.sender.out.ptr + (l.at.rank * LANE_BYTES + 2 * of.start * w) as u64;
        // SAFETY: inside the lane, which `tp_deal` sized and the link keeps
        // alive; `PlanePart` never frees it.
        let part = unsafe { self.stream.upgrade_device_ptr(p, of.len() * w) };
        Ok(PlanePart(std::mem::ManuallyDrop::new(part)))
    }

    /// Send my finished rows of group `g` to every peer.
    pub fn tp_send_rows(&self, d: &TpDeal, g: usize) -> Result<(), GpuError> {
        let l = self.lanes()?;
        let (me, of, w) = (l.at.rank, d.of(l.at.rank, g), d.width);
        let (off, n) = (2 * (of.start * w) as u64, of.len() * w);
        let ready = self.stream.record_event(None).map_err(drv)?;
        l.sender.stream.wait(&ready).map_err(drv)?;
        let out = l.sender.out.ptr + (me * LANE_BYTES) as u64 + off;
        for r in (0..l.at.ranks).filter(|r| *r != me) {
            let to = l.shared.lanes.at(r, Lane::Rows, me) + off;
            self.lane_copy(l, out, to, n)?;
        }
        l.post()
    }

    /// Every peer's finished rows at their places in `y [rows, width]`, in bf16
    /// in `y16`, or both. My own are mine to put there: what reads them alone can
    /// run ahead of this.
    pub fn tp_land(
        &self,
        d: &TpDeal,
        y: Option<&mut CudaSlice<f32>>,
        y16: Option<&mut CudaSlice<half::bf16>>,
    ) -> Result<(), GpuError> {
        let l = self.lanes()?;
        let f = self.kernels.tp_land_f16;
        let f = f.ok_or(GpuError::MissingOp("tp_land_f16"))?;
        for _ in 0..d.groups {
            l.take(&self.stream)?;
        }
        let (me, w) = (l.at.rank, d.width);
        let end = d.rows.iter().map(|r| r.end).max().unwrap_or(0) * w;
        assert!(y.as_ref().is_none_or(|y| y.len() >= end));
        assert!(y16.as_ref().is_none_or(|y| y.len() >= end));
        let q = y.map(|y| y.device_ptr_mut(&self.stream));
        let q16 = y16.map(|y| y.device_ptr_mut(&self.stream));
        let (mut at, mut len) = ([0u32; TP_MAX_RANKS], [0u32; TP_MAX_RANKS]);
        for (r, run) in d.rows.iter().enumerate().filter(|(r, _)| *r != me) {
            (at[r], len[r]) = ((run.start * w) as u32, (run.len() * w) as u32);
        }
        let from = l.sources(Lane::Rows, |_| 0);
        // SAFETY: the rows lie in the planes, checked above, and in the lane.
        check(unsafe {
            f(
                from.as_ptr(),
                q.as_ref().map_or(0, |(p, _)| *p) as *mut _,
                q16.as_ref().map_or(0, |(p, _)| *p) as *mut _,
                at.as_ptr(),
                len.as_ptr(),
                l.at.ranks as u32,
                self.stream.cu_stream().cast(),
            )
        })
    }
}
