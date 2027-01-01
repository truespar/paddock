//! A walk's activations narrowed to bf16 once, for the planes that read them
//! (slot 1182): prompt walks, batched ticks and the verify rounds beside them.
//!
//! A bf16 projection reads its activations as bf16 whatever they are stored
//! in. The other tiles cast them from f32 in their main loop, once a block
//! that reads them, and that load is what the tile waits on: narrowed ahead of
//! it the same planes run 1.4 to 3 times as fast at a prompt's rows on an RTX
//! PRO 6000. The entry sums every plane in one order at every row count, so a
//! stream's rows are the same bits in a tick of 2 as of 32 and in the round
//! that verifies them; the one-row tick keeps its GEMVs, and the rounds held
//! to its bits theirs. The norm in front of a hyper-connection mix and
//! the mix in front of a block write the bf16 copy at their store, so the
//! widest planes' costs nothing; every other input takes one short launch.
//!
//! The copies live in the stage's `xb16`, `[rows, width]`, in stream order:
//! the normalized state fills it for the mix's down plane, then the block
//! input takes the front `rows * hidden` for the block's mixers, experts and
//! shared expert, and the rest holds whichever other input is read next. Who
//! owns the front is tracked by row count and starts over every walk.

use cudarc::driver::CudaSlice;

use super::{DensePlane, DenseStage, GpuError, GpuExecutor, HcW};
use crate::gpu::{PlanePart, Q4xHcPlanes, QuantTensor};
use paddock_models::ggml_type::GgmlType;

/// Which rows of `DenseStage::xb16` hold what (see the module's note).
pub struct Narrow {
    /// The walk reads narrowed activations.
    on: bool,
    /// Values a row of the plane holds.
    width: usize,
    /// Rows of the normalized state / of the block input that are there.
    state: usize,
    input: usize,
    hidden: usize,
}

impl Narrow {
    pub(super) fn new(width: usize) -> Self {
        Self {
            on: false,
            width,
            state: 0,
            input: 0,
            hidden: 0,
        }
    }
}

/// Widest K that is one slab of the entry's sum: there slot 1091's unsplit
/// tiles land the same bits, and the narrower of the two costs decides.
const ONE_SLAB: usize = 512;
/// The hyper-connection up plane (K 256) off f32 activations up to this many
/// rows: the narrowing launch costs more than its tile gains.
const F32_UP_ROWS: usize = 256;
/// Outputs past which a plane is the lm_head's, which has tiles of its own.
const MAX_OUT: usize = 32 << 10;

/// `PADDOCK_Q4X_NARROW=0` keeps every walk on the f32 tiles, `=1` takes them
/// off it on any board; without it the boards it was measured on.
fn elected(e: &GpuExecutor) -> bool {
    match paddock_models::dev_var!("PADDOCK_Q4X_NARROW").as_deref() {
        Ok("0") => false,
        Ok(_) => true,
        Err(_) => e.compute_capability() == (12, 0),
    }
}

fn bf16(p: &DensePlane) -> Option<&QuantTensor> {
    match p {
        DensePlane::Bf16(w) | DensePlane::Dual { w, .. } => Some(w),
        _ => None,
    }
}

/// The bf16 twin of a small `[n, k]` plane the other walks read in f32 (the
/// router, the GDN's alpha and beta), where prompt walks narrow. None where
/// they do not, or for a plane bf16 does not hold exactly.
pub(super) fn twin(
    e: &GpuExecutor,
    v: &[f32],
    n: usize,
    k: usize,
) -> Result<Option<DensePlane>, GpuError> {
    let exact = |v: &f32| half::bf16::from_f32(*v).to_f32().to_bits() == v.to_bits();
    if !elected(e) || !e.has_bf16_gemm_inv16() || !v.iter().all(exact) {
        return Ok(None);
    }
    let raw: Vec<u8> = v
        .iter()
        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
        .collect();
    Ok(Some(DensePlane::Bf16(QuantTensor {
        bytes: e.to_device_u8(&raw)?,
        ty: GgmlType::Bf16,
        dims: vec![k, n],
    })))
}

impl DenseStage {
    /// A walk begins, over several rows in no one-row class (`several`) or
    /// not: nothing is narrowed yet. `mix` stands for the lane's dense planes,
    /// which are held in bf16 together or not at all.
    pub(super) fn narrow_begin(
        &mut self,
        e: &GpuExecutor,
        hidden: usize,
        mix: &DensePlane,
        several: bool,
    ) {
        self.narrow = Narrow {
            on: several && bf16(mix).is_some() && e.has_bf16_gemm_inv16() && elected(e),
            hidden,
            ..Narrow::new(self.narrow.width)
        };
    }

    /// A drafter's pass: its planes elect for themselves.
    pub(super) fn narrow_off(&mut self) {
        self.narrow.on = false;
    }

    /// A drafter's pass over a prompt's rows for their cache entries alone
    /// (`mtp_seed`): a prompt walk's kernels where those narrow, else as
    /// [`Self::narrow_off`]. `mix` as [`Self::narrow_begin`]'s.
    pub(super) fn narrow_fed(&mut self, e: &GpuExecutor, hidden: usize, mix: &DensePlane) {
        self.narrow_begin(e, hidden, mix, true);
        self.inv = self.narrowed();
    }

    /// Whether [`Self::narrow_fed`] will take the prompt walks' kernels.
    pub(super) fn feeds_narrowed(e: &GpuExecutor, mix: &DensePlane) -> bool {
        bf16(mix).is_some() && e.has_bf16_gemm_inv16() && elected(e)
    }

    fn narrowed(&self) -> bool {
        self.narrow.on
    }

    /// Whether a prompt walk's side branches go on the side stream (see `fork_ok`'s
    /// uses): its planes stage nothing two branches would share. In a
    /// development build `PADDOCK_Q4X_PROMPT_FORK=0` keeps one stream (A/B).
    pub(super) fn prompt_forks(&self) -> bool {
        self.inv
            && self.narrowed()
            && paddock_models::dev_var!("PADDOCK_Q4X_PROMPT_FORK").as_deref() != Ok("0")
    }

    /// Where a norm writes the bf16 copy of the `rows` it normalizes; `None`
    /// when nothing reads one.
    pub(super) fn narrow_state(&mut self, rows: usize) -> Option<&mut CudaSlice<half::bf16>> {
        if !self.narrowed() {
            return None;
        }
        (self.narrow.state, self.narrow.input) = (rows, 0);
        Some(&mut self.xb16)
    }

    /// Of the normalized state's `rows` narrowed rows only some are read from
    /// here on: `moves` names each one's place at the front and where it is,
    /// both ascending.
    pub(super) fn narrow_pick(
        &mut self,
        e: &GpuExecutor,
        rows: usize,
        moves: &[(usize, usize)],
    ) -> Result<(), GpuError> {
        if self.narrowed() && self.narrow.state == rows {
            let w = self.narrow.width;
            for &(to, from) in moves.iter().filter(|(to, from)| to != from) {
                e.copy_within(&mut self.xb16, from * w, to * w, w)?;
            }
            self.narrow.state = moves.len();
        }
        Ok(())
    }

    /// Where a mix writes the bf16 copy of the `rows` of block input it
    /// computes - all of the walk's, or `None` for it to be narrowed once they
    /// are gathered ([`Self::narrow_gathered`]).
    pub(super) fn narrow_input(
        &mut self,
        rows: usize,
        all: bool,
    ) -> Option<&mut CudaSlice<half::bf16>> {
        if !self.narrowed() {
            return None;
        }
        (self.narrow.state, self.narrow.input) = (0, if all { rows } else { 0 });
        all.then_some(&mut self.xb16)
    }

    /// The block input's bf16 plane again, for the rows of it that come later.
    pub(super) fn narrow_rest(&mut self) -> Option<&mut CudaSlice<half::bf16>> {
        self.narrowed().then_some(&mut self.xb16)
    }

    /// The planes of `w`'s mix for the pass that runs it with the combine
    /// before it (`hc::turn`), on a narrowed walk of a lane that holds them.
    pub(super) fn turn_planes<'a>(&self, e: &GpuExecutor, w: &'a HcW) -> Option<Q4xHcPlanes<'a>> {
        let down = bf16(&w.down)?;
        let ours = self.narrowed()
            && e.has_q4x_hc_turn()
            && w.inject_rows == 4
            && down.dims == [4 * self.narrow.hidden, w.lowrank + 4]
            && self.narrow.hidden.is_multiple_of(128)
            && (256..=4096).contains(&self.narrow.hidden)
            && w.lowrank.is_multiple_of(32)
            && (32..=512).contains(&w.lowrank);
        ours.then_some(Q4xHcPlanes {
            norm: &w.norm.buf,
            down,
            up: w.up_hcmix.as_ref()?,
        })
    }

    /// The block input `bi` of `rows` rows is complete: narrow it if its mix
    /// did not.
    pub(super) fn narrow_gathered(
        &mut self,
        e: &GpuExecutor,
        bi: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), GpuError> {
        if self.narrowed() && self.narrow.input != rows {
            e.convert_f32_bf16(bi, &mut self.xb16, rows * self.narrow.hidden)?;
            (self.narrow.state, self.narrow.input) = (0, rows);
        }
        Ok(())
    }

    /// `y` = the plane over the block input's narrowed rows. `Ok(false)` off a
    /// narrowed walk: the caller reads the f32 plane.
    pub(super) fn input_gemm(
        &mut self,
        e: &GpuExecutor,
        p: &DensePlane,
        y: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<bool, GpuError> {
        let here = self.narrowed() && self.narrow.input == rows;
        match bf16(p) {
            Some(w) if here && w.dims[0] == self.narrow.hidden => {
                e.bf16_gemm_inv16(w, (w.dims[1], 0), &self.xb16, 0, y, None, rows)
            }
            _ => Ok(false),
        }
    }

    /// [`Self::input_gemm`] over some of the walk's rows, for a sublayer that
    /// starts on this rank's own while its peers' are on their way
    /// (`hc::arrive`). The same bits as in one launch.
    pub(super) fn input_rows(
        &mut self,
        e: &GpuExecutor,
        p: &DensePlane,
        y: &mut CudaSlice<f32>,
        rows: std::ops::Range<usize>,
    ) -> Result<bool, GpuError> {
        match bf16(p) {
            Some(w) if self.holds(&rows) && w.dims[0] == self.narrow.hidden => {
                let (at, out) = (rows.start * self.narrow.hidden, w.dims[1]);
                let mut y = e.plane_part(y, rows.start * out);
                e.bf16_gemm_inv16(w, (out, 0), &self.xb16, at, &mut y, None, rows.len())
            }
            _ => Ok(false),
        }
    }

    /// `rows` lie within the block input's narrowed ones.
    fn holds(&self, rows: &std::ops::Range<usize>) -> bool {
        self.narrowed() && !rows.is_empty() && rows.end <= self.narrow.input
    }

    /// [`Self::router_gemm`] over some of the walk's rows.
    pub(super) fn router_rows(
        &mut self,
        e: &GpuExecutor,
        p: &DensePlane,
        logits: &mut CudaSlice<f32>,
        gate: &mut CudaSlice<f32>,
        rows: std::ops::Range<usize>,
    ) -> Result<bool, GpuError> {
        match bf16(p) {
            Some(w) if self.inv && self.holds(&rows) => {
                let (at, out) = (rows.start * self.narrow.hidden, w.dims[1] - 1);
                let mut logits = e.plane_part(logits, rows.start * out);
                let mut gate = e.plane_part(gate, rows.start);
                let to = (&mut *logits, Some(&mut *gate));
                e.bf16_gemm_inv16(w, (out, 1), &self.xb16, at, to.0, to.1, rows.len())
            }
            _ => Ok(false),
        }
    }

    /// A prompt walk's router and the shared expert's scalar gate, its last
    /// row, off the block input in one launch: `[rows, experts]` and `[rows]`.
    /// `Ok(false)` as [`Self::input_gemm`], and off a prompt walk: a tick's
    /// picks stay the one-row tick's, whose router reads f32.
    pub(super) fn router_gemm(
        &mut self,
        e: &GpuExecutor,
        p: &DensePlane,
        logits: &mut CudaSlice<f32>,
        gate: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<bool, GpuError> {
        let here = self.inv && self.narrowed() && self.narrow.input == rows;
        match bf16(p) {
            Some(w) if here => e.bf16_gemm_inv16(
                w,
                (w.dims[1] - 1, 1),
                &self.xb16,
                0,
                logits,
                Some(gate),
                rows,
            ),
            _ => Ok(false),
        }
    }

    /// A mix's down plane over the normalized state's narrowed rows: its rows
    /// `[0, oq)` to `ya` and `[oq, oq + ob)`, the inject logits, to `yb`.
    pub(super) fn state_gemm(
        &mut self,
        e: &GpuExecutor,
        p: &DensePlane,
        (oq, ob): (usize, usize),
        ya: &mut CudaSlice<f32>,
        yb: Option<&mut CudaSlice<f32>>,
        rows: usize,
    ) -> Result<bool, GpuError> {
        match bf16(p) {
            Some(w) if self.narrowed() && self.narrow.state == rows => {
                e.bf16_gemm_inv16(w, (oq, ob), &self.xb16, 0, ya, yb, rows)
            }
            _ => Ok(false),
        }
    }

    /// `y` = the plane over each of the normalized state's `streams` rows a
    /// row, narrowed by their norm. `Ok(false)` as [`Self::state_gemm`]'s.
    pub(super) fn streams_gemm(
        &mut self,
        e: &GpuExecutor,
        p: &DensePlane,
        y: &mut CudaSlice<f32>,
        rows: usize,
        streams: usize,
    ) -> Result<bool, GpuError> {
        let here = self.narrowed() && self.narrow.state == rows;
        match bf16(p) {
            Some(w) if here && w.dims[0] * streams == self.narrow.width => {
                e.bf16_gemm_inv16(w, (w.dims[1], 0), &self.xb16, 0, y, None, rows * streams)
            }
            _ => Ok(false),
        }
    }

    /// `y` = the whole plane over any other input, narrowed here behind the
    /// block input's rows. `Ok(false)` by the plane's shape alone, but for a
    /// plane of one slab, whose bits slot 1091 lands too.
    pub(super) fn other_gemm(
        &mut self,
        e: &GpuExecutor,
        w: &QuantTensor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<bool, GpuError> {
        let Some(at) = self.other_at(w, rows) else {
            return Ok(false);
        };
        e.convert_f32_bf16_at(x, &mut self.xb16, at, rows * w.dims[0])?;
        e.bf16_gemm_inv16(w, (w.dims[1], 0), &self.xb16, at, y, None, rows)
    }

    /// Where [`Self::other_gemm`] narrows a plane's `rows` input rows to.
    fn other_at(&self, w: &QuantTensor, rows: usize) -> Option<usize> {
        let (k, at) = (w.dims[0], rows * self.narrow.hidden);
        let takes = self.narrowed()
            && k + self.narrow.hidden <= self.narrow.width
            && w.dims[1] <= MAX_OUT
            && at + rows * k <= self.xb16.len()
            && (k >= ONE_SLAB || rows > F32_UP_ROWS);
        takes.then_some(at)
    }

    /// [`Self::other_gemm`] for a pass that computes its input in runs of the
    /// walk's `n` rows and leaves it here itself: where run `rows` goes, which
    /// [`Self::other_rows`] then reads. `None` as `other_gemm`'s false.
    pub(super) fn other_input(
        &mut self,
        e: &GpuExecutor,
        p: &DensePlane,
        rows: &std::ops::Range<usize>,
        n: usize,
    ) -> Option<PlanePart<half::bf16>> {
        let w = bf16(p)?;
        let at = self.other_at(w, n)? + rows.start * w.dims[0];
        Some(e.plane_part(&mut self.xb16, at))
    }

    /// `y`'s run `rows` = the plane over what [`Self::other_input`] was handed.
    pub(super) fn other_rows(
        &mut self,
        e: &GpuExecutor,
        p: &DensePlane,
        y: &mut CudaSlice<f32>,
        rows: &std::ops::Range<usize>,
        n: usize,
    ) -> Result<bool, GpuError> {
        let Some((w, at)) = bf16(p).and_then(|w| Some((w, self.other_at(w, n)?))) else {
            return Ok(false);
        };
        let (k, out) = (w.dims[0], w.dims[1]);
        let mut y = e.plane_part(y, rows.start * out);
        let x = (&self.xb16, at + rows.start * k);
        e.bf16_gemm_inv16(w, (out, 0), x.0, x.1, &mut y, None, rows.len())
    }
}
