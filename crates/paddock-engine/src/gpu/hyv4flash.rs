//! Hy4.1-flash op wrappers - pack slots 1195-1197: the four-stream residual
//! state's turn between sublayers and the Engram's update of it. The state is
//! `h [rows][3072][4]` f32, a column's four streams side by side.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor, Land};

/// The width the kernels are written for.
pub const HY4_WIDTH: usize = 3072;
/// Floats a row of [`GpuExecutor::hy4_turn`]'s `part` takes: the dots of eight
/// blocks of columns.
pub const HY4_TURN_PART: usize = 8 * 9;

/// What gates a sublayer's read of the state (and its write, unless it is the
/// model's exit).
pub struct Hy4Read {
    /// `[gates][3072][4]`: a column's coefficients for its four streams
    /// together, columns side by side
    pub fold: CudaSlice<f32>,
    /// 8, or the exit's 4
    pub gates: usize,
    /// the two scales, then the eight biases
    pub sb: [f32; 10],
    pub norm: CudaSlice<half::bf16>,
}

/// Where a read of the state lands.
pub struct Hy4Into<'a> {
    pub x: Land<'a>,
    /// through f16, as rows cross between the ranks of a prompt walk
    pub round: bool,
    /// ... and those f16 rows, for the crossing
    pub wire: Option<&'a mut CudaSlice<half::f16>>,
}

/// What becomes of the state before the next read.
pub enum Hy4Land<'a> {
    /// Nothing: it is current.
    Not,
    /// All four streams take these embeddings.
    Init(&'a CudaSlice<f32>),
    /// Each stream takes its gate times the sublayer's normed output.
    Write {
        y: &'a CudaSlice<f32>,
        norm: &'a CudaSlice<half::bf16>,
    },
}

fn need(ok: bool, what: &str) -> Result<(), GpuError> {
    if ok {
        Ok(())
    } else {
        Err(GpuError::Unsupported(format!("hy_v4_flash: {what}")))
    }
}

impl GpuExecutor {
    pub fn has_hy4(&self) -> bool {
        self.kernels.hy4_turn.is_some()
            && self.kernels.hy4_engram_in.is_some()
            && self.kernels.hy4_engram.is_some()
    }

    /// Slot 1195: `land` in the state, then with `read` the next sublayer's
    /// input, and the gates of its write in `gates [rows][4]`.
    /// `eps` = (the gates', the write gates' magnitude, the norms'). `part`
    /// ([`HY4_TURN_PART`] floats a row) takes the form for a tick's few rows,
    /// which adds in another order than the prompts'.
    #[allow(clippy::too_many_arguments)]
    pub fn hy4_turn(
        &self,
        h: &mut CudaSlice<f32>,
        land: Hy4Land<'_>,
        gates: &mut CudaSlice<f32>,
        read: Option<(&Hy4Read, Hy4Into<'_>)>,
        (hc_eps, mag, eps): (f32, f32, f32),
        part: Option<&mut CudaSlice<f32>>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .hy4_turn
            .ok_or(GpuError::MissingOp("hy4_turn"))?;
        let w = HY4_WIDTH;
        let (y, post, mut flags) = match land {
            Hy4Land::Not => (None, None, 0),
            Hy4Land::Init(y) => (Some(y), None, 2),
            Hy4Land::Write { y, norm } => (Some(y), Some(norm), 1),
        };
        need(
            h.len() >= rows * 4 * w
                && gates.len() >= rows * 4
                && part
                    .as_ref()
                    .is_none_or(|p| p.len() >= rows * HY4_TURN_PART)
                && y.is_none_or(|y| y.len() >= rows * w)
                && post.is_none_or(|p| p.len() >= w)
                && read.as_ref().is_none_or(|(r, to)| {
                    r.fold.len() >= w * r.gates * 4
                        && r.norm.len() >= w
                        && to.x.holds(rows * w)
                        && to.wire.as_ref().is_none_or(|q| q.len() >= rows * w)
                        && !(to.round && part.is_some())
                }),
            "turn planes",
        )?;
        let st = &self.stream;
        let (hp, _g0) = h.device_ptr_mut(st);
        let (gp, _g1) = gates.device_ptr_mut(st);
        let tp = part.map(|p| p.device_ptr_mut(st));
        let yp = y.map(|y| y.device_ptr(st));
        let pp = post.map(|p| p.device_ptr(st));
        let sb = read.as_ref().map_or([0.0; 10], |(r, _)| r.sb);
        let rd = read.map(|(r, to)| {
            flags |= if to.round || to.wire.is_some() {
                4 | 8
            } else {
                4
            };
            (
                (r.fold.device_ptr(st), r.norm.device_ptr(st)),
                to.x.f.map(|x| x.device_ptr_mut(st)),
                to.x.b.map(|x| x.device_ptr_mut(st)),
                to.wire.map(|x| x.device_ptr_mut(st)),
                r.gates as u32,
            )
        });
        let (fold, norm, x, x16, wire, g) =
            rd.as_ref()
                .map_or((0, 0, 0, 0, 0, 0), |((f, n), x, x16, wire, g)| {
                    let at = |p: Option<u64>| p.unwrap_or(0);
                    (
                        f.0,
                        n.0,
                        at(x.as_ref().map(|p| p.0)),
                        at(x16.as_ref().map(|p| p.0)),
                        at(wire.as_ref().map(|p| p.0)),
                        *g,
                    )
                });
        // SAFETY: ABI contract (slot 1195); `sb` is read before it returns
        check(unsafe {
            f(
                hp as *mut _,
                yp.as_ref().map_or(0, |p| p.0) as *const _,
                pp.as_ref().map_or(0, |p| p.0) as *const _,
                fold as *const _,
                sb.as_ptr(),
                g,
                hc_eps,
                mag,
                eps,
                norm as *const _,
                gp as *mut _,
                x as *mut _,
                x16 as *mut _,
                wire as *mut _,
                tp.as_ref().map_or(0, |p| p.0) as *mut _,
                rows as u32,
                flags,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1196: looked-up rows `raw [rows][16][96]`, each to its head's norm.
    pub fn hy4_engram_in(
        &self,
        raw: &CudaSlice<half::bf16>,
        (norm, eps): (&CudaSlice<half::bf16>, f32),
        out: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .hy4_engram_in
            .ok_or(GpuError::MissingOp("hy4_engram_in"))?;
        let n = rows * 1536;
        need(
            raw.len() >= n && out.len() >= n && norm.len() >= 1536,
            "Engram input",
        )?;
        let (rp, _g0) = raw.device_ptr(&self.stream);
        let (np, _g1) = norm.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1196)
        check(unsafe {
            f(
                rp as *const _,
                np as *const _,
                eps,
                op as *mut _,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1197: the Engram's update of the state; row `r` of `kv
    /// [rows][5][3072]` (the value, then a key a stream) is pass row `at[r]`'s.
    pub fn hy4_engram(
        &self,
        h: &mut CudaSlice<f32>,
        kv: &CudaSlice<f32>,
        (cols, eps): (&CudaSlice<f32>, f32),
        at: &CudaSlice<u32>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .hy4_engram
            .ok_or(GpuError::MissingOp("hy4_engram"))?;
        let w = HY4_WIDTH;
        need(
            kv.len() >= rows * 5 * w && cols.len() >= 16 * w && at.len() >= rows,
            "Engram planes",
        )?;
        let (hp, _g0) = h.device_ptr_mut(&self.stream);
        let (kp, _g1) = kv.device_ptr(&self.stream);
        let (cp, _g2) = cols.device_ptr(&self.stream);
        let (ap, _g3) = at.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1197); `at` names rows of `h`
        check(unsafe {
            f(
                hp as *mut _,
                kp as *const _,
                cp as *const _,
                eps,
                ap as *const _,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }
}
