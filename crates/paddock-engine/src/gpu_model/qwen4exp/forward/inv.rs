//! Batch-invariant prompt walks: a prompt's rows are the same bits whether it
//! walks alone or packed beside other prompts, at every walk width. A plane
//! whose kernel elects its arm by row count reads one association here
//! instead (`DenseStage::inv`, set per walk); decode ticks and verify walks
//! keep their own classes, which match each other.

use cudarc::driver::CudaSlice;

use super::super::{DensePlane, GdnW};
use super::{DenseStage, GpuExecutor, GpuModelError, Phase, Scratch};

/// `PADDOCK_Q4X_NO_INV=1` lets prompt walks elect by width again (A/B).
fn on() -> bool {
    paddock_models::dev_var_os!("PADDOCK_Q4X_NO_INV").is_none()
}

/// Whether a walk is a prompt walk that must be batch-invariant: prompt rows
/// only (no decode rows leading it, not a verify round).
pub(super) fn walk(phase: Phase, lead: usize, verify: bool) -> bool {
    matches!(phase, Phase::Prefill | Phase::PrefillRuns) && lead == 0 && !verify && on()
}

/// An f32 projection of a prompt walk (`[n, in] x [out, in]^T`) in the
/// pack's one association (slot 1090). `Ok(false)` off a prompt walk, or
/// when the pack or the shape declines - the caller keeps its own arm.
#[allow(clippy::too_many_arguments)]
pub(super) fn f32_rows(
    e: &GpuExecutor,
    w: &CudaSlice<f32>,
    in_dim: usize,
    out_dim: usize,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    stage: &DenseStage,
    n: usize,
) -> Result<bool, GpuModelError> {
    if !stage.inv {
        return Ok(false);
    }
    Ok(e.matvec_f32_kwin(w, in_dim, out_dim, x, y, n)?)
}

/// The GDN alpha / beta plane of a prompt walk (see [`f32_rows`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn ab(
    e: &GpuExecutor,
    w: &GdnW,
    sc: &mut Scratch,
    stage: &DenseStage,
    h: usize,
    out: usize,
    n: usize,
) -> Result<bool, GpuModelError> {
    f32_rows(e, &w.ab.buf, h, out, &sc.d_bi, &mut sc.d_ab, stage, n)
}

/// The logits plane of a prompt walk: one row per prompt finishing in it, so
/// its row count is the walk's mix of prompts. Under `DenseStage::inv` it
/// runs the verify class (`row_exact`), whose multi-row arms land every row
/// on its one-row call's bits and still read the plane once.
pub(super) fn head(
    e: &GpuExecutor,
    w: &DensePlane,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    rows: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuModelError> {
    if !stage.inv {
        return Ok(w.matmul(e, x, y, rows, stage)?);
    }
    stage.inv = false;
    stage.row_exact = true;
    let done = w.matmul(e, x, y, rows, stage);
    stage.row_exact = false;
    stage.inv = true;
    Ok(done?)
}
