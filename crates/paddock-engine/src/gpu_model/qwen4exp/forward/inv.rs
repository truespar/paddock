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

/// The GDN alpha / beta plane of a prompt walk: off the narrowed block input
/// where the lane holds its bf16 twin, else as [`f32_rows`].
#[allow(clippy::too_many_arguments)]
pub(super) fn ab(
    e: &GpuExecutor,
    w: &GdnW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    h: usize,
    out: usize,
    n: usize,
) -> Result<bool, GpuModelError> {
    if let Some(ab) = w.ab16.as_ref().filter(|_| stage.inv)
        && stage.input_gemm(e, ab, &mut sc.d_ab, n)?
    {
        return Ok(true);
    }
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
    part: &mut Option<CudaSlice<f32>>,
    rows: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuModelError> {
    if !stage.inv {
        return head_tick(e, w, x, y, part, rows, stage);
    }
    stage.inv = false;
    stage.row_exact = true;
    let done = head_tick(e, w, x, y, part, rows, stage);
    stage.row_exact = false;
    stage.inv = true;
    done
}

/// The vocabulary columns each tensor-parallel rank computes.
fn head_widths(vocab: usize, ranks: usize) -> Vec<u32> {
    // whole 64-row tiles, the last rank taking what is left
    let w = (vocab / ranks).next_multiple_of(64);
    let at = |r: usize| (r * w).min(vocab);
    (0..ranks).map(|r| (at(r + 1) - at(r)) as u32).collect()
}

/// The buffer a rank's columns wait in; `None` on one GPU.
pub(super) fn head_part(
    e: &GpuExecutor,
    vocab: usize,
    rows: usize,
) -> Result<Option<CudaSlice<f32>>, GpuModelError> {
    let Some(l) = e.tp() else { return Ok(None) };
    let w = head_widths(vocab, l.at.ranks)[l.at.rank] as usize;
    Ok(Some(e.alloc(rows * w)?))
}

/// `y [rows, vocab]` = the lm_head over `x`. The plane is a sixth of what a
/// one-row tick reads outside the experts, so a tensor-parallel rank reads
/// only its share of the vocabulary's rows and gathers the others'. It holds
/// the whole plane: the drafter's shortlist is a prefix of it.
pub(super) fn head_tick(
    e: &GpuExecutor,
    w: &DensePlane,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    part: &mut Option<CudaSlice<f32>>,
    rows: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuModelError> {
    let (Some(l), Some(part)) = (e.tp(), part.as_mut()) else {
        return Ok(w.matmul(e, x, y, rows, stage)?);
    };
    let widths = head_widths(w.in_out().1, l.at.ranks);
    let first: u32 = widths[..l.at.rank].iter().sum();
    let mine = widths[l.at.rank] as usize;
    w.matmul_rows(e, first as usize, mine, x, part, rows, stage)?;
    Ok(e.tp_gather(part, y, rows, &widths)?)
}
