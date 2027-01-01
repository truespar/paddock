//! The GDN recurrence of a prompt walk in blocks of 16 tokens (slot 1183),
//! for both walks that carry prompts: one sequence's (`Phase::Prefill`) and a
//! runs walk (`Phase::PrefillRuns`). The segment walk it replaces takes one
//! token after another with a head on one SM; on the RTX PRO 6000 Max-Q that
//! was 36 of the 120 ms a 2048-token prompt of Qwen4-35B-A3B took on two
//! cards.
//!
//! Another association than the segment walk's, so every prompt walk has to
//! take it or none: the election asks nothing of the rows. A block is a page,
//! where spans start, where the f16 state settles and where the prefix cache
//! cuts; a run's bits are then its own in whatever walk it rides.

use cudarc::driver::CudaSlice;
use paddock_kernels::abi::{GDN_BLK_TOKENS, gdn_blk_scratch};

use super::{BLOCK_TOKENS, GpuExecutor, GpuModelError, Qwen4ExpConfig, Run, Scratch};
use crate::gpu::{GdnBlkPart, GdnRuns};

const _: () = assert!(GDN_BLK_TOKENS == BLOCK_TOKENS);

/// Whether this card's prompt walks take it: elected where it was measured,
/// for the f16 state class. `PADDOCK_Q4X_GDN_BLK=0/1` pins it.
fn elected(e: &GpuExecutor, c: &Qwen4ExpConfig) -> bool {
    e.has_gated_delta_recurrent_blk()
        && c.gdn_k_dim == 128
        && c.gdn_v_dim == c.gdn_k_dim
        && match paddock_models::dev_var!("PADDOCK_Q4X_GDN_BLK").as_deref() {
            Ok("0") => false,
            Ok(_) => true,
            Err(_) => e.compute_capability() == (12, 0),
        }
}

/// Whether a walk's recurrence takes it: a batch-invariant prompt walk whose
/// input pass wrote the records (`gdn_in` / `gdn_runs`).
pub(super) fn route(e: &GpuExecutor, c: &Qwen4ExpConfig, inv: bool, records: bool) -> bool {
    inv && records && elected(e, c)
}

/// Floats of `Scratch::d_gdn_blk` for walks of `rows` rows over `slots` seats.
pub(super) fn scratch(e: &GpuExecutor, c: &Qwen4ExpConfig, rows: usize, slots: usize) -> usize {
    if elected(e, c) {
        gdn_blk_scratch(rows, slots.max(1), c.gdn_v_heads)
    } else {
        1
    }
}

/// The coefficients of every page of one sequence's `n` rows, or of `runs`'
/// where there are any: what [`walk_rows`] and [`walk_runs`] go by.
pub(super) fn coef(
    e: &GpuExecutor,
    sc: &mut Scratch,
    state: &mut CudaSlice<f32>,
    runs: &[Run],
    n: usize,
    hv: usize,
) -> Result<(), GpuModelError> {
    let rows = |tables| match runs {
        [] => GdnRuns::One { from: 0, len: n },
        _ => GdnRuns::Many {
            tables,
            runs: runs.len(),
            rows: runs.last().map_or(0, |r| r.off + r.len),
            longest: runs.iter().map(|r| r.len).max().unwrap_or(0),
        },
    };
    e.gated_delta_recurrent_blk(
        (&mut sc.d_dq, &sc.d_dk, &sc.d_dv, &sc.d_dnrn),
        (state, 0),
        &mut sc.d_dattn,
        rows((&sc.d_run_off, &sc.d_run_len, &sc.d_run_slot)),
        hv,
        None,
        &mut sc.d_gdn_blk,
        GdnBlkPart::Coef,
    )?;
    Ok(())
}

/// Rows `from..from + len` of one sequence against the state at `st_off`;
/// `from` is where its span or a cut left it, so a page into the walk.
pub(super) fn walk_rows(
    e: &GpuExecutor,
    sc: &mut Scratch,
    state: &mut CudaSlice<f32>,
    st_off: usize,
    from: usize,
    len: usize,
    hv: usize,
) -> Result<(), GpuModelError> {
    let Scratch {
        d_dq,
        d_dk,
        d_dv,
        d_dnrn,
        d_dattn,
        d_gdn_blk,
        ..
    } = sc;
    e.gated_delta_recurrent_blk(
        (d_dq, d_dk, d_dv, d_dnrn),
        (state, st_off),
        d_dattn,
        GdnRuns::One { from, len },
        hv,
        None,
        d_gdn_blk,
        GdnBlkPart::Walk,
    )?;
    Ok(())
}

/// A runs walk's prompt runs, each against its slot's state, its cut states
/// into `snap` = (cut rows, cut blobs, pool, stride, offset).
#[allow(clippy::type_complexity)]
pub(super) fn walk_runs(
    e: &GpuExecutor,
    sc: &mut Scratch,
    state: &mut CudaSlice<f32>,
    runs: &[Run],
    hv: usize,
    snap: Option<(&mut CudaSlice<f32>, usize, usize)>,
) -> Result<(), GpuModelError> {
    let Scratch {
        d_dq,
        d_dk,
        d_dv,
        d_dnrn,
        d_dattn,
        d_gdn_blk,
        d_run_off,
        d_run_len,
        d_run_slot,
        d_run_cut_row,
        d_run_cut_blob,
        ..
    } = sc;
    e.gated_delta_recurrent_blk(
        (d_dq, d_dk, d_dv, d_dnrn),
        (state, 0),
        d_dattn,
        GdnRuns::Many {
            tables: (d_run_off, d_run_len, d_run_slot),
            runs: runs.len(),
            rows: runs.last().map_or(0, |r| r.off + r.len),
            longest: runs.iter().map(|r| r.len).max().unwrap_or(0),
        },
        hv,
        snap.map(|(pool, stride, off)| (&*d_run_cut_row, &*d_run_cut_blob, pool, stride, off)),
        d_gdn_blk,
        GdnBlkPart::Walk,
    )?;
    Ok(())
}
