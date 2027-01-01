//! The GDN layer's runs-walk arms (`Phase::PrefillRuns`): every run its own
//! sequence - a burst of prompts, or a finishing prompt with the next one's
//! head - against its own slot's state and conv window.
//!
//! Where the pack has slots 1077 / 1078 the runs take the single-sequence
//! walk's lane: one input pass over every run's rows (the conv, split-widen
//! and the segment walk's records, slot 1060 a run) and one segment walk
//! with a run a grid layer (slot 1061 a run). Each run then lands bit for bit
//! where its own single-sequence walk would, and the in-walk checkpoints the
//! single-sequence walk takes (the conv window at a cut, the state after it)
//! work per run: a walk packing several finishing prompts files every one's
//! cuts. The older arm - the per-run conv chain and slot 541's runs
//! recurrence - stays for packs without the pair and for the verify and
//! mixed-band walks; over a 4095-row walk on GB10 it took 183 + 76 ms of GDN
//! recurrence and conv where the single-sequence lane took 97 + 44.

use cudarc::driver::CudaSlice;

use super::{GpuExecutor, GpuModelError, Qwen4ExpConfig, Run, Scratch};

/// Longest run the one-launch runs conv takes: its rows walk serially a
/// thread, so a prompt-length run stays on the per-run kernels.
const CONV_RUNS_MAX_LEN: usize = 16;

/// Whether this runs walk's GDN takes slots 1077 / 1078: prompt runs only
/// (no leading decode rows, not a verify walk), contiguous over the walk's
/// `n` rows, 128-wide heads, and the pack carries the pair. Must hold for
/// every GDN layer of the walk alike - the in-walk cuts ride on it
/// (`cuts_ok`).
pub(super) fn route(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    n: usize,
    lead: usize,
    verify: bool,
    runs: &[Run],
) -> bool {
    lead == 0
        && !verify
        && runs.first().is_some_and(|r| r.off == 0)
        && runs.last().is_some_and(|r| r.off + r.len == n)
        && cuts_ok(e, c)
}

/// Whether a runs walk can take in-walk checkpoints: the GDN layers walk on
/// slots 1077 / 1078 (the PLE ring's cut rows are plain copies).
pub(super) fn cuts_ok(e: &GpuExecutor, c: &Qwen4ExpConfig) -> bool {
    c.gdn_k_dim == 128
        && c.gdn_v_dim == c.gdn_k_dim
        && super::super::gdn_seg_enabled()
        && e.has_q4x_gdn_runs()
        && super::gdn_in::inpass_shape(c)
        && !super::gdn_in::inpass_pinned_off()
}

/// The walk's in-walk cuts per run, for slot 1078: `[runs][3]` local rows
/// (ascending, u32::MAX for none) and staging blobs. `cuts` are (walk row,
/// blob); a cut belongs to the run whose rows end at or after it, and sits
/// at least a page into that run (its span started on a page boundary).
pub(super) fn stage_cuts(
    e: &GpuExecutor,
    sc: &mut Scratch,
    runs: &[Run],
    cuts: &[(usize, u32)],
) -> Result<(), GpuModelError> {
    let mut row = vec![u32::MAX; 3 * runs.len()];
    let mut blob = vec![0u32; 3 * runs.len()];
    for (i, r) in runs.iter().enumerate() {
        let mine = cuts
            .iter()
            .filter(|&&(at, _)| at > r.off && at <= r.off + r.len);
        for (j, &(at, b)) in mine.enumerate() {
            // a span that does not start on a page takes no cuts
            // (`span_end`), and the block walk stops only at pages
            debug_assert!((at - r.off).is_multiple_of(super::BLOCK_TOKENS));
            if j >= 3 {
                return Err(GpuModelError::Unsupported(format!(
                    "qwen4exp runs walk: more than three in-walk cuts in the run at row {}",
                    r.off
                )));
            }
            row[3 * i + j] = (at - r.off) as u32;
            blob[3 * i + j] = b;
        }
    }
    e.upload_u32(&row, &mut sc.d_run_cut_row)?;
    e.upload_u32(&blob, &mut sc.d_run_cut_blob)?;
    Ok(())
}

/// The runs inputs on slot 1077: the gates, then one pass writing q / k / v
/// and the walk's records for every run (a continuing run's taps read its
/// slot's window), then the window each run leaves and the window at each
/// in-walk cut - the single-sequence input arm (`gdn_in::prefill_inputs`)
/// run by run.
#[allow(clippy::too_many_arguments)]
pub(super) fn inputs(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::GdnW,
    sc: &mut Scratch,
    win: &mut CudaSlice<f32>,
    n: usize,
    runs: &[Run],
    cuts: &[(usize, u32)],
    sink: Option<&mut super::super::prefix::CkptSink<'_>>,
    gdn_ord: usize,
) -> Result<bool, GpuModelError> {
    let (hv, kd, vd) = (c.gdn_v_heads, c.gdn_k_dim, c.gdn_v_dim);
    let (qkv_rows, km1) = (c.gdn_qkv_rows(), c.gdn_conv - 1);
    e.delta_gate_ab(
        &sc.d_ab,
        &w.ssm_a.buf,
        &w.dt_bias.buf,
        &mut sc.d_g,
        &mut sc.d_beta,
        n,
        hv,
    )?;
    let done = {
        let Scratch {
            d_qkv,
            d_g,
            d_beta,
            d_dq,
            d_dk,
            d_dv,
            d_dnrn,
            d_run_off,
            d_run_slot,
            d_run_cont,
            ..
        } = sc;
        e.q4x_gdn_inpass_runs(
            d_qkv,
            &w.conv.buf,
            win,
            (d_run_off, d_run_slot, d_run_cont, runs.len()),
            d_g,
            d_beta,
            (d_dq, d_dk, d_dv, d_dnrn),
            n,
            c.gdn_conv,
            (c.gdn_k_heads, hv, kd, vd),
            w.tiled_heads,
        )?
    };
    if !done {
        return Ok(false);
    }
    for r in runs {
        shift_window(e, sc, win, r, qkv_rows, km1)?;
    }
    // in-walk checkpoints: the window a walk ending at each cut row would
    // leave (the last k-1 pre-conv rows before it, all inside its run)
    if let Some(sk) = sink {
        for &(rc, idx) in cuts {
            let off = sk.win_off(idx, gdn_ord);
            e.copy_region(
                &sc.d_qkv,
                (rc - km1) * qkv_rows,
                &mut *sk.pool,
                off,
                km1 * qkv_rows,
            )?;
        }
    }
    Ok(true)
}

/// The runs recurrence on slot 1078 over the records `inputs` wrote, each
/// run's state also stored at its in-walk cuts (`stage_cuts`' tables).
#[allow(clippy::too_many_arguments)]
pub(super) fn walk(
    e: &GpuExecutor,
    sc: &mut Scratch,
    state: &mut CudaSlice<f32>,
    runs: &[Run],
    hv: usize,
    kd: usize,
    cuts: &[(usize, u32)],
    sink: Option<&mut super::super::prefix::CkptSink<'_>>,
    gdn_ord: usize,
    // in blocks of 16 tokens (gdn_blk.rs)
    blk: bool,
) -> Result<(), GpuModelError> {
    let sink = sink.filter(|_| !cuts.is_empty());
    if blk {
        let snap = sink.map(|sk| {
            let (stride, off) = (sk.cut_stride(), sk.state_off(0, gdn_ord));
            (&mut *sk.pool, stride, off)
        });
        return super::gdn_blk::walk_runs(e, sc, state, runs, hv, snap);
    }
    let Scratch {
        d_dq,
        d_dk,
        d_dv,
        d_dnrn,
        d_dattn,
        d_run_off,
        d_run_len,
        d_run_slot,
        d_run_cut_row,
        d_run_cut_blob,
        ..
    } = sc;
    let snap = sink.map(|sk| {
        let (stride, off) = (sk.cut_stride(), sk.state_off(0, gdn_ord));
        (
            &*d_run_cut_row,
            &*d_run_cut_blob,
            &mut *sk.pool,
            stride,
            off,
        )
    });
    e.gated_delta_recurrent_seg_gp_runs(
        (d_dq, d_dk, d_dv, d_dnrn),
        state,
        d_dattn,
        (d_run_off, d_run_len, d_run_slot, runs.len()),
        hv,
        kd,
        snap,
    )?;
    Ok(())
}

/// The window a run leaves: its last k-1 PRE-conv rows, oldest first; a
/// run shorter than the window keeps the window's tail in front of its rows
/// when it continues a sequence, and lands at the tail over the reset zeros
/// when it is fresh.
fn shift_window(
    e: &GpuExecutor,
    sc: &mut Scratch,
    win: &mut CudaSlice<f32>,
    r: &Run,
    qkv_rows: usize,
    km1: usize,
) -> Result<(), GpuModelError> {
    let wbase = r.slot * km1 * qkv_rows;
    if r.len >= km1 {
        e.copy_region(
            &sc.d_qkv,
            (r.off + r.len - km1) * qkv_rows,
            win,
            wbase,
            km1 * qkv_rows,
        )?;
    } else if r.row0 > 0 {
        let keep = km1 - r.len;
        e.copy_region(
            win,
            wbase + r.len * qkv_rows,
            &mut sc.d_gdn_ext_in,
            0,
            keep * qkv_rows,
        )?;
        e.copy_region(
            &sc.d_qkv,
            r.off * qkv_rows,
            &mut sc.d_gdn_ext_in,
            keep * qkv_rows,
            r.len * qkv_rows,
        )?;
        e.copy_region(&sc.d_gdn_ext_in, 0, win, wbase, km1 * qkv_rows)?;
    } else {
        e.copy_region(
            &sc.d_qkv,
            r.off * qkv_rows,
            win,
            wbase + (km1 - r.len) * qkv_rows,
            r.len * qkv_rows,
        )?;
    }
    Ok(())
}

/// Whether [`conv_legacy`] takes these runs in one launch, off their device
/// tables: short runs that continue their slots.
pub(super) fn conv_one_launch(e: &GpuExecutor, runs: &[Run]) -> bool {
    let short = |r: &Run| r.row0 > 0 && r.len <= CONV_RUNS_MAX_LEN;
    !runs.is_empty()
        && runs.iter().all(short)
        && e.kernels().is_ok_and(|k| k.conv_runs_silu.is_some())
}

/// The older runs conv: short continuing runs (a verify walk's, every
/// round) in one launch (slot 1052, the loop's bits), otherwise per run the
/// Prefill arm at a row offset - `causal_conv1d_silu_at` documents exactly
/// this contract (rows before the offset base are never read, which is the
/// fresh prompt's zero left-pad) - with a continuing run's first k-1 rows
/// recomputed over [window ; rows]. The split-widen and the gates follow in
/// `gdn_pass`.
pub(super) fn conv_legacy(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::GdnW,
    sc: &mut Scratch,
    win: &mut CudaSlice<f32>,
    runs: &[Run],
) -> Result<(), GpuModelError> {
    let (qkv_rows, km1) = (c.gdn_qkv_rows(), c.gdn_conv - 1);
    let one_launch = conv_one_launch(e, runs)
        && e.conv_runs_silu(
            win,
            &sc.d_qkv,
            &w.conv.buf,
            &mut sc.d_conv,
            &sc.d_run_off,
            &sc.d_run_len,
            &sc.d_run_slot,
            runs.len(),
            qkv_rows,
            c.gdn_conv,
        )?;
    if one_launch {
        return Ok(());
    }
    for r in runs {
        e.causal_conv1d_silu_at(
            &sc.d_qkv,
            &w.conv.buf,
            &mut sc.d_conv,
            r.off,
            r.off,
            r.len,
            qkv_rows,
            c.gdn_conv,
        )?;
        if r.row0 > 0 {
            // a continuing run (see the Prefill arm): recompute the run's
            // first k-1 rows over [window ; rows], then shift
            let wbase = r.slot * km1 * qkv_rows;
            let m = r.len.min(km1);
            let Scratch {
                d_qkv,
                d_conv,
                d_gdn_ext_in,
                d_gdn_ext_out,
                ..
            } = sc;
            e.copy_region(win, wbase, d_gdn_ext_in, 0, km1 * qkv_rows)?;
            e.copy_region(
                d_qkv,
                r.off * qkv_rows,
                d_gdn_ext_in,
                km1 * qkv_rows,
                m * qkv_rows,
            )?;
            e.causal_conv1d_silu(
                d_gdn_ext_in,
                &w.conv.buf,
                d_gdn_ext_out,
                km1 + m,
                qkv_rows,
                c.gdn_conv,
            )?;
            e.copy_region(
                d_gdn_ext_out,
                km1 * qkv_rows,
                d_conv,
                r.off * qkv_rows,
                m * qkv_rows,
            )?;
        }
        shift_window(e, sc, win, r, qkv_rows, km1)?;
    }
    Ok(())
}

/// The older runs recurrence: every run's whole sequence in one launch,
/// grid (n_heads, n_runs) - slot 541's pre-normed walk where the pack has
/// it, else the plain runs walk. The single-run entry grids 48 blocks at
/// 255 registers - 32% of a 148-SM die - and a serially-prefilled wave paid
/// 195.9 us per layer per prompt for it (7.05 ms of a 33.9 ms 128-token
/// prefill).
#[allow(clippy::too_many_arguments)]
pub(super) fn recur_legacy(
    e: &GpuExecutor,
    sc: &mut Scratch,
    state: &mut CudaSlice<f32>,
    runs: &[Run],
    n: usize,
    hv: usize,
    kd: usize,
) -> Result<(), GpuModelError> {
    if runs.is_empty() {
        return Ok(());
    }
    let pn = super::super::dn_prenorm_on()
        && e.gated_delta_recurrent_runs_pn(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_g,
            &sc.d_beta,
            state,
            &mut sc.d_dattn,
            &sc.d_run_off,
            &sc.d_run_len,
            &sc.d_run_slot,
            runs.len(),
            n,
            hv,
            kd,
            &mut sc.d_dnrn,
        )?;
    if !pn {
        e.gated_delta_recurrent_runs(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_g,
            &sc.d_beta,
            state,
            &mut sc.d_dattn,
            &sc.d_run_off,
            &sc.d_run_len,
            &sc.d_run_slot,
            runs.len(),
            hv,
            kd,
        )?;
    }
    Ok(())
}
