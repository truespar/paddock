//! The walk's PLE n-gram layer: the table rows staged ahead of the walk
//! (ple.rs) projected on the device, gated per stream, run through the
//! dilated conv and added into the hyper-connection state (f32, or f16 on a
//! prompt walk - see hc.rs).

use super::*;

/// The ring a walk ending at walk row `rc` (sequence position `pos`) would
/// have committed, into a checkpoint's ring at element `base`: the `wrows`
/// pre-conv rows before `rc`, each at its ring index (position % wrows). A
/// cut sits at least a page into its run, so all of them come from the walk.
#[allow(clippy::too_many_arguments)]
fn ring_at_cut(
    e: &GpuExecutor,
    pkn: &CudaSlice<f32>,
    pool: &mut CudaSlice<f32>,
    base: usize,
    rc: usize,
    pos: usize,
    wrows: usize,
    hw: usize,
) -> Result<(), GpuModelError> {
    let r = (pos - wrows) % wrows;
    let len1 = wrows - r;
    e.copy_region(pkn, (rc - wrows) * hw, pool, base + r * hw, len1 * hw)?;
    if len1 < wrows {
        e.copy_region(
            pkn,
            (rc - wrows + len1) * hw,
            pool,
            base,
            (wrows - len1) * hw,
        )?;
    }
    Ok(())
}

/// PLE n-gram layer: device projections off the host-gathered rows, per-stream
/// gate, dilated conv, then `H += gv + conv`.
#[allow(clippy::too_many_arguments)]
pub(super) fn ple_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    ple: &PleW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    phase: Phase,
    win: &mut CudaSlice<f32>,
    slot_ids: &[usize],
    runs: &[Run],
    // a mixed walk's leading decode rows (see `walk_lead`); `runs` is then
    // just the prompt runs behind them
    lead: usize,
    row0: usize,
    // a verify walk: every run is its slot's next few tokens
    verify: bool,
    // in-walk prefix-cache checkpoints (Prefill): (row in the span, pool
    // index), where their blobs sit, and how many GDN layers precede the ring
    cuts: &[(usize, u32)],
    sink: Option<&mut super::super::prefix::CkptSink<'_>>,
    n_gdn: usize,
) -> Result<(), GpuModelError> {
    let (h, hw, hc, eps) = (c.hidden, c.hc_width(), c.hc_count, c.eps);
    let wrows = (c.ple_conv - 1) * PLE_DILATION;
    ple.key.matmul(e, &sc.d_emb, &mut sc.d_pkey, n, stage)?;
    ple.value.matmul(e, &sc.d_emb, &mut sc.d_pval, n, stage)?;
    e.q4x_group_norm_1p(
        &sc.d_pkey,
        &ple.norm_key.buf,
        &mut sc.d_pkn,
        None,
        n,
        hc,
        h,
        eps,
    )?;
    e.q4x_group_norm_1p_hc(
        hs(&sc.d_h, &sc.d_h16, sc.h16),
        &ple.norm_query.buf,
        &mut sc.d_pqn,
        None,
        n,
        hc,
        h,
        eps,
    )?;
    e.q4x_ple_gate(&sc.d_pkn, &sc.d_pqn, &sc.d_pval, &mut sc.d_pgv, n, hc, h)?;
    // the conv rides norm_conv(gv); d_pkn is free again, reuse it as the source
    e.q4x_group_norm_1p(
        &sc.d_pgv,
        &ple.norm_conv.buf,
        &mut sc.d_pkn,
        None,
        n,
        hc,
        h,
        eps,
    )?;
    match phase {
        Phase::Prefill => {
            e.q4x_conv_dil(
                &sc.d_pkn,
                &ple.conv.buf,
                &mut sc.d_pconv,
                n,
                hw,
                c.ple_conv,
                PLE_DILATION,
            )?;
            // Seed the RING: the pre-conv row for token position q lives at
            // ring row `q % wrows`, which is the same rule the decode step
            // applies, so the two need no handshake. For n >= wrows the last
            // `wrows` rows land rotated (two contiguous copies); for a prompt
            // shorter than the window the rows land at 0..n and the rest keeps
            // the zeros `reset` left - which under the ring's own indexing is
            // the tail, i.e. the zero left-pad the sequence form applies.
            let pbase = slot_ids.first().copied().unwrap_or(0) * wrows * hw;
            if row0 > 0 {
                // a continued sequence: the ring holds the pre-conv rows of
                // positions row0-wrows..row0 at index (pos % wrows); stage them
                // in order in front of the span's first rows and recompute
                // those rows' conv (the fresh conv above zero-padded them)
                let m = n.min(wrows);
                let s0 = row0 % wrows; // ring index of position row0 - wrows
                let Scratch {
                    d_pkn,
                    d_pconv,
                    d_ple_ext_in,
                    d_ple_ext_out,
                    ..
                } = sc;
                e.copy_region(win, pbase + s0 * hw, d_ple_ext_in, 0, (wrows - s0) * hw)?;
                if s0 > 0 {
                    e.copy_region(win, pbase, d_ple_ext_in, (wrows - s0) * hw, s0 * hw)?;
                }
                e.copy_region(d_pkn, 0, d_ple_ext_in, wrows * hw, m * hw)?;
                e.q4x_conv_dil(
                    d_ple_ext_in,
                    &ple.conv.buf,
                    d_ple_ext_out,
                    wrows + m,
                    hw,
                    c.ple_conv,
                    PLE_DILATION,
                )?;
                e.copy_region(d_ple_ext_out, wrows * hw, d_pconv, 0, m * hw)?;
            }
            // commit the span's last min(n, wrows) rows at their ring index
            // (pos % wrows); for a fresh sequence this is the two-copy
            // wrap-around commit above exactly
            let m = n.min(wrows);
            let q0 = row0 + n - m; // position of the first committed row
            let r = q0 % wrows;
            let len1 = m.min(wrows - r);
            e.copy_region(&sc.d_pkn, (n - m) * hw, win, pbase + r * hw, len1 * hw)?;
            if len1 < m {
                e.copy_region(&sc.d_pkn, (n - m + len1) * hw, win, pbase, (m - len1) * hw)?;
            }
            // in-walk checkpoints: the ring a walk ending at each cut row would
            // have committed (a cut sits at least a page into the walk, so all
            // `wrows` rows come from this span)
            if let Some(sk) = sink {
                for &(rc, idx) in cuts {
                    debug_assert!(rc >= wrows && rc <= n, "cut row {rc} of a {n}-row walk");
                    let base = sk.ple_off(idx, n_gdn);
                    ring_at_cut(e, &sc.d_pkn, &mut *sk.pool, base, rc, row0 + rc, wrows, hw)?;
                }
            }
        }
        // A verify walk steps the ring as the ticks it stands for do. A row
        // reads what the row `PLE_DILATION` before it wrote, so a longer run
        // takes more than one launch.
        Phase::PrefillRuns if verify && lead == 0 => {
            for (at, rows) in ring_windows(runs) {
                e.q4x_conv_dil_step_ring(
                    &sc.d_pkn,
                    win,
                    &ple.conv.buf,
                    &mut sc.d_pconv,
                    &sc.d_slots,
                    &sc.d_pos,
                    hw,
                    c.ple_conv,
                    PLE_DILATION,
                    at,
                    rows,
                )?;
            }
        }
        Phase::PrefillRuns => {
            // A mixed walk's decode rows: the decode tick's one-launch ring
            // step over rows [0, lead), each at its own slot and position.
            if lead > 0 {
                e.q4x_conv_dil_step_ring(
                    &sc.d_pkn,
                    win,
                    &ple.conv.buf,
                    &mut sc.d_pconv,
                    &sc.d_slots,
                    &sc.d_pos,
                    hw,
                    c.ple_conv,
                    PLE_DILATION,
                    0,
                    lead,
                )?;
            }
            // Per run, the Prefill arm at a row offset: the dilated conv's own
            // left-pad guard is relative to the offset base, so a run never
            // reads the run before it - exactly a fresh sequence's zero pad.
            for r in runs {
                e.q4x_conv_dil_at(
                    &sc.d_pkn,
                    &ple.conv.buf,
                    &mut sc.d_pconv,
                    r.off,
                    r.len,
                    hw,
                    c.ple_conv,
                    PLE_DILATION,
                )?;
                let pbase = r.slot * wrows * hw;
                if r.row0 > 0 {
                    // a continuing run (see the Prefill arm): the ring's rows
                    // in order in front of the run's first rows, recomputed
                    let m = r.len.min(wrows);
                    let s0 = r.row0 % wrows;
                    let Scratch {
                        d_pkn,
                        d_pconv,
                        d_ple_ext_in,
                        d_ple_ext_out,
                        ..
                    } = sc;
                    e.copy_region(win, pbase + s0 * hw, d_ple_ext_in, 0, (wrows - s0) * hw)?;
                    if s0 > 0 {
                        e.copy_region(win, pbase, d_ple_ext_in, (wrows - s0) * hw, s0 * hw)?;
                    }
                    e.copy_region(d_pkn, r.off * hw, d_ple_ext_in, wrows * hw, m * hw)?;
                    e.q4x_conv_dil(
                        d_ple_ext_in,
                        &ple.conv.buf,
                        d_ple_ext_out,
                        wrows + m,
                        hw,
                        c.ple_conv,
                        PLE_DILATION,
                    )?;
                    e.copy_region(d_ple_ext_out, wrows * hw, d_pconv, r.off * hw, m * hw)?;
                }
                // the run's last min(len, wrows) rows at their ring index
                // (pos % wrows) - for a fresh run this is the old commit exactly
                let m = r.len.min(wrows);
                let q0 = r.row0 + r.len - m;
                let ri = q0 % wrows;
                let len1 = m.min(wrows - ri);
                e.copy_region(
                    &sc.d_pkn,
                    (r.off + r.len - m) * hw,
                    win,
                    pbase + ri * hw,
                    len1 * hw,
                )?;
                if len1 < m {
                    e.copy_region(
                        &sc.d_pkn,
                        (r.off + r.len - m + len1) * hw,
                        win,
                        pbase,
                        (m - len1) * hw,
                    )?;
                }
            }
            // in-walk checkpoints of a walk packing several prompts (walk
            // rows, see chunked.rs): each cut's ring from its own run's rows
            if let Some(sk) = sink {
                for &(rc, idx) in cuts {
                    let Some(r) = runs.iter().find(|r| rc > r.off && rc <= r.off + r.len) else {
                        continue;
                    };
                    debug_assert!(rc - r.off >= wrows, "cut {rc} too near its run's start");
                    let base = sk.ple_off(idx, n_gdn);
                    let pos = r.row0 + rc - r.off;
                    ring_at_cut(e, &sc.d_pkn, &mut *sk.pool, base, rc, pos, wrows, hw)?;
                }
            }
        }
        Phase::Decode | Phase::DecodeBatch => {
            // One launch: the conv step reads the ring by position and stores
            // this token's pre-conv row over the one it just evicted. The
            // shifted form this replaces cost 1 + 3*rows launches per tick
            // (96 dependent copies at c32, 10.5 MB through a shared scratch
            // row) and computed its offsets on the host from the slot set,
            // which is what pinned a captured decode graph to the slot set it
            // was taken against.
            e.q4x_conv_dil_step_ring(
                &sc.d_pkn,
                win,
                &ple.conv.buf,
                &mut sc.d_pconv,
                &sc.d_slots,
                &sc.d_pos,
                hw,
                c.ple_conv,
                PLE_DILATION,
                0,
                n,
            )?;
        }
    }
    if let Some(h16) = sc.d_h16.as_mut().filter(|_| sc.h16) {
        e.q4x_hc_add_h16(h16, &sc.d_pgv, n * hw)?;
        e.q4x_hc_add_h16(h16, &sc.d_pconv, n * hw)?;
    } else {
        e.add(&mut sc.d_h, &sc.d_pgv, n * hw)?;
        e.add(&mut sc.d_h, &sc.d_pconv, n * hw)?;
    }
    Ok(())
}

/// The launches a verify walk's ring step takes, as (first row, rows): one
/// over every row while no run is longer than the dilation, else windows in
/// which no run has two rows that far apart (a later row reads the ring row
/// the earlier one writes).
fn ring_windows(runs: &[Run]) -> Vec<(usize, usize)> {
    let n: usize = runs.iter().map(|r| r.len).sum();
    if runs.iter().all(|r| r.len <= PLE_DILATION) {
        return vec![(0, n)];
    }
    let step = |at| (at, PLE_DILATION.min(n - at));
    (0..n).step_by(PLE_DILATION).map(step).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(lens: &[usize]) -> Vec<Run> {
        let mut off = 0;
        let run = |(slot, &len): (usize, &usize)| {
            off += len;
            Run {
                slot,
                off: off - len,
                len,
                row0: 100,
            }
        };
        lens.iter().enumerate().map(run).collect()
    }

    #[test]
    fn a_ring_window_never_holds_a_row_and_the_one_it_reads() {
        assert_eq!(ring_windows(&runs(&[3, 1, 2])), [(0, 6)]);
        for lens in [&[4][..], &[4, 4], &[1, 9, 2], &[3, 5, 1, 7]] {
            let runs = runs(lens);
            let got = ring_windows(&runs);
            let mut at = 0;
            for &(a, rows) in &got {
                assert_eq!(a, at);
                at += rows;
                for r in &runs {
                    let (lo, hi) = (a.max(r.off), at.min(r.off + r.len));
                    assert!(hi.saturating_sub(lo) <= PLE_DILATION, "{lens:?}");
                }
            }
            assert_eq!(at, lens.iter().sum::<usize>());
        }
    }
}
