//! The walk's PLE n-gram layer: the table rows staged ahead of the walk
//! (ple.rs) projected on the device, gated per stream, run through the
//! dilated conv and added into the hyper-connection state (f32, or f16 on a
//! prompt walk - see hc.rs). A prompt walk over the f16 state does all of that
//! in halves, in three passes behind the projections ([`walk_halves`]).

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

/// The ring of every in-walk checkpoint, off the walk's pre-conv rows: the one
/// a walk ending at each cut row would have committed, from its own run's rows.
fn rings_at_cuts(
    e: &GpuExecutor,
    pkn: &CudaSlice<f32>,
    runs: &[Run],
    cuts: &[(usize, u32)],
    sink: Option<&mut super::super::prefix::CkptSink<'_>>,
    n_gdn: usize,
    (wrows, hw): (usize, usize),
) -> Result<(), GpuModelError> {
    let Some(sk) = sink else { return Ok(()) };
    for &(rc, idx) in cuts {
        let Some(r) = runs.iter().find(|r| rc > r.off && rc <= r.off + r.len) else {
            continue;
        };
        debug_assert!(rc - r.off >= wrows, "cut {rc} too near its run's start");
        let base = sk.ple_off(idx, n_gdn);
        let pos = r.row0 + rc - r.off;
        ring_at_cut(e, pkn, &mut *sk.pool, base, rc, pos, wrows, hw)?;
    }
    Ok(())
}

/// The window a run continuing its sequence at position `row0` reads: the
/// `wrows` pre-conv rows before it, each at its ring index (position % wrows),
/// in order into the front of `out`.
fn window_in_order(
    e: &GpuExecutor,
    win: &CudaSlice<f32>,
    r: &Run,
    out: &mut CudaSlice<f32>,
    (wrows, hw): (usize, usize),
) -> Result<(), GpuModelError> {
    let base = r.slot * wrows * hw;
    let s0 = r.row0 % wrows; // ring index of position row0 - wrows
    e.copy_region(win, base + s0 * hw, out, 0, (wrows - s0) * hw)?;
    if s0 > 0 {
        e.copy_region(win, base, out, (wrows - s0) * hw, s0 * hw)?;
    }
    Ok(())
}

/// Seed the RING behind a run: the pre-conv row for token position q lives at
/// ring row `q % wrows`, which is the same rule the decode step applies, so the
/// two need no handshake. The run's last `wrows` rows land rotated (two
/// contiguous copies); for a fresh prompt shorter than the window the rows land
/// at 0..n and the rest keeps the zeros `reset` left - which under the ring's
/// own indexing is the tail, i.e. the zero left-pad the sequence form applies.
fn commit_window(
    e: &GpuExecutor,
    pkn: &CudaSlice<f32>,
    win: &mut CudaSlice<f32>,
    r: &Run,
    (wrows, hw): (usize, usize),
) -> Result<(), GpuModelError> {
    let base = r.slot * wrows * hw;
    let m = r.len.min(wrows);
    let first = r.off + r.len - m;
    let at = (r.row0 + r.len - m) % wrows; // ...of the first committed row
    let len1 = m.min(wrows - at);
    e.copy_region(pkn, first * hw, win, base + at * hw, len1 * hw)?;
    if len1 < m {
        e.copy_region(pkn, (first + len1) * hw, win, base, (m - len1) * hw)?;
    }
    Ok(())
}

/// Whether prompt walks run the layer over halves ([`walk_halves`]). Not where
/// the scratch has no planes of halves (they are made with the room of the
/// mixes' one launch, where the device elects that: cc 12.1), a projection is
/// there neither in s8 nor in f16, the embedding is wider than `hidden`, or the
/// pack lacks the passes: one answer for a model's prompt walks, whatever their
/// width (inv.rs).
pub(super) fn over_halves(e: &GpuExecutor, c: &Qwen4ExpConfig, ple: &PleW, sc: &Scratch) -> bool {
    let Some(halves) = &sc.halves else {
        return false;
    };
    // (a plane's s8 has taken the place of its f16 twin)
    let lands = ple.s8.is_some() && halves.codes.is_some()
        || ple.key.lands_f16(e) && ple.value.lands_f16(e);
    // (the rows' halves land in a plane `hidden` wide)
    lands && e.has_q4x_ple_walk(c.ple_conv, c.hidden) && c.ple_embed <= c.hidden
}

/// A prompt walk's layer over the f16 state: the projections in halves, then
/// each (row, stream)'s gate and the scale of the conv's source in one pass
/// and what the layer adds in another (slots 1232 - 1233). Of the source
/// itself only the rows somebody keeps are made (slot 1234), at their places
/// in `d_pkn`: the window behind each run, and the cuts'.
///
/// `Ok(false)`, nothing touched, where the walk is no prompt's or the load has
/// not elected it ([`over_halves`]).
#[allow(clippy::too_many_arguments)]
fn walk_halves(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    ple: &PleW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    win: &mut CudaSlice<f32>,
    runs: &[Run],
    cuts: &[(usize, u32)],
) -> Result<bool, GpuModelError> {
    if !stage.inv || !over_halves(e, c, ple, sc) {
        return Ok(false);
    }
    // the embedding's halves and the values land in the planes the blocks'
    // output and input are in, which nobody reads before the next mix; the two
    // numbers a stream where that mix leaves its inject logits and in a plane
    // of the f32 passes
    let Scratch {
        h16: true,
        d_h16: Some(state),
        halves:
            Some(Halves {
                out: emb,
                bi: value,
                codes,
                ..
            }),
        d_inj: gate,
        d_pgv: scale,
        d_emb,
        d_pkn,
        d_ple_ext_in: before,
        ..
    } = sc
    else {
        return Ok(false);
    };
    // (the conversion below checks no length)
    if n * c.ple_embed > emb.len().min(d_emb.len()) {
        return Err(GpuModelError::Unsupported(format!(
            "an n-gram layer over {n} rows of halves: more than the walk's planes hold"
        )));
    }
    // every run reads its window before any run commits its own: right for
    // one run a slot, which is what a prompt walk has
    debug_assert!(
        runs.iter()
            .enumerate()
            .all(|(i, r)| runs[..i].iter().all(|b| b.slot != r.slot)),
        "two runs of one slot in a prompt walk's n-gram layer"
    );
    let (wrows, hw) = ((c.ple_conv - 1) * PLE_DILATION, c.hc_width());
    let shape = (c.hc_count, c.hidden);
    e.convert_f32_f16(d_emb, emb, n * c.ple_embed)?;
    if let (Some([key, val]), Some(codes)) = (&ple.s8, codes) {
        e.f16_to_s8_rows(emb, &mut codes.bi, n, c.ple_embed, None)?;
        let lands = [
            S8Land::F16(key, &mut stage.x16),
            S8Land::F16(val, &mut *value),
        ];
        e.pf_tile(&codes.bi, lands, n)?;
    } else {
        ple.key.land_f16(e, emb, &mut stage.x16, n)?;
        ple.value.land_f16(e, emb, value, n)?;
    }
    e.q4x_ple_weigh(
        &stage.x16,
        state,
        value,
        (&ple.norm_key.buf, &ple.norm_query.buf),
        (gate, scale),
        n,
        shape,
        c.eps,
    )?;
    for r in runs {
        if r.row0 > 0 {
            window_in_order(e, win, r, before, (wrows, hw))?;
        }
        e.q4x_ple_add(
            state,
            value,
            (gate, scale),
            (&ple.conv.buf, &ple.norm_conv.buf),
            (r.row0 > 0).then_some(&*before),
            r.off..r.off + r.len,
            shape,
            (c.ple_conv, PLE_DILATION),
        )?;
    }
    let ends = runs
        .iter()
        .map(|r| r.off + r.len - r.len.min(wrows)..r.off + r.len);
    let cut = cuts.iter().map(|&(rc, _)| rc.saturating_sub(wrows)..rc);
    for rows in ends.chain(cut) {
        e.q4x_ple_source(value, scale, &ple.norm_conv.buf, d_pkn, rows, shape)?;
    }
    for r in runs {
        commit_window(e, d_pkn, win, r, (wrows, hw))?;
    }
    Ok(true)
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
    // in-walk prefix-cache checkpoints: (walk row, pool index), where their
    // blobs sit, and how many GDN layers precede the ring
    cuts: &[(usize, u32)],
    sink: Option<&mut super::super::prefix::CkptSink<'_>>,
    n_gdn: usize,
) -> Result<(), GpuModelError> {
    let (h, hw, hc, eps) = (c.hidden, c.hc_width(), c.hc_count, c.eps);
    let wrows = (c.ple_conv - 1) * PLE_DILATION;
    // a single-slot walk is a walk of one run
    let one = [Run {
        slot: slot_ids.first().copied().unwrap_or(0),
        off: 0,
        len: n,
        row0,
    }];
    let runs = if phase == Phase::Prefill { &one } else { runs };
    // a verify walk steps the ring as its ticks do (below), never over halves
    if !verify && walk_halves(e, c, ple, sc, stage, n, win, runs, cuts)? {
        return rings_at_cuts(e, &sc.d_pkn, runs, cuts, sink, n_gdn, (wrows, hw));
    }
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
        Phase::Prefill | Phase::PrefillRuns => {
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
            // Per run: the dilated conv's own left-pad guard is relative to
            // the offset base, so a run never reads the run before it -
            // exactly a fresh sequence's zero pad.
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
                if r.row0 > 0 {
                    // a continued sequence: the ring's rows in order in front
                    // of the run's first rows, and those rows' conv recomputed
                    // (the one above zero-padded them)
                    let m = r.len.min(wrows);
                    let Scratch {
                        d_pkn,
                        d_pconv,
                        d_ple_ext_in,
                        d_ple_ext_out,
                        ..
                    } = sc;
                    window_in_order(e, win, r, d_ple_ext_in, (wrows, hw))?;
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
                commit_window(e, &sc.d_pkn, win, r, (wrows, hw))?;
            }
            rings_at_cuts(e, &sc.d_pkn, runs, cuts, sink, n_gdn, (wrows, hw))?;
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
