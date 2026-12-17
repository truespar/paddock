//! A prompt walk's GDN layers over halves: the projections of the block input
//! land f16 rows, and one launch takes a run of them from there to the rows the
//! out projection reads - the conv, the recurrence sixteen tokens at a time and
//! the gated norm (gpu/gdn_walk.rs). Nothing else is written between the two,
//! where the passes it stands for go over the layer's rows in f32 six times
//! (gdn_in.rs, gdn_runs.rs; they stay for every other model and walk).
//!
//! The device and the layer's planes elect it at load (`GdnW::ab_f16`) and no
//! walk's width does, so a prompt's rows are one class however they come
//! (inv.rs). It works in the room that the mixes' one launch gives a walk
//! ([`Halves`]): a device that does not take that launch keeps the passes.

use super::*;
use crate::gpu::{GdnRows, GdnSpan};

/// Whether the walk runs the layer so.
pub(super) fn takes(w: &super::super::GdnW, sc: &Scratch, stage: &DenseStage) -> bool {
    stage.inv && sc.h16 && sc.halves.is_some() && w.ab_f16.is_some()
}

/// The layer over the walk's `n` rows, from the block input's halves to the
/// block output's ([`Halves`]). The state and the conv window of each run's
/// slot move on by its rows; `sink` takes both as they stand at the in-walk
/// checkpoints (`cuts`: the walk's row, the checkpoint's staging slot).
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::GdnW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    state: &mut CudaSlice<f32>,
    win: &mut CudaSlice<f32>,
    n: usize,
    runs: &[Run],
    cuts: &[(usize, u32)],
    mut sink: Option<&mut super::super::prefix::CkptSink<'_>>,
    gdn_ord: usize,
) -> Result<(), GpuModelError> {
    let declined = || GpuModelError::Unsupported("a GDN layer without its halves".into());
    let ab = w.ab_f16.as_ref().ok_or_else(declined)?;
    let Scratch {
        halves: Some(Halves { bi, out, zg }),
        d_ab,
        d_g,
        d_beta,
        d_gdn_ext_in: ext,
        ..
    } = sc
    else {
        return Err(declined());
    };
    let hv = c.gdn_v_heads;
    w.z.land_f16(e, bi, zg, n)?;
    if !e.f16_gemm_inv(ab, 0, bi, d_ab, c.hidden, 2 * hv, n, 0.0)? {
        return Err(declined());
    }
    e.delta_gate_ab(d_ab, &w.ssm_a.buf, &w.dt_bias.buf, d_g, d_beta, n, hv)?;
    pm_lap(e, "gdn-ab");
    // (the staging plane, which none of the passes behind this one takes)
    w.qkv.land_f16(e, bi, &mut stage.x16, n)?;
    pm_lap(e, "gdn-proj");
    let shape = super::super::gdn_shape(c, w.tiled_heads);
    let weights = (&w.conv.buf, &w.norm.buf, c.eps);
    let rows = GdnRows {
        qkv: &stage.x16,
        g: d_g,
        beta: d_beta,
    };
    let (km1, ch) = (c.gdn_conv - 1, c.gdn_qkv_rows());
    let st_elems = hv * c.gdn_k_dim * c.gdn_v_dim;
    for r in runs {
        let mine = cuts
            .iter()
            .filter(|&&(at, _)| at > r.off && at <= r.off + r.len)
            .map(|&(at, idx)| (at - r.off, Some(idx)));
        let mut from = 0;
        for (to, cut) in mine.chain([(r.len, None)]) {
            if from < to {
                let at = GdnSpan {
                    off: r.off,
                    pos: r.row0,
                    from,
                    to,
                };
                let before = (r.row0 > 0).then_some((&*win, r.slot * km1 * ch));
                let state = (&mut *state, r.slot * st_elems);
                e.gdn_walk(shape, weights, &rows, at, before, state, zg)?;
                from = to;
            }
            if let (Some(idx), Some(sk)) = (cut, sink.as_deref_mut()) {
                let (from, at) = (st_words(r.slot * st_elems), sk.state_off(idx, gdn_ord));
                e.copy_region(&*state, from, &mut *sk.pool, at, sk.st_elems)?;
                let at = sk.win_off(idx, gdn_ord);
                let pool = Some((&mut *sk.pool, at));
                window_behind(e, &stage.x16, win, ext, r, to, pool, (km1, ch))?;
            }
        }
        window_behind(e, &stage.x16, win, ext, r, r.len, None, (km1, ch))?;
    }
    pm_lap(e, "gdn-recur");
    w.out.land_f16(e, zg, out, n)?;
    pm_lap(e, "gdn-out");
    sc.out_h16 = true;
    Ok(())
}

/// The conv's window as a walk that ended behind the first `at` rows of the
/// run would leave it: the `km1` raw rows before that, oldest first, in f32. It
/// lands in the run's slot, or at a place of a checkpoint's (`to`). Where the
/// run has fewer, the end of the window it came with is in front of them - the
/// zeros of a reset slot for a prompt that begins here.
#[allow(clippy::too_many_arguments)]
fn window_behind(
    e: &GpuExecutor,
    qkv: &CudaSlice<half::f16>,
    win: &mut CudaSlice<f32>,
    ext: &mut CudaSlice<f32>,
    r: &Run,
    at: usize,
    to: Option<(&mut CudaSlice<f32>, usize)>,
    (km1, ch): (usize, usize),
) -> Result<(), GpuModelError> {
    let (base, own) = (r.slot * km1 * ch, at.min(km1));
    let kept = km1 - own;
    if kept > 0 {
        e.copy_region(win, base + own * ch, ext, 0, kept * ch)?;
        e.q4x_hc_widen_h16(qkv, r.off * ch, ext, kept * ch, own * ch)?;
    }
    let (dst, dst_off) = to.unwrap_or((win, base));
    if kept > 0 {
        e.copy_region(ext, 0, dst, dst_off, km1 * ch)?;
    } else {
        e.q4x_hc_widen_h16(qkv, (r.off + at - km1) * ch, dst, dst_off, km1 * ch)?;
    }
    Ok(())
}
