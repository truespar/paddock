//! The hyper-connection passes of a walk: the combine that folds a block's
//! output into the 4-stream state (fused with the next mix's norm where it
//! can be), and the mix that reduces the state to the next block's input.
//! The state is f32, or f16 on a prompt walk (`Scratch::h16`, see
//! [`hs`] / [`hs_mut`]); the passes take whichever plane the walk keeps.

use super::*;
use crate::gpu::{HcPlane, HcPlaneMut};

/// `PADDOCK_Q4X_HC_F32` keeps every walk's hc state in f32 (A/B).
pub(super) fn hc_h16_enabled() -> bool {
    paddock_models::dev_var_os!("PADDOCK_Q4X_HC_F32").is_none()
}

/// The walk's hyper-connection state plane, read.
pub(super) fn hs<'a>(
    d_h: &'a CudaSlice<f32>,
    d_h16: &'a Option<CudaSlice<half::f16>>,
    h16: bool,
) -> HcPlane<'a> {
    match d_h16.as_ref().filter(|_| h16) {
        Some(p) => HcPlane::F16(p),
        None => HcPlane::F32(d_h),
    }
}

/// The walk's hyper-connection state plane, written.
pub(super) fn hs_mut<'a>(
    d_h: &'a mut CudaSlice<f32>,
    d_h16: &'a mut Option<CudaSlice<half::f16>>,
    h16: bool,
) -> HcPlaneMut<'a> {
    match d_h16.as_mut().filter(|_| h16) {
        Some(p) => HcPlaneMut::F16(p),
        None => HcPlaneMut::F32(d_h),
    }
}

/// Apply the combine against whichever place the mix left its inject, FUSING
/// the grouped norm that consumes the result when there is one - which is
/// every combine except the one whose output a PLE layer modifies before the
/// next mix reads it. Returns whether `d_xn` now holds that mix's normalized
/// state.
#[allow(clippy::too_many_arguments)]
pub(super) fn combine(
    e: &GpuExecutor,
    sc: &mut Scratch,
    inj: Inj,
    next_norm: Option<&DeviceTensor>,
    // the down plane that reads the normalized state next (None where nothing
    // may take mmq rows): when it takes the pre-quantized pipe rung the norm
    // pass emits them too (slot 602), and the second flag says it did
    next_down: Option<&DensePlane>,
    // the mix that reads the state next and its `d_hcaux` index: when its
    // inject and up + mix both rebuild the state from h (slots 607 / 608) and
    // the down takes the rows above, no state is stored at all (slot 606) and
    // the third return names the aux plane the 1/rms went to
    next_rn: Option<(&HcW, usize)>,
    n: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
    stage: &mut DenseStage,
) -> Result<(bool, bool, Option<(usize, bool)>), GpuModelError> {
    let preq = next_norm.is_some()
        && next_down.is_some_and(|p| p.takes_preq_mmq(e, n, stage))
        && sc.d_hcq.len() >= super::super::hc_preq_bytes(hc * hidden, n);
    // REBUILD (slots 606 - 608): with the down on the pre-quantized rows, the
    // next mix's inject and up + mix are the state's only readers; when both
    // rebuild it from h the combine stores none - a [rows][hc*hidden] write a
    // call (bench/combine_rn_gb10_bench.cu, 1024 rows: the chain 1223 -> 1022
    // us, every output byte-identical)
    // ...and when the pack folds the next mix's inject into this pass (slot
    // 609), the second field says the logits are already in `d_inj`
    let rn = next_rn
        .filter(|(w, idx)| {
            preq && *idx < sc.d_hcaux.len() && hc_takes_rn(e, w, n, hc, hidden, stage)
        })
        .map(|(w, idx)| {
            let fold = hc_inj_fold_ok(e, w, n, hc, hidden, sc.d_injp.len());
            (idx, fold)
        });
    // xn's bf16 MIRROR: this kernel is the only writer of d_xn on the decode
    // path, so mirroring at the store retires the per-consumer cast (the hc
    // down plane's TGV arm cast a [n, 10240] plane every layer). Any path
    // below that does not mirror invalidates, since d_xn is one buffer.
    // d_h, d_mix, d_m/d_inj and d_xn are disjoint fields, so the borrows below
    // are all simultaneous without any shuffling.
    match (inj, next_norm) {
        (Inj::InM(off), Some(nw)) => {
            if let (Some((idx, true)), Some((w, _))) = (rn, next_rn) {
                let wi = w.inject.as_ref().expect("a folded inject has its weight");
                e.q4x_combine_norm_q8mmq_nsi(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    Some((&sc.d_m, off)),
                    &nw.buf,
                    &mut sc.d_hcaux[idx],
                    hc * hidden,
                    &mut sc.d_hcq,
                    &wi.buf,
                    &mut sc.d_injp,
                    &mut sc.d_inj,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else if let Some((idx, _)) = rn {
                e.q4x_combine_norm_q8mmq_ns(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_m,
                    off,
                    &nw.buf,
                    &mut sc.d_hcaux[idx],
                    hc * hidden,
                    &mut sc.d_hcq,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else if preq {
                e.q4x_combine_norm_q8mmq(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_m,
                    off,
                    &nw.buf,
                    &mut sc.d_xn,
                    &mut sc.d_hcq,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else {
                e.q4x_combine_norm(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_m,
                    off,
                    &nw.buf,
                    &mut sc.d_xn,
                    None,
                    n,
                    hc,
                    hidden,
                    eps,
                )?;
            }
            Ok((true, preq, rn))
        }
        (Inj::Separate, Some(nw)) => {
            if let (Some((idx, true)), Some((w, _))) = (rn, next_rn) {
                // this combine's logits are read from d_inj before the fold
                // writes the next mix's there (one buffer, stream order)
                let wi = w.inject.as_ref().expect("a folded inject has its weight");
                e.q4x_combine_norm_q8mmq_nsi(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    None,
                    &nw.buf,
                    &mut sc.d_hcaux[idx],
                    hc * hidden,
                    &mut sc.d_hcq,
                    &wi.buf,
                    &mut sc.d_injp,
                    &mut sc.d_inj,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else if let Some((idx, _)) = rn {
                e.q4x_combine_norm_q8mmq_ns(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_inj,
                    0,
                    &nw.buf,
                    &mut sc.d_hcaux[idx],
                    hc * hidden,
                    &mut sc.d_hcq,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else if preq {
                e.q4x_combine_norm_q8mmq(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_inj,
                    0,
                    &nw.buf,
                    &mut sc.d_xn,
                    &mut sc.d_hcq,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else {
                e.q4x_combine_norm(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_inj,
                    0,
                    &nw.buf,
                    &mut sc.d_xn,
                    None,
                    n,
                    hc,
                    hidden,
                    eps,
                )?;
            }
            Ok((true, preq, rn))
        }
        (Inj::InM(off), None) => {
            e.q4x_hc_combine_at(
                hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                &sc.d_mix,
                &sc.d_m,
                off,
                n,
                hc,
                hidden,
            )?;
            Ok((false, false, None))
        }
        (Inj::Separate, None) => {
            e.q4x_hc_combine(
                hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                &sc.d_mix,
                &sc.d_inj,
                n,
                hc,
                hidden,
            )?;
            Ok((false, false, None))
        }
    }
}

/// Triage dump of the inject logits, wherever the fold put them.
#[allow(clippy::too_many_arguments)]
pub(super) fn dump_inj(
    e: &GpuExecutor,
    dump: &Dump,
    li: usize,
    tag: &str,
    sc: &Scratch,
    inj: Inj,
    n: usize,
    hc: usize,
) -> Result<(), GpuModelError> {
    match inj {
        Inj::InM(off) => {
            let v = e.to_host_len(&sc.d_m, off + n * hc)?;
            dump.put_host(li, tag, &v[off..off + n * hc])
        }
        Inj::Separate => dump.put(e, li, tag, &sc.d_inj, n * hc),
    }
}

/// One hyper-connection mix: grouped (1+w) norm -> low-rank down -> scale+silu
/// -> up -> gated reduce, plus the raw inject logits. Leaves `d_bi` = block
/// input and `d_inj` = inject logits.
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_mix_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &HcW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    pre_normed: bool,
    // the preceding combine also left this pass's down plane its mmq rows in
    // `d_hcq` (slot 602) - consumed here, never kept
    preq: bool,
    // ...and stored no normalized state (slot 606): the inject and the up +
    // mix rebuild it from h off `d_hcaux[rn.0]` (slots 607 / 608) - or, with
    // rn.1, the combine already folded the inject into `d_inj` (slot 609)
    rn: Option<(usize, bool)>,
) -> Result<Inj, GpuModelError> {
    let (h, hc, lr) = (c.hidden, c.hc_count, c.hc_lowrank);
    // `pre_normed`: the preceding combine already produced this mix's
    // normalized state as part of its own single pass (slot 517).
    if !pre_normed {
        // mirror at the store across the whole low-M band, not just n==1:
        // the HC island reads xn as bf16, and an UNMIRRORED write here
        // would leave mir_xn aimed at this same buffer with stale bytes.
        e.q4x_group_norm_1p_hc(
            hs(&sc.d_h, &sc.d_h16, sc.h16),
            &w.norm.buf,
            &mut sc.d_xn,
            None,
            n,
            hc,
            h,
            c.eps,
        )?;
    }
    pm_lap(e, "hc-norm");
    let mut silu_done = false;
    let inj = if w.inject_rows > 0 && n == 1 && !stage.inv && !stage.exact_band {
        // One launch for both projections: the inject logits come out as the
        // tail of the low-rank output and are read there, so folding the
        // launch does not cost a copy back. The scale+silu that follows is
        // folded into the same launch's epilogue over the low-rank rows -
        // the inject tail must pass through untouched, hence `lr`.
        silu_done = {
            let done =
                w.down
                    .matmul_silu(e, &sc.d_xn, &mut sc.d_m, None, 1, lr, 1.0 / hc as f32)?;
            // record only when the silu path actually wrote the mirror
            done
        };
        if !silu_done {
            w.down.matmul(e, &sc.d_xn, &mut sc.d_m, 1, stage)?;
        }
        pm_lap(e, "hc-down");
        Inj::InM(lr)
    } else if w.inject_rows > 0 {
        // One launch for both segments (the batch-1 arm above already fuses
        // them; above batch 1 the inject tail is not contiguous, so this uses
        // the segmented store instead of two row-range calls). Measured at
        // c32: 2.02 + 2.00 launches/layer and 0.944 + 0.801 ms/step went to
        // one launch - the hc chain was half our whole dense launch count.
        // An exact walk has one of its own, with the low-rank rows' scale +
        // silu in the epilogue: each row the two calls' and the silu's bits
        // (slot 1175).
        if stage.exact_rows(n) && super::super::hc_down_2seg_exact_on() {
            silu_done = w.down.matmul_rows_exact_2seg(
                e,
                lr,
                hc,
                &sc.d_xn,
                &mut sc.d_m,
                &mut sc.d_inj,
                n,
                Some(1.0 / hc as f32),
            )?;
        }
        if !silu_done
            && (stage.exact_band
                || stage.inv
                || !w
                    .down
                    .matmul_2seg(e, lr, hc, &sc.d_xn, &mut sc.d_m, &mut sc.d_inj, n)?)
        {
            w.down
                .matmul_rows(e, 0, lr, &sc.d_xn, &mut sc.d_m, n, stage)?;
            w.down
                .matmul_rows(e, lr, hc, &sc.d_xn, &mut sc.d_inj, n, stage)?;
        }
        pm_lap(e, "hc-down");
        Inj::Separate
    } else {
        let taken = preq
            && w.down
                .matmul_preq_mmq(e, &sc.d_hcq, &mut sc.d_m, n, stage)?;
        debug_assert!(
            taken || !preq,
            "a combine emitted mmq rows the hc down did not take"
        );
        // the int8 decode class reads the inject rows in the down plane's
        // launch (slot 1081) - they share its input, and as an f32 matvec of
        // 4 rows they were a second ~10 us launch a mix
        let mut inj_done = false;
        if !taken {
            if rn.is_some() {
                return Err(GpuModelError::Unsupported(
                    "hc down declined the mmq rows of a combine that stored no normalized state"
                        .into(),
                ));
            }
            if let Some(wq) = w.inject_q8.as_ref() {
                inj_done = super::super::q8_int8_sk_pair(
                    e,
                    &w.down,
                    wq,
                    &sc.d_xn,
                    &mut sc.d_m,
                    &mut sc.d_inj,
                    n,
                    stage,
                )?;
            }
            if !inj_done {
                w.down.matmul(e, &sc.d_xn, &mut sc.d_m, n, stage)?;
            }
        }
        pm_lap(e, "hc-down");
        let wi = w.inject.as_ref().expect("unfolded block hc carries inject");
        match rn {
            _ if inj_done => {}
            Some((_, true)) => {} // the combine folded it (slot 609)
            Some((idx, false)) => e.q4x_hc_inject_rn(
                &wi.buf,
                hs(&sc.d_h, &sc.d_h16, sc.h16),
                &sc.d_hcaux[idx],
                &mut sc.d_inj,
                h,
                hc,
                hc,
                n,
            )?,
            None => e.matvec_f32_raw(&wi.buf, hc * h, hc, &sc.d_xn, &mut sc.d_inj, n)?,
        }
        pm_lap(e, "hc-inj");
        Inj::Separate
    };
    if !silu_done {
        e.q4x_scale_silu(&mut sc.d_m, n * lr, 1.0 / hc as f32)?;
    }
    // FUSED mix tail: the up GEMM emits the mixed output straight from its
    // epilogue, so the [rows][hc*hidden] gate plane is never materialised and
    // the separate q4x_hc_mix launch disappears. Bit-exact vs the two-launch
    // path (verified at batch 16/32/64); 1.03 -> 0.79 ms/step at c32 and -96
    // launches. The permute that makes it possible is done once at load.
    // DECODE-BAND only (n <= 32): the fused-epilogue kernel is bf16-only, and
    // at wave widths it was CAPTURING the up plane away from its tc5 twin --
    // 22 ms of the c8 prefill burst ran a 144 us bf16 tile where the f16 lane
    // does the same rows in ~20 us. Above the band the plain matmul below
    // takes the Dual election and the separate q4x_hc_mix launch is noise.
    let fused = rn.is_none()
        && !stage.inv
        && !stage.exact_band
        && match (
            &w.up_hcmix,
            (2..=super::super::DECODE_BAND_ROWS).contains(&n),
        ) {
            (Some(wp), true) => {
                e.bf16_hcmix_gemm(wp, &sc.d_m, &sc.d_xn, &mut sc.d_bi, lr, h, hc, n)?
            }
            _ => false,
        };
    if !fused {
        let upmix = n == 1
            && !stage.inv
            && !stage.exact_band
            && super::super::fuse_upmix_on()
            && match super::super::plane_bytes(&w.up) {
                Some(wp) => {
                    e.bf16_gemv_up_hcmix(wp, &sc.d_m, &sc.d_xn, &mut sc.d_bi, None, h, hc)?
                }
                None => false,
            };
        // prefill widths: the up GEMM with the gated mix in its epilogue (slot
        // 605) - the [rows][hc*hidden] gate plane never lands, byte-identical
        // to the two launches below (bench/hcup_mix_gb10_bench.cu, 1024 rows:
        // 613 -> 415 us a call)
        // only the launch below lands the block input's mmq rows
        stage.bi_q_ready = false;
        if let Some((idx, _)) = rn {
            // the rung the combine elected on (`hc_takes_rn`); declining now
            // would leave a state nobody stored
            // the block input's mmq rows land too, unless its quantize is off
            // (`PADDOCK_Q4X_NO_BI_Q_FUSE` keeps the separate pass, an A/B)
            let fuse = super::bi_q::bi_preq_enabled()
                && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_BI_Q_FUSE").is_none();
            let bq = fuse.then_some(&mut sc.d_hcq);
            if !w.up.matmul_hcmix_rn(
                e,
                &sc.d_m,
                hs(&sc.d_h, &sc.d_h16, sc.h16),
                &sc.d_hcaux[idx],
                &mut sc.d_bi,
                bq,
                n,
                hc,
                h,
                stage,
            )? {
                return Err(GpuModelError::Unsupported(
                    "hc up + mix declined the rebuild rung its combine elected".into(),
                ));
            }
        } else if !upmix
            && (stage.exact_band
                || !w
                    .up
                    .matmul_hcmix(e, &sc.d_m, &sc.d_xn, &mut sc.d_bi, n, hc, h, stage)?)
        {
            w.up.matmul(e, &sc.d_m, &mut sc.d_gate, n, stage)?;
            e.q4x_hc_mix(&sc.d_xn, &sc.d_gate, &mut sc.d_bi, None, n, hc, h)?;
        }
    }
    pm_lap(e, "hc-up");
    Ok(inj)
}

/// Where a mix pass left its inject logits: folded into the tail of the
/// low-rank output at an element offset, or in its own plane.
#[derive(Clone, Copy)]
pub(super) enum Inj {
    InM(usize),
    Separate,
}
