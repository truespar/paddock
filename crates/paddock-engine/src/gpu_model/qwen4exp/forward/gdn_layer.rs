//! The Gated DeltaNet layer of a walk (`gdn_pass`): its input projections,
//! the conv and gates, the recurrent walk over the rows (`gdn_walk_rows`'s
//! spans on a single-sequence prefill) and the gated norm and output
//! projection. A decode tick's and a verify walk's side branch fork here too.

use super::*;

/// Gated DeltaNet mixer. Writes `d_mix` `[n, hidden]` and advances `state`.
#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::GdnW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    state: &mut CudaSlice<f32>,
    win: &mut CudaSlice<f32>,
    n: usize,
    phase: Phase,
    // slot this PREFILL belongs to; ignored in the decode arms, which carry a
    // slot per row in `sc.d_slots`
    slot: usize,
    // run table; non-empty only in `PrefillRuns`
    runs: &[Run],
    // a mixed walk's leading decode rows (see `walk_lead`); `runs` is then
    // just the prompt runs behind them
    lead: usize,
    fork_ok: bool,
    // the sequence position of the span's first row (`walk_row0`): a
    // continued sequence re-stages its conv window in front of the span
    row0: usize,
    // a decode tick or a verify walk on the band (gdn_band.rs): all between
    // the projections in one launch
    band: Option<gdn_band::Walk<'_>>,
    // a decode-exact verify walk's one-row staging and, when folding, the
    // layer's carries (see `spec::verify_gdn_rows`)
    vrows: Option<(&mut spec::VerifyRows, Option<spec::GdnCarry<'_>>)>,
    // in-walk prefix-cache checkpoints (Prefill): (row in the span, pool
    // index), where their blobs sit, and this layer's place among the GDN
    // layers
    cuts: &[(usize, u32)],
    mut sink: Option<&mut super::super::prefix::CkptSink<'_>>,
    gdn_ord: usize,
) -> Result<(), GpuModelError> {
    let (h, hv, kd, vd) = (c.hidden, c.gdn_v_heads, c.gdn_k_dim, c.gdn_v_dim);
    let qkv_rows = c.gdn_qkv_rows();
    let mine = hc::arrive(e, sc, stage, |sc, stage, rows| {
        Ok(stage.input_rows(e, &w.qkv, &mut sc.d_qkv, rows)?)
    })?;
    // Two independent chains hang off `d_bi` and only meet at the recurrence:
    //   MAIN:  qkv -> conv -> split_widen -> (dq,dk,dv)
    //   SIDE:  z;  ab -> delta_gate_ab     -> (g,beta)
    // Both are under-occupied on their own (the a||b plane is out=96, i.e. 96
    // blocks on a 148-SM die, measured 65 GB/s), so running them concurrently
    // costs nothing and hides one behind the other. Under graph capture the
    // fork/join record+wait pair lowers to plain DAG edges, which is how the
    // rival's decode graph reaches 17 streams and 30% overlap against our 1
    // stream and 13%.
    // One-launch z|qkv (2-segment plane, the rival's in_proj_qkvz shape).
    // Runs on the MAIN stream before any fork so both branches see the
    // results; per-segment output is the fused export's documented
    // bit-identity contract with the separate launches. Only where the
    // separate calls would take the bf16 route (the f16/tc5 election above
    // this width must keep its own class).
    let bf16_route = !(stage.f16_ok && n >= super::super::f16_min_batch() && n <= stage.f16_max);
    let fused_zq = n >= 2
        && bf16_route
        && !stage.inv
        && !stage.exact_band
        && super::super::fuse_gdn_zq_on()
        && match &w.zqkv {
            Some(f) => e.bf16_gemm_2seg(
                f,
                &sc.d_bi,
                &mut sc.d_zg,
                &mut sc.d_qkv,
                c.gdn_z_rows(),
                c.gdn_qkv_rows(),
                n,
            )?,
            None => false,
        };
    // ...or both off one stream of words, where a decode walk reads them so
    let fused_zq = fused_zq
        || band.is_some()
            && DensePlane::matmul_together(
                e,
                &mut [(&w.qkv, &mut sc.d_qkv), (&w.z, &mut sc.d_zg)],
                &sc.d_bi,
                n,
                stage,
            )?;
    // a row-exact walk forks only where both branches' planes run their
    // multi-row twins (a one-row fallback stages through `stage`)
    let twins = !stage.row_exact || (w.z.exact_twin(e) && w.qkv.exact_twin(e));
    // (the band's side branch is z alone)
    let mut forked = fork_ok
        && twins
        && super::super::gdn_fork_enabled()
        && !(band.is_some() && fused_zq)
        && e.side_fork().is_ok();
    // until the join no plane may stage rows one at a time (`DenseStage::forked`)
    stage.forked = forked;
    // a prompt walk's gate projection waits for the recurrence and runs beside
    // that instead: its walk holds a third of the die and waits on latency
    let late_z = forked
        && match phase {
            Phase::Prefill => gdn_in::inpass_route(e, c, n, false, stage.inv),
            Phase::PrefillRuns => gdn_runs::route(e, c, n, lead, vrows.is_some(), runs),
            _ => false,
        }
        && gdn_blk::route(e, c, stage.inv, true)
        && super::super::gdn_late_z();
    let bq = !forked && !fused_zq && bi_preq(e, sc, &[&w.z, &w.qkv], h, n, stage)?;
    if !forked {
        if !fused_zq {
            bi_matmul(
                e,
                &w.z,
                &sc.d_bi,
                bq.then_some(&sc.d_hcq),
                &mut sc.d_zg,
                n,
                stage,
            )?;
        }
        // This is the branch prefill actually takes (the fork is decode-side),
        // and the lap that follows covers the z matmul AND the ab matvec. Price
        // them apart: if z is skipped (fused_zq) this reads ~0 and the whole
        // lap is the ab pair.
        pm_lap(e, "gdn-z");
        // one plane, one launch: rows [0,h) are alpha and [h,2h) beta, which is
        // delta_gate_ab's own layout
        if band.is_none() {
            // [in=2560, out=96] is 96 blocks on a 148-SM die under the
            // one-block-per-row matvec; split-K refills the wave.
            let sp = sk_split();
            let done = inv::ab(e, w, sc, stage, h, 2 * hv, n)?
                || n == 1
                    && sp >= 2
                    && e.matvec_f32_sk(
                        &w.ab.buf,
                        h,
                        2 * hv,
                        &sc.d_bi,
                        &mut sc.d_ab,
                        &mut sc.d_skp,
                        &mut sc.d_skc,
                        sp,
                    )?;
            if !done && stage.row_exact {
                // a verify walk: the tick's sub-16-row kernel, row for row
                e.matvec_f32_rows_exact(&w.ab.buf, 0, h, 2 * hv, &sc.d_bi, &mut sc.d_ab, n)?;
            } else if !done {
                e.matvec_f32_raw(&w.ab.buf, h, 2 * hv, &sc.d_bi, &mut sc.d_ab, n)?;
            }
        }
    } else {
        if !fused_zq && !late_z {
            bi_matmul(e, &w.z, &sc.d_bi, None, &mut sc.d_zg, n, stage)?;
        }
        if band.is_none() {
            // [in=2560, out=96] is 96 blocks on a 148-SM die under the
            // one-block-per-row matvec; split-K refills the wave.
            //
            // NOTE (2026-09-16): this is the FORKED branch, which prefill does
            // not take - `forked` is decode-side. A fused ab+gate election
            // (`matvec_ab_gate`, bit-identical) was tried here and measured
            // nothing because it never ran. Elect it on the branch above if it
            // is ever worth it; at 1024 rows the ab matvec is 0.094 ms a layer
            // (47% of the bus), so it is not.
            let sp = sk_split();
            let done = inv::ab(e, w, sc, stage, h, 2 * hv, n)?
                || n == 1
                    && sp >= 2
                    && e.matvec_f32_sk(
                        &w.ab.buf,
                        h,
                        2 * hv,
                        &sc.d_bi,
                        &mut sc.d_ab,
                        &mut sc.d_skp,
                        &mut sc.d_skc,
                        sp,
                    )?;
            if !done && stage.row_exact {
                // a verify walk: the tick's sub-16-row kernel, row for row
                e.matvec_f32_rows_exact(&w.ab.buf, 0, h, 2 * hv, &sc.d_bi, &mut sc.d_ab, n)?;
            } else if !done {
                e.matvec_f32_raw(&w.ab.buf, h, 2 * hv, &sc.d_bi, &mut sc.d_ab, n)?;
            }
        }
        // g = ssm_a * softplus(a + dt_bias), beta = sigmoid(b) - depends only
        // on d_ab, so it belongs on this branch, not after the join. (A prompt
        // walk's operand pass computes them itself, and the band's launch on
        // a decode walk.)
        if !stage.inv && band.is_none() {
            e.delta_gate_ab(
                &sc.d_ab,
                &w.ssm_a.buf,
                &w.dt_bias.buf,
                &mut sc.d_g,
                &mut sc.d_beta,
                n,
                hv,
            )?;
        }
        e.side_end()?;
    }
    // Without this the qkv matmul's lap swallowed the z + ab work too, and
    // "gdn-proj" read as one 1.109 ms kernel when it is three things. Measured
    // a layer at 1024 rows: z 0.408, ab 0.094, qkv 0.653.
    pm_lap(e, "gdn-ab");
    if mine.is_some() {
        bi_rest(e, &w.qkv, &sc.d_bi, &mut sc.d_qkv, n, mine.as_ref(), stage)?;
    } else if !fused_zq {
        bi_matmul(
            e,
            &w.qkv,
            &sc.d_bi,
            bq.then_some(&sc.d_hcq),
            &mut sc.d_qkv,
            n,
            stage,
        )?;
    }
    if forked && stage.inv {
        // a prompt walk's operand pass reads both branches
        e.side_join()?;
        (forked, stage.forked) = (false, false);
    }
    if let Some(b) = band {
        if forked {
            e.side_join()?;
            stage.forked = false;
        }
        pm_lap(e, "gdn-proj");
        b.run(e, c, w, sc, (&*state, &*win), n)?;
        pm_lap(e, "gdn-recur");
        gdn_norm_out(e, sc, &w.norm.buf, &w.out, false, n, hv, vd, c.eps, stage)?;
        pm_lap(e, "gdn-out");
        return Ok(());
    }
    let mut split_done = false;
    // slot 1060 wrote the operands and the walk's records (gdn_in.rs)
    let mut inpass = false;
    // the runs walk's GDN on slots 1077 / 1078 (gdn_runs.rs)
    let mut runs_in = false;
    pm_lap(e, "gdn-proj");
    match phase {
        Phase::Prefill => {
            inpass = gdn_in::inpass_route(e, c, n, forked, stage.inv);
            let sk = sink.as_deref_mut();
            split_done =
                gdn_in::prefill_inputs(e, c, w, sc, win, n, slot, row0, inpass, cuts, sk, gdn_ord)?;
            inpass &= split_done;
        }
        Phase::PrefillRuns => {
            // A mixed walk's decode rows: the decode tick's per-slot conv step
            // over rows [0, lead) - the UNFUSED entry, so the split+widen below
            // runs once over every row of the walk.
            if lead > 0 {
                let Scratch {
                    d_qkv,
                    d_conv,
                    d_slots,
                    ..
                } = sc;
                e.conv_step_slots(
                    win,
                    d_qkv,
                    &w.conv.buf,
                    d_conv,
                    d_slots,
                    lead,
                    qkv_rows,
                    c.gdn_conv,
                )?;
            }
            // the prompt runs on the single-sequence lane a run where the
            // pack has it (gdn_runs.rs), else the older per-run chain
            let sk = sink.as_deref_mut();
            runs_in = gdn_runs::route(e, c, n, lead, vrows.is_some(), runs)
                && gdn_runs::inputs(e, c, w, sc, win, n, runs, cuts, sk, gdn_ord)?;
            if runs_in {
                (split_done, inpass) = (true, true);
            } else if cuts.is_empty() {
                gdn_runs::conv_legacy(e, c, w, sc, win, runs)?;
            } else {
                return Err(GpuModelError::Unsupported(
                    "qwen4exp: in-walk cuts in a runs walk off slots 1077 / 1078".into(),
                ));
            }
        }
        // conv_step shifts the window itself
        Phase::Decode => e.conv_step(
            win,
            &sc.d_qkv,
            &w.conv.buf,
            &mut sc.d_conv,
            qkv_rows,
            c.gdn_conv,
        )?,
        // same contract, one window per slot. slot 563 folds the q/k/v
        // split+widen below into this kernel's epilogue (the conv row's only
        // consumer), retiring a launch on every GDN layer's critical branch.
        Phase::DecodeBatch => {
            let Scratch {
                d_qkv,
                d_conv,
                d_dq,
                d_dk,
                d_dv,
                d_slots,
                ..
            } = sc;
            // the fused conv+split widens with the interleave map; the tiled
            // lane takes the unfused conv and its own split below
            if w.tiled_heads
                || !e.conv_step_slots_split(
                    win,
                    d_qkv,
                    &w.conv.buf,
                    d_dq,
                    d_dk,
                    d_dv,
                    d_slots,
                    n,
                    qkv_rows,
                    c.gdn_conv,
                    (c.gdn_k_heads, hv, kd, vd),
                )?
            {
                e.conv_step_slots(
                    win,
                    d_qkv,
                    &w.conv.buf,
                    d_conv,
                    d_slots,
                    n,
                    qkv_rows,
                    c.gdn_conv,
                )?;
            } else {
                split_done = true;
            }
        }
    }
    if !split_done {
        if w.tiled_heads {
            if !e.has_q4x_gdn_split_widen_tiled() {
                return Err(GpuModelError::Unsupported(
                    "kernel pack has no q4x_gdn_split_widen_tiled (slot 540) - rebuild packs/cuda"
                        .into(),
                ));
            }
            e.q4x_gdn_split_widen_tiled(
                &sc.d_conv,
                &mut sc.d_dq,
                &mut sc.d_dk,
                &mut sc.d_dv,
                n,
                c.gdn_k_heads,
                hv,
                kd,
                vd,
            )?;
        } else {
            e.q4x_gdn_split_widen(
                &sc.d_conv,
                &mut sc.d_dq,
                &mut sc.d_dk,
                &mut sc.d_dv,
                n,
                c.gdn_k_heads,
                hv,
                kd,
                vd,
            )?;
        }
    }
    pm_lap(e, "gdn-conv");
    // Join before the recurrence: it is the first consumer of both branches.
    if forked {
        e.side_join()?;
        stage.forked = false;
    } else if !inpass {
        // g = ssm_a * softplus(a + dt_bias) with ssm_a = -exp(A_log) folded at
        // load; beta = sigmoid(b). The same expressions as reference::gdn_gates.
        e.delta_gate_ab(
            &sc.d_ab,
            &w.ssm_a.buf,
            &w.dt_bias.buf,
            &mut sc.d_g,
            &mut sc.d_beta,
            n,
            hv,
        )?;
    }
    // the block walk's coefficients, ahead of the walk itself: what runs beside
    // it is issued behind it, or its few long blocks would wait for that
    let runs_blk = matches!(phase, Phase::PrefillRuns) && runs_in;
    if (matches!(phase, Phase::Prefill) || runs_blk) && gdn_blk::route(e, c, stage.inv, inpass) {
        gdn_blk::coef(e, sc, state, if runs_blk { runs } else { &[] }, n, hv)?;
    }
    if late_z {
        e.side_behind()?;
    }
    let mut gn_done = false;
    if let (Phase::PrefillRuns, Some((vr, carry))) = (phase, vrows) {
        spec::verify_gdn_rows(e, c, w, sc, state, vr, carry, runs)?;
        gn_done = true;
    } else if matches!(phase, Phase::PrefillRuns) {
        // A mixed walk's decode rows: one token per slot against its carried
        // state, the decode tick's recurrence entry over rows [0, lead). The
        // gated norm stays unfused (below) - it covers every row of the walk.
        if lead > 0 {
            let Scratch {
                d_dq,
                d_dk,
                d_dv,
                d_g,
                d_beta,
                d_slots,
                d_dattn,
                ..
            } = sc;
            e.gated_delta_recurrent_slots(
                d_dq, d_dk, d_dv, d_g, d_beta, d_slots, state, d_dattn, lead, hv, kd,
            )?;
        }
        if runs_in {
            let sk = sink.as_deref_mut();
            let blk = gdn_blk::route(e, c, stage.inv, true);
            gdn_runs::walk(e, sc, state, runs, hv, kd, cuts, sk, gdn_ord, blk)?;
        } else {
            gdn_runs::recur_legacy(e, sc, state, runs, n, hv, kd)?;
        }
    } else if matches!(phase, Phase::DecodeBatch) {
        // one token per SLOT, each against its own carried state. slot 564
        // folds the gated norm below into this kernel's epilogue: the norm's
        // row is a block's head output, so its reduction is block-local.
        let Scratch {
            d_dq,
            d_dk,
            d_dv,
            d_g,
            d_beta,
            d_slots,
            d_dattn,
            d_zg,
            d_core,
            ..
        } = sc;
        gn_done = e.gated_delta_recurrent_slots_gn(
            d_dq,
            d_dk,
            d_dv,
            d_g,
            d_beta,
            d_slots,
            state,
            d_core,
            d_zg,
            &w.norm.buf,
            None,
            c.eps,
            n,
            hv,
            kd,
        )?;
        if !gn_done {
            e.gated_delta_recurrent_slots(
                d_dq, d_dk, d_dv, d_g, d_beta, d_slots, state, d_dattn, n, hv, kd,
            )?;
        }
    } else {
        // prefill walks `n` tokens of one sequence sequentially; decode is the
        // n == 1 case of that. Same kernel either way, taken at this slot's
        // region of the [slots, heads, D, D] state - at slot 0 that offset is
        // zero, so the single-sequence lane's numerics do not move.
        // The PRE-NORMED, P-split walk (slot 596) where the pack has it: the
        // shipped walk holds a whole state column per thread (255 registers,
        // 2 blocks an SM, 12.57% occupancy on ncu) and runs two shared trees
        // a token. Prefill widths only - the decode tick is n == 1, where the
        // split has nothing to spread and the legacy order is kept.
        // SEGMENT-TILED walk (slot 604) for a 128-wide head: a thread carries
        // 32 state floats instead of slot 596's 8, a head is 4 blocks at 4 an
        // SM, and the gates and norms are one float4 a (token, head) from its
        // pre-pass (bench/gdn_prefill_gb10_bench.cu, 1024 tokens: 2.76 -> 1.11
        // ms a layer). Same class as slot 596 (the dots re-associate), and
        // still a sequential token loop, so the checkpoint spans stay exact.
        // (a batch-invariant prompt walk takes it at one row too: a lone
        // token's prompt then walks as it does packed)
        let seg = (n > 1 || stage.inv)
            && kd == 128
            && vd == kd
            && super::super::gdn_seg_enabled()
            && e.has_gated_delta_recurrent_seg();
        if seg || (n > 1 && e.has_gated_delta_recurrent_pn() && super::super::gdn_pn_enabled()) {
            let st_off = slot * hv * kd * kd;
            let blk = gdn_blk::route(e, c, stage.inv, inpass);
            let ck = sink
                .as_mut()
                .filter(|_| matches!(phase, Phase::Prefill) && !cuts.is_empty());
            match ck {
                None => gdn_walk_rows(e, sc, state, st_off, 0, n, (hv, kd, vd), seg, inpass, blk)?,
                Some(sk) => {
                    // in-walk checkpoints: stop at each cut row, copy the slot's
                    // state into the checkpoint, go on - both walks are
                    // sequential token loops, so the rows land as one call's
                    let mut from = 0;
                    for &(rc, idx) in cuts {
                        gdn_walk_rows(
                            e,
                            sc,
                            state,
                            st_off,
                            from,
                            rc - from,
                            (hv, kd, vd),
                            seg,
                            inpass,
                            blk,
                        )?;
                        let (dst, len) = (sk.state_off(idx, gdn_ord), sk.st_elems);
                        e.copy_region(&*state, st_words(st_off), &mut *sk.pool, dst, len)?;
                        from = rc;
                    }
                    if from < n {
                        gdn_walk_rows(
                            e,
                            sc,
                            state,
                            st_off,
                            from,
                            n - from,
                            (hv, kd, vd),
                            seg,
                            inpass,
                            blk,
                        )?;
                    }
                }
            }
        } else {
            e.gated_delta_recurrent_at(
                &sc.d_dq,
                &sc.d_dk,
                &sc.d_dv,
                &sc.d_g,
                &sc.d_beta,
                state,
                slot * hv * kd * kd,
                &mut sc.d_dattn,
                n,
                hv,
                kd,
            )?;
        }
    }
    if !gn_done {
        pm_lap(e, "gdn-recur");
    }
    if late_z {
        stage.forked = true;
        e.side_arm();
        bi_matmul(e, &w.z, &sc.d_bi, None, &mut sc.d_zg, n, stage)?;
        e.side_end()?;
        e.side_join()?;
        stage.forked = false;
    }
    // the gated norm lands as the out projection's rows (bi_q.rs)
    gdn_norm_out(
        e,
        sc,
        &w.norm.buf,
        &w.out,
        !gn_done,
        n,
        hv,
        vd,
        c.eps,
        stage,
    )?;
    pm_lap(e, "gdn-out");
    Ok(())
}

/// One span of a single-sequence GDN prefill walk, rows `from..from + len`:
/// the block walk when `blk` (gdn_blk.rs), slot 604's segment-tiled walk when
/// `seg`, slot 596's P-split walk otherwise. The last two are sequential token
/// loops and the first works in pages, where spans meet: they compose exactly.
#[allow(clippy::too_many_arguments)]
fn gdn_walk_rows(
    e: &GpuExecutor,
    sc: &mut Scratch,
    state: &mut CudaSlice<f32>,
    st_off: usize,
    from: usize,
    len: usize,
    (hv, kd, vd): (usize, usize, usize),
    seg: bool,
    // slot 1060 wrote the walk's records into `d_dnrn` (gdn_in.rs)
    gp_ready: bool,
    blk: bool,
) -> Result<(), GpuModelError> {
    if blk {
        gdn_blk::walk_rows(e, sc, state, st_off, from, len, hv)?;
    } else if gp_ready {
        e.gated_delta_recurrent_seg_gp_rows(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_dnrn,
            state,
            st_off,
            &mut sc.d_dattn,
            from,
            len,
            hv,
            kd,
        )?;
    } else if seg {
        e.gated_delta_recurrent_seg_rows(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_g,
            &sc.d_beta,
            state,
            st_off,
            &mut sc.d_dattn,
            &mut sc.d_dnrn,
            from,
            len,
            hv,
            kd,
        )?;
    } else {
        e.gated_delta_recurrent_pn_rows(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_g,
            &sc.d_beta,
            state,
            st_off,
            &mut sc.d_dattn,
            &mut sc.d_dnrn,
            from,
            len,
            hv,
            kd,
            vd,
        )?;
    }
    Ok(())
}
