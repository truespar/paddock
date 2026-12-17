//! The walk's MoE layer: the router (and the shared expert's scalar gate),
//! the routed experts on whichever seat class the layer loaded, the shared
//! expert, and their gated sum into `d_mix`.

use super::*;
use crate::gpu::{BandExperts, MOE_BAND_ROWS};

/// Where the logits of the shared expert's gate lie, one a row.
#[derive(Clone, Copy, Debug)]
pub(super) enum GateAt {
    /// in a plane of their own, `d_shgate`
    Own,
    /// in the router's rows in `d_logits`: the first one's place, and from row
    /// to row
    Router { first: usize, stride: usize },
}

/// The routed `experts` of a decode walk's `n` rows into `d_mix`, in launches
/// of up to [`MOE_BAND_ROWS`] rows that read an expert once for all of them
/// ([`GpuExecutor::moe_band`]); `false` where no launch takes them. With
/// `leave` the rows' picks stay apart in `d_moe_part` ([`mix_sums`]). A row's
/// bits are the same in any walk.
fn band_rows(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    experts: BandExperts<'_>,
    sc: &mut Scratch,
    n: usize,
    leave: bool,
) -> Result<bool, GpuModelError> {
    let Some(room) = sc.moe_band.as_mut() else {
        return Ok(false);
    };
    let (h, k) = (c.hidden, c.n_active);
    for t0 in (0..n).step_by(MOE_BAND_ROWS) {
        let m = (n - t0).min(MOE_BAND_ROWS);
        e.moe_band(
            experts,
            &sc.d_idx,
            &sc.d_topw,
            &sc.d_bi,
            &mut sc.d_act,
            &mut sc.d_moe_part,
            room,
            (t0, m),
        )?;
        if !leave {
            e.moe_slot_combine_init_at(&sc.d_moe_part, &mut sc.d_mix, t0, h, k, m)?;
        }
    }
    Ok(true)
}

/// 512-expert top-10 NVFP4 MoE + the bf16 sigmoid-gated shared expert, their
/// sum in `d_mix`. Where the caller takes it in parts (`leave`: [`mix_sums`])
/// and the experts ran in the launch that leaves them, the sum is not taken:
/// then it says where the gate's logits are.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::MoeW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    fork_ok: bool,
    // DECODE PHASE, not decode WIDTH. The c16 decomposition (2026-08-30)
    // convicted the n<=32 bound: serve PREFILL CHUNKS of <=32 rows leaked
    // into the fold (513-row alignment trap) and the sh 2seg - the lone
    // RFOLD+SH leg ran -6.8% vs base while both arms win at decode widths.
    decode: bool,
    // the mix behind the layer sums its parts
    leave: bool,
    // sorted-expert scratch for a Q8_0 seat above token-batch widths (the MTP
    // head seeding a prompt, a Q8_0 GGUF's trunk); None on other seats
    mut wide: Option<&mut Q8Wide>,
) -> Result<Option<GateAt>, GpuModelError> {
    let (h, k, sff) = (c.hidden, c.n_active, c.shared_ff);
    // Router: softmax over all experts, top-k, renormalized over the picks -
    // which is exactly moe_topk_batch's local softmax over the selected logits
    // (the global denominator cancels). Bias is zero for this family.
    // one launch covers the router AND the shared expert's scalar gate (row
    // n_expert). At batch 1 the topk reads logits[0..n_expert] in place; above
    // it the two are row-segment reads of the same residency, because a fused
    // output is only contiguous per projection at one row.
    let fused_router = n == 1 && !stage.inv;
    // the router, the top-k and the shared expert are done, the gate in the
    // router's rows
    let fronted = front(e, c, w, sc, stage, n)?;
    // row stride of the logits plane: the low-M GEMM arm below writes the
    // PADDED width, every other arm the folded ne+1. `router_folded` says the
    // plane carries the shared-expert gate as row n_expert (every batch arm
    // here does; the plain 512-row arm does not).
    let mut router_rs = c.n_expert + 1;
    let mut router_folded = false;
    // the routing front ran in the verify arm below: Some(whether it laid out
    // the grouped gate|up's columns)
    let mut routed = None;
    if let Some(stride) = fronted {
        (router_rs, router_folded) = (stride, true);
    } else if fused_router {
        {
            // TGV lane (slot 547) on the bf16 router twin, fed by the
            // d_bi mirror (already fresh at n==1 - zero extra launches).
            // block-per-row gemv first: TGV's 64-row tiles grid only 9 CTAs
            // for a 513-row router (0.49 TB/s), and the gemv reads d_bi in
            // f32 directly, so it needs no bf16 mirror either.
            let gemv_done = match &w.router16 {
                Some(r16) if super::super::router_gemv_on() => {
                    e.bf16_gemv_bytes(r16, &sc.d_bi, &mut sc.d_logits, h, c.n_expert + 1)?
                }
                _ => false,
            };
            let tgv_done = gemv_done;
            let sp = sk_split();
            let done = tgv_done
                || (sp >= 2
                    && e.matvec_f32_sk(
                        &w.router.buf,
                        h,
                        c.n_expert + 1,
                        &sc.d_bi,
                        &mut sc.d_logits,
                        &mut sc.d_skp,
                        &mut sc.d_skc,
                        sp,
                    )?);
            if !done {
                e.matvec_f32_raw(
                    &w.router.buf,
                    h,
                    c.n_expert + 1,
                    &sc.d_bi,
                    &mut sc.d_logits,
                    1,
                )?;
            }
        }
    } else if super::super::router_fold_on() && decode && n <= 32 {
        // one launch covers router AND the shared gate row, exactly like the
        // n==1 arm: logits land [n, ne+1]; the strided topk/gated-add below
        // read the same values in the same order (bit-identical picks).
        //
        // DECODE-BAND only (n <= 32). The first board with this unbounded
        // regressed every batched cell 3-24%, p50 +15% across the ladder:
        // a PREFILL WAVE also routes here (n up to 512), and the folded
        // 513-row plane fails the matvec launcher's `out_dim & 7` gate that
        // sends the 512-row router to the tile kernel at batch >= 16 - the
        // wave's router fell from the tile arm to the scalar BT walk. The
        // example bench never runs the wave path, which is why b8/b32 legs
        // measured clean ([[prefill-path-decides-prefix-reuse]] again).
        e.matvec_f32_rows(
            &w.router.buf,
            0,
            h,
            c.n_expert + 1,
            &sc.d_bi,
            &mut sc.d_logits,
            n,
        )?;
        router_folded = true;
    } else if super::inv::f32_rows(
        e,
        &w.router.buf,
        h,
        c.n_expert,
        &sc.d_bi,
        &mut sc.d_logits,
        stage,
        n,
    )? {
        // a prompt walk: the router in one association at every walk width
    } else if stage.row_exact {
        // A verify walk: the router's logits are the decode tick's bit for
        // bit only on the batch matvec's sub-16-row kernel. From 16 rows its
        // tile kernel sums K in another order, and a near-tie top-k then picks
        // other experts - measured: every row of a 16-row verify off the
        // tick by up to 0.17 in the logits, 14 rows exact.
        //
        // The routing front runs this walk, the top-k below and the grouped
        // gate|up's columns as one launch: each boundary was a drain and a
        // dependent's start on every layer's critical branch. (The experts'
        // one launch lays out columns of its own.)
        let cols = matches!(w.seats, ExpertSeats::Nvf4 { .. })
            && sc.moe_band.is_none()
            && n >= GU_GROUP_MIN_ROWS
            && super::super::gu_group_on(e);
        routed = route_front(e, c, w, sc, n, cols)?;
        if routed.is_none() {
            e.matvec_f32_rows_exact(
                &w.router.buf,
                0,
                h,
                c.n_expert,
                &sc.d_bi,
                &mut sc.d_logits,
                n,
            )?;
        }
    } else {
        e.matvec_f32_rows(
            &w.router.buf,
            0,
            h,
            c.n_expert,
            &sc.d_bi,
            &mut sc.d_logits,
            n,
        )?;
    }
    // The router projection on its own: [h -> ne] at prefill width. Split out
    // because "pre-route" bills whatever preceded it, and the fork block below
    // is DECODE-ONLY (fork_ok gates on the phase; a verify walk is the one
    // exception, forward.rs `moe_fork_ok`), so at prefill that window is not
    // the shared expert it looks like.
    pm_lap(e, "router");
    let folded_wide = !fused_router && router_folded;
    // The shared expert's gate asks for a launch of its own where the router's
    // plane does not hold it.
    let own_gate = !fused_router && !folded_wide;
    // Where the mix sums the layer's parts, the shared expert goes ahead of the
    // routed ones on the walk's own stream: their launch then ends the layer,
    // and the mix, which waits for no second stream, is up as it does.
    let ahead = leave || fronted.is_some();
    // The shared expert reads `d_bi` and never touches the routed chain - the
    // two only meet at the gated add below. The routed chain is ~64 us/layer
    // (topk + gu_swiglu + down_acc) and the shared chain ~30 us, so running
    // the shared expert on the side stream hides it entirely.
    //
    // A row-exact walk does so only where the shared expert's planes run their
    // multi-row twins (`DensePlane::exact_twin`). A checkpoint may hold them in
    // MXFP8 beside bf16 hyper-connections, which `fork_ok` goes by.
    let twins = !stage.row_exact
        || [&w.sh_gate, &w.sh_up, &w.sh_down]
            .iter()
            .all(|p| p.exact_twin(e));
    let moe_forked =
        fork_ok && !ahead && twins && super::super::gdn_fork_enabled() && e.side_fork().is_ok();
    // until the join no plane may stage rows one at a time (`DenseStage::forked`)
    stage.forked = moe_forked;
    // whether the gate's logits are there, in either place, and whether in
    // `d_shgate`, the one place the plain gated add reads them
    let mut gated = !own_gate;
    let mut shgate = false;
    if moe_forked {
        // shared expert: swiglu, then a per-token sigmoid scalar gate.
        // gate|up ride one 2-segment launch when the fused plane is loaded
        // (per-segment bit-identity is the export's contract).
        // slot 546 (PADDOCK_Q38FN_SH2): at n=1 the gate|up pair + swiglu run
        // as one dual-plane GEMV writing silu(g)*u into d_shg directly.
        let sh2 = n == 1
            && !stage.inv
            && !stage.exact_band
            && super::super::sh2_on()
            // planes the band reads their NVFP4 images of take `matmul`
            && !w.sh_gate.reads_image(stage, n)
            && match (
                super::super::plane_bytes(&w.sh_gate),
                super::super::plane_bytes(&w.sh_up),
            ) {
                (Some(wg), Some(wu)) => {
                    e.bf16_gemv2_swiglu(&wg.bytes, &wu.bytes, &sc.d_bi, &mut sc.d_shg, h, sff, n)?
                }
                _ => false,
            };
        let sh_fused = !sh2
            && n >= 2
            && decode
            && !stage.exact_band
            && match &w.sh_gu {
                Some(f) => {
                    e.bf16_gemm_2seg(f, &sc.d_bi, &mut sc.d_shg, &mut sc.d_shu, sff, sff, n)?
                }
                None => false,
            };
        if !sh2 && !sh_fused {
            let pair = &mut [(&w.sh_gate, &mut sc.d_shg), (&w.sh_up, &mut sc.d_shu)];
            if !DensePlane::matmul_together(e, pair, &sc.d_bi, n, stage)? {
                w.sh_gate.matmul(e, &sc.d_bi, &mut sc.d_shg, n, stage)?;
                w.sh_up.matmul(e, &sc.d_bi, &mut sc.d_shu, n, stage)?;
            }
        }
        if !sh2 {
            e.swiglu(&mut sc.d_shg, &sc.d_shu, n * sff)?;
        }
        w.sh_down.matmul(e, &sc.d_shg, &mut sc.d_shd, n, stage)?;
        // its scalar gate too, where the router did not fold it (a verify
        // walk, an unfolded batch) and the board is GB10, where that was
        // measured: one more latency-bound launch the routed chain no longer
        // waits behind. Another board runs it on the walk's stream, below
        if !gated && e.compute_capability() == (12, 1) {
            shared_gate(e, c, w, sc, n)?;
            (gated, shgate) = (true, true);
        }
        e.side_end()?;
    }
    // The routed pair's laps used to open at whatever lapped last, so the
    // router and the shared-expert side billed as "x-quant" - 1.07 ms a layer
    // for two streaming kernels that move 17 MB. Split here.
    pm_lap(e, "pre-route");
    if fronted.is_none()
        && routed.is_none()
        && !(folded_wide
            && e.moe_topk_batch_s(
                &sc.d_logits,
                &sc.d_zero_bias,
                c.n_expert,
                router_rs,
                k,
                &mut sc.d_idx,
                &mut sc.d_topw,
                n,
            )?)
    {
        e.moe_topk_batch(
            &sc.d_logits,
            &sc.d_zero_bias,
            c.n_expert,
            k,
            &mut sc.d_idx,
            &mut sc.d_topw,
            n,
        )?;
    }
    pm_lap(e, "route");
    let fused = false;
    // the routed experts' sum is the mix's behind the layer
    let mut left = false;
    // the Q8_0 pair left its partials in f16 for the fused tail below
    let mut tail16 = false;
    // the block input's int8 rows once for the shared expert and the routed
    // pair (bi_q.rs)
    let bq = !moe_forked && bi_preq(e, sc, &[&w.sh_gate, &w.sh_up], h, n, stage)?;
    if ahead && fronted.is_none() {
        shared_rows(e, c, w, sc, stage, n, decode, bq)?;
        if !gated {
            shared_gate(e, c, w, sc, n)?;
            shgate = true;
        }
    }
    match &w.seats {
        ExpertSeats::Nvf4 {
            gate,
            up,
            down,
            cal,
        } => {
            // W4A4 PREFILL arm (slot 631 + 408): the checkpoint quantizes the
            // routed experts at `input_activations` 4-bit, and the GEMV below
            // serves them W4A16 off f32 - GEMV cost for precision the export
            // was never quantized at. The bs pair is BM=32 token columns, so
            // it is the PREFILL geometry by construction: at decode routing a
            // 32-wide block is ~7.5% live (measured for the _st arm), which is
            // why the width gate is here and the decode tick keeps the GEMV
            // until the BM=8 tiled twin exists.
            // `nvf4_moe_down_bs` lands per-(token, slot) partials at
            // part[(tok*np + slot)*embd], so a wave needs wave * (k+1) * hidden
            // floats. `d_moe_part` is a DECODE-BAND buffer (64 rows x the
            // z-split's halved slots) and a 128-token prefill overruns it 4x -
            // measured as CUDA_ERROR_ILLEGAL_ADDRESS on the first serve where
            // this arm actually ran - so the pair has its own plane, sized for
            // a whole walk up to NVF4_BS_MAX_ROWS tokens.
            //
            // A wider walk runs the pair in SUB-WAVES of the plane's width
            // (`moe_align_at` & co. read one token range, land its partials
            // local, fold them into that range's residual rows). It used to
            // fall to the W4A16 GEMV instead, which re-reads every expert per
            // token: a 4096-row prefill walk spent 395 ms a MoE layer there
            // against 3.6 ms at 264 rows on the pair (GB10, the MX export),
            // and a 16K-token prompt took 85 s. Every op of the pair is per
            // token (the nvfp4 quantize, each output row's K loop, the fold),
            // so a sub-wave's rows are bit-identical to a full-width wave's.
            //
            // And only where the checkpoint declares W4A4: a ModelOpt W4A4
            // export ships every expert's `input_scale` (`cal`), a W4A16 one
            // (Flash-Next's MTP experts) ships none, and its activations stay
            // f32 on the GEMV at every width - 4-bit activations are a
            // precision class the weights were never calibrated against.
            //
            // Nor on a verify walk of up to VERIFY_BAND_ROWS rows: its rows
            // must carry the decode tick's logits, which the pair's W4A4
            // rows do not, and the grouped gate|up below reads each expert
            // once a round there as the pair does (on GB10, over 256 picks at
            // most: 32 rows of Qwen4's 8, 25 of Flash-Next's 10; past those,
            // and on another board, each pick by itself).
            let wave_max = sc.d_nvf4_part.len() / ((k + 1) * h);
            // (a batch-invariant prompt walk takes the declared W4A4 pair
            // at every width: the GEMV below is another activation class)
            let bs = cal.is_some()
                && !(stage.row_exact && n <= VERIFY_BAND_ROWS)
                && (n >= super::super::nvf4_bs_min_rows() || stage.inv)
                && e.has_nvf4_moe_gu_swiglu_bs()
                && e.has_nvf4_moe_bs()
                && c.hidden.is_multiple_of(32)
                && c.moe_ff.is_multiple_of(16)
                && wave_max >= super::super::nvf4_bs_min_rows();
            if bs {
                // the checkpoint's activation calibration (its static
                // `input_scale`s, see `Nvf4MoeCal`). Block scales alone only
                // on a pack without slot 1084, or under
                // `PADDOCK_Q4X_NVF4_NO_CAL` (an A/B)
                let cal = cal.as_deref().filter(|_| {
                    e.has_nvf4_moe_gu_swiglu_bs_gs()
                        && paddock_models::dev_var_os!("PADDOCK_Q4X_NVF4_NO_CAL").is_none()
                });
                match cal {
                    Some(cal) => {
                        e.quantize_nvf4_gs(
                            &sc.d_bi,
                            &mut sc.d_xq4,
                            &mut sc.d_xs4,
                            n * h,
                            cal.gs_in,
                        )?;
                    }
                    None => e.quantize_nvf4(&sc.d_bi, &mut sc.d_xq4, &mut sc.d_xs4, n * h)?,
                }
                let mut t0 = 0usize;
                while t0 < n {
                    let m = (n - t0).min(wave_max);
                    let nb = grp_align_blocks(m * k, c.n_expert, 32);
                    e.moe_align_at(
                        &sc.d_idx,
                        t0,
                        &mut sc.d_srow32,
                        &mut sc.d_sslot32,
                        &mut sc.d_bexp32,
                        m,
                        k,
                        c.n_expert,
                        nb,
                    )?;
                    match cal {
                        Some(cal) => e.nvf4_moe_gu_swiglu_bs_gs(
                            gate,
                            up,
                            (&cal.gate_s2, &cal.up_s2, &cal.gs_mid),
                            &sc.d_srow32,
                            &sc.d_bexp32,
                            (&sc.d_xq4, &sc.d_xs4),
                            (&mut sc.d_nfq, &mut sc.d_nfs),
                            nb,
                            t0,
                        )?,
                        None => e.nvf4_moe_gu_swiglu_bs(
                            gate,
                            up,
                            &sc.d_srow32,
                            &sc.d_bexp32,
                            &sc.d_xq4,
                            &sc.d_xs4,
                            &mut sc.d_nfq,
                            &mut sc.d_nfs,
                            nb,
                            t0,
                        )?,
                    }
                    match cal {
                        Some(cal) => e.nvf4_moe_down_bs_cal_at(
                            down,
                            &cal.down_s2,
                            (&sc.d_srow32, &sc.d_sslot32, &sc.d_bexp32),
                            &sc.d_topw,
                            (&sc.d_nfq, &sc.d_nfs),
                            &mut sc.d_nvf4_part,
                            (k, k + 1, 0),
                            nb,
                            t0,
                        )?,
                        None => e.nvf4_moe_down_bs_at(
                            down,
                            &sc.d_srow32,
                            &sc.d_sslot32,
                            &sc.d_bexp32,
                            Some(&sc.d_topw),
                            &sc.d_nfq,
                            &sc.d_nfs,
                            &mut sc.d_nvf4_part,
                            k,
                            k + 1,
                            0,
                            nb,
                            t0,
                        )?,
                    }
                    // the INIT twin: residual = sum. The plain
                    // `moe_slot_combine` ACCUMULATES, so using it here added
                    // every layer's MoE on top of the previous layer's stale
                    // d_mix - coherent-looking text that drifts from the GEMV
                    // arm on every prompt. The GEMV path beside this one has
                    // always used _init.
                    e.moe_slot_combine_init_at(&sc.d_nvf4_part, &mut sc.d_mix, t0, h, k + 1, m)?;
                    t0 += m;
                }
            } else if band_rows(e, c, BandExperts::Nvf4([gate, up, down]), sc, n, leave)? {
                // in d_mix, or left in parts. The GEMV pair below reads an
                // expert's down once a pick, and waits for a block's words
                // before the first of its products.
                left = leave;
            } else {
                // from 3 rows enough picks share an expert that walking its
                // slots in one column wins; at 2 the column launch costs more
                // than it saves (GB10). The same bits either way. Off the
                // columns the routing front laid out, where it did.
                let grouped = n >= GU_GROUP_MIN_ROWS
                    && super::super::gu_group_on(e)
                    && if routed == Some(true) {
                        e.q4x_moe_gu_swiglu_grp_cols(
                            gate,
                            up,
                            &sc.d_bi,
                            &mut sc.d_act,
                            &mut sc.d_gu_cols,
                            k,
                            n,
                        )?
                    } else {
                        e.q4x_moe_gu_swiglu_grp(
                            gate,
                            up,
                            &sc.d_idx,
                            &sc.d_bi,
                            &mut sc.d_act,
                            &mut sc.d_gu_cols,
                            k,
                            n,
                        )?
                    };
                if !grouped {
                    e.q4x_moe_gu_swiglu(gate, up, &sc.d_idx, &sc.d_bi, &mut sc.d_act, k, n)?;
                }
                // z-split + deterministic combine (ncu: warp-per-row is CTA-starved;
                // ascending-z init-fold == the serial walk's exact order)
                let zs = n <= 64;
                if zs {
                    e.nvf4_moe_down_acc(
                        down,
                        &sc.d_idx,
                        &sc.d_topw,
                        &sc.d_act,
                        &mut sc.d_mix,
                        Some(&mut sc.d_moe_part),
                        k,
                        n,
                        false,
                    )?;
                    e.moe_slot_combine_init(&sc.d_moe_part, &mut sc.d_mix, h, k.div_ceil(2), n)?;
                } else {
                    e.nvf4_moe_down_acc(
                        down,
                        &sc.d_idx,
                        &sc.d_topw,
                        &sc.d_act,
                        &mut sc.d_mix,
                        None,
                        k,
                        n,
                        false,
                    )?;
                }
            }
        }
        ExpertSeats::Kq {
            gate,
            up,
            down,
            cache,
        } => kq_moe_routed(e, c, gate, up, down, cache.as_deref(), sc, n, stage.inv)?,
        ExpertSeats::Q8 { gate, up, down } => {
            // the gated add below takes the f16 tail when it is the plain
            // (prefill) arm: the decode arms read the gate elsewhere
            let tail = !fused && !fused_router && !folded_wide;
            tail16 = q8_moe_routed(
                e,
                c,
                gate,
                up,
                down,
                sc,
                n,
                wide.as_deref_mut(),
                stage.row_exact,
                stage.inv,
                tail,
                bq,
            )?;
        }
        ExpertSeats::F8g { gate, up, down } => {
            // the tick's row, a verify walk's and a batch's in one class,
            // however many: prompt walks take the sorted tiles, and so does a
            // longer pass of the MTP head. (The launch reads a row in f16; the
            // tiles round it to e4m3 by 128, the checkpoint's scheme)
            let experts = BandExperts::F8g([gate, up, down]);
            let band = !stage.inv && (n <= MOE_BAND_ROWS || decode || stage.row_exact);
            if band && band_rows(e, c, experts, sc, n, leave)? {
                left = leave;
            } else {
                f8g_moe_routed(e, c, gate, up, down, sc, n, wide.as_deref_mut())?
            }
        }
    }
    if moe_forked {
        e.side_join()?;
        stage.forked = false;
    } else if !ahead {
        shared_rows(e, c, w, sc, stage, n, decode, bq)?;
    }
    if left {
        return Ok(Some(if own_gate {
            GateAt::Own
        } else {
            GateAt::Router {
                first: c.n_expert,
                stride: router_rs,
            }
        }));
    }
    if fused {
        // the shared row rides the fused combine_norm's gather instead
    } else if fused_router {
        e.q4x_add_gated_row_at(&mut sc.d_mix, &sc.d_shd, &sc.d_logits, c.n_expert, n, h)?;
    } else if folded_wide
        && e.q4x_add_gated_row_s(
            &mut sc.d_mix,
            &sc.d_shd,
            &sc.d_logits,
            c.n_expert,
            router_rs,
            n,
            h,
        )?
    {
        // gate came out of the folded router plane; nothing else to launch
    } else {
        // (the router's plane may hold the logits and the strided add above
        // have declined them)
        if !shgate {
            shared_gate(e, c, w, sc, n)?;
        }
        match wide.as_deref().filter(|_| tail16) {
            // the routed pair left f16 partials: one pass folds them and adds
            // the gated shared row (slot 1074)
            Some(wd) => e.moe_slot_combine_gated_h16(
                &wd.part,
                &sc.d_shd,
                &sc.d_shgate,
                1,
                &mut sc.d_mix,
                h,
                k,
                n,
            )?,
            None => e.q4x_add_gated_row(&mut sc.d_mix, &sc.d_shd, &sc.d_shgate, n, h)?,
        }
    }
    Ok(None)
}

/// Widest verify walk the routed experts serve on the GEMV band rather than the
/// W4A4 pair: a depth-1 round over 16 live slots. The pair is faster there, but
/// its rows are not the tick's (GB10, greedy requests at 16 live, tok/s a
/// stream: 20.1 on the pair, 17.6 here). The service keeps the rounds it
/// lengthens on its own (copy drafts) inside it too (`spec_exact_rows`).
pub(super) const VERIFY_BAND_ROWS: usize = 32;

/// The shared expert over the block input's `n` rows into `d_shd` on the
/// walk's own stream; `bq`: the layer has its input's mmq rows for it.
#[allow(clippy::too_many_arguments)]
fn shared_rows(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::MoeW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    decode: bool,
    bq: bool,
) -> Result<(), GpuModelError> {
    let (h, sff) = (c.hidden, c.shared_ff);
    // the forked twin's arms, same fallback.
    // slot 546 (PADDOCK_Q38FN_SH2): at n=1 the gate|up pair + swiglu run
    // as one dual-plane GEMV writing silu(g)*u into d_shg directly.
    let sh2 = n == 1
        && !stage.inv
        && !stage.exact_band
        && super::super::sh2_on()
        && !w.sh_gate.reads_image(stage, n)
        && match (
            super::super::plane_bytes(&w.sh_gate),
            super::super::plane_bytes(&w.sh_up),
        ) {
            (Some(wg), Some(wu)) => {
                e.bf16_gemv2_swiglu(&wg.bytes, &wu.bytes, &sc.d_bi, &mut sc.d_shg, h, sff, n)?
            }
            _ => false,
        };
    let sh_fused = !sh2
        && n >= 2
        && decode
        && !stage.exact_band
        && match &w.sh_gu {
            Some(f) => e.bf16_gemm_2seg(f, &sc.d_bi, &mut sc.d_shg, &mut sc.d_shu, sff, sff, n)?,
            None => false,
        };
    if !sh2 && !sh_fused {
        let q = bq.then_some(&sc.d_hcq);
        let pair = &mut [(&w.sh_gate, &mut sc.d_shg), (&w.sh_up, &mut sc.d_shu)];
        if q.is_some() || !DensePlane::matmul_together(e, pair, &sc.d_bi, n, stage)? {
            bi_matmul(e, &w.sh_gate, &sc.d_bi, q, &mut sc.d_shg, n, stage)?;
            bi_matmul(e, &w.sh_up, &sc.d_bi, q, &mut sc.d_shu, n, stage)?;
        }
    }
    if sh2 {
        w.sh_down.matmul(e, &sc.d_shg, &mut sc.d_shd, n, stage)?;
    } else {
        super::bi_q::swiglu_down(e, sc, &w.sh_down, n, sff, stage)?;
    }
    Ok(())
}

/// The fewest rows a verify walk's routed gate|up walks expert-grouped.
const GU_GROUP_MIN_ROWS: usize = 3;

/// What goes ahead of the routed experts on a walk that streams its dense
/// planes, the router among them (`MoeW::router_b8`): its rows, the shared
/// gate's with them, in the launch of the shared expert's gate and up; then
/// the top-k and the rest of the shared expert. By themselves the two leave the
/// memory all but idle, and that launch has both for a quarter more bytes.
/// `Some`: the logits' stride a row. `None`: not such a walk, nothing ran.
fn front(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::MoeW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
) -> Result<Option<usize>, GpuModelError> {
    use crate::gpu::StreamPlane;
    let takes = |r: &&crate::gpu::B8Plane| {
        stage.band_rows(n) && sc.d_logits.len() >= n * r.out_dim && e.has_moe_topk_batch_s()
    };
    let Some(router) = w.router_b8.as_ref().filter(takes) else {
        return Ok(None);
    };
    let stride = router.out_dim;
    let lead = StreamPlane::whole(router.words(), &mut sc.d_logits);
    let pair = &mut [(&w.sh_gate, &mut sc.d_shg), (&w.sh_up, &mut sc.d_shu)];
    if !DensePlane::matmul_behind(e, Some(lead), pair, &sc.d_bi, n, stage)? {
        return Ok(None);
    }
    e.moe_topk_batch_s(
        &sc.d_logits,
        &sc.d_zero_bias,
        c.n_expert,
        stride,
        c.n_active,
        &mut sc.d_idx,
        &mut sc.d_topw,
        n,
    )?;
    super::bi_q::swiglu_down(e, sc, &w.sh_down, n, c.shared_ff, stage)?;
    Ok(Some(stride))
}

/// A verify walk's routing front ([`GpuExecutor::q4x_route_front`], slot
/// 1179) in place of the router's rows-exact walk and `moe_topk_batch`, and
/// with `cols` the grouped gate|up's columns too. `None` where it did not run
/// (not elected, no slot, a shape it declines): the caller runs those
/// launches. Otherwise whether it laid the columns out - not where the
/// launcher declines them for the shape (more than 256 picks), and the
/// grouped gate|up then lays them out itself.
fn route_front(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::MoeW,
    sc: &mut Scratch,
    n: usize,
    cols: bool,
) -> Result<Option<bool>, GpuModelError> {
    use super::super::RouteFront;
    let arm = super::super::route_front_arm();
    let takes = e.q4x_route_front_takes(c.n_expert, c.n_active);
    if !takes || !super::super::route_front_on(e, arm) {
        return Ok(None);
    }
    let plane = match (&w.router_b16, arm) {
        (Some(b16), RouteFront::Auto | RouteFront::Bf16) => crate::gpu::RouterPlane::Bf16(b16),
        _ => crate::gpu::RouterPlane::F32(&w.router.buf),
    };
    let shape = (c.hidden, c.n_expert, c.n_active, n);
    let mut go = |with_cols: bool| {
        e.q4x_route_front(
            plane,
            &sc.d_bi,
            &mut sc.d_logits,
            &sc.d_zero_bias,
            shape,
            &mut sc.d_idx,
            &mut sc.d_topw,
            with_cols.then_some(&mut sc.d_gu_cols),
            &mut sc.d_route_tk,
        )
    };
    // past the columns' law the front is asked once, without them
    if cols && e.q4x_route_front_cols(c.n_active, n) && go(true)? {
        return Ok(Some(true));
    }
    Ok(go(false)?.then_some(false))
}

/// The shared expert's scalar gate on its own: the router plane's row
/// `n_expert` over the block input, one value a row into `d_shgate`.
fn shared_gate(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::MoeW,
    sc: &mut Scratch,
    n: usize,
) -> Result<(), GpuModelError> {
    e.matvec_f32_rows(
        &w.router.buf,
        c.n_expert,
        c.hidden,
        1,
        &sc.d_bi,
        &mut sc.d_shgate,
        n,
    )?;
    Ok(())
}
