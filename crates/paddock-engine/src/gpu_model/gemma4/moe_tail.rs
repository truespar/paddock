//! The 26B-A4B hybrid-FFN tail (shared branch + routed experts + the combine
//! trailer), all lanes - moved out of batch.rs whole.

use cudarc::driver::CudaSlice;

use crate::gpu::{GpuError, GpuExecutor};

use super::{ExpertPlanes, planes};

/// 26B-A4B hybrid-FFN tail, all lanes (ref lines 291-344 of the pinned
/// b9895 gemma4 graph; design). On entry
/// the shared branch's down output sits in proj (pf_proj / proj) and x
/// (pf_x / x) still holds attn_out - this replaces the dense
/// `rmsnorm_add_scale(x, proj, ffn_post_norm, out_scale)` tail with:
///
///   s = post_ffw_norm_1(proj)
///   m = post_ffw_norm_2( moe( pre_ffw_norm_2(x) ) )
///   x = (x + ffn_post_norm(s + m)) * out_scale
///
/// MoE = router(one folded weighted rmsnorm -> f32 GEMV -> top-8 softmax,
/// which EQUALS the ref's softmax-all-128 -> top-8 -> renorm: the 6.1e-5
/// sum clamp is unreachable since the top-8 of a 128-way softmax hold
/// >= 1/16 of the mass) -> routed geglu experts -> down + weighted combine
/// > with the per-expert down scale pre-folded into the weights.
/// > Token-batched dp4a class for bring-up; the sorted/mma port is the perf
/// > follow-up. `pf` picks the lane's residual/proj pair.
#[allow(clippy::too_many_arguments)]
/// > Default-ON gate for the shared-vs-routed branch overlap fork
/// > (kill: PADDOCK_NO_MOE_FORK). A clear wide-batch throughput and ITL win,
/// > and greedy-identical - it only changes scheduling.
pub(super) fn g4_moe_fork() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_NO_MOE_FORK").is_none())
}

pub(super) fn g4_moe_tail(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    moe: &super::MoeWeights,
    ffn_post_norm: &CudaSlice<f32>,
    hp: &super::Hparams,
    out_scale: f32,
    r: usize,
    pf: bool,
) -> Result<(), GpuError> {
    let (k, ff) = (hp.n_expert_used, hp.ff_exp);
    // Fused head/router (depth cuts): one kernel norms x for both the
    // router (gamma) and the expert input (pre_ffw_norm_2, f32 + q8 forms),
    // and the topk folds the per-expert down scale - 13 moe nodes/layer -> 7.
    // PADDOCK_NO_MOE_FUSE pins the legacy chain for A/B.
    let fused =
        exec.has_moe_fusions() && paddock_models::dev_var_os!("PADDOCK_NO_MOE_FUSE").is_none();
    // K-split router (slot 486, g26a4b act): the tile matvec ran the decode
    // router shape at 0.34 waves / 15.8us; the K-split fills the die (~3us).
    // moe_part is dead between the previous tick's combine and this tick's
    // down half, so it serves as the partials scratch - no new allocation.
    // r < 16 keeps the PDL-cascade matvec route. OPT-IN
    // (PADDOCK_ROUTER_KS=1) because a serve A/B measured it NET NEGATIVE:
    // it costs TTFT (a prefill r=2048 re-reads the plane per 4-token tile x
    // 512) and buys no ITL at decode, so the 15.8us tile matvec is not the
    // critical-path cost a kernel census makes it look like. Kept as an arm
    // for a shaped retune (prefill keeps
    // the tile route; decode needs kernel-level proof first).
    let rks = r >= 16
        && exec.has_matvec_f32_ks()
        && paddock_models::dev_var_os!("PADDOCK_ROUTER_KS").is_some();
    // tail+combine fold (slot 491): arms that produce per-(token,slot)
    // partials skip the standalone combine - the tail sums part directly
    // (bitwise the combine_init -> moe_tail chain). Only valid when the
    // fused tail actually runs. PADDOCK_NO_TAIL_FOLD = A/B.
    let tail_fold = fused
        && exec.has_moe_tail_combine()
        && paddock_models::dev_var_os!("PADDOCK_NO_TAIL_FOLD").is_none();
    // hibatch lane elections (function scope: consumed at the router AND gu
    // sites). PADDOCK_HIBATCH_MIN_ROWS default 48; both lanes opt-in.
    let hb_min: usize = paddock_models::dev_var!("PADDOCK_HIBATCH_MIN_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48);
    // P1-2 per-128 activation-scale lane (PADDOCK_HIBATCH_XG=1): engages the
    // head_xg producer + mma2g consumer together (coherent per tick).
    let xg_lane = r >= hb_min
        && hp.n_embd.is_multiple_of(128)
        && exec.has_moe_head_xg()
        && exec.has_q8_moe_mma2g()
        && std::env::var("PADDOCK_HIBATCH_XG")
            .ok()
            .is_some_and(|v| v != "0");
    // P1-1 bf16-partials lane (PADDOCK_HIBATCH_PARTBF16, r>=thresh): runtime
    // coherence via part_is_bf16 - set only when the bf16 down twin ran, so
    // the tail can never misread the plane whatever arm produced it.
    let pbf16_env = r >= hb_min
        && tail_fold  // combine_init fallback reads f32 part - never mix
        && exec.has_q8_moe_down_pbf16()
        && exec.has_moe_tail_combine_bf16()
        && std::env::var("PADDOCK_HIBATCH_PARTBF16").ok().is_some_and(|v| v != "0");
    // dn64: per-64 Y-scale pair - the mma2g y64 producer
    // and fs64 down consumer flip together (fs encoding coherence within
    // the tick; fs_is_64 is set only when the y64 gu actually ran, so the
    // down site can never misread the fs stride). Requires the xg lane
    // (the producer is the per-128-X mma2g). The finer fq grid adds about a
    // percent, and passes the quality gates.
    let dn64_env = r >= hb_min
        && exec.has_q8_moe_mma2g_y64()
        && exec.has_q8_moe_down_fs64()
        && paddock_models::dev_var!("PADDOCK_HIBATCH_DN64")
            .ok()
            .is_some_and(|v| v != "0");
    let mut fs_is_64 = false;
    let mut part_is_bf16 = false;
    let mut part_combined = false;
    if fused {
        // slot 487 (g26a4b act): head + router GEMV + scaled top-k in one
        // launch - bit-identical to the three-node chain below (the
        // in-kernel logit walk is the tile matvec's exact summation order,
        // top-k/scale fold verbatim); rn never touches gmem.
        // PADDOCK_NO_HEADR restores the chain for A/B.
        // r >= 16 only: below that the chain's matvec is the b<16 kernel
        // (256-thread-strided sums) - a different summation order than the
        // fused warp walk, so r=1 identity is impossible by construction
        // (the 08-25 greedy gate caught exactly that; PPL saw +0.049 nats
        // on the r=1 reorder). At r >= 16 the chain runs the tile matvec,
        // whose per-token walk the fused kernel reproduces exactly.
        // OPT-IN (PADDOCK_HEADR=1): bitwise vs the chain at r>=16 (offline
        // probe, a4b_headr_probe) but FALSIFIED as a default on perf - the
        // per-token-block router phase re-reads the 1.4MB plane per token
        // (spec verify r=128: ~180MB/tick, serve spec arm -12%), and the
        // c32 arm showed no win outside boot-lottery noise. A shared-plane
        // router phase is the shape that could revive it.
        let headr = r >= 16
            && exec.has_moe_head_router()
            && paddock_models::dev_var_os!("PADDOCK_HEADR").is_some();
        let hb = r >= hb_min
            && exec.has_moe_head_router_hb()
            && paddock_models::dev_var_os!("PADDOCK_HIBATCH_LANE").is_some();
        if hb {
            let x = if pf { &sc.pf_x } else { &sc.x };
            exec.moe_head_router_hb(
                x,
                &moe.router_gamma,
                &moe.pre_norm2,
                &moe.router_w,
                &moe.down_scale,
                &mut sc.moe_out,
                &mut sc.moe_xq,
                &mut sc.moe_xs,
                &mut sc.moe_idx,
                &mut sc.moe_w,
                hp.n_embd,
                hp.n_expert,
                k,
                hp.eps,
                r,
            )?;
        } else if headr {
            let x = if pf { &sc.pf_x } else { &sc.x };
            exec.moe_head_router(
                x,
                &moe.router_gamma,
                &moe.pre_norm2,
                &moe.router_w,
                &moe.down_scale,
                &mut sc.moe_out,
                &mut sc.moe_xq,
                &mut sc.moe_xs,
                &mut sc.moe_idx,
                &mut sc.moe_w,
                hp.n_embd,
                hp.n_expert,
                k,
                hp.eps,
                r,
            )?;
        } else {
            {
                let x = if pf { &sc.pf_x } else { &sc.x };
                // P1-2 lane (path 1): per-128 activation-scale head twin. The gu
                // consumer flips with it (xg_lane checked at the gu site below) -
                // producer/consumer coherence within the tick.
                if xg_lane && exec.has_moe_head_xg() {
                    exec.moe_head_xg(
                        x,
                        &moe.router_gamma,
                        &moe.pre_norm2,
                        &mut sc.moe_xn,
                        &mut sc.moe_out,
                        &mut sc.moe_xq,
                        &mut sc.moe_xs,
                        hp.n_embd,
                        hp.eps,
                        r,
                    )?;
                } else {
                    exec.moe_head(
                        x,
                        &moe.router_gamma,
                        &moe.pre_norm2,
                        &mut sc.moe_xn,
                        &mut sc.moe_out,
                        &mut sc.moe_xq,
                        &mut sc.moe_xs,
                        hp.n_embd,
                        hp.eps,
                        r,
                    )?;
                }
            }
            // B3-1 cooperative router stage (PADDOCK_HIBATCH_RSTAGE=1, r>=thresh):
            // matvec + topk in one die-filling kernel; per-logit math verbatim
            // (bit-identical logits at the tile-matvec shape, r>=16 class).
            let rstage = r >= hb_min
                && exec.has_moe_router_stage()
                && paddock_models::dev_var!("PADDOCK_HIBATCH_RSTAGE")
                    .ok()
                    .is_some_and(|v| v != "0");
            if rstage {
                exec.moe_router_stage(
                    &moe.router_w,
                    &sc.moe_xn,
                    &mut sc.moe_logits,
                    &moe.down_scale,
                    &mut sc.moe_idx,
                    &mut sc.moe_w,
                    hp.n_embd,
                    hp.n_expert,
                    r,
                    k,
                )?;
            } else {
                if rks {
                    exec.matvec_f32_ks(
                        &moe.router_w,
                        &sc.moe_xn,
                        &mut sc.moe_part,
                        &mut sc.moe_logits,
                        r,
                    )?;
                } else {
                    exec.matvec_f32_batch(&moe.router_w, &sc.moe_xn, &mut sc.moe_logits, r)?;
                }
                exec.moe_topk_scaled(
                    &sc.moe_logits,
                    &moe.down_scale,
                    hp.n_expert,
                    k,
                    &mut sc.moe_idx,
                    &mut sc.moe_w,
                    r,
                )?;
            }
        }
    } else {
        // legacy chain (gamma = gate_inp_s/sqrt(d), folded at load)
        {
            let x = if pf { &sc.pf_x } else { &sc.x };
            exec.rmsnorm_batch(x, &moe.router_gamma, &mut sc.moe_xn, hp.n_embd, hp.eps, r)?;
        }
        exec.matvec_f32_batch(&moe.router_w, &sc.moe_xn, &mut sc.moe_logits, r)?;
        exec.moe_topk_batch(
            &sc.moe_logits,
            &sc.moe_zbias,
            hp.n_expert,
            k,
            &mut sc.moe_idx,
            &mut sc.moe_w,
            r,
        )?;
        exec.moe_scale_w(&mut sc.moe_w, &sc.moe_idx, &moe.down_scale, r * k)?;
        {
            let x = if pf { &sc.pf_x } else { &sc.x };
            exec.rmsnorm_batch(x, &moe.pre_norm2, &mut sc.moe_xn, hp.n_embd, hp.eps, r)?;
        }
        exec.quantize_q8(&sc.moe_xn, &mut sc.moe_xq, &mut sc.moe_xs, r * hp.n_embd)?;
    }
    //  diagnostic (PADDOCK_MOE_UNIQ=path): accumulate the real
    // uniq-experts-per-(tick,layer) histogram - the number that prices a
    // decode-band expert kernel's true weight bytes (uniform kbench cells
    // assume uniq = min(r*k, n_expert); real routing overlaps). Sits
    // before the arm branches so every route is measured. Launch-only
    // (~2us) so captured decode graphs bake it in and it keeps counting on
    // replays; the dump runs on a detached thread (g4_moe_uniq_arm).
    // P1-0 activation census dump (hibatch path 1):
    // env-gated raw capture. pn = this layer's pre-quantize MoE activations;
    // fq/fs = the previous layer-tick's GEGLU outputs (still resident in the
    // scratch - valid census data, avoids a second hook site). Capped at 12.
    if let Ok(dir) = std::env::var("PADDOCK_ACT_DUMP") {
        static PN_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        // only steady serving rows (boot warmup runs r=4 and would eat the cap)
        let i = if r >= 32 {
            PN_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        } else {
            usize::MAX
        };
        if i < 12 {
            let host: Vec<f32> = exec.stream.clone_dtoh(&sc.moe_out).expect("act dump pn");
            let m = (r * hp.n_embd).min(host.len());
            let bytes: Vec<u8> = host[..m].iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{dir}/pn_{i:03}.f32"), bytes);
            if i > 0 {
                let hq: Vec<i8> = exec.stream.clone_dtoh(&sc.moe_fq).expect("act dump fq");
                let hs: Vec<f32> = exec.stream.clone_dtoh(&sc.moe_fs).expect("act dump fs");
                let bq: Vec<u8> = hq.iter().map(|v| *v as u8).collect();
                let bs: Vec<u8> = hs.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(format!("{dir}/fq_{i:03}.i8"), bq);
                let _ = std::fs::write(format!("{dir}/fs_{i:03}.f32"), bs);
            }
        }
    }
    if sc.moe_uniq_dev != 0 {
        exec.moe_uniq_hist(&sc.moe_idx, r * k, hp.n_expert, sc.moe_uniq_dev)?;
    }
    // The expert planes' class picks the whole expert path: k-quant seats
    // take their own two-band routine (planes.rs), the Q8 trio the ladder
    // of arms below.
    match &moe.experts {
        ExpertPlanes::Kq { gate, up, down } => {
            planes::g4_moe_experts_kq(exec, sc, hp, gate, up, down, r)?;
        }
        ExpertPlanes::Q8 {
            gate: gate_exps,
            up: up_exps,
            down: down_exps,
        } => {
            // Sorted (moe_align) vs token-batched: sorted reads each touched
            // expert's weights once per pass; token-batched re-reads routed rows per
            // token (the qwen bring-up measured 0.18x llama at prefill on exactly
            // that). Boundary default = qwen's measured mma crossover (128 pairs);
            // PADDOCK_QMOE_SORTED_MIN retunes, PADDOCK_NO_SORTED_QMOE pins
            // token-batched for A/B. BM=64 (wider prefill block) engages on the
            // same fill heuristic as qwen (only pays when blocks populate).
            //
            // A spec VERIFY tick takes it from 16 pairs: its rows are one
            // sequence's consecutive tokens, whose experts overlap, so the
            // one-read-per-expert path pays where it would not for unrelated
            // decode rows (GB10, 26B-A4B + assistant at depth 3: single stream
            // 47.3-70.7 -> 52.9-76.9 tok/s;
            // four streams 124 -> 132; four undrafted streams on it measured
            // 84 -> 82, so plain decode keeps 128).
            let sorted_min: usize = std::env::var("PADDOCK_QMOE_SORTED_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if sc.moe_verify { 16 } else { 128 });
            let sorted = r * k >= sorted_min
                && exec.has_q8_moe_geglu_sorted()
                && paddock_models::dev_var_os!("PADDOCK_NO_SORTED_QMOE").is_none();
            // tcgen05 e4m3 expert lane (a4b-expert-tcgen05.md): the sorted layout at
            // BM=128 (a block is a tc5 Y tile) over the fused/K-padded f8 planes.
            // Engages only at prefill-scale pair counts - the 128-row blocks are
            // mostly PAD below that (the sorted-min=1 falsification, amplified).
            // PADDOCK_MOE_F8_MIN retunes; PADDOCK_NO_MOE_F8_RUN pins the s8 route.
            // The boundary was swept: 64 regresses badly (PAD overhead on
            // pure-decode 64-pair ticks vs dec2) and 512 wins every config, so
            // mixed ticks from ~512 pairs ride tc5 and pure decode keeps the dec2
            // pair.
            let f8_min: usize = paddock_models::dev_var!("PADDOCK_MOE_F8_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(512);
            // v2 ring-pair band routing: at
            // verify-scale pair counts the exact-class sorted v2 pair beats the
            // e4m3 f8s band outright (kbench uni:128 = 1024 pairs: v2 gu+dn 228.9us
            // vs f8s 418.5 + its quantize/gather interstitials), so ticks up to
            // PADDOCK_QMMA2_MAX pairs (default 2048; uni:256 priced the boundary)
            // stay on the sorted route. PADDOCK_NO_MOE_QMMA2 restores the f8s band
            // (one-env A/B, same switch as the pair itself).
            let qmma2_max: usize = paddock_models::dev_var!("PADDOCK_QMMA2_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                // 4096 (was 2048): kbench uni:512 = 4096 pairs has v2 at 315.2us vs
                // f8s 448.8 + interstitials; uni:1024 (8192) is a wash - and 8192 is
                // exactly the bm=64 election edge, so the bound stays below it.
                .unwrap_or(4096);
            let qmma2_route = exec.has_q8_moe_qmma2()
                && hp.n_embd.is_multiple_of(256)
                && ff % 64 == 0
                && paddock_models::dev_var_os!("PADDOCK_NO_MOE_QMMA2").is_none();
            let f8s = r * k >= f8_min
                && !(qmma2_route && r * k <= qmma2_max)
                && moe.gu_f8.is_some()
                && exec.has_f8bs_moe()
                && paddock_models::dev_var_os!("PADDOCK_NO_MOE_F8_RUN").is_none();
            // decode-band f8 shapes - OPT-IN (PADDOCK_MOE_F8D=1) until the serve
            // gates arbitrate. Profiling the f8_min=64 arm showed the M=128 gu
            // already beat dec2 at decode (55 vs 71us) and the chain lost on the
            // dn geometry (81us) + worst-case-srp interstitials (41us); this band
            // reruns the tc5 pipe at BM=32 with the Y-resident dn and PAD-aware
            // geglu. e4m3-expert numeric class (same as the >=512 default band).
            // PADDOCK_MOE_F8D_MIN sets the lower edge (default 8 = everything).
            let f8d_min: usize = paddock_models::dev_var!("PADDOCK_MOE_F8D_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8);
            let f8d = !f8s
                && r * k >= f8d_min
                && moe.gu_f8.is_some()
                && exec.has_f8d_moe()
                && paddock_models::dev_var_os!("PADDOCK_MOE_F8D").is_some()
                && paddock_models::dev_var_os!("PADDOCK_NO_MOE_F8_RUN").is_none();
            if f8s {
                let bm = 128usize;
                let mb = (r * k + hp.n_expert * (bm - 1)).div_ceil(bm);
                let srp = mb * bm;
                let ffp = ff.next_multiple_of(128);
                {
                    // pre2-normed f32 rows: the fused head lands them in moe_out
                    let pn = if fused { &sc.moe_out } else { &sc.moe_xn };
                    exec.quantize_e4m3(pn, &mut sc.moe_e4q, &mut sc.moe_e4s, r * hp.n_embd)?;
                }
                exec.moe_align_bm(
                    &sc.moe_idx,
                    &mut sc.moe_srow,
                    &mut sc.moe_sslot,
                    &mut sc.moe_bexp,
                    r,
                    k,
                    hp.n_expert,
                    bm,
                    mb,
                )?;
                exec.moe_gather_e4m3(
                    &sc.moe_e4q,
                    &sc.moe_e4s,
                    &sc.moe_srow,
                    &mut sc.moe_xg,
                    &mut sc.moe_sg,
                    hp.n_embd,
                    srp,
                )?;
                exec.f8bs_moe_gemm_gu(
                    moe.gu_f8.as_ref().expect("checked by f8s"),
                    &sc.moe_xg,
                    &sc.moe_sg,
                    &sc.moe_bexp,
                    &mut sc.moe_gu,
                    hp.n_embd,
                    2 * ff,
                    hp.n_expert,
                    srp,
                    mb,
                )?;
                // prefill dn hybrid (slots 489/490): at every measured width the
                // BM=128 tc5 down loses to the v2 BM=32 down (uni:1024 8192p: 424
                // vs 213us), so the f8s-gu f32 output is GEGLU-quantized to q8
                // STRAIGHT into bm32 rows (pair map) and the v2 down runs the
                // band. fq moves e4m3 -> q8 (finer); PPL_PREFIX=2048 + the serve
                // cells gate it. PADDOCK_NO_PF_HYBRID restores the tc5 down.
                let hybrid = exec.has_pf_dn_hybrid()
                    && exec.has_q8_moe_qmma2()
                    && ff % 64 == 0
                    && paddock_models::dev_var_os!("PADDOCK_NO_PF_HYBRID").is_none();
                if hybrid {
                    let mb32 = (r * k + hp.n_expert * 31).div_ceil(32);
                    exec.moe_align(
                        &sc.moe_idx,
                        &mut sc.moe_srow2,
                        &mut sc.moe_sslot2,
                        &mut sc.moe_bexp2,
                        r,
                        k,
                        hp.n_expert,
                        mb32,
                    )?;
                    exec.moe_pair_map(
                        &sc.moe_srow2,
                        &sc.moe_sslot2,
                        &mut sc.moe_pairmap,
                        k,
                        mb32 * 32,
                    )?;
                    exec.quantize_q8_geglu_remap(
                        &sc.moe_gu,
                        &sc.moe_srow,
                        &sc.moe_sslot,
                        &sc.moe_pairmap,
                        &mut sc.moe_fq,
                        &mut sc.moe_fs,
                        ff,
                        k,
                        srp,
                        0,
                    )?;
                    // DBG bisect: =1 exercises every hybrid WRITE (align2/map/remap)
                    // but keeps the old e4m3 + f8s down producing the output - an
                    // OOB write in the new kernels still corrupts, a v2-down issue
                    // does not.
                    if paddock_models::dev_var_os!("PADDOCK_PF_HYBRID_DBG").is_some() {
                        exec.quantize_e4m3_geglu2_pad(
                            &sc.moe_gu,
                            &mut sc.moe_fq8,
                            &mut sc.moe_fs8,
                            ff,
                            ffp,
                            srp,
                        )?;
                        exec.f8bs_moe_gemm_dn(
                            moe.dn_f8.as_ref().expect("dn_f8 pairs gu_f8"),
                            &sc.moe_fq8,
                            &sc.moe_fs8,
                            &sc.moe_bexp,
                            &sc.moe_srow,
                            &sc.moe_sslot,
                            &sc.moe_w,
                            &mut sc.moe_part,
                            ffp,
                            hp.n_embd,
                            hp.n_expert,
                            srp,
                            mb,
                            k,
                        )?;
                    } else {
                        if exec.has_q8_moe_qmma2t()
                            && paddock_models::dev_var_os!("PADDOCK_MOE_QMMA2_TMA").is_some()
                        {
                            // v3t twin on the hybrid prefill down (bitwise)
                            exec.q8_0_moe_down_mma2t(
                                down_exps,
                                &sc.moe_srow2,
                                &sc.moe_sslot2,
                                &sc.moe_bexp2,
                                &sc.moe_w,
                                &sc.moe_fq,
                                &sc.moe_fs,
                                &mut sc.moe_part,
                                k,
                                mb32,
                                32,
                            )?;
                        } else {
                            exec.q8_0_moe_down_mma2(
                                down_exps,
                                &sc.moe_srow2,
                                &sc.moe_sslot2,
                                &sc.moe_bexp2,
                                &sc.moe_w,
                                &sc.moe_fq,
                                &sc.moe_fs,
                                &mut sc.moe_part,
                                k,
                                mb32,
                                32,
                            )?;
                        }
                    }
                } else {
                    exec.quantize_e4m3_geglu2_pad(
                        &sc.moe_gu,
                        &mut sc.moe_fq8,
                        &mut sc.moe_fs8,
                        ff,
                        ffp,
                        srp,
                    )?;
                    exec.f8bs_moe_gemm_dn(
                        moe.dn_f8.as_ref().expect("dn_f8 pairs gu_f8"),
                        &sc.moe_fq8,
                        &sc.moe_fs8,
                        &sc.moe_bexp,
                        &sc.moe_srow,
                        &sc.moe_sslot,
                        &sc.moe_w,
                        &mut sc.moe_part,
                        ffp,
                        hp.n_embd,
                        hp.n_expert,
                        srp,
                        mb,
                        k,
                    )?;
                }
                if tail_fold {
                    part_combined = true; // the tail fold sums part directly
                } else if exec.has_moe_combine_init()
                    && paddock_models::dev_var_os!("PADDOCK_NO_COMBINE_INIT").is_none()
                {
                    // slot 485: write-out fold - bitwise the memset + combine chain
                    // (0.0f + x == x), minus the ~8.8us/tick driver memset the gap
                    // census caught idling the die after every down launch.
                    exec.moe_slot_combine_init(&sc.moe_part, &mut sc.moe_xn, hp.n_embd, k, r)?;
                } else {
                    exec.stream
                        .memset_zeros(&mut sc.moe_xn)
                        .map_err(|e| GpuError::Driver(e.to_string()))?;
                    exec.moe_slot_combine(&sc.moe_part, &mut sc.moe_xn, hp.n_embd, k, r)?;
                }
            } else if f8d {
                // decode band at BM=32: the histogram worst case caps ~140 blocks
                // below f8_min=512 and every live block holds >= 1 pair, so
                // min(r*k, worst) is a true bound - it shrinks the srp-scaled
                // interstitials 2-16x at small r. f8s-sized scratch covers all of it.
                let bm = 32usize;
                let mb = (r * k + hp.n_expert * (bm - 1)).div_ceil(bm).min(r * k);
                let srp = mb * bm;
                let ffp = ff.next_multiple_of(128);
                {
                    let pn = if fused { &sc.moe_out } else { &sc.moe_xn };
                    exec.quantize_e4m3(pn, &mut sc.moe_e4q, &mut sc.moe_e4s, r * hp.n_embd)?;
                }
                exec.moe_align_bm(
                    &sc.moe_idx,
                    &mut sc.moe_srow,
                    &mut sc.moe_sslot,
                    &mut sc.moe_bexp,
                    r,
                    k,
                    hp.n_expert,
                    bm,
                    mb,
                )?;
                exec.moe_gather_e4m3(
                    &sc.moe_e4q,
                    &sc.moe_e4s,
                    &sc.moe_srow,
                    &mut sc.moe_xg,
                    &mut sc.moe_sg,
                    hp.n_embd,
                    srp,
                )?;
                exec.f8bs_moe_gemm_gu_d32(
                    moe.gu_f8.as_ref().expect("checked by f8d"),
                    &sc.moe_xg,
                    &sc.moe_sg,
                    &sc.moe_bexp,
                    &mut sc.moe_gu,
                    hp.n_embd,
                    2 * ff,
                    hp.n_expert,
                    srp,
                    mb,
                )?;
                exec.quantize_e4m3_geglu2_pad_b(
                    &sc.moe_gu,
                    &mut sc.moe_fq8,
                    &mut sc.moe_fs8,
                    &sc.moe_bexp,
                    ff,
                    ffp,
                    bm,
                    srp,
                )?;
                exec.f8bs_moe_gemm_dn_d32(
                    moe.dn_f8.as_ref().expect("dn_f8 pairs gu_f8"),
                    &sc.moe_fq8,
                    &sc.moe_fs8,
                    &sc.moe_bexp,
                    &sc.moe_srow,
                    &sc.moe_sslot,
                    &sc.moe_w,
                    &mut sc.moe_part,
                    ffp,
                    hp.n_embd,
                    hp.n_expert,
                    srp,
                    mb,
                    k,
                )?;
                if tail_fold {
                    part_combined = true; // the tail fold sums part directly
                } else if exec.has_moe_combine_init()
                    && paddock_models::dev_var_os!("PADDOCK_NO_COMBINE_INIT").is_none()
                {
                    // slot 485: write-out fold - bitwise the memset + combine chain
                    // (0.0f + x == x), minus the ~8.8us/tick driver memset the gap
                    // census caught idling the die after every down launch.
                    exec.moe_slot_combine_init(&sc.moe_part, &mut sc.moe_xn, hp.n_embd, k, r)?;
                } else {
                    exec.stream
                        .memset_zeros(&mut sc.moe_xn)
                        .map_err(|e| GpuError::Driver(e.to_string()))?;
                    exec.moe_slot_combine(&sc.moe_part, &mut sc.moe_xn, hp.n_embd, k, r)?;
                }
            } else if sorted {
                let bm64_fill: usize = paddock_models::dev_var!("PADDOCK_QMOE_BM64_FILL")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(64);
                let bm = if r * k >= hp.n_expert * bm64_fill
                    && paddock_models::dev_var_os!("PADDOCK_NO_QMOE_BM64").is_none()
                {
                    64usize
                } else {
                    32usize
                };
                let max_blocks = (r * k + hp.n_expert * (bm - 1)).div_ceil(bm);
                // g2 lane pre-gate: when the token-major GU will
                // run, one dual-output align emits the bm32 CSR + bm16 CSR + pair
                // map (saves two launches vs align+align16+pair_map).
                let g2_max: usize = paddock_models::dev_var!("PADDOCK_MOE_G2_MAX")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(2048);
                let g2_align = bm == 32
                    && !xg_lane
                    && r * k <= g2_max
                    && hp.n_embd.is_multiple_of(256)
                    && ff % 64 == 0
                    && exec.has_q8_moe_g2()
                    && paddock_models::dev_var_os!("PADDOCK_NO_MOE_QMMA2").is_none()
                    && std::env::var("PADDOCK_MOE_G2")
                        .ok()
                        .is_some_and(|v| v != "0");
                let g2_mb16 = (r * k + hp.n_expert * 15).div_ceil(16);
                if g2_align {
                    exec.moe_align_dual(
                        &sc.moe_idx,
                        &mut sc.moe_srow,
                        &mut sc.moe_sslot,
                        &mut sc.moe_bexp,
                        &mut sc.moe_srow2,
                        &mut sc.moe_sslot2,
                        &mut sc.moe_bexp2,
                        &mut sc.moe_pairmap,
                        r,
                        k,
                        hp.n_expert,
                        max_blocks,
                        g2_mb16,
                    )?;
                } else if bm == 64 {
                    exec.moe_align_bm(
                        &sc.moe_idx,
                        &mut sc.moe_srow,
                        &mut sc.moe_sslot,
                        &mut sc.moe_bexp,
                        r,
                        k,
                        hp.n_expert,
                        bm,
                        max_blocks,
                    )?;
                } else {
                    exec.moe_align(
                        &sc.moe_idx,
                        &mut sc.moe_srow,
                        &mut sc.moe_sslot,
                        &mut sc.moe_bexp,
                        r,
                        k,
                        hp.n_expert,
                        max_blocks,
                    )?;
                }
                // Flat-scale e4m3 gate_up (change A) - same sorted layout,
                // same fq/fs handshake into the q8 down GEMM, but the weight scale is
                // per-OUTPUT-ROW so it never enters the k walk. That drops 6.25% of
                // the weight bytes (no per-32 scale plane to stream) and ~5x the
                // per-mma ALU. Lossy requant: OPT-IN until the greedy gate says
                // otherwise, and it needs the planes built at load.
                let f8row = moe.gate_f8r.is_some() && exec.has_f8row_moe();
                // The down half is a separate arm: with it, gate_up must use the
                // e4m3-out epilogue so the two agree on fq's encoding. Without it,
                // gate_up emits int8 and the Q8_0 down keeps serving.
                let f8row_dn = f8row && moe.down_f8r.is_some() && exec.has_f8row_moe_down();
                // v2 ring twins of the q8 pair:
                // S-stage cp.async ring + live-quarter skip, BITWISE vs the shipped
                // pair on live outputs -- default-on where the shape qualifies
                // (BM=32 blocks, in_dim % 256, ff % 64). PADDOCK_NO_MOE_QMMA2 = A/B.
                let qmma2 = bm == 32
                    && exec.has_q8_moe_qmma2()
                    && hp.n_embd.is_multiple_of(256)
                    && ff % 64 == 0
                    && paddock_models::dev_var_os!("PADDOCK_NO_MOE_QMMA2").is_none();
                // v3t: TMA-staged v2 twins - bitwise, opt-in
                // (PADDOCK_MOE_QMMA2_TMA=1), sm_90+ packs only. Excludes the xg/dn64
                // encodings (v3t writes the v2 fq/fs layout).
                let qmma2t = qmma2
                    && !xg_lane
                    && exec.has_q8_moe_qmma2t()
                    && paddock_models::dev_var_os!("PADDOCK_MOE_QMMA2_TMA").is_some();
                // g2 (slot 504): the dual align already ran when g2_align is set.
                let g2 = qmma2 && g2_align;
                if f8row {
                    let pn = if fused { &sc.moe_out } else { &sc.moe_xn };
                    exec.quantize_e4m3_b32f(pn, &mut sc.moe_x8q, &mut sc.moe_x8s, r * hp.n_embd)?;
                    let (g, u) = (
                        moe.gate_f8r.as_ref().expect("checked by f8row"),
                        moe.up_f8r.as_ref().expect("up_f8r pairs gate_f8r"),
                    );
                    if f8row_dn {
                        exec.f8row_moe_gate_up_mma_geglu_f8(
                            g,
                            u,
                            &sc.moe_srow,
                            &sc.moe_bexp,
                            &sc.moe_x8q,
                            &sc.moe_x8s,
                            &mut sc.moe_fq,
                            &mut sc.moe_fs,
                            hp.n_embd,
                            ff,
                            max_blocks,
                            bm,
                        )?;
                    } else {
                        exec.f8row_moe_gate_up_mma_geglu(
                            g,
                            u,
                            &sc.moe_srow,
                            &sc.moe_bexp,
                            &sc.moe_x8q,
                            &sc.moe_x8s,
                            &mut sc.moe_fq,
                            &mut sc.moe_fs,
                            hp.n_embd,
                            ff,
                            max_blocks,
                            bm,
                        )?;
                    }
                } else if qmma2 {
                    // v5 (slot 488): the rival-geometry gate_up (BM16 tile view,
                    // 128 thr) - BITWISE the v2 kernel but FALSIFIED on perf
                    // (u64r32 73.9 vs 72.4 wash; u48r8 70.1 vs 58.7 worse): the
                    // rival's tile geometry is not the differentiator. OPT-IN for
                    // the record (PADDOCK_MOE_QMMA3=1).
                    if g2 {
                        static G2_ONCE: std::sync::Once = std::sync::Once::new();
                        G2_ONCE.call_once(|| {
                            tracing::info!("g2 token-major GU lane ENGAGED (dual align)")
                        });
                        let mb16 = g2_mb16;
                        exec.q8_0_moe_gate_up_g2_geglu(
                            gate_exps,
                            up_exps,
                            &sc.moe_srow2,
                            &sc.moe_sslot2,
                            &sc.moe_bexp2,
                            &sc.moe_pairmap,
                            &sc.moe_xq,
                            &sc.moe_xs,
                            &mut sc.moe_fq,
                            &mut sc.moe_fs,
                            k,
                            mb16,
                            16,
                        )?;
                    } else if qmma2t {
                        static Q2T_ONCE: std::sync::Once = std::sync::Once::new();
                        Q2T_ONCE.call_once(|| tracing::info!("v3t qmma2t lane ENGAGED (decode)"));
                        exec.q8_0_moe_gate_up_mma2t_geglu(
                            gate_exps,
                            up_exps,
                            &sc.moe_srow,
                            &sc.moe_bexp,
                            &sc.moe_xq,
                            &sc.moe_xs,
                            &mut sc.moe_fq,
                            &mut sc.moe_fs,
                            max_blocks,
                            bm,
                        )?;
                    } else if exec.has_q8_moe_mma3()
                        && paddock_models::dev_var_os!("PADDOCK_MOE_QMMA3").is_some()
                    {
                        exec.q8_0_moe_gate_up_mma3_geglu(
                            gate_exps,
                            up_exps,
                            &sc.moe_srow,
                            &sc.moe_bexp,
                            &sc.moe_xq,
                            &sc.moe_xs,
                            &mut sc.moe_fq,
                            &mut sc.moe_fs,
                            max_blocks,
                            bm,
                        )?;
                    } else if xg_lane && dn64_env {
                        exec.q8_0_moe_gate_up_mma2g_y64_geglu(
                            gate_exps,
                            up_exps,
                            &sc.moe_srow,
                            &sc.moe_bexp,
                            &sc.moe_xq,
                            &sc.moe_xs,
                            &mut sc.moe_fq,
                            &mut sc.moe_fs,
                            max_blocks,
                            bm,
                        )?;
                        fs_is_64 = true;
                    } else if xg_lane {
                        exec.q8_0_moe_gate_up_mma2g_geglu(
                            gate_exps,
                            up_exps,
                            &sc.moe_srow,
                            &sc.moe_bexp,
                            &sc.moe_xq,
                            &sc.moe_xs,
                            &mut sc.moe_fq,
                            &mut sc.moe_fs,
                            max_blocks,
                            bm,
                        )?;
                    } else {
                        exec.q8_0_moe_gate_up_mma2_geglu(
                            gate_exps,
                            up_exps,
                            &sc.moe_srow,
                            &sc.moe_bexp,
                            &sc.moe_xq,
                            &sc.moe_xs,
                            &mut sc.moe_fq,
                            &mut sc.moe_fs,
                            max_blocks,
                            bm,
                        )?;
                    }
                } else {
                    exec.q8_0_moe_gate_up_mma_geglu(
                        gate_exps,
                        up_exps,
                        &sc.moe_srow,
                        &sc.moe_bexp,
                        &sc.moe_xq,
                        &sc.moe_xs,
                        &mut sc.moe_fq,
                        &mut sc.moe_fs,
                        max_blocks,
                        bm,
                    )?;
                }
                if f8row_dn {
                    exec.f8row_moe_down_mma(
                        moe.down_f8r.as_ref().expect("checked by f8row_dn"),
                        &sc.moe_srow,
                        &sc.moe_sslot,
                        &sc.moe_bexp,
                        &sc.moe_w,
                        &sc.moe_fq,
                        &sc.moe_fs,
                        &mut sc.moe_part,
                        ff,
                        hp.n_embd,
                        k,
                        max_blocks,
                        bm,
                    )?;
                } else if qmma2 {
                    if fs_is_64 {
                        // dn64: fs was written per-64 this tick - the fs64 consumer
                        // is the only down that reads that stride (pbf16 composes).
                        exec.q8_0_moe_down_mma2_fs64(
                            down_exps,
                            &sc.moe_srow,
                            &sc.moe_sslot,
                            &sc.moe_bexp,
                            &sc.moe_w,
                            &sc.moe_fq,
                            &sc.moe_fs,
                            &mut sc.moe_part,
                            k,
                            max_blocks,
                            bm,
                            pbf16_env,
                        )?;
                        part_is_bf16 = pbf16_env;
                    } else if pbf16_env {
                        exec.q8_0_moe_down_mma2_pbf16(
                            down_exps,
                            &sc.moe_srow,
                            &sc.moe_sslot,
                            &sc.moe_bexp,
                            &sc.moe_w,
                            &sc.moe_fq,
                            &sc.moe_fs,
                            &mut sc.moe_part,
                            k,
                            max_blocks,
                            bm,
                        )?;
                        part_is_bf16 = true;
                    } else if qmma2t {
                        exec.q8_0_moe_down_mma2t(
                            down_exps,
                            &sc.moe_srow,
                            &sc.moe_sslot,
                            &sc.moe_bexp,
                            &sc.moe_w,
                            &sc.moe_fq,
                            &sc.moe_fs,
                            &mut sc.moe_part,
                            k,
                            max_blocks,
                            bm,
                        )?;
                    } else {
                        exec.q8_0_moe_down_mma2(
                            down_exps,
                            &sc.moe_srow,
                            &sc.moe_sslot,
                            &sc.moe_bexp,
                            &sc.moe_w,
                            &sc.moe_fq,
                            &sc.moe_fs,
                            &mut sc.moe_part,
                            k,
                            max_blocks,
                            bm,
                        )?;
                    }
                } else {
                    exec.q8_0_moe_down_mma(
                        down_exps,
                        &sc.moe_srow,
                        &sc.moe_sslot,
                        &sc.moe_bexp,
                        &sc.moe_w,
                        &sc.moe_fq,
                        &sc.moe_fs,
                        &mut sc.moe_part,
                        k,
                        max_blocks,
                        bm,
                    )?;
                }
                if tail_fold {
                    part_combined = true; // the tail fold sums part directly
                } else if exec.has_moe_combine_init()
                    && paddock_models::dev_var_os!("PADDOCK_NO_COMBINE_INIT").is_none()
                {
                    // slot 485: write-out fold - bitwise the memset + combine chain
                    // (0.0f + x == x), minus the ~8.8us/tick driver memset the gap
                    // census caught idling the die after every down launch.
                    exec.moe_slot_combine_init(&sc.moe_part, &mut sc.moe_xn, hp.n_embd, k, r)?;
                } else {
                    exec.stream
                        .memset_zeros(&mut sc.moe_xn)
                        .map_err(|e| GpuError::Driver(e.to_string()))?;
                    exec.moe_slot_combine(&sc.moe_part, &mut sc.moe_xn, hp.n_embd, k, r)?;
                }
            } else if exec
                .kernels()
                .map(|kt| kt.q8_0_moe_gu_dec2_geglu.is_some())
                .unwrap_or(false)
                && paddock_models::dev_var_os!("PADDOCK_MOE_DEC2").is_some()
            {
                // decode-band intensity twins - now OPT-IN (PADDOCK_MOE_DEC2=1).
                // GREEDY-REFUTED 2026-09-04 on gemma-4-26b-A4B: the gu_dec2 + dn_dec2
                // PAIR produces token-repetition garbage ("CAPITAL.- Ezil, own-own..."
                // deterministic), while either twin paired with its original
                // counterpart is correct (bisected: gu_dec2 + original down = OK;
                // original gate_up + dn_dec2 = OK; both dec2 = garbage). So neither
                // kernel is wrong alone - the defect is an interaction between the
                // two (a value-/state-dependent hazard; survives PADDOCK_NO_MOE_FORK,
                // so not the side-stream fork). The old "greedy-identical" claim held
                // only because aiperf never reads the text. Root cause still open;
                // default routes the correct original gate_up_geglu + down below.
                // The 1.5x/1.25x decode-band win (a4b_moe_kbench: gu 110.5->74.5us,
                // dn 67.6->53.3us at r=8) is forfeited until the pair is fixed;
                // it only ever engaged at r*k < 128 (the sorted path owns >=128).
                //
                // dec3 gate_up - OPT-IN only, FALSIFIED as default. The
                // bulk-streamed kernel (moe_align BM=2 + one TMA-ring CTA per
                // (block, out tile)) is bitwise gu dec2 and won every UNIFORM-routing
                // kbench cell from r=4 - but the serve A/B LOST, and profiling told
                // why: real routing is SKEWED, hot experts make straggler CTAs
                // (gu dec3 median 96us stdev 20 vs dec2 stdev 1.1), and the kbench
                // `hot` case then showed dec2 on skewed routing beats everything
                // (40us at r=8: the hot slabs are L2-RESIDENT, so dec2's per-pair
                // "re-reads" are L2 hits - the dedup dec3 streams for, the cache
                // already gives dec2 for free, and evict_first bypasses it). Kept
                // for the uniform/large-uniq regime study; the down half always
                // stays dec2 (dn dec3 lost at every r).
                let dec3_min: usize = paddock_models::dev_var!("PADDOCK_MOE_DEC3_MIN")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(32);
                let dec3 = r * k >= dec3_min
                    && exec.has_moe_dec3()
                    && paddock_models::dev_var_os!("PADDOCK_MOE_DEC3").is_some();
                if dec3 {
                    let mb2 = (r * k + hp.n_expert).div_ceil(2);
                    exec.moe_align_bm(
                        &sc.moe_idx,
                        &mut sc.moe_srow,
                        &mut sc.moe_sslot,
                        &mut sc.moe_bexp,
                        r,
                        k,
                        hp.n_expert,
                        2,
                        mb2,
                    )?;
                    exec.q8_0_moe_gu_dec3_geglu(
                        gate_exps,
                        up_exps,
                        &sc.moe_bexp,
                        &sc.moe_srow,
                        &sc.moe_sslot,
                        &sc.moe_xq,
                        &sc.moe_xs,
                        &mut sc.moe_fused,
                        k,
                        mb2,
                        r * k,
                    )?;
                } else {
                    exec.q8_0_moe_gu_dec2_geglu(
                        gate_exps,
                        up_exps,
                        &sc.moe_idx,
                        &sc.moe_xq,
                        &sc.moe_xs,
                        &mut sc.moe_fused,
                        k,
                        r,
                    )?;
                }
                exec.quantize_q8(&sc.moe_fused, &mut sc.moe_fq, &mut sc.moe_fs, r * k * ff)?;
                exec.q8_0_moe_dn_dec2(
                    down_exps,
                    &sc.moe_idx,
                    &sc.moe_w,
                    &sc.moe_fq,
                    &sc.moe_fs,
                    &mut sc.moe_xn,
                    k,
                    r,
                )?;
            } else {
                exec.q8_0_moe_gate_up_geglu(
                    gate_exps,
                    up_exps,
                    &sc.moe_idx,
                    &sc.moe_xq,
                    &sc.moe_xs,
                    &mut sc.moe_fused,
                    k,
                    r,
                )?;
                exec.quantize_q8(&sc.moe_fused, &mut sc.moe_fq, &mut sc.moe_fs, r * k * ff)?;
                exec.q8_0_moe_down(
                    down_exps,
                    &sc.moe_idx,
                    &sc.moe_w,
                    &sc.moe_fq,
                    &sc.moe_fs,
                    &mut sc.moe_xn,
                    k,
                    r,
                )?;
            }
        }
    }
    // Join the forked shared branch (no-op when not forked): the tail below
    // is the first consumer of both branches (proj + the routed dn output).
    exec.side_join()?;
    if fused {
        // combine trailer in one launch: x = (x + rmsnorm(rmsnorm(proj)*pn1
        // + rmsnorm(dn)*pn2) * postw) * out_scale
        let (x, proj) = if pf {
            (&mut sc.pf_x, &sc.pf_proj)
        } else {
            (&mut sc.x, &sc.proj)
        };
        if part_combined {
            if part_is_bf16 {
                exec.moe_tail_combine_bf16(
                    x,
                    proj,
                    &sc.moe_part,
                    &moe.post_norm1,
                    &moe.post_norm2,
                    ffn_post_norm,
                    hp.n_embd,
                    k,
                    hp.eps,
                    out_scale,
                    r,
                )?;
            } else {
                exec.moe_tail_combine(
                    x,
                    proj,
                    &sc.moe_part,
                    &moe.post_norm1,
                    &moe.post_norm2,
                    ffn_post_norm,
                    hp.n_embd,
                    k,
                    hp.eps,
                    out_scale,
                    r,
                )?;
            }
        } else {
            exec.moe_tail(
                x,
                proj,
                &sc.moe_xn,
                &moe.post_norm1,
                &moe.post_norm2,
                ffn_post_norm,
                hp.n_embd,
                hp.eps,
                out_scale,
                r,
            )?;
        }
        return Ok(());
    }
    exec.rmsnorm_batch(
        &sc.moe_xn,
        &moe.post_norm2,
        &mut sc.moe_out,
        hp.n_embd,
        hp.eps,
        r,
    )?;
    // shared-branch post-norm, branch sum, outer post-norm+residual+scale
    {
        let proj = if pf { &sc.pf_proj } else { &sc.proj };
        exec.rmsnorm_batch(proj, &moe.post_norm1, &mut sc.moe_xn, hp.n_embd, hp.eps, r)?;
    }
    exec.add(&mut sc.moe_xn, &sc.moe_out, r * hp.n_embd)?;
    {
        let x = if pf { &mut sc.pf_x } else { &mut sc.x };
        exec.rmsnorm_add_scale(
            x,
            &sc.moe_xn,
            ffn_post_norm,
            hp.n_embd,
            hp.post_norm_eps,
            out_scale,
            r,
        )?;
    }
    Ok(())
}
