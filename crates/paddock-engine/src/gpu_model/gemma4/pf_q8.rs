//! The Q8_0 prefill GEMM rungs of the gemma4 lane: the mmq ladder every Q8
//! projection takes above the decode band, the FFN's gate|up pair landed
//! straight into the down GEMM's input, and the sandwich norms landed
//! straight into the next GEMM's activations - quantized for the Q8 planes,
//! f32 + bf16 for the NVFP4 W4A16 ones.

use cudarc::driver::CudaSlice;

use crate::gpu::{GluAct, GpuError, GpuExecutor, RepackedQ8};

/// mmq GEMM ladder for the prefill lane (qwen35's `prefill_mm_pre` shape):
/// the deep-pipe kernel on %128 weights, plain split-tile mmq otherwise.
/// Caller has already quantized the activation tile into `yq`.
///
/// The pipe used to be gated at `r > 1024` - inherited from qwen35's
/// `mmq_hi_min_batch`, never measured below it on this lane. It is BIT-EQUAL
/// to the sync mmq (both fold per k32 in ascending order; only the staging
/// differs - memcmp-gated across 24 shape x batch cells, and the live server's
/// greedy text is byte-identical across this flip), and
/// the mcol prototype bench measured it faster at every row count 64..512 on
/// all three muse shapes: ffn_gate 128 rows 520 -> 331 us, 136 rows 828 -> 570,
/// ffn_down 136 rows 1254 -> 805, wq 202 -> 125. The sync kernel is
/// barrier-bound at 1 block/SM (its own header says so) and nothing about that
/// changes below 1024 rows, which is why the old gate was leaving a third of
/// the prefill on the floor. PADDOCK_G4_PF_SYNC=1 pins the old kernel for A/B.
pub(super) fn pf_mmq(
    exec: &GpuExecutor,
    w: &RepackedQ8,
    yq: &CudaSlice<u8>,
    skfix: &mut CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    r: usize,
) -> Result<(), GpuError> {
    // The A/B pin reproduces the old GATE, not "sync everywhere": this lane
    // already took the pipe above 1024 rows, so a pin that forced sync at
    // every r would measure pipe-vs-sync rather than new-vs-old and credit
    // the 1024-row flip with a gain at 2048..8192 tokens that was already
    // there. Keep the `r <= 1024` clause.
    if pf_sync_pin() && r <= 1024 {
        return exec.q8_0_gemm_mmq(w, yq, Some(skfix), y, r);
    }
    if w.dims[0].is_multiple_of(128) && exec.has_q8_0_gemm_mmq_pipe() {
        // stream-K tail split (qwen35's serving rung) - OPT-IN via
        // PADDOCK_G4_SK: it recovers last-wave slack on the narrow
        // projections (~1% throughput) but reproducibly costs c8 TTFT p50
        // around +180 ms - and TTFT is the standing target. skfix doubles
        // as the partials plane (sized 256*128*128, the sk contract).
        // (kept on its original r > 1024 band - the tail-split arm was only
        // ever measured there, and this change is not the place to widen it)
        if r > 1024
            && exec.has_q8_0_gemm_mmq_pipe_sk()
            && paddock_models::dev_var_os!("PADDOCK_G4_SK").is_some()
        {
            exec.q8_0_gemm_mmq_pipe_sk(w, yq, skfix, y, r)
        } else {
            exec.q8_0_gemm_mmq_pipe(w, None, yq, y, r)
        }
    } else {
        exec.q8_0_gemm_mmq(w, yq, Some(skfix), y, r)
    }
}

/// A/B pin for the prefill GEMM rung: `PADDOCK_G4_PF_SYNC=1` restores the
/// old ladder - sync mmq at or below 1024 rows, pipe above. Read once; this
/// sits inside the per-projection prefill path.
fn pf_sync_pin() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_G4_PF_SYNC")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// The FFN's gate and up mmq GEMMs with `glu(gate) * up` quantized in the
/// landing (pack slot 865): `yq` the FFN input in the mmq layout, `yo` the
/// down GEMM's input. Byte-identical to two [`pf_mmq`] pipe GEMMs +
/// `quantize_q8_mmq_glu` - same per-row values at any row count, so the
/// warm-vs-cold prefill invariant holds. Ok(false) = not this pack / shape
/// / activation (the caller keeps its chain). `PADDOCK_G4_NO_GU8=1` pins the
/// chain for A/B.
pub(super) fn pf_gu_q8(
    exec: &GpuExecutor,
    gate: &RepackedQ8,
    up: &RepackedQ8,
    yq: &CudaSlice<u8>,
    yo: &mut CudaSlice<u8>,
    r: usize,
    act: GluAct,
) -> Result<bool, GpuError> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_GU8").is_some());
    let fits = gate.dims[1].is_multiple_of(128)
        && gate.dims[0].is_multiple_of(128)
        && up.dims == gate.dims
        && yo.len() >= gate.dims[1] / 128 * r.next_multiple_of(128) * 144;
    if off || pf_sync_pin() || !fits || !exec.has_q8_0_gemm_mmq_gu(act) {
        return Ok(false);
    }
    exec.q8_0_gemm_mmq_gu(gate, up, yq, yo, r, act)?;
    Ok(true)
}

/// The batched lane's Q8_0 gate|up arm above the decode band: quantize the
/// normed rows, then land the down GEMM's input directly when `fuse` allows
/// ([`pf_gu_q8`]), else run gate and up and fold the GLU into `pf_gate`.
/// True = the down's input already sits in `pf_yq_ff` ([`pf_down_q8`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn pf_gu_q8_arm(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    gate: &RepackedQ8,
    up: &RepackedQ8,
    n_embd: usize,
    r: usize,
    act: GluAct,
    fuse: bool,
) -> Result<bool, GpuError> {
    exec.quantize_q8_mmq(&sc.pf_normed, &mut sc.pf_yq, n_embd, r)?;
    if fuse && pf_gu_q8(exec, gate, up, &sc.pf_yq, &mut sc.pf_yq_ff, r, act)? {
        return Ok(true);
    }
    pf_mmq(exec, gate, &sc.pf_yq, &mut sc.pf_skfix, &mut sc.pf_gate, r)?;
    pf_mmq(exec, up, &sc.pf_yq, &mut sc.pf_skfix, &mut sc.pf_up, r)?;
    exec.glu(&mut sc.pf_gate, &sc.pf_up, r * gate.dims[1], act)
        .map(|()| false)
}

/// The down GEMM over the gate|up arm's output: `landed` = its mmq input
/// is already in `pf_yq_ff`, else quantize the GLU'd `pf_gate` first.
pub(super) fn pf_down_q8(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    down: &RepackedQ8,
    r: usize,
    landed: bool,
) -> Result<(), GpuError> {
    if !landed {
        exec.quantize_q8_mmq(&sc.pf_gate, &mut sc.pf_yq, down.dims[0], r)?;
    }
    let yq = if landed { &sc.pf_yq_ff } else { &sc.pf_yq };
    pf_mmq(exec, down, yq, &mut sc.pf_skfix, &mut sc.pf_proj, r)
}

/// Whether a layer's attention reads its input norm only through the Q8_0
/// mmq arm - one quantize of the normed rows feeds q / k / v and nothing
/// reads the f32 rows: no e4m3 attention planes, live Q8_0 q / k / v, and not
/// gated (muse's output gate reads them). The precondition for landing that
/// norm from the previous layer's sandwich ([`pf_sandwich_q8`]).
pub(super) fn attn_q8_only(lw: &super::LayerWeights) -> bool {
    let live = |p: &super::Plane| p.q8().is_some_and(|w| w.data.len() > 48);
    lw.fused_norm_ok()
        && lw.f8t_qkv.is_none()
        && lw.f8a_wq.is_none()
        && lw.f8a_wqkv.is_none()
        && lw.f8w_wq.is_none()
        && lw.f8_wq.is_none()
        && lw.qkv_ws.is_none()
        && live(&lw.wq)
        && live(&lw.wk)
        && lw.wv.as_ref().is_none_or(live)
}

/// A sandwich block's post-norm + residual, `x = (x + rmsnorm(proj) *
/// w_post) * s`, with the NEXT norm landed mmq-quantized in `pf_yq` (pack
/// slot 866) - the bytes rmsnorm_add_scale + rmsnorm_batch +
/// quantize_q8_mmq write, `pf_normed` left unwritten. Ok(false) = not this
/// pack / band (rows < 256, n % 128, the two norms' eps differ, or
/// `PADDOCK_G4_NO_NQ8=1`): the caller runs its chain.
#[allow(clippy::too_many_arguments)]
pub(super) fn pf_sandwich_q8(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    w_post: &CudaSlice<f32>,
    w_next: &CudaSlice<f32>,
    hp: &super::Hparams,
    s: f32,
    r: usize,
) -> Result<bool, GpuError> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_NQ8").is_some())
        || !hp.fused_two_norm_ok()
    {
        return Ok(false);
    }
    exec.rmsnorm_add_scale_norm_q8(
        &mut sc.pf_x,
        &sc.pf_proj,
        w_post,
        w_next,
        None,
        &mut sc.pf_yq,
        hp.n_embd,
        hp.eps,
        s,
        r,
    )
}

/// What the end of a prefill layer landed of the NEXT layer's attention
/// input besides the residual ([`pf_layer_tail`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NextNorm {
    /// nothing: the next layer runs its own norm
    None,
    /// the norm mmq-quantized in `pf_yq` (slot 866, [`pf_sandwich_q8`])
    Yq,
    /// the norm in `pf_normed` and its bf16 copy in `pf_x16` (slot 777) - the
    /// next layer skips its norm and its W4A16 staging
    X16,
}

/// A layer whose attention input is the plain norm and whose q plane reads a
/// staged bf16 copy of it at `r` rows (the W4A16 prefill route or slot 1107):
/// the previous layer's tail can land both forms. Unlike the Q8 form the f32
/// plane is written too, so a gated layer (its output gate reads
/// `pf_normed`) qualifies.
pub(crate) fn attn_x16_only(exec: &GpuExecutor, lw: &super::LayerWeights, r: usize) -> bool {
    lw.f8t_qkv.is_none()
        && lw.f8a_wq.is_none()
        && lw.f8a_wqkv.is_none()
        && lw.f8w_wq.is_none()
        && lw.f8_wq.is_none()
        && lw.qkv_ws.is_none()
        && super::planes::x16_stages(exec, &lw.wq, r)
}

/// PADDOCK_G4_NO_NX16=1 keeps the separate norm passes of the NVFP4 W4A16
/// layers ([`pf_layer_tail`]'s bf16 arm, [`pf_sandwich_ffn`]) for A/B.
fn nx16_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_NX16").is_some())
}

/// The end of a prefill layer: the FFN post-norm + residual + layer output
/// scale (`x = (x + rmsnorm(proj) * w_post) * s`, the same element order as
/// the separate rmsnorm + add + scale - bit-exact), with the NEXT layer's
/// attention norm fused in where that layer reads it as Q8 codes or as a
/// staged bf16 copy; MoE layers take the hybrid two-branch tail, a bf16
/// `pf_proj` (the c16 arms) its own landing. Says what it landed.
pub(super) fn pf_layer_tail(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    lw: &super::LayerWeights,
    next: Option<&super::LayerWeights>,
    hp: &super::Hparams,
    c16: bool,
    r: usize,
) -> Result<NextNorm, GpuError> {
    if sc.bres {
        return bres_tail(exec, sc, lw, next, hp, c16, r);
    }
    if let Some(moe) = &lw.moe {
        super::moe_tail::g4_moe_tail(exec, sc, moe, &lw.ffn_post_norm, hp, lw.out_scale, r, true)?;
        return Ok(NextNorm::None);
    }
    if c16 {
        // pf_proj holds bf16 (o16 down epilogue, or the b16 wide arm)
        exec.rmsnorm_add_scale_p16(
            &mut sc.pf_x,
            &sc.pf_proj,
            &lw.ffn_post_norm,
            hp.n_embd,
            hp.post_norm_eps,
            lw.out_scale,
            r,
        )?;
        return Ok(NextNorm::None);
    }
    if let Some(nl) = next.filter(|nl| attn_q8_only(nl))
        && pf_sandwich_q8(
            exec,
            sc,
            &lw.ffn_post_norm,
            &nl.attn_norm,
            hp,
            lw.out_scale,
            r,
        )?
    {
        return Ok(NextNorm::Yq);
    }
    // the NVFP4 W4A16 layer's input norm and its bf16 staging ride the same
    // pass (slot 1108: bit-identical to rmsnorm_add_scale + rmsnorm_batch +
    // convert_f32_bf16, each norm at its own eps) - x is re-read from L1/L2,
    // not DRAM, two launches go, and the f32 norm is not written when every
    // attention plane reads the bf16 copy
    if let Some(nl) = next.filter(|nl| attn_x16_only(exec, nl, r))
        && !nx16_off()
        && sc.pf_x16.len() >= r * hp.n_embd
    {
        let xn = (!attn_x16_all(exec, nl, r)).then_some(&mut sc.pf_normed);
        if exec.rmsnorm_add_scale_norm2(
            (&mut sc.pf_x, &sc.pf_proj),
            (&lw.ffn_post_norm, &nl.attn_norm),
            xn,
            Some(&mut sc.pf_x16),
            None,
            hp.n_embd,
            (hp.post_norm_eps, hp.eps, lw.out_scale),
            r,
        )? {
            return Ok(NextNorm::X16);
        }
    }
    exec.rmsnorm_add_scale(
        &mut sc.pf_x,
        &sc.pf_proj,
        &lw.ffn_post_norm,
        hp.n_embd,
        hp.post_norm_eps,
        lw.out_scale,
        r,
    )?;
    Ok(NextNorm::None)
}

/// Every plane that reads a layer's attention input norm - q, k, v and the
/// output gate - takes it as the staged bf16 rows at `r`: nothing reads the
/// f32 `pf_normed`, so the tail need not write it.
fn attn_x16_all(exec: &GpuExecutor, lw: &super::LayerWeights, r: usize) -> bool {
    let x16 = |p: &super::Plane| super::planes::x16_stages(exec, p, r);
    x16(&lw.wq)
        && x16(&lw.wk)
        && lw.wv.as_ref().is_none_or(x16)
        && lw.attn_gate.as_ref().is_none_or(x16)
}

/// The attention half's post-norm + residual with the FFN norm in the same
/// pass (slot 1108, bit-identical to rmsnorm_add_scale + rmsnorm_batch, each
/// at its own eps): landed as the W4A4 pair's NVFP4 codes where gate_up
/// quantizes them (`sc.ffn_in`, the f32 plane unwritten), else into
/// `pf_normed`. Ok(false) = not this pack / band (rows < 256,
/// PADDOCK_G4_NO_NX16): the caller runs both.
pub(super) fn pf_sandwich_ffn(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    lw: &super::LayerWeights,
    hp: &super::Hparams,
    r: usize,
) -> Result<bool, GpuError> {
    if sc.bres {
        return bres_ffn(exec, sc, lw, hp, r, (true, false)).map(|_| true);
    }
    if nx16_off() {
        return Ok(false);
    }
    let codes = super::planes::ffn_in_codes(exec, lw, sc, (r, hp.glu_act()));
    let (xn, q4) = match codes {
        Some((true, s)) => (None, Some((&mut sc.nv_gq, &mut sc.nv_gs, 1.0 / s))),
        Some((false, s)) => (None, Some((&mut sc.nv_xq, &mut sc.nv_xs, 1.0 / s))),
        None => (Some(&mut sc.pf_normed), None),
    };
    let ok = exec.rmsnorm_add_scale_norm2(
        (&mut sc.pf_x, &sc.pf_proj),
        (&lw.attn_post_norm, &lw.ffn_norm),
        xn,
        None,
        q4,
        hp.n_embd,
        (hp.post_norm_eps, hp.eps, 1.0),
        r,
    )?;
    sc.ffn_in = ok && codes.is_some();
    Ok(ok)
}

/// A bf16-residual walk's pass that pack slot 1114 declined: no f32 chain
/// may stand in for it (the residual is not in `pf_x`), so it is an error.
fn bres_refused(what: &str) -> GpuError {
    GpuError::Unsupported(format!("bf16 residual: slot 1114 declined the {what} pass"))
}

/// [`pf_layer_tail`] over the bf16 residual (`pf_xb`, slot 1114): the FFN
/// post-norm + residual + layer scale with the projection rounded to bf16,
/// the next layer's attention norm landed as its bf16 staging (and the f32
/// plane where a reader needs it) when that layer reads one.
pub(super) fn bres_tail(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    lw: &super::LayerWeights,
    next: Option<&super::LayerWeights>,
    hp: &super::Hparams,
    c16: bool,
    r: usize,
) -> Result<NextNorm, GpuError> {
    if lw.moe.is_some() || c16 {
        return Err(bres_refused("expert / bf16-landing tail"));
    }
    let n = hp.n_embd;
    let x16_next = next.filter(|nl| attn_x16_only(exec, nl, r) && sc.pf_x16.len() >= r * n);
    // the down landed as bf16 (planes.rs `glu_down`, slot 1116) or f32
    let proj = if std::mem::take(&mut sc.p16) {
        Err(&sc.pf_p16)
    } else {
        Ok(&sc.pf_proj)
    };
    let ok = match x16_next {
        Some(nl) => {
            let xn = (!attn_x16_all(exec, nl, r)).then_some(&mut sc.pf_normed);
            exec.rmsnorm_bres(
                &mut sc.pf_xb,
                Some((proj, &lw.ffn_post_norm)),
                Some(&nl.attn_norm),
                xn,
                Some(&mut sc.pf_x16),
                None,
                n,
                (hp.post_norm_eps, hp.eps, lw.out_scale),
                r,
            )?
        }
        None => exec.rmsnorm_bres(
            &mut sc.pf_xb,
            Some((proj, &lw.ffn_post_norm)),
            None,
            None,
            None,
            None,
            n,
            (hp.post_norm_eps, hp.eps, lw.out_scale),
            r,
        )?,
    };
    if !ok {
        return Err(bres_refused("layer tail"));
    }
    Ok(if x16_next.is_some() {
        NextNorm::X16
    } else {
        NextNorm::None
    })
}

/// [`pf_sandwich_ffn`] over the bf16 residual: the attention post-norm +
/// residual, the FFN norm landed as the W4A4 pair's codes where gate_up
/// quantizes them (`codes`: the caller's FFN IS gate_up - the batched walk's
/// one-row arm runs the planes on `pf_normed` instead), else in `pf_normed`.
/// `refused`: the walk elected an FFN-norm arm that reads the f32 residual.
pub(super) fn bres_ffn(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    lw: &super::LayerWeights,
    hp: &super::Hparams,
    r: usize,
    (codes, refused): (bool, bool),
) -> Result<(), GpuError> {
    if refused {
        return Err(GpuError::Unsupported(
            "bf16 residual: an e4m3 / split / bf16-landing FFN-norm arm".into(),
        ));
    }
    let codes = codes
        .then(|| super::planes::ffn_in_codes(exec, lw, sc, (r, hp.glu_act())))
        .flatten();
    let (xn, q4) = match codes {
        Some((true, s)) => (None, Some((&mut sc.nv_gq, &mut sc.nv_gs, 1.0 / s))),
        Some((false, s)) => (None, Some((&mut sc.nv_xq, &mut sc.nv_xs, 1.0 / s))),
        None => (Some(&mut sc.pf_normed), None),
    };
    let proj = if std::mem::take(&mut sc.p16) {
        Err(&sc.pf_p16)
    } else {
        Ok(&sc.pf_proj)
    };
    let ok = exec.rmsnorm_bres(
        &mut sc.pf_xb,
        Some((proj, &lw.attn_post_norm)),
        Some(&lw.ffn_norm),
        xn,
        None,
        q4,
        hp.n_embd,
        (hp.post_norm_eps, hp.eps, 1.0),
        r,
    )?;
    if !ok {
        return Err(bres_refused("attention post-norm"));
    }
    sc.ffn_in = codes.is_some();
    Ok(())
}

/// A layer's attention input over the bf16 residual in the batched walk:
/// `prev` is what the last layer's tail landed ([`bres_tail`]) - the staged
/// bf16 copy, or nothing and this layer runs its own norm. `refused`: the
/// walk elected an arm that reads the f32 residual. Says whether `pf_x16`
/// holds the input.
pub(super) fn bres_attn_in(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    (lw, hp, r): (&super::LayerWeights, &super::Hparams, usize),
    prev: NextNorm,
    refused: bool,
) -> Result<bool, GpuError> {
    if refused {
        return Err(GpuError::Unsupported(
            "bf16 residual: a deferred / e4m3 attention-norm arm reads the f32 residual".into(),
        ));
    }
    if prev == NextNorm::X16 {
        return Ok(true);
    }
    bres_norm(exec, sc, &lw.attn_norm, hp, r)?;
    Ok(false)
}

/// A walk's own attention norm over the bf16 residual (the first layer, or
/// any whose predecessor landed none): `pf_normed` = rmsnorm(x) * w.
pub(super) fn bres_norm(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    w: &CudaSlice<f32>,
    hp: &super::Hparams,
    r: usize,
) -> Result<(), GpuError> {
    let ok = exec.rmsnorm_bres(
        &mut sc.pf_xb,
        None,
        Some(w),
        Some(&mut sc.pf_normed),
        None,
        None,
        hp.n_embd,
        (hp.post_norm_eps, hp.eps, 1.0),
        r,
    )?;
    if !ok {
        return Err(bres_refused("attention norm"));
    }
    Ok(())
}
