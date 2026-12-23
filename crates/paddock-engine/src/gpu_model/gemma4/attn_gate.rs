//! muse-glimmer's attention output gate - see [`GpuGemma4::attn_gate_apply`].

use cudarc::driver::CudaSlice;

use crate::gpu::{GpuError, GpuExecutor};

use super::GpuGemma4;
use super::pf_q8::pf_mmq;
use super::planes::kq_rows16;

/// q, k, v and the output gate - four W4A16 planes over the same staged bf16
/// rows `x16` - in ONE fragment-tile launch (slot 1112) when all four ride
/// that tile at `r` rows: at verify widths q and the gate alone are 32 row
/// tiles each on GB10's 48 SMs (Muse's four, 128 rows: 251 -> 213 us). Past
/// the width where the four planes stay L2-resident the pack declines them
/// and q / k / v go alone (2048 rows 1492 -> 1291 us), the gate on its own
/// launch. `Some(true)`: all four landed (the gate's projection in `agate`,
/// [`GpuGemma4::attn_gate_tick`] then only applies it); `Some(false)`: q /
/// k / v; None: nothing ran. `q16`: q / k / v land bf16 in their planes'
/// storage (slot 1120, [`q16_on`]), the gate f32. Kill
/// PADDOCK_G4_NO_QKVG_GROUP.
pub(crate) fn qkvg_grouped(
    exec: &GpuExecutor,
    lw: &super::LayerWeights,
    x16: &CudaSlice<half::bf16>,
    (q, k, v, agate): (
        &mut CudaSlice<f32>,
        &mut CudaSlice<f32>,
        &mut CudaSlice<f32>,
        &mut CudaSlice<f32>,
    ),
    (r, q16): (usize, bool),
) -> Result<Option<bool>, GpuError> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_QKVG_GROUP").is_some())
        || !exec.has_nvf4_tcw_group()
    {
        return Ok(None);
    }
    fn tile<'a>(
        exec: &GpuExecutor,
        p: Option<&'a super::Plane>,
        r: usize,
    ) -> Option<&'a crate::gpu::Nvf4Plane> {
        p.and_then(|p| p.nvf4())
            .filter(|d| super::planes::tc16_takes(exec, d, r))
            .map(|d| &d.w)
    }
    let (Some(wq), Some(wk), Some(wv)) = (
        tile(exec, Some(&lw.wq), r),
        tile(exec, Some(&lw.wk), r),
        tile(exec, lw.wv.as_ref(), r),
    ) else {
        return Ok(None);
    };
    if let Some(wg) = tile(exec, lw.attn_gate.as_ref(), r)
        && exec.nvf4_gemm_tc16_group(
            &[wq, wg, wk, wv],
            x16,
            &mut [&mut *q, &mut *agate, &mut *k, &mut *v],
            r,
            if q16 { 0b1101 } else { 0 },
        )?
    {
        return Ok(Some(true));
    }
    Ok(exec
        .nvf4_gemm_tc16_group(
            &[wq, wk, wv],
            x16,
            &mut [q, k, v],
            r,
            if q16 { 0b111 } else { 0 },
        )?
        .then_some(false))
}

impl GpuGemma4 {
    /// The batched walk's gate: [`Self::attn_gate_apply`], or - when
    /// [`qkvg_grouped`] landed the projection beside q / k / v - its sigmoid
    /// product alone. Over the bf16 residual it is the prompt walk's
    /// [`Self::attn_gate_pf`]: true = `pf_x16` holds wo's input.
    pub(crate) fn attn_gate_tick(
        exec: &GpuExecutor,
        lw: &super::LayerWeights,
        sc: &mut super::Scratch,
        pf16: bool,
        (n_embd, q_dim, r): (usize, usize, usize),
    ) -> Result<bool, GpuError> {
        if sc.bres {
            return Self::attn_gate_pf(exec, lw, sc, pf16, (n_embd, q_dim, r));
        }
        if std::mem::take(&mut sc.agate_landed) {
            return exec
                .mul_sigmoid(&mut sc.pf_attn, &sc.pf_agate, r * q_dim)
                .map(|_| false);
        }
        Self::attn_gate_apply(
            exec,
            lw,
            &sc.pf_normed,
            &mut sc.pf_agate,
            &mut sc.pf_attn,
            kq_rows16!(sc, pf16),
            &mut sc.pf_e4q,
            &mut sc.pf_e4rs,
            n_embd,
            q_dim,
            r,
        )
        .map(|_| false)
    }

    /// muse-glimmer's attention output gate, applied in place to the
    /// head-concatenated attention output before `wo`:
    ///
    /// ```text
    ///   g   = W_gate @ attn_norm(x)          [rows, n_head*head_dim]
    ///   out = out * sigmoid(g)
    /// ```
    ///
    /// `W_gate` has the exact shape of `W_q` ([n_embd, n_head*head_dim]) and
    /// eats the same post-`attn_norm` state the Q/K/V projections do - Not the
    /// raw residual. Order matters: the sigmoid multiplies the concatenated
    /// heads, so it has to land before the out-projection AND before whatever
    /// activation quantize the chosen `wo` arm does.
    ///
    /// No-op (and not even a launch) on gemma4, which ships no gate planes.
    ///
    /// SOTA gap, deliberate: this is a separate GEMM re-reading the normed
    /// activations, which is what the reference graph does but not what this
    /// engine can do best. Because `attn_gate` is dimensionally identical to
    /// `attn_q` and consumes the same input, it belongs as a fourth segment of
    /// the fused q|k|v concat plane (`f8a_wqkv`/`f8t_qkv`) - one GEMM, one
    /// activation quantize, one plane read instead of two. That needs the
    /// offset-addressed consumers, `pf_q` sizing and the fused nra epilogue to
    /// all learn a 4-segment layout, so it lands as a measured perf rung after
    /// the correctness gate, not before it.
    ///
    /// What is not deferrable, and was: the gate had no fp8 arm at
    /// all, so every batched prefill row fell to `q8_0_gemm_repacked` - a
    /// GEMV-shaped kernel (one block per output column, 16-row tiles) running a
    /// prefill-shaped GEMM. On the binding workload that is 15.86 ms per layer
    /// versus 0.159 ms for `wo`, which has the identical 93.3 GFLOP - 5.9 vs
    /// 587 TFLOP/s. At 52 layers that one plane was ~831 ms of a ~1180 ms
    /// prefill. The gate now takes wq's tile plane, which is the same class
    /// change already applied to q/k/v/o and the FFN on this model, so the
    /// e4m3 quality gate covers one more plane rather than a new family.
    ///
    /// It rides the same Q8_0 weights, on the int8 tensor-core GEMMs `wo`
    /// already uses - `mma_ks` through 192 rows (the `pf_xq` sizing cap), the
    /// `mmq` tile ladder above. The weight class does not move at all, which is
    /// the point: an e4m3 plane for this tensor was built and measured first,
    /// and although it was slightly faster, it moved an answer on the
    /// correctness gate (the reference's value survived but the surrounding
    /// text drifted, which an unconditional criterion counts as a fail).
    /// Same-weights int8 keeps the gate green AND costs no VRAM, so it is
    /// strictly the better rung - the e4m3 plane is a measured, rejected
    /// alternative.
    ///
    /// What does change vs the old fallback is the activation side: f32 rows
    /// become int8 per-32, exactly as `wo`'s arms do. That is a far smaller
    /// move than e4m3 (8 mantissa bits per block vs 3), and it is the class
    /// every other Q8_0-lane projection on this model already runs.
    ///
    /// The quantize is the gate's own rather than the QKV block's: this runs
    /// after attention, and the callers in between reuse this scratch for the
    /// attention epilogue. Clobbering it back is safe in the other direction -
    /// every `wo` arm downstream re-quantizes `pf_attn` into it before reading.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_gate_apply(
        exec: &GpuExecutor,
        lw: &super::LayerWeights,
        normed: &CudaSlice<f32>,
        agate: &mut CudaSlice<f32>,
        attn: &mut CudaSlice<f32>,
        st: &mut super::planes::KqRows<'_>,
        e4q: &mut CudaSlice<i8>,
        e4rs: &mut CudaSlice<f32>,
        n_embd: usize,
        q_dim: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let Some(wgp) = &lw.attn_gate else {
            return Ok(());
        };
        debug_assert_eq!(wgp.dims()[0], n_embd, "attn_gate in-dim must match n_embd");
        debug_assert_eq!(
            wgp.dims()[1],
            q_dim,
            "attn_gate out-dim must match n_head*head_dim"
        );
        // the 1.5 release ships the gate NVFP4 W4A16 (no int8 staging; at
        // prefill widths it rides q's bf16 staging when `st` carries it)
        if wgp.is_nvf4() {
            wgp.gemm(exec, st, normed, agate, rows)?;
            return exec.mul_sigmoid(attn, agate, rows * q_dim);
        }
        // otherwise the gate rides the Q8 rungs: muse-glimmer's UD-Q8_K_XL
        // keeps it Q8_0, and the int8 staging here carries no sums plane for
        // a k-quant one
        let Some(wg) = wgp.q8() else {
            return Err(GpuError::Unsupported(
                "attention output gate outside the Q8 class".into(),
            ));
        };
        let r = rows;
        if let Some(p) = lw.f8t_attn_gate.as_ref() {
            // cc-10: ride the e4m3 tile GEMV like qkv/wo at every r.
            // The o-gate was the last per-layer projection on the crippled int8
            // path (dp4a at r==1, int8-mma/mmq at r>1) - ~52 us/layer, 17% of
            // the c1 decode tick, and at c32 PREFILL the wide-chunk o-gate was
            // still on Q8 int8 (the r<=64 cap this replaces). f8t_gemm serves
            // every r for wq/wo (the decode plane covers r==1 through prefill),
            // so the o-gate rides it too. r==1 +10% c1; the prefill band is the
            // c32/TTFT reach. `part` doubles as the skfix. Gated behind the
            // plane (PADDOCK_MUSE_OGATE_F8T); Q8 is the quality-safe fallback.
            exec.quantize_e4m3_row(normed, e4q, e4rs, n_embd, r)?;
            exec.f8t_gemm(p, e4q, e4rs, st.part, agate, n_embd, q_dim, r)?;
        } else if r == 1 {
            exec.q8_0_gemv_repacked(wg, None, normed, agate)?;
        } else if paddock_models::dev_var_os!("PADDOCK_G4_NO_AGATE_TC").is_some() {
            // A/B kill for this rung - the earlier route, which put every
            // batched prefill row on a GEMV-shaped kernel: 15.86 ms per layer
            // against wo's 0.159 ms for the identical 93.3 GFLOP (5.9 vs 587
            // TFLOP/s), ~831 ms of a ~1180 ms prefill across 52 layers
            exec.q8_0_gemm_repacked(wg, None, normed, agate, r)?;
        } else if r <= 192 {
            exec.quantize_q8(normed, st.xq, st.xs, r * n_embd)?;
            exec.q8_0_gemm_mma_ks(wg, st.xq, st.xs, st.part, agate, r)?;
        } else {
            exec.quantize_q8_mmq(normed, st.yq, n_embd, r)?;
            pf_mmq(exec, wg, st.yq, st.part, agate, r)?;
        }
        exec.mul_sigmoid(attn, agate, rows * q_dim)
    }

    /// The prefill walk's [`Self::attn_gate_apply`]. A W4A16 gate before a
    /// `wo` that reads staged bf16 rows lands the product straight as that
    /// staging (slot 1109: the multiply and the convert in one pass) and
    /// leaves the f32 `pf_attn` unwritten - true = `pf_x16` holds wo's input.
    /// `pf16`: the attention input's own staging is live in `pf_x16` (the
    /// gate reads it before the product overwrites it).
    pub(crate) fn attn_gate_pf(
        exec: &GpuExecutor,
        lw: &super::LayerWeights,
        sc: &mut super::Scratch,
        pf16: bool,
        (n_embd, q_dim, r): (usize, usize, usize),
    ) -> Result<bool, GpuError> {
        // the projection already landed beside q / k / v (`qkvg_grouped`)
        let landed = std::mem::take(&mut sc.agate_landed);
        if let Some(wg) = lw
            .attn_gate
            .as_ref()
            .filter(|_| o16_arm(exec, lw, sc, (r, q_dim)))
        {
            if !landed {
                wg.gemm(
                    exec,
                    kq_rows16!(sc, pf16),
                    &sc.pf_normed,
                    &mut sc.pf_agate,
                    r,
                )?;
            }
            let n = r * q_dim;
            if exec.mul_sigmoid_bf16(&mut sc.pf_attn, &sc.pf_agate, &mut sc.pf_x16, n, false)? {
                return Ok(true);
            }
            exec.mul_sigmoid(&mut sc.pf_attn, &sc.pf_agate, n)?;
            return Ok(false);
        }
        if landed {
            exec.mul_sigmoid(&mut sc.pf_attn, &sc.pf_agate, r * q_dim)?;
            return Ok(false);
        }
        Self::attn_gate_apply(
            exec,
            lw,
            &sc.pf_normed,
            &mut sc.pf_agate,
            &mut sc.pf_attn,
            kq_rows16!(sc, pf16),
            &mut sc.pf_e4q,
            &mut sc.pf_e4rs,
            n_embd,
            q_dim,
            r,
        )?;
        Ok(false)
    }
}

/// Does the prompt walk land q / k / v in bf16 (slot 1120) - the class a
/// bf16-landing GEMM gives them, read by the norm / rope and the fused K / V
/// appends' bf16 twins? The bf16 residual stream's walks only. Kill:
/// PADDOCK_G4_NO_Q16.
pub(crate) fn q16_on(exec: &GpuExecutor, sc: &super::Scratch) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    sc.bres
        && exec.has_nvf4_tcw_group_o16()
        && !*OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_Q16").is_some())
}

/// The prompt walk's q norm / rope over bf16 q (the c16 stack's i16 twin,
/// q only - the fused appends own K / V). `q16`: the prefill rows' q lands
/// in `pf_p16` as f16 already scaled for the gated store (slot 1122), the
/// decode rows of a mixed tick (the leading `nd`) in `pf_qn` as f32; says
/// whether that landed (else every row's f32 q is in `pf_qn`).
pub(crate) fn q_norm_rope_i16(
    exec: &GpuExecutor,
    (lw, hp, sc): (&super::LayerWeights, &super::Hparams, &mut super::Scratch),
    (factors, rope, hd): (
        Option<&CudaSlice<f32>>,
        (f32, f32, f32, f32, f32, f32),
        usize,
    ),
    (nd, r, ascale): (usize, usize, f32),
    q16: bool,
) -> Result<bool, GpuError> {
    let q16 = q16
        && exec.qkv_norm_rope_q16i(
            &sc.pf_q,
            &lw.q_norm,
            &mut sc.pf_p16,
            &sc.pf_pos,
            factors,
            (hp.n_head, hd, hp.eps),
            rope,
            (nd, r - nd, ascale * std::f32::consts::LOG2_E),
        )?;
    let f32_rows = if q16 { nd } else { r };
    if f32_rows > 0 {
        exec.qkv_norm_rope_batch_i16(
            &sc.pf_q,
            &sc.pf_k,
            &sc.pf_v,
            &lw.q_norm,
            &lw.k_norm,
            &mut sc.pf_qn,
            &mut sc.pf_kn,
            &mut sc.pf_vn,
            &sc.pf_pos,
            factors,
            hp.n_head,
            0,
            hd,
            hp.eps,
            rope,
            f32_rows,
            hp.rope_neox(),
            hp.v_norm(),
        )?;
    }
    Ok(q16)
}

/// Does the gated store read q as f16 already scaled (slots 1122 / 1121)?
/// The f16-q norm / rope is the NEOX rope's closed form. Kill:
/// PADDOCK_G4_NO_ATTN_Q16.
pub(crate) fn attn_q16_on(exec: &GpuExecutor, neox: bool) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    neox && exec.has_attn_gate16q()
        && !*OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_ATTN_Q16").is_some())
}

/// [`GpuGemma4::attn_gate_pf`]'s bf16 arm: an NVFP4 gate whose layer reads
/// the attention input staged in bf16 and whose wo reads its input so.
fn o16_arm(
    exec: &GpuExecutor,
    lw: &super::LayerWeights,
    sc: &super::Scratch,
    (r, q_dim): (usize, usize),
) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_O16").is_some());
    lw.attn_gate.as_ref().is_some_and(|g| g.is_nvf4())
        && !off
        && super::pf_q8::attn_x16_only(exec, lw, r)
        && super::planes::x16_stages(exec, &lw.wo, r)
        && sc.pf_x16.len() >= r * q_dim
}

/// Does the prompt walk put the gate in the attention store (slot 1118,
/// gpu/attn_gate16.rs) for this layer? The bf16 arm; the store reads the
/// projection, so it lands here first where q / k / v's launch did not
/// carry it (past 256 rows the planes group without it) - the same GEMM
/// over the same staged input, before the attention instead of after, and
/// the same bits as [`GpuGemma4::attn_gate_pf`]. `pf16`: the input's bf16
/// staging is live. Kill: PADDOCK_G4_NO_GATE16.
pub(crate) fn gate16_takes(
    exec: &GpuExecutor,
    lw: &super::LayerWeights,
    sc: &mut super::Scratch,
    pf16: bool,
    (r, q_dim): (usize, usize),
) -> Result<bool, GpuError> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let Some(wg) = lw.attn_gate.as_ref() else {
        return Ok(false);
    };
    if *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_GATE16").is_some())
        || !exec.has_attn_gate16()
        || !o16_arm(exec, lw, sc, (r, q_dim))
    {
        return Ok(false);
    }
    if !sc.agate_landed {
        wg.gemm(
            exec,
            kq_rows16!(sc, pf16),
            &sc.pf_normed,
            &mut sc.pf_agate,
            r,
        )?;
        sc.agate_landed = true;
    }
    Ok(true)
}

/// The end of an armed layer's attention: every prefill row is gated in
/// `pf_x16`; the decode rows of a mixed tick (`nd`, leading - they attend
/// through the decode kernels, outside the armed entry) take slot 1109 here.
/// Says wo's bf16 input is landed, as `attn_gate_pf` does.
pub(crate) fn gate16_done(
    exec: &GpuExecutor,
    sc: &mut super::Scratch,
    (nd, q_dim): (usize, usize),
) -> Result<bool, GpuError> {
    sc.agate_landed = false;
    if nd > 0
        && !exec.mul_sigmoid_bf16(
            &mut sc.pf_attn,
            &sc.pf_agate,
            &mut sc.pf_x16,
            nd * q_dim,
            false,
        )?
    {
        return Err(GpuError::Unsupported(
            "attention gate: slot 1109 declined the decode rows".into(),
        ));
    }
    Ok(true)
}
