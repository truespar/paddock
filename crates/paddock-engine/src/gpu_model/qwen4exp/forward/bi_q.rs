//! The block input's int8 rows, quantized once. Every Q8_0 plane that reads
//! `d_bi` at prefill width (GDN z and qkv, attention q / k / v, the shared
//! expert's gate and up, the routed pair) quantized it again inside its own
//! GEMM - the same bytes up to five times a sublayer, ~165 us each on a
//! 4096-row walk. [`bi_preq`] writes them into `d_hcq` once (free between
//! the hc mix's GEMMs and the next combine, which refills it) and
//! [`bi_matmul`] takes the plane's pre-quantized rung off them - the element
//! K order is the chunked GEMM's, so the outputs are bit-identical.

use super::*;

/// `PADDOCK_Q4X_NO_BI_PREQ` quantizes per plane again (A/B).
pub(super) fn bi_preq_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_NO_BI_PREQ").is_none())
}

/// Quantize `d_bi` ([n][hidden]) into `d_hcq` when every plane in `planes`
/// takes the pre-quantized rung at this width; whether it did.
pub(super) fn bi_preq(
    e: &GpuExecutor,
    sc: &mut Scratch,
    planes: &[&DensePlane],
    hidden: usize,
    n: usize,
    stage: &mut DenseStage,
) -> Result<bool, GpuModelError> {
    // rows the up + mix already landed (slot 1083) are taken once
    let ready = std::mem::take(&mut stage.bi_q_ready);
    if !bi_preq_enabled()
        || planes.is_empty()
        || !planes.iter().all(|p| p.takes_preq_mmq(e, n, stage))
        || sc.d_hcq.len() < super::super::hc_preq_bytes(hidden, n)
    {
        return Ok(false);
    }
    if !ready {
        e.quantize_q8_mmq(&sc.d_bi, &mut sc.d_hcq, hidden, n)?;
    }
    Ok(true)
}

/// `p`'s GEMM off the block input: its pre-quantized rung off `bi_q` when
/// [`bi_preq`] filled it, else the plane's own path off `bi`.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub(super) fn bi_matmul(
    e: &GpuExecutor,
    p: &DensePlane,
    bi: &CudaSlice<f32>,
    bi_q: Option<&CudaSlice<u8>>,
    out: &mut CudaSlice<f32>,
    n: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuModelError> {
    if let Some(q) = bi_q
        && p.matmul_preq_mmq(e, q, out, n, stage)?
    {
        return Ok(());
    }
    p.matmul(e, bi, out, n, stage)?;
    Ok(())
}

/// The attention's joint q | gate projection, split per head into `q` and
/// `gate`: off the pre-quantized rung the GEMM's epilogue lands the two planes
/// itself (slot 1082 - the same values, and the split's full round trip of
/// the plane goes); otherwise `p`'s GEMM into `qg` and the split. `p` None:
/// a fused projection already wrote `qg`.
#[allow(clippy::too_many_arguments)]
pub(super) fn qg_split(
    e: &GpuExecutor,
    p: Option<&DensePlane>,
    bi: &CudaSlice<f32>,
    bi_q: Option<&CudaSlice<u8>>,
    (qg, q, gate): (
        &mut CudaSlice<f32>,
        &mut CudaSlice<f32>,
        &mut CudaSlice<f32>,
    ),
    n: usize,
    (nh, hd): (usize, usize),
    stage: &mut DenseStage,
) -> Result<(), GpuModelError> {
    if let Some(p) = p {
        if let Some(yq) = bi_q
            && p.matmul_preq_mmq_2seg(e, yq, q, gate, hd, n, stage)?
        {
            return Ok(());
        }
        bi_matmul(e, p, bi, bi_q, qg, n, stage)?;
    }
    e.split_qg(qg, q, gate, n, nh, hd)?;
    Ok(())
}

/// Whether a pass may hand its projection mmq rows instead of the f32 plane
/// a probe would read (`PADDOCK_Q38FN_DUMP` keeps the planes).
fn rows_ok(e: &GpuExecutor, p: &DensePlane, n: usize, stage: &DenseStage) -> bool {
    bi_preq_enabled() && p.takes_preq_mmq(e, n, stage) && !Dump::arm(n).on()
}

/// The GDN layer's tail: its gated norm (unless the walk already ran it,
/// `norm == false`) and the out projection into `d_mix`. When the projection
/// takes pre-quantized rows the norm writes them itself (slot 1075) into
/// `d_hcq` - the f32 plane and its quantize never run; the GEMM's input is
/// those bytes either way.
#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_norm_out(
    e: &GpuExecutor,
    sc: &mut Scratch,
    norm_w: &CudaSlice<f32>,
    out: &DensePlane,
    norm: bool,
    n: usize,
    hv: usize,
    vd: usize,
    eps: f32,
    stage: &mut DenseStage,
) -> Result<(), GpuModelError> {
    if norm
        && rows_ok(e, out, n, stage)
        && sc.d_hcq.len() >= super::super::hc_preq_bytes(hv * vd, n)
        && e.q4x_gdn_gated_norm_q8mmq(&sc.d_dattn, &sc.d_zg, norm_w, &mut sc.d_hcq, n, hv, vd, eps)?
    {
        if !out.matmul_preq_mmq(e, &sc.d_hcq, &mut sc.d_mix, n, stage)? {
            return Err(GpuModelError::Unsupported(
                "gdn out projection declined the rows it was sized for".into(),
            ));
        }
        return Ok(());
    }
    if norm {
        e.q4x_gdn_gated_norm(
            &sc.d_dattn,
            &sc.d_zg,
            norm_w,
            &mut sc.d_core,
            None,
            n * hv,
            vd,
            eps,
        )?;
    }
    out.matmul(e, &sc.d_core, &mut sc.d_mix, n, stage)?;
    Ok(())
}

/// The attention layer's tail: the output's sigmoid gate and the o
/// projection into `d_mix` - through the projection's mmq rows written by the
/// gate itself (slot 1076) when it takes them.
pub(super) fn attn_gate_out(
    e: &GpuExecutor,
    sc: &mut Scratch,
    o: &DensePlane,
    n: usize,
    q_dim: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuModelError> {
    if rows_ok(e, o, n, stage)
        && sc.d_hcq.len() >= super::super::hc_preq_bytes(q_dim, n)
        && e.q4x_mul_sigmoid_q8mmq(&sc.d_attn, &sc.d_agate, &mut sc.d_hcq, q_dim, n)?
    {
        if !o.matmul_preq_mmq(e, &sc.d_hcq, &mut sc.d_mix, n, stage)? {
            return Err(GpuModelError::Unsupported(
                "attention o projection declined the rows it was sized for".into(),
            ));
        }
        return Ok(());
    }
    e.mul_sigmoid(&mut sc.d_attn, &sc.d_agate, n * q_dim)?;
    o.matmul(e, &sc.d_attn, &mut sc.d_mix, n, stage)?;
    Ok(())
}

/// The shared expert's SwiGLU and down projection into `d_shd`: SwiGLU fused
/// into the down's mmq rows (`quantize_q8_mmq_swiglu`, pd_swiglu's formula)
/// when the plane takes them, else the f32 activation and the plane's GEMM.
pub(super) fn swiglu_down(
    e: &GpuExecutor,
    sc: &mut Scratch,
    down: &DensePlane,
    n: usize,
    ff: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuModelError> {
    if rows_ok(e, down, n, stage)
        && sc.d_hcq.len() >= super::super::hc_preq_bytes(ff, n)
        && e.kernels()
            .is_ok_and(|k| k.quantize_q8_mmq_swiglu.is_some())
    {
        e.quantize_q8_mmq_swiglu(&sc.d_shg, &sc.d_shu, &mut sc.d_hcq, ff, n)?;
        if !down.matmul_preq_mmq(e, &sc.d_hcq, &mut sc.d_shd, n, stage)? {
            return Err(GpuModelError::Unsupported(
                "shared down declined the rows it was sized for".into(),
            ));
        }
        return Ok(());
    }
    e.swiglu(&mut sc.d_shg, &sc.d_shu, n * ff)?;
    down.matmul(e, &sc.d_shg, &mut sc.d_shd, n, stage)?;
    Ok(())
}
