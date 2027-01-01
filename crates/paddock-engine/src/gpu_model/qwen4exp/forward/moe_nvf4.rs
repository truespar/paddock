//! The routed experts of an NVFP4 seat at batched widths: the sorted W4A4
//! pair (gate|up, then down) and the fold of its partials.
//!
//! Two kernel pairs land it. The ring pair (slots 1184 / 1185) is elected
//! where it was measured; elsewhere, and for a shape it declines, the 32-row
//! tiles of slots 631 / 1084 and 408 do. A tick or a verify round takes the
//! ring over the same 32-row blocks with f32 partials: the tiles' bits, so
//! nothing that compares widths can tell. A batch-invariant prompt walk takes
//! it over 64-row blocks with f16 partials, at every width: half the bytes to
//! scatter, which then fold out of L2 together with the shared expert's gated
//! row (slot 1074), as the Q8_0 seats' do.

use cudarc::driver::CudaSlice;

use super::{GpuExecutor, GpuModelError, Qwen4ExpConfig, Scratch, grp_align_blocks};
use crate::gpu::Nvf4MoePlane;
use crate::gpu_model::qwen4exp::Nvf4MoeCal;

/// Rows a block of the prompt walk's ring; the tiles and a tick's ring: 32.
const WIDE_BM: usize = 64;

/// Whether this card runs the rings. `PADDOCK_Q4X_NVF4_RING=0/1` pins it.
fn elected(e: &GpuExecutor, c: &Qwen4ExpConfig) -> bool {
    e.has_nvf4_moe_ring()
        && c.hidden.is_multiple_of(256)
        && match paddock_models::dev_var!("PADDOCK_Q4X_NVF4_RING").as_deref() {
            Ok("0") => false,
            Ok(_) => true,
            Err(_) => e.compute_capability() == (12, 0),
        }
}

/// Entries of the sorted planes (`d_srow32`, `d_sslot32`, and the rows of
/// `d_nfq` / `d_nfs`) for `pairs` routed picks: the widest block's padding.
pub(super) fn sorted_rows(pairs: usize, n_expert: usize) -> usize {
    [32, WIDE_BM]
        .map(|bm| grp_align_blocks(pairs, n_expert, bm) * bm)
        .into_iter()
        .max()
        .unwrap_or(0)
}

/// Floats of `d_nvf4_part` a token takes: one f32 partial a pick. (A prompt
/// walk's f16 ones take half.)
pub(super) fn part_floats(c: &Qwen4ExpConfig) -> usize {
    c.n_active * c.hidden
}

/// The pair over `n` rows of `d_bi`, routed by `d_idx` / `d_topw`. `tail`: the
/// caller can fold f16 partials (`moe_slot_combine_gated_h16` over
/// `d_nvf4_part`). True = it has to; false = the experts' sum is in `d_mix`.
///
/// A walk wider than the partial plane goes in token waves of its width.
/// Every op here is per token (the nvfp4 quantize, each output row's K loop,
/// the fold), so a wave's rows are bit-identical to the whole walk's.
#[allow(clippy::too_many_arguments)]
pub(super) fn pair(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    (gate, up, down): (&Nvf4MoePlane, &Nvf4MoePlane, &Nvf4MoePlane),
    cal: Option<&Nvf4MoeCal>,
    sc: &mut Scratch,
    n: usize,
    tail: bool,
) -> Result<bool, GpuModelError> {
    let (h, k) = (c.hidden, c.n_active);
    match cal {
        Some(cal) => {
            e.quantize_nvf4_gs(&sc.d_bi, &mut sc.d_xq4, &mut sc.d_xs4, n * h, cal.gs_in)?
        }
        None => e.quantize_nvf4(&sc.d_bi, &mut sc.d_xq4, &mut sc.d_xs4, n * h)?,
    }
    // the down's K is the experts' inner width (a rank's share of it)
    let ring = elected(e, c) && down.in_dim.is_multiple_of(256) && down.in_dim <= 1024;
    if ring && tail && wide_ring(e, c, (gate, up, down), cal, sc, n)? {
        return Ok(true);
    }
    let wave_max = sc.d_nvf4_part.len() / part_floats(c);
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
        if !(ring && gu_ring(e, (gate, up), cal, sc, (nb, 32), t0)?) {
            gu_tiles(e, (gate, up), cal, sc, nb, t0)?;
        }
        if !(ring && down_ring(e, down, cal, sc, k, (nb, false), (t0, m))?) {
            down_tiles(e, down, cal, sc, k, nb, t0)?;
        }
        // the INIT twin: residual = sum. The plain `moe_slot_combine`
        // ACCUMULATES, so using it here added every layer's MoE on top of the
        // previous layer's stale d_mix - coherent-looking text that drifts.
        e.moe_slot_combine_init_at(&sc.d_nvf4_part, &mut sc.d_mix, t0, h, k, m)?;
        t0 += m;
    }
    Ok(false)
}

/// A prompt walk's whole width in one wave (f16 partials take half the
/// plane), left unfolded. False = declined with nothing the tiles read
/// touched: they stage every plane this one does themselves.
fn wide_ring(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    (gate, up, down): (&Nvf4MoePlane, &Nvf4MoePlane, &Nvf4MoePlane),
    cal: Option<&Nvf4MoeCal>,
    sc: &mut Scratch,
    n: usize,
) -> Result<bool, GpuModelError> {
    let k = c.n_active;
    let nb = grp_align_blocks(n * k, c.n_expert, WIDE_BM);
    e.moe_align_bm(
        &sc.d_idx,
        &mut sc.d_srow32,
        &mut sc.d_sslot32,
        &mut sc.d_bexp32,
        n,
        k,
        c.n_expert,
        WIDE_BM,
        nb,
    )?;
    Ok(gu_ring(e, (gate, up), cal, sc, (nb, WIDE_BM), 0)?
        && down_ring(e, down, cal, sc, k, (nb, true), (0, n))?)
}

fn gu_ring(
    e: &GpuExecutor,
    (gate, up): (&Nvf4MoePlane, &Nvf4MoePlane),
    cal: Option<&Nvf4MoeCal>,
    sc: &mut Scratch,
    blocks: (usize, usize),
    t0: usize,
) -> Result<bool, GpuModelError> {
    Ok(e.nvf4_moe_gu_swiglu_ring(
        gate,
        up,
        cal.map(|c| (&c.gate_s2, &c.up_s2, &c.gs_mid)),
        (&sc.d_srow32, &sc.d_bexp32),
        (&sc.d_xq4, &sc.d_xs4),
        (&mut sc.d_nfq, &mut sc.d_nfs),
        blocks,
        t0,
    )?)
}

fn down_ring(
    e: &GpuExecutor,
    down: &Nvf4MoePlane,
    cal: Option<&Nvf4MoeCal>,
    sc: &mut Scratch,
    k: usize,
    blocks: (usize, bool),
    rows: (usize, usize),
) -> Result<bool, GpuModelError> {
    let s2: Option<&CudaSlice<f32>> = cal.map(|c| &c.down_s2);
    let (nb, half) = blocks;
    Ok(e.nvf4_moe_down_ring(
        down,
        s2,
        (&sc.d_srow32, &sc.d_sslot32, &sc.d_bexp32),
        &sc.d_topw,
        (&sc.d_nfq, &sc.d_nfs),
        &mut sc.d_nvf4_part,
        k,
        (nb, if half { 64 } else { 32 }, half),
        rows,
    )?)
}

fn gu_tiles(
    e: &GpuExecutor,
    (gate, up): (&Nvf4MoePlane, &Nvf4MoePlane),
    cal: Option<&Nvf4MoeCal>,
    sc: &mut Scratch,
    nb: usize,
    t0: usize,
) -> Result<(), GpuModelError> {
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
    Ok(())
}

fn down_tiles(
    e: &GpuExecutor,
    down: &Nvf4MoePlane,
    cal: Option<&Nvf4MoeCal>,
    sc: &mut Scratch,
    k: usize,
    nb: usize,
    t0: usize,
) -> Result<(), GpuModelError> {
    match cal {
        Some(cal) => e.nvf4_moe_down_bs_cal_at(
            down,
            &cal.down_s2,
            (&sc.d_srow32, &sc.d_sslot32, &sc.d_bexp32),
            &sc.d_topw,
            (&sc.d_nfq, &sc.d_nfs),
            &mut sc.d_nvf4_part,
            (k, k, 0),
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
            k,
            0,
            nb,
            t0,
        )?,
    }
    Ok(())
}
