//! The GDN prefill's input pass on the single-sequence walk
//! (`Phase::Prefill`): the walk's qkv rows through the causal conv + SiLU and
//! the split into the recurrence's operands, then the conv window the walk
//! leaves (and its in-walk checkpoints' windows). Where the pack has slots
//! 1060 / 1061 and the segment walk serves the layer, ONE pass writes q / k /
//! v and the walk's per-(token, head) records (`d_dnrn`) - bit for bit the
//! conv, split-widen and prep chain, which moved the qkv plane through three
//! passes (~3.2 ms a layer of a 4096-row walk on GB10, at the memory roof).

use cudarc::driver::CudaSlice;

use super::{GpuExecutor, GpuModelError, Qwen4ExpConfig, Scratch};

/// `PADDOCK_Q4X_NO_GDN_INPASS` keeps the conv / split / prep chain (A/B).
pub(super) fn inpass_pinned_off() -> bool {
    paddock_models::dev_var_os!("PADDOCK_Q4X_NO_GDN_INPASS").is_some()
}

/// The shapes slots 1060 and 1077 are written for: four taps, and one, two or
/// four value heads to a key head. The conv / split / prep chain takes any.
pub(super) fn inpass_shape(c: &Qwen4ExpConfig) -> bool {
    c.gdn_conv == 4 && [1, 2, 4].iter().any(|g| c.gdn_v_heads == g * c.gdn_k_heads)
}

/// Whether the single-sequence walk's GDN inputs take slot 1060: the
/// segment walk serves the layer (128-wide heads, more than one row) and
/// the pack carries the pass and its walk. Must match the recurrence's own
/// election in `gdn_pass` - the records are only the segment walk's.
pub(super) fn inpass_route(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    n: usize,
    forked: bool,
    // a batch-invariant prompt walk (`DenseStage::inv`): one row too
    inv: bool,
) -> bool {
    (n > 1 || inv)
        && !forked
        && c.gdn_k_dim == 128
        && c.gdn_v_dim == c.gdn_k_dim
        && inpass_shape(c)
        && super::super::gdn_seg_enabled()
        && e.has_gated_delta_recurrent_seg()
        && e.has_q4x_gdn_inpass()
        && !inpass_pinned_off()
}

/// The `Phase::Prefill` input arm. With `inpass` (see [`inpass_route`]) the
/// gates are computed first and slot 1060 writes `d_dq` / `d_dk` / `d_dv`
/// and the walk's records; otherwise the conv lands in `d_conv` for the
/// split. Either way the slot's window then holds the walk's last k-1
/// pre-conv rows. Returns whether the operands are complete (the split and
/// the gates are then done).
#[allow(clippy::too_many_arguments)]
pub(super) fn prefill_inputs(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::GdnW,
    sc: &mut Scratch,
    win: &mut CudaSlice<f32>,
    n: usize,
    slot: usize,
    row0: usize,
    inpass: bool,
    cuts: &[(usize, u32)],
    sink: Option<&mut super::super::prefix::CkptSink<'_>>,
    gdn_ord: usize,
) -> Result<bool, GpuModelError> {
    let (hv, kd, vd) = (c.gdn_v_heads, c.gdn_k_dim, c.gdn_v_dim);
    let (qkv_rows, km1) = (c.gdn_qkv_rows(), c.gdn_conv - 1);
    let mut done = false;
    if inpass {
        e.delta_gate_ab(
            &sc.d_ab,
            &w.ssm_a.buf,
            &w.dt_bias.buf,
            &mut sc.d_g,
            &mut sc.d_beta,
            n,
            hv,
        )?;
        let Scratch {
            d_qkv,
            d_g,
            d_beta,
            d_dq,
            d_dk,
            d_dv,
            d_dnrn,
            ..
        } = sc;
        // a continued span's first k-1 rows read the window before it
        let wv = (row0 > 0).then_some((&*win, slot * km1 * qkv_rows));
        done = e.q4x_gdn_inpass(
            d_qkv,
            &w.conv.buf,
            wv,
            d_g,
            d_beta,
            d_dq,
            d_dk,
            d_dv,
            d_dnrn,
            n,
            c.gdn_conv,
            (c.gdn_k_heads, hv, kd, vd),
            w.tiled_heads,
        )?;
    }
    if !done {
        e.causal_conv1d_silu(
            &sc.d_qkv,
            &w.conv.buf,
            &mut sc.d_conv,
            n,
            qkv_rows,
            c.gdn_conv,
        )?;
    }
    // window = the last k-1 PRE-conv rows, oldest first (conv_step's
    // contract); a short prompt lands at the tail over the reset zeros
    let wbase = slot * km1 * qkv_rows;
    if row0 > 0 {
        let m = n.min(km1);
        let Scratch {
            d_qkv,
            d_conv,
            d_gdn_ext_in,
            d_gdn_ext_out,
            ..
        } = sc;
        if !done {
            // a continued sequence: the fresh conv above zero-padded the
            // span's first k-1 rows; recompute them over [window ; rows]
            // (the whole-sequence conv bit for bit) - slot 1060 reads the
            // window for those taps itself
            e.copy_region(win, wbase, d_gdn_ext_in, 0, km1 * qkv_rows)?;
            e.copy_region(d_qkv, 0, d_gdn_ext_in, km1 * qkv_rows, m * qkv_rows)?;
            e.causal_conv1d_silu(
                d_gdn_ext_in,
                &w.conv.buf,
                d_gdn_ext_out,
                km1 + m,
                qkv_rows,
                c.gdn_conv,
            )?;
            e.copy_region(d_gdn_ext_out, km1 * qkv_rows, d_conv, 0, m * qkv_rows)?;
        }
        // then the window SHIFTS - a span shorter than the window keeps its
        // tail
        if n >= km1 {
            e.copy_region(d_qkv, (n - km1) * qkv_rows, win, wbase, km1 * qkv_rows)?;
        } else {
            let keep = km1 - n;
            e.copy_region(win, wbase + n * qkv_rows, d_gdn_ext_in, 0, keep * qkv_rows)?;
            e.copy_region(d_qkv, 0, d_gdn_ext_in, keep * qkv_rows, n * qkv_rows)?;
            e.copy_region(d_gdn_ext_in, 0, win, wbase, km1 * qkv_rows)?;
        }
    } else if n >= km1 {
        e.copy_region(&sc.d_qkv, (n - km1) * qkv_rows, win, wbase, km1 * qkv_rows)?;
    } else {
        e.copy_region(
            &sc.d_qkv,
            0,
            win,
            wbase + (km1 - n) * qkv_rows,
            n * qkv_rows,
        )?;
    }
    // in-walk checkpoints: the window a walk ending at each cut row would
    // leave (the last k-1 pre-conv rows before it)
    if let Some(sk) = sink {
        for &(rc, idx) in cuts {
            debug_assert!(rc >= km1 && rc <= n, "cut row {rc} of a {n}-row walk");
            let off = sk.win_off(idx, gdn_ord);
            e.copy_region(
                &sc.d_qkv,
                (rc - km1) * qkv_rows,
                &mut *sk.pool,
                off,
                km1 * qkv_rows,
            )?;
        }
    }
    Ok(done)
}
