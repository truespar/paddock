//! A prompt walk's MoE layers over halves: the mix in front lands the block
//! input in f16, and in the NVFP4 rows the routed experts read it in. The
//! router and the shared expert take the halves, or the same rows in s8 in one
//! launch ([`MoeWalkW::S8`]), and the routed experts' call (gpu/moe_walk.rs)
//! sums a token's picks on the chip and lands the block's output with the
//! shared expert's row in it. The passes it stands for
//! (moe_layer.rs; they stay for every other model and walk) pass a token's
//! eight partials through the memory, the shared expert's rows four times in
//! f32 and the sum twice.
//!
//! The device and the layer's planes elect it at load ([`MoeW::walk`]) and no
//! walk's width does, so a prompt's rows are one class however they come
//! (inv.rs).

use super::super::{MoeW, MoeWalkW};
use super::*;
use crate::gpu::MoeWalkRows;

/// What the mix in front of the layer lands for it, where the walk runs the
/// layer so; `None` where it does not.
pub(super) fn reads(w: &MoeW, sc: &Scratch, stage: &DenseStage) -> Option<BiReads> {
    let ExpertSeats::Nvf4 { cal: Some(cal), .. } = &w.seats else {
        return None;
    };
    sc.moe_walk.as_ref().filter(|_| stage.inv && sc.h16)?;
    let codes = sc.halves.as_ref()?.codes.is_some();
    let rows = match w.walk.as_ref()? {
        MoeWalkW::Halves { .. } => BiReads::HALVES,
        MoeWalkW::S8 { .. } if codes => BiReads::S8,
        MoeWalkW::S8 { .. } => return None,
    };
    Some(BiReads {
        nvf4: Some(cal.gs_in),
        ..rows
    })
}

/// The layer over the walk's `n` rows, from the block input's halves to the
/// block output's ([`Halves`]).
pub(super) fn run(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &MoeW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
) -> Result<(), GpuModelError> {
    let declined = || GpuModelError::Unsupported("a MoE layer without its halves".into());
    let (
        Some(planes),
        ExpertSeats::Nvf4 {
            gate,
            up,
            down,
            cal: Some(cal),
        },
    ) = (&w.walk, &w.seats)
    else {
        return Err(declined());
    };
    let Scratch {
        halves: Some(Halves { bi, out, codes, .. }),
        moe_walk: Some(room),
        xq4_ready,
        d_bi,
        d_xq4,
        d_xs4,
        d_logits,
        d_zero_bias,
        d_idx,
        d_topw,
        ..
    } = sc
    else {
        return Err(declined());
    };
    let (h, ne) = (c.hidden, c.n_expert);
    if !std::mem::take(xq4_ready) {
        // (a mix in passes lands f32 rows)
        e.quantize_nvf4_gs(d_bi, d_xq4, d_xs4, n * h, cal.gs_in)?;
    }
    // the router, the shared expert's gate its last output, and that expert's
    // own gate and up
    let stride = match (planes, codes) {
        (MoeWalkW::Halves { router, gate_up }, _) => {
            if !e.f16_gemm_inv(router, 0, bi, d_logits, h, ne + 1, n, 0.0)? {
                return Err(declined());
            }
            pm_lap(e, "router");
            e.f16_gemm_h_swiglu(gate_up, bi, &mut stage.x16, n)?;
            ne + 1
        }
        (MoeWalkW::S8 { router, gate, up }, Some(codes)) => {
            let lands = [
                S8Land::Gated(gate, up, &mut stage.x16),
                S8Land::F32(router, &mut *d_logits),
            ];
            e.pf_tile(&codes.bi, lands, n)?;
            router.stride()
        }
        _ => return Err(declined()),
    };
    // (nobody reads the block input's halves any more, whose place its rows take)
    w.sh_down.land_f16(e, &stage.x16, bi, n)?;
    pm_lap(e, "shared");
    if !e.moe_topk_batch_s(
        d_logits,
        d_zero_bias,
        ne,
        stride,
        c.n_active,
        d_idx,
        d_topw,
        n,
    )? {
        return Err(declined());
    }
    pm_lap(e, "topk");
    e.nvf4_moe_walk(
        [(gate, &cal.gate_s2), (up, &cal.up_s2), (down, &cal.down_s2)],
        &cal.gs_mid,
        &MoeWalkRows {
            picks: (d_idx, d_topw),
            x: (d_xq4, d_xs4),
            shared: bi,
            gates: (d_logits, ne, stride),
        },
        out,
        room,
        n,
    )?;
    pm_lap(e, "moe-routed");
    sc.out_h16 = true;
    Ok(())
}
