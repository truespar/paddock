//! The GDN recurrent state's storage class and its planes. Qwen4 keeps the
//! state in f16 (the pack's state class 2, f32 math in registers): the decode
//! ticks and the verify forms share one pinned row, so speculation stays
//! exact, and the state's DRAM traffic and every checkpoint halve. The planes
//! stay `CudaSlice<f32>`, so allocations, zeroing and raw copies count f32
//! words (`st_words`) while the kernels take element offsets.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use paddock_models::qwen4exp::{Qwen4ExpBlock, Qwen4ExpConfig};

use super::{GpuExecutor, GpuModelError};

/// Elect the state class before the first plane is sized: f16 for Qwen4
/// unless the environment already says (`PADDOCK_DN_STATE_F16=0` pins f32),
/// f32 for every other qwen4exp model. The class is one process-global pick
/// (`dn_state_esz`), read once.
pub(super) fn elect_class(cfg: &Qwen4ExpConfig) {
    if cfg.qwen4 && std::env::var_os("PADDOCK_DN_STATE_F16").is_none() {
        crate::envset::set_env("PADDOCK_DN_STATE_F16", "1");
    }
    let class = if GpuExecutor::dn_state_esz() == 2 {
        "f16"
    } else {
        "f32"
    };
    tracing::info!("qwen4exp: GDN recurrent state {class}");
}

/// f32 words a GDN state of `elems` elements takes in its planes at the
/// state class.
pub(in crate::gpu_model::qwen4exp) fn st_words(elems: usize) -> usize {
    (elems * GpuExecutor::dn_state_esz() as usize).div_ceil(4)
}

/// Per-GDN-layer recurrent state, `[slots][v_heads][k_dim][v_dim]` at the
/// state class.
pub(super) fn alloc_recur(
    e: &Arc<GpuExecutor>,
    c: &Qwen4ExpConfig,
    slots: usize,
) -> Result<Vec<Option<CudaSlice<f32>>>, GpuModelError> {
    let state_len = st_words(slots * c.gdn_v_heads * c.gdn_k_dim * c.gdn_v_dim);
    let mut recur = Vec::with_capacity(c.n_layer);
    for li in 0..c.n_layer {
        recur.push(match c.blocks[li] {
            Qwen4ExpBlock::Gdn => Some(e.alloc(state_len)?),
            Qwen4ExpBlock::Attention => None,
        });
    }
    Ok(recur)
}
