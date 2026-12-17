//! Qwen4's GDN state band holds the state in f16 (forward/gdn_band.rs), so it
//! serves the f16 class alone: under another a decode tick would round the
//! state where no prompt walk does. A load whose state is pinned to f32
//! (`PADDOCK_DN_STATE_F16=0`, the engine's own election) keeps its decode
//! walks on the slots' planes. The band is elected on GB10 alone, so on
//! another device this holds by the pack's decline as well.
//!
//! Heavy: `QWEN4_FP8_DIR` or `QWEN4_NVFP4_DIR=<a Qwen4 checkpoint dir>`.

mod common;

use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;

#[test]
fn a_state_pinned_to_f32_stays_off_the_band() {
    if !common::heavy() {
        return;
    }
    let Some(dir) = ["QWEN4_FP8_DIR", "QWEN4_NVFP4_DIR"]
        .iter()
        .find_map(std::env::var_os)
        .map(std::path::PathBuf::from)
    else {
        common::missing("QWEN4_FP8_DIR or QWEN4_NVFP4_DIR");
        return;
    };
    // SAFETY: this binary's one test, before anything reads the class (the
    // engine reads it once, OnceLock)
    unsafe { std::env::set_var("PADDOCK_DN_STATE_F16", "0") };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 4096, 2).expect("load checkpoint");
    assert_eq!(GpuExecutor::dn_state_esz(), 4, "the state is pinned to f32");
    assert!(
        !m.gdn_state_banded(),
        "decode walks keep an f32 state on the slots' planes, not the f16 band"
    );
}
