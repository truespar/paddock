//! Inkling 2 Mini off a GGUF export (unsloth's mainline-layout UD files):
//! every plane the export carries from the release's own bytes lands on the
//! device exactly as the release's lane lands it - the NVFP4 experts after
//! the repack out of ggml's blocks, the F32-widened planes after the exact
//! narrowing, the fused planes' bf16 rows. Heavy: `INKLING2_DIR` (the
//! release) and `INKLING2_GGUF` (the export).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu_model::inkling2::GpuInkling2;

#[test]
fn gguf_planes_are_the_release_bytes() {
    if !common::heavy() {
        return;
    }
    let Some(dir) = common::model_dir("INKLING2_DIR", &["Inkling-2-Mini"]) else {
        return;
    };
    let Some(gguf) = std::env::var_os("INKLING2_GGUF").map(std::path::PathBuf::from) else {
        common::missing("INKLING2_GGUF");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    // the export's tower beside it (`INKLING2_MMPROJ`, else none on either)
    let mmproj = std::env::var_os("INKLING2_MMPROJ").map(std::path::PathBuf::from);
    if mmproj.is_none() {
        unsafe { std::env::set_var("PADDOCK_NO_VISION", "1") };
    }
    let release = {
        let m = GpuInkling2::load(exec.clone(), &dir, 4096, 512, 1).expect("release");
        m.plane_digests().expect("release digests")
    };
    let export = {
        let m = GpuInkling2::load_gguf(exec.clone(), &gguf, mmproj.as_deref(), None, 4096, 512, 1)
            .expect("gguf");
        m.plane_digests().expect("gguf digests")
    };
    assert_eq!(release.len(), export.len(), "plane lists differ in length");
    let mut off = Vec::new();
    for ((rn, rh), (gn, gh)) in release.iter().zip(&export) {
        assert_eq!(rn, gn, "plane order");
        if rh != gh {
            off.push(rn.clone());
        }
    }
    eprintln!(
        "GGUF planes: {} of {} identical to the release's",
        release.len() - off.len(),
        release.len()
    );
    assert!(off.is_empty(), "planes off the release's bytes: {off:?}");
}
