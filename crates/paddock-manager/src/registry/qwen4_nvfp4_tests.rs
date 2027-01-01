//! Qwen 4's NVFP4 lane, NVIDIA's own export: publishing and election gates,
//! not numerical qualification (the engine's verify-exact, batch-invariance
//! and spec gates hold that).
use super::*;

const MODEL: &str = "qwen4-35b-a3b";
const FOLDER: &str = "Qwen4-35B-A3B-NVFP4";
const REVISION: &str = "00b1f612ea8c24739c2fc38d010d92ce54349e22";

#[test]
fn qwen4_nvfp4_is_pinned_complete_and_mirrored() {
    let reg = Registry::new("./models".into());
    let model = reg.catalog_of(MODEL).unwrap();
    let a = model.artifact("nvfp4").unwrap();
    assert_eq!(a.runtime.backends, ["cuda"]);
    assert!(a.runtime.checkpoint_dir && !a.runtime.experimental && a.default);
    assert_eq!(a.min_cc, Some([12, 1]));
    // the picture tower ships inside the checkpoint: no GGUF companion
    assert_eq!(a.runtime.companions.as_deref(), Some(&[][..]));
    assert_eq!(a.quant.as_deref(), Some("NVFP4"));
    let source = a.source.as_ref().unwrap();
    assert_eq!(source.repo, "nvidia/Qwen4-35B-A3B-NVFP4");
    assert_eq!(source.revision, REVISION);
    assert_eq!(source.base_model, "Qwen/Qwen4-35B-A3B");
    assert_eq!(a.files.len(), 21);
    assert_eq!(a.total_size(), 46_920_465_337);
    for f in &a.files {
        let name = f.dest.strip_prefix(&format!("{FOLDER}/")).unwrap();
        assert!(name != ".gitattributes" && !name.ends_with(".py"));
        assert_eq!(f.sha256.len(), 64);
        assert_eq!(
            f.url,
            format!("https://models.truespar.io/models/nvidia/{REVISION}/{FOLDER}/{name}")
        );
    }
    for name in (1..=4)
        .map(|s| format!("model-{s:05}-of-00004.safetensors"))
        .chain([
            "hf_quant_config.json".into(),
            "tokenizer-compat/tokenizer.json".into(),
        ])
    {
        assert!(
            a.files.iter().any(|f| f.dest == format!("{FOLDER}/{name}")),
            "{name} missing"
        );
    }
}

#[test]
fn qwen4_nvfp4_is_the_default_on_gb10_alone() {
    let reg = Registry::new("./models".into());
    let m = reg.catalog_of(MODEL).unwrap();
    let ids = |cc: Option<[u32; 2]>| -> Vec<String> {
        m.default_bundle_for_backend("cuda", cc)
            .iter()
            .map(|a| a.id.clone())
            .collect()
    };
    // GB10: NVIDIA's checkpoint, its tower inside
    assert_eq!(ids(Some([12, 1])), ["nvfp4"]);
    // a cc 12.0 card was never measured on the NVFP4 lane; it, every older
    // card and an unknown one keep the Q8_0 and its picture tower
    for cc in [Some([12, 0]), Some([8, 9]), Some([8, 6]), None] {
        assert_eq!(ids(cc), ["q8", "vision"], "{cc:?}");
    }
    assert_eq!(m.default_weights_for(Some([12, 1])).unwrap().id, "nvfp4");
    assert_eq!(m.default_weights_for(Some([12, 0])).unwrap().id, "q8");
    assert_eq!(m.default_weights_for(None).unwrap().id, "q8");
    // the Mac keeps its own lane
    assert_eq!(
        m.default_weights_for_backend("metal", None).unwrap().id,
        "mlx-4bit"
    );
}
