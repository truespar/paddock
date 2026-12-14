//! Qwen 4's Mac lane: publishing, platform and memory-pricing gates, not
//! numerical qualification (that lives in paddock-metal's parity tests).
use super::*;

const MODEL: &str = "qwen4-35b-a3b";
const ARTIFACT: &str = "mlx-4bit";
const FOLDER: &str = "Qwen4-35B-A3B-MLX-4bit";
const REVISION: &str = "8f55c0174eea7d6ee46ccaefdc1b59b219800209";

#[test]
fn qwen4_mlx_bundle_is_pinned_complete_and_mac_only() {
    let reg = Registry::new("./models".into()).with_backend("metal");
    let model = reg.catalog_of(MODEL).unwrap();
    let a = model.artifact(ARTIFACT).unwrap();
    assert_eq!(a.runtime.backends, ["metal"]);
    assert!(a.runtime.checkpoint_dir && !a.runtime.experimental && !a.default);
    assert_eq!(a.runtime.companions.as_deref(), Some(&[][..]));
    assert_eq!(a.quant.as_deref(), Some("MLX-AFFINE-4-G64"));
    let caps = a.capabilities(model);
    assert!(caps.iter().any(|c| c == "vision"));
    assert!(!caps.iter().any(|c| c == "speculative"));
    let source = a.source.as_ref().unwrap();
    assert_eq!(source.repo, "mlx-community/Qwen4-35B-A3B-4bit");
    assert_eq!(source.revision, REVISION);
    assert_eq!(source.base_model, "Qwen/Qwen4-35B-A3B");
    assert_eq!(a.files.len(), 19);
    assert_eq!(a.total_size(), 32_179_125_734);
    for f in &a.files {
        let name = f.dest.strip_prefix(&format!("{FOLDER}/")).unwrap();
        assert!(!name.contains('/') && name != ".gitattributes");
        assert_eq!(f.sha256.len(), 64);
        let expected = if name == "LICENSE" {
            "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/LICENSE".to_string()
        } else {
            format!(
                "https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/resolve/{REVISION}/{name}"
            )
        };
        assert_eq!(f.url, expected);
    }
    for shard in 1..=7 {
        assert!(
            a.files
                .iter()
                .any(|f| f.dest == format!("{FOLDER}/model-{shard:05}-of-00007.safetensors"))
        );
    }
    // The Mac picks this lane on its own: the GGUF and FP8 lanes are CUDA's.
    assert_eq!(
        model.default_weights_for_backend("metal", None).unwrap().id,
        ARTIFACT
    );
    let (_, mmproj, mtp) = reg.planned_paths(MODEL, Some(ARTIFACT)).unwrap();
    assert!(mmproj.is_none() && mtp.is_none(), "the tower is bundled");
    let cuda = reg.with_backend("cuda");
    assert!(cuda.planned_paths(MODEL, Some(ARTIFACT)).is_none());
}

#[test]
fn qwen4_mlx_estimate_covers_the_measured_peaks() {
    let reg = Registry::new("./models".into()).with_backend("metal");
    let model = reg.catalog_of(MODEL).unwrap();
    let a = model.artifact(ARTIFACT).unwrap();
    let env = paddock_estimator::Envelope {
        concurrency: 4,
        kv_dtype: a
            .runtime
            .estimate_kv_dtype(paddock_estimator::KvDtype::Fp8E4m3),
        spec: None,
        offload: None,
    };
    let device = paddock_estimator::Device {
        free_bytes: 120 << 30,
        total_bytes: 128 << 30,
    };
    // Native device bytes on an M5 Max, four slots: loaded with the tower,
    // plus the 3,458,285,584-byte peak of four concurrent largest pictures.
    for (ctx, loaded) in [(32768u64, 37_602_903_612u64), (131072, 47_367_439_932)] {
        for vision in [true, false] {
            let tower = crate::estimate::towers_bytes_for(model, &reg, Some(a), vision, None);
            let mut shape = a
                .shape
                .clone()
                .unwrap()
                .into_model_shape(tower, a.workspace.unwrap_or(0));
            a.runtime.memory.as_ref().unwrap().apply(&mut shape);
            shape.max_ctx = shape.max_ctx.min(ctx);
            crate::estimate::metal_cache_shape(&mut shape, model, Some(a), &env);
            let e = crate::estimate::backend_estimate("metal", &shape, &env, &device);
            assert_eq!(e.max_ctx, ctx);
            let priced = e.resident + e.kv_pool;
            let native = if vision {
                loaded + 3_458_285_584
            } else {
                loaded - 899_263_424
            };
            assert!(
                priced >= native,
                "ctx {ctx} vision {vision}: {priced} < {native}"
            );
            // Beyond the estimator's global allowances (the fixed reserve and
            // allocator slack every model carries), this artifact's own terms
            // stay within 10% of what the engine allocated.
            let own = priced - e.overhead_parts.fixed - e.overhead_parts.allocator_slack;
            assert!(
                own < native + native / 10,
                "ctx {ctx} vision {vision}: {own} overprices {native}"
            );
        }
    }
}
