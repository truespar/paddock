//! A lossy dense class (`PADDOCK_Q38FN_DENSE=b8|nvfp4`, the runner's
//! `dense_dtype`) is refused at load where this device would round none of a
//! model's planes, before a weight is read: a load that rounded nothing would
//! serve the exact class under the asked one's name. Where the class is
//! served the load goes past the check, here to the shards a config alone does
//! not have. Over shards whose dense planes are MXFP8, which are served as they
//! are, it is refused there.
//!
//! Light: a pack, a device and a config written here. A process reads the
//! class once: `PADDOCK_Q38FN_DENSE` picks it, b8 where it is unset.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;

/// Qwen4's shapes over four layers: all the check reads.
const CONFIG: &str = r#"{
  "model_type": "qwen4_moe",
  "text_config": {
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
    "head_dim": 256,
    "output_gate_type": "sigmoid",
    "ple_layer_ids": [2],
    "mtp_num_hidden_layers": 1,
    "bos_token_id": 248044,
    "hidden_size": 2048,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 0.000001,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "indexer_n_heads": 16,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 1000000,
    "split_ngram_parts": 2
  }
}"#;

#[test]
fn a_lossy_dense_class_is_refused_where_nothing_would_be_rounded() {
    /// The first layer's mixer plane in MXFP8, one byte of it: the check asks
    /// for its type.
    const MXFP8: &str = r#"{
      "model.language_model.layers.0.linear_attn.in_proj_qkv.weight":
        {"dtype": "F8_E4M3", "shape": [1], "data_offsets": [0, 1]},
      "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale":
        {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]}
    }"#;
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if std::env::var_os("PADDOCK_Q38FN_DENSE").is_none() {
        // SAFETY: this file's one test sets it before its one load; the engine
        // reads it at load, on this thread
        unsafe { std::env::set_var("PADDOCK_Q38FN_DENSE", "b8") };
    }
    let class = std::env::var("PADDOCK_Q38FN_DENSE").unwrap();
    let (major, minor) = exec.compute_capability();
    // where the class rounds something of these shapes: B8 where the decode
    // walks' stream takes a plane of `hidden` columns (in a development build
    // `PADDOCK_Q4X_NV4_STREAM=0` turns the stream off), NVFP4 on GB10, where
    // the class is gated
    let stream = std::env::var("PADDOCK_Q4X_NV4_STREAM").as_deref() != Ok("0");
    let served = match class.as_str() {
        "b8" => stream && exec.gemm_stream_takes(2048, 512),
        "nvfp4" | "nvf4" | "nv4" => (major, minor) == (12, 1),
        _ => true,
    };
    let dir = std::env::temp_dir().join(format!("paddock-dense-class-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": [248046, 248044]}"#,
    )
    .unwrap();
    let refusal = || match Qwen4ExpGpu::load_with_slots(&exec, &dir, 4096, 1) {
        Ok(_) => panic!("a config alone loaded"),
        Err(e) => e.to_string(),
    };
    let err = refusal();
    let mut shard = (MXFP8.len() as u64).to_le_bytes().to_vec();
    shard.extend(MXFP8.as_bytes());
    shard.extend([0u8; 2]);
    std::fs::write(dir.join("model.safetensors"), shard).unwrap();
    let over_mxfp8 = refusal();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!err.contains("qwen4exp config"), "the test's config: {err}");
    if err.contains("rebuild packs/cuda") || err.contains("pack has no") {
        common::missing(&format!("the pack's qwen4exp family: {err}"));
        return;
    }
    // (the refusal's reasons: none of the planes rounded, NVFP4 off GB10)
    let refused = err.contains("would round none") || err.contains("on GB10 (12.1) alone");
    eprintln!("{class} on {major}.{minor}: {err}");
    assert_eq!(
        refused,
        !served,
        "{class} on compute capability {major}.{minor}: the load {} ({err})",
        if refused {
            "refused a class it serves"
        } else {
            "took a class it rounds nothing of"
        }
    );
    eprintln!("{class} over MXFP8 planes: {over_mxfp8}");
    assert!(
        !served || over_mxfp8.contains("in MXFP8"),
        "{class} over MXFP8 planes: {over_mxfp8}"
    );
}
