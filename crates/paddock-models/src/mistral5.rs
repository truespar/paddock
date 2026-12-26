//! Mistral 5 Nano checkpoint contract (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
//! Mistral's consolidated format: `params.json` + `tekken.json` +
//! `consolidated-*.safetensors`) - what the CUDA lane loads.
//!
//! The model: 72 sublayers in a Megatron hybrid pattern - 32 Gated DeltaProduct
//! linear-attention mixers (`M`), 8 sparse MQA mixers with a lightning indexer
//! (`*`, DSA), 28 latent MoE FFNs (`E`, 512 experts top 10 over a 768-wide
//! latent, a shared expert beside) and 4 dense FFNs (`-`) - over a 3-stream
//! wide residual, plus one MTP layer run 3 deep. Routed experts ship MXFP4
//! (E8M0 per 32); the attention, shared-expert, dense-FFN and MTP-input planes
//! ship bf16 beside a power-of-two `qscale_weight` per 32 inputs and serve
//! MXFP8; everything else is bf16. Study references: Mistral's vLLM fork
//! (`mistral_large5`) and llama.cpp's `nemochonk` graph.
//!
//! Every switch the engine hard-codes is checked here, so a sibling (Flash's
//! 422B geometry, a different update count or routing rule) fails at load
//! instead of decoding with the wrong shapes.
use serde_json::{Value, json};
use std::path::Path;

pub const WIDTH: usize = 3072;
pub const SUBLAYERS: usize = 72;
pub const VOCAB: usize = 262144;
pub const EPS: f32 = 1e-5;
/// The wide residual's stream count and the retention's ceiling.
pub const STREAMS: usize = 3;
pub const MAX_FORGET: f32 = 0.1;

/// Sparse MQA: 16 query heads over ONE key / value head of 256, no positions.
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 256;
/// The lightning indexer: 4 heads of 128 over a 128-wide key, top 2048 keys.
pub const IDX_HEADS: usize = 4;
pub const IDX_DIM: usize = 128;
pub const IDX_TOPK: usize = 2048;
pub const IDX_EPS: f32 = 1e-6;

/// Gated DeltaProduct: 24 heads, keys 128, values 64, three Householder
/// (delta-rule) updates a token, a causal conv of 4 taps over q | k | v.
pub const GDP_HEADS: usize = 24;
pub const GDP_DK: usize = 128;
pub const GDP_DV: usize = 64;
pub const GDP_UPDATES: usize = 3;
pub const GDP_CONV: usize = 4;
/// q | k (x3) | v (x3) channels the conv runs over.
pub const GDP_Q: usize = GDP_HEADS * GDP_DK;
pub const GDP_K: usize = GDP_HEADS * GDP_UPDATES * GDP_DK;
pub const GDP_V: usize = GDP_HEADS * GDP_UPDATES * GDP_DV;
pub const GDP_CHANNELS: usize = GDP_Q + GDP_K + GDP_V;
/// The output gate / RMSNorm width (heads x values).
pub const GDP_OUT: usize = GDP_HEADS * GDP_DV;

/// Latent MoE.
pub const EXPERTS: usize = 512;
pub const TOP_K: usize = 10;
pub const LATENT: usize = 768;
pub const EXPERT_FF: usize = 4096;
pub const ROUTED_SCALE: f32 = 3.16;
/// The dense FFNs' width.
pub const DENSE_FF: usize = 12288;
/// `relu(CLAMP tanh(x / CLAMP))^2`, every FFN.
pub const CLAMP: f32 = 16.0;

/// MTP: one layer, run this many steps a round.
pub const MTP_DEPTH: usize = 3;

/// Tekken ids the serving path needs (v15 control tokens).
pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
pub const INST: u32 = 3;
pub const INST_END: u32 = 4;
pub const TOOLS: u32 = 5;
pub const TOOLS_END: u32 = 6;
pub const TOOL_RESULTS: u32 = 7;
pub const TOOL_RESULTS_END: u32 = 8;
pub const TOOL_CALLS: u32 = 9;
pub const IMG: u32 = 10;
pub const IMG_BREAK: u32 = 12;
pub const IMG_END: u32 = 13;
pub const SYSTEM: u32 = 17;
pub const SYSTEM_END: u32 = 18;
pub const ARGS: u32 = 32;
pub const CALL_ID: u32 = 33;
pub const THINK: u32 = 34;
pub const THINK_END: u32 = 35;
pub const SETTINGS: u32 = 36;
pub const SETTINGS_END: u32 = 37;

/// The published hybrid pattern this lane is built for.
pub const PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// Gated DeltaProduct linear attention.
    Gdp,
    /// Sparse MQA with its lightning indexer.
    Mqa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    None,
    Dense,
    Moe,
}

/// One block: a mixer sublayer and the FFN sublayer after it (if any), with
/// the pattern's sublayer indices.
#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub mixer: Mixer,
    pub ffn: Ffn,
    pub mixer_sub: usize,
    pub ffn_sub: Option<usize>,
}

impl Block {
    /// The checkpoint index (`layers.{i}.*`) holding the FFN's tensors: a
    /// MoE FFN is filed under its block's MIXER index (the release has no
    /// `layers.{i}` for an `E` position at all), a dense FFN under its own.
    pub fn ffn_tensors(&self) -> Option<usize> {
        match self.ffn {
            Ffn::None => None,
            Ffn::Moe => Some(self.mixer_sub),
            Ffn::Dense => self.ffn_sub,
        }
    }
}

/// The pattern split into blocks: `[M*][-E]?` each.
pub fn blocks(pattern: &str) -> Result<Vec<Block>, String> {
    let b = pattern.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let mixer = match b[i] {
            b'M' => Mixer::Gdp,
            b'*' => Mixer::Mqa,
            c => {
                return Err(format!(
                    "pattern: a block must open with M or *, got {}",
                    c as char
                ));
            }
        };
        let (ffn, ffn_sub) = match b.get(i + 1) {
            Some(b'-') => (Ffn::Dense, Some(i + 1)),
            Some(b'E') => (Ffn::Moe, Some(i + 1)),
            _ => (Ffn::None, None),
        };
        out.push(Block {
            mixer,
            ffn,
            mixer_sub: i,
            ffn_sub,
        });
        i += if ffn_sub.is_some() { 2 } else { 1 };
    }
    Ok(out)
}

#[derive(Debug)]
pub struct Mistral5Config {
    value: Value,
    pub blocks: Vec<Block>,
    /// `max_position_embeddings` (1Mi).
    pub max_positions: usize,
    pub vision: bool,
}

impl Mistral5Config {
    /// Whether `dir` holds a Mistral consolidated checkpoint of this family
    /// (a `params.json` naming a GDP hybrid pattern).
    pub fn is_dir(dir: &Path) -> bool {
        std::fs::read(dir.join("params.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .is_some_and(|v| v.get("hybrid_layer_pattern").is_some() && v.get("gdp").is_some())
    }

    pub fn read(dir: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(dir.join("params.json")).map_err(|e| e.to_string())?;
        Self::parse(serde_json::from_slice(&bytes).map_err(|e| e.to_string())?)
    }

    pub fn parse(v: Value) -> Result<Self, String> {
        let req = |path: &str, expected: Value| -> Result<(), String> {
            if v.pointer(path) != Some(&expected) {
                return Err(format!("Mistral 5 Nano requires {path}={expected}"));
            }
            Ok(())
        };
        for (path, expected) in [
            ("/dim", json!(WIDTH)),
            ("/n_layers", json!(SUBLAYERS)),
            ("/head_dim", json!(HEAD_DIM)),
            ("/n_heads", json!(HEADS)),
            ("/n_kv_heads", json!(1)),
            ("/vocab_size", json!(VOCAB)),
            ("/tied_embeddings", json!(false)),
            ("/nope", json!("nope")),
            ("/hidden_dim", json!(DENSE_FF)),
            ("/hybrid_layer_pattern", json!(PATTERN)),
            ("/layer_naming_convention", json!("megatron")),
            ("/ffn_type", json!("squared_relu")),
            ("/unemb_logits_in_fp32", json!(true)),
            ("/dsa/topk", json!(IDX_TOPK)),
            ("/dsa/n_heads", json!(IDX_HEADS)),
            ("/dsa/head_dim", json!(IDX_DIM)),
            ("/dsa/rope_head_dim", json!(0)),
            ("/dsa/match_nope", json!(true)),
            ("/dsa/ssmax_scaling", json!(false)),
            ("/dsa/fp8_indexer", json!(true)),
            ("/dsa/fp8_kv_cache", json!(true)),
            ("/moe/num_experts", json!(EXPERTS)),
            ("/moe/num_experts_per_tok", json!(TOP_K)),
            ("/moe/num_expert_groups", json!(1)),
            ("/moe/expert_hidden_dim", json!(EXPERT_FF)),
            ("/moe/num_shared_experts", json!(1)),
            ("/moe/expert_latent_dim", json!(LATENT)),
            ("/moe/expert_latent_rms_norm", json!(true)),
            ("/moe/shortcut_moe_pos1", json!(true)),
            ("/moe/experts_fake_quant", json!("mxfp4")),
            ("/moe/renorm_strategy", json!("NORMALIZED_SIGMOID")),
            ("/moe/use_load_balancing_bias", json!(true)),
            ("/moe/router_bias_space", json!("score")),
            ("/moe/first_k_dense_replace", json!(0)),
            ("/moe/route_every_n", json!(1)),
            ("/gdp/n_qk_heads", json!(GDP_HEADS)),
            ("/gdp/n_v_heads", json!(GDP_HEADS)),
            ("/gdp/qk_head_dim", json!(GDP_DK)),
            ("/gdp/v_head_dim", json!(GDP_DV)),
            ("/gdp/conv_kernel_size", json!(GDP_CONV)),
            ("/gdp/output_gate", json!("mamba2")),
            ("/gdp/decay/activation", json!("softplus")),
            ("/gdp/decay/lower_bound", Value::Null),
            ("/gdp/num_householder", json!(GDP_UPDATES)),
            ("/residual/residual_discount", Value::Null),
            ("/residual/wide_residual/num_residuals", json!(STREAMS)),
            ("/residual/wide_residual/wide_embedding", json!(false)),
            ("/quantization/qformat_weight", json!("fp8_e4m3")),
            ("/quantization/qformat_act", json!("fp8_e4m3")),
            ("/quantization/qscheme_weight", json!("BLOCK")),
            ("/quantization/qscheme_act", json!("BLOCK")),
            ("/quantization/qdynamic_act", json!(true)),
            ("/quantization/use_ue8m0_for_qscales", json!(true)),
            ("/quantization/block_size_out", json!(1)),
            ("/quantization/block_size_in", json!(32)),
            ("/converted/PackMxfp4RoutedExperts", json!(true)),
            ("/mtp/n_layers", json!(1)),
            ("/mtp/depth", json!(MTP_DEPTH)),
            ("/mtp/norm_strategy", json!("megatron")),
            ("/mtp/is_moe", json!(true)),
            ("/mtp/shortcut_moe", json!(true)),
            ("/mtp/target_activation_layers", json!("-1")),
            ("/mtp/dsa/topk", json!(IDX_TOPK)),
            ("/mtp/dsa/n_heads", json!(IDX_HEADS)),
            ("/mtp/dsa/head_dim", json!(IDX_DIM)),
            ("/mtp/dsa/fp8_kv_cache", json!(false)),
        ] {
            req(path, expected)?;
        }
        // f64 literals: the f32 constants widened would not equal the JSON's
        for (path, expected) in [
            ("/norm_eps", 1e-5),
            ("/dsa/norm_eps", 1e-6),
            ("/moe/routed_scale", 3.16),
            ("/squared_relu_tanh_clamp_scale", 16.0),
            ("/residual/wide_residual/retention/max_forget", 0.1),
        ] {
            if v.pointer(path).and_then(Value::as_f64) != Some(expected) {
                return Err(format!("Mistral 5 Nano requires {path}={expected}"));
            }
        }
        // every attention layer carries its own indexer ("full"), nothing shared
        let sharing = v
            .pointer("/dsa/sharing")
            .and_then(Value::as_str)
            .ok_or("Mistral 5 Nano requires dsa.sharing")?;
        let blocks = blocks(PATTERN)?;
        let want: Vec<&str> = PATTERN
            .bytes()
            .map(|c| if c == b'*' { "full" } else { "off" })
            .collect();
        if sharing.split(',').collect::<Vec<_>>() != want {
            return Err("Mistral 5 Nano requires an own indexer on every MQA layer".into());
        }
        let max_positions =
            v.get("max_position_embeddings")
                .and_then(Value::as_u64)
                .ok_or("Mistral 5 Nano requires max_position_embeddings")? as usize;
        let vision = match v.get("vision_encoder") {
            None | Some(Value::Null) => false,
            Some(e) => {
                vision::check(e)?;
                true
            }
        };
        Ok(Self {
            value: v,
            blocks,
            max_positions,
            vision,
        })
    }

    pub fn value(&self) -> &Value {
        &self.value
    }
}

/// The blocks of a GGUF export (llama.cpp's `nemochonk` graph, unsloth's
/// UD files): its per-block arrays - KV heads (MQA 1, GDP 0), dense FFN
/// length, expert FFN length - must spell [`PATTERN`], and its scalars match
/// this lane's constants. The MTP head is its own file (`mtp-*.gguf`).
pub fn gguf_blocks(g: &crate::gguf::GgufFile) -> Result<Vec<Block>, String> {
    if g.architecture() != Some("nemochonk") {
        return Err(format!(
            "a Mistral 5 GGUF names its graph nemochonk, not {:?}",
            g.architecture()
        ));
    }
    let int = |k: &str| -> Result<i64, String> {
        g.arch_field(k)
            .and_then(crate::gguf::Value::as_i64)
            .ok_or_else(|| format!("nemochonk.{k}: missing"))
    };
    let float = |k: &str| -> Result<f32, String> {
        g.arch_field(k)
            .and_then(crate::gguf::Value::as_f32)
            .ok_or_else(|| format!("nemochonk.{k}: missing"))
    };
    let arr = |k: &str| -> Result<Vec<i64>, String> {
        match g.arch_field(k) {
            Some(crate::gguf::Value::Array(a)) => a
                .iter()
                .map(|v| {
                    v.as_i64()
                        .ok_or_else(|| format!("nemochonk.{k}: not integers"))
                })
                .collect(),
            _ => Err(format!("nemochonk.{k}: missing or not an array")),
        }
    };
    let blocks = blocks(PATTERN)?;
    for (k, want) in [
        ("block_count", blocks.len()),
        ("embedding_length", WIDTH),
        ("attention.head_count", HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("expert_count", EXPERTS),
        ("expert_used_count", TOP_K),
        ("expert_shared_count", 1),
        ("moe_latent_size", LATENT),
        ("attention.indexer.head_count", IDX_HEADS),
        ("attention.indexer.key_length", IDX_DIM),
        ("attention.indexer.top_k", IDX_TOPK),
        ("ssm.conv_kernel", GDP_CONV),
        ("ssm.group_count", GDP_HEADS),
        ("ssm.state_size", GDP_DK),
        ("ssm.time_step_rank", GDP_HEADS),
        ("ssm.inner_size", GDP_OUT),
        ("hyper_connection.count", STREAMS),
        ("vocab_size", VOCAB),
    ] {
        if int(k)? != want as i64 {
            return Err(format!(
                "nemochonk.{k} = {}, the lane is built for {want}",
                int(k)?
            ));
        }
    }
    for (k, want) in [
        ("expert_weights_scale", ROUTED_SCALE),
        ("attention.layer_norm_rms_epsilon", EPS),
        ("attention.layer_norm_epsilon", IDX_EPS),
    ] {
        if float(k)? != want {
            return Err(format!(
                "nemochonk.{k} = {}, the lane is built for {want}",
                float(k)?
            ));
        }
    }
    // sigmoid routing, renormalized over the picks, the bias in score space
    if g.arch_field("expert_weights_norm") != Some(&crate::gguf::Value::Bool(true))
        || int("expert_gating_func")? != 2
        || g.arch_field("router_bias_space")
            .and_then(crate::gguf::Value::as_str)
            != Some("score")
    {
        return Err("nemochonk: the lane routes by normalized sigmoid, bias in score space".into());
    }
    // a decay floor would clamp g, which the lane does not
    if g.arch_field("ssm.decay_min").is_some() {
        return Err("nemochonk.ssm.decay_min: the lane has no decay floor".into());
    }
    let (kv, ff, eff) = (
        arr("attention.head_count_kv")?,
        arr("feed_forward_length")?,
        arr("expert_feed_forward_length")?,
    );
    if kv.len() != blocks.len() || ff.len() != blocks.len() || eff.len() != blocks.len() {
        return Err("nemochonk: a per-block array is not one entry a block".into());
    }
    for (i, b) in blocks.iter().enumerate() {
        let mixer_ok = kv[i] == i64::from(b.mixer == Mixer::Mqa);
        let ffn_ok = match b.ffn {
            Ffn::None => ff[i] == 0 && eff[i] == 0,
            Ffn::Dense => ff[i] == DENSE_FF as i64 && eff[i] == 0,
            Ffn::Moe => ff[i] == 0 && eff[i] == EXPERT_FF as i64,
        };
        if !mixer_ok || !ffn_ok {
            return Err(format!(
                "nemochonk block {i}: kv {} / ff {} / expert ff {} do not spell the published pattern",
                kv[i], ff[i], eff[i]
            ));
        }
    }
    Ok(blocks)
}

/// The Pixtral picture tower (`vision_encoder`): 30 pre-norm layers at 2048
/// (16 heads of 128, SiLU-gated FFN 6144, RMSNorm), a 2D rope, 14-pixel
/// patches, pictures up to 1540 pixels a side; then a pre-projector RMSNorm,
/// the 2 x 2 patch merger (8192 -> 2048) and the adapter 2048 -> 3072
/// (GELU, tanh form) -> 3072.
pub mod vision {
    use serde_json::{Value, json};

    pub const WIDTH: usize = 2048;
    pub const LAYERS: usize = 30;
    pub const HEADS: usize = 16;
    pub const HEAD_DIM: usize = WIDTH / HEADS;
    pub const FF: usize = 6144;
    pub const PATCH: usize = 14;
    pub const MERGE: usize = 2;
    pub const MAX_SIDE: usize = 1540;
    pub const ROPE_THETA: f32 = 10000.0;
    pub const EPS: f32 = 1e-5;

    /// The processor's per-channel mean / std (mistral_common's
    /// DATASET_MEAN / DATASET_STD, CLIP's), RGB.
    pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
    pub const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
    /// Pixels a merged token spans a side.
    pub const UNIT: usize = PATCH * MERGE;

    /// A `w` x `h` picture's token grid (columns, rows) - mistral_common's
    /// `_image_to_num_tokens`: past the longest-side cap both sides shrink by
    /// the same ratio, rounded half to even (Python's round) and kept >= 1;
    /// then each side covers whole 28-pixel tokens.
    pub fn grid(w: usize, h: usize) -> Result<(usize, usize), String> {
        if w == 0 || h == 0 || w > 16384 || h > 16384 {
            return Err(format!(
                "a {w} x {h} picture: sides must be within 1..16384"
            ));
        }
        let ratio = (h as f64 / MAX_SIDE as f64).max(w as f64 / MAX_SIDE as f64);
        let (mut ww, mut hh) = (w, h);
        if ratio > 1.0 {
            ww = ((w as f64 / ratio).round_ties_even() as usize).max(1);
            hh = ((h as f64 / ratio).round_ties_even() as usize).max(1);
        }
        Ok(((ww - 1) / UNIT + 1, (hh - 1) / UNIT + 1))
    }

    /// The processor's resize target for a `w` x `h` picture, pixels.
    pub fn target(w: usize, h: usize) -> Result<(usize, usize), String> {
        let (c, r) = grid(w, h)?;
        Ok((c * UNIT, r * UNIT))
    }

    /// A picture's prompt run for its token grid: each row `cols` x `[IMG]`
    /// then `[IMG_BREAK]`, the last row's break an `[IMG_END]`.
    pub fn prompt_run(cols: usize, rows: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity((cols + 1) * rows);
        for r in 0..rows {
            out.extend(std::iter::repeat_n(super::IMG, cols));
            out.push(if r + 1 == rows {
                super::IMG_END
            } else {
                super::IMG_BREAK
            });
        }
        out
    }

    /// The 2D rope's frequencies (`HEAD_DIM / 2`): the even-indexed ones
    /// (the row half) then the odd-indexed (the column half) -
    /// `precompute_freqs_cis_2d`'s `freqs[::2]` / `freqs[1::2]`.
    pub fn inv_freq() -> Vec<f32> {
        let inv: Vec<f32> = (0..HEAD_DIM / 2)
            .map(|i| 1.0f32 / ROPE_THETA.powf((2 * i) as f32 / HEAD_DIM as f32))
            .collect();
        inv.iter()
            .step_by(2)
            .chain(inv.iter().skip(1).step_by(2))
            .copied()
            .collect()
    }

    /// One patch's rope angles at grid (`row`, `col`): the first half from
    /// the row, the second from the column, each the reference's f32 product.
    pub fn rope_angles(inv: &[f32], row: usize, col: usize, out: &mut [f32]) {
        let q = inv.len() / 2;
        for (k, o) in out.iter_mut().enumerate().take(inv.len()) {
            *o = (if k < q { row } else { col }) as f32 * inv[k];
        }
    }

    pub fn check(e: &Value) -> Result<(), String> {
        for (key, expected) in [
            ("image_token_id", json!(super::IMG)),
            ("image_break_token_id", json!(super::IMG_BREAK)),
            ("image_end_token_id", json!(super::IMG_END)),
            ("intermediate_size", json!(FF)),
            ("num_hidden_layers", json!(LAYERS)),
            ("num_attention_heads", json!(HEADS)),
            ("mm_projector_id", json!("patch_merge")),
            ("spatial_merge_size", json!(MERGE)),
            ("hidden_size", json!(WIDTH)),
            ("num_channels", json!(3)),
            ("image_size", json!(MAX_SIDE)),
            ("max_image_size", json!(MAX_SIDE)),
            ("patch_size", json!(PATCH)),
            ("add_pre_mm_projector_layer_norm", json!(true)),
            ("adapter_bias", json!(false)),
            ("projector_gelu_tanh_approximate", json!(true)),
        ] {
            if e.get(key) != Some(&expected) {
                return Err(format!(
                    "Mistral 5 Nano requires vision_encoder.{key}={expected}"
                ));
            }
        }
        if e.get("rope_theta").and_then(Value::as_f64) != Some(10000.0) {
            return Err("Mistral 5 Nano requires vision_encoder.rope_theta=10000".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod vision_tests {
    use super::vision::*;

    #[test]
    fn grid_matches_mistral_common() {
        // (w, h) -> processed size, from mistral_common's ImageEncoder
        for (w, h, tw, th) in [
            (1000, 700, 1008, 700),
            (3000, 2000, 1540, 1036),
            (2800, 1400, 1540, 784),
            (1680, 840, 1540, 784),
            (3080, 1568, 1540, 784),
            (100, 80, 112, 84),
            (3000, 300, 1540, 168),
            (1600, 50, 1540, 56),
            (640, 480, 644, 504),
        ] {
            assert_eq!(target(w, h).unwrap(), (tw, th), "{w} x {h}");
        }
        let run = prompt_run(3, 2);
        assert_eq!(run.len(), 8);
        assert_eq!(run[3], super::IMG_BREAK);
        assert_eq!(run[7], super::IMG_END);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pattern_splits_into_forty_blocks() {
        let b = blocks(PATTERN).expect("pattern");
        assert_eq!(b.len(), 40);
        let gdp = b.iter().filter(|b| b.mixer == Mixer::Gdp).count();
        let mqa: Vec<usize> = b
            .iter()
            .filter(|b| b.mixer == Mixer::Mqa)
            .map(|b| b.mixer_sub)
            .collect();
        assert_eq!(gdp, 32);
        assert_eq!(mqa, vec![5, 12, 21, 30, 39, 48, 57, 64]);
        assert_eq!(b.iter().filter(|b| b.ffn == Ffn::Moe).count(), 28);
        assert_eq!(b.iter().filter(|b| b.ffn == Ffn::Dense).count(), 4);
        assert_eq!(b.iter().filter(|b| b.ffn == Ffn::None).count(), 8);
        // every MoE follows a mixer and every MQA carries a MoE
        assert!(
            b.iter()
                .filter(|b| b.mixer == Mixer::Mqa)
                .all(|b| b.ffn == Ffn::Moe)
        );
        assert_eq!(b[0].ffn_sub, Some(1));
        assert_eq!(GDP_CHANNELS, 16896);
    }

    /// The downloaded release (`MISTRAL5_DIR`, else the data root's copy);
    /// skipped where it is not on disk.
    #[test]
    fn the_downloaded_release_reads() {
        let dir = std::env::var_os("MISTRAL5_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| {
                    std::path::Path::new(&h).join("paddock/models/NemoChonk-Nano-95B-A7B-Preview")
                })
            });
        let Some(dir) = dir.filter(|d| d.join("params.json").exists()) else {
            eprintln!("SKIP: no NemoChonk-Nano on disk");
            return;
        };
        assert!(Mistral5Config::is_dir(&dir));
        let c = Mistral5Config::read(&dir).expect("the official release");
        assert!(c.vision);
        assert_eq!(c.max_positions, 1 << 20);
        let mut v = c.value().clone();
        v["gdp"]["num_householder"] = json!(2);
        assert!(
            Mistral5Config::parse(v).is_err(),
            "a two-update sibling must fail"
        );
    }
}
