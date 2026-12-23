//! Muse Glimmer 1.5's DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-
//! NVFP4-assistant`, a `DFlash2DraftModel`) seen as the `dflash` GGUF the
//! gemma4 lane's drafter loads, without copying a weight - the text view's
//! approach (module doc above) for the assistant.
//!
//! Names and keys are the ones the reference's own GGUF loader maps (Meta's
//! ExecuTorch Muse Glimmer example): `fc`, `enc.output_norm` (the checkpoint's
//! `hidden_norm`), `output_norm` (`norm`), `selector_{hidden,predecessor,
//! successor}`, and per layer the q / k / v / output and gate / up / down
//! planes, the four norms, and `{attn,ffn}_conv_{base,proj}`. The GGUF
//! `dflash.target_layers` name the layer whose INPUT is tapped, so they are
//! config.json's `target_layer_ids` + 1.
//!
//! Classes, as the checkpoint ships them: attention, MLP and `fc` are ModelOpt
//! NVFP4 W4A16 triples (listed like the text view's: I8 codes and scales, f32
//! global); the conv projections and the selector are BF16, listed over
//! their own bytes; the conv bases and the norms are computed into f32 (the
//! norms are plain Qwen3 RMSNorm weights - not centered - and a base keeps
//! the checkpoint's `[side, tap, channel]` order, which is the GGUF's
//! `[embd, taps, 2]`). The drafter has no embedding or head: it borrows the
//! target's.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value as Json;

use super::{ViewError, bad, read_json, tensor_info};
use crate::ggml_type::GgmlType;
use crate::gguf::{GgufFile, TensorInfo, Value};
use crate::mapped::MappedGguf;
use crate::safetensors::{SafetensorsFile, StDtype, StTensor};

/// Metadata key: the drafter's linear planes are ModelOpt NVFP4 triples.
pub const KEY_DFLASH_MODELOPT: &str = "dflash.modelopt_nvfp4";

/// Whether `dir` holds a ModelOpt NVFP4 DFlash-2 drafter.
pub fn is_dflash_dir(dir: &Path) -> bool {
    read_json(&dir.join("config.json")).is_ok_and(|c| {
        c.get("architectures")
            .and_then(Json::as_array)
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("DFlash2DraftModel")))
            && c.pointer("/quantization_config/quant_method")
                .and_then(Json::as_str)
                == Some("modelopt")
    })
}

/// Where a checkpoint tensor lands.
enum Place {
    /// an NVFP4 plane's codes / scales / global
    Nvf4(String, &'static str),
    /// a BF16 plane over its own bytes, GGUF name
    Bf16(String),
    /// a norm or a conv base the view computes into f32: GGUF name, dims
    F32(String, Vec<u64>),
}

fn place(name: &str) -> Result<Place, ViewError> {
    let nv = |g: String, part: &'static str| Ok(Place::Nvf4(g, part));
    let (stem, part) = if let Some(s) = name.strip_suffix(".weight_scale_2") {
        (s, "scale")
    } else if let Some(s) = name.strip_suffix(".weight_scale") {
        (s, "weight_scale")
    } else if let Some(s) = name.strip_suffix(".weight") {
        (s, "weight")
    } else if let Some(s) = name.strip_suffix(".base_kernel") {
        (s, "base")
    } else if name.ends_with("_codebook") {
        // the selector's codebooks carry no `.weight`
        (name, "weight")
    } else {
        return Err(bad(format!("unexpected drafter tensor {name}")));
    };
    match stem {
        "fc" => return nv("fc".into(), part),
        "hidden_norm" => return Ok(Place::F32("enc.output_norm.weight".into(), vec![])),
        "norm" => return Ok(Place::F32("output_norm.weight".into(), vec![])),
        "candidate_selector.hidden_projection" => {
            return Ok(Place::Bf16("selector_hidden.weight".into()));
        }
        "candidate_selector.predecessor_codebook" => {
            return Ok(Place::Bf16("selector_predecessor.weight".into()));
        }
        "candidate_selector.successor_codebook" => {
            return Ok(Place::Bf16("selector_successor.weight".into()));
        }
        _ => {}
    }
    let rest = stem
        .strip_prefix("layers.")
        .ok_or_else(|| bad(format!("unexpected drafter tensor {name}")))?;
    let (i, what) = rest
        .split_once('.')
        .ok_or_else(|| bad(format!("unexpected drafter tensor {name}")))?;
    let i: usize = i
        .parse()
        .map_err(|_| bad(format!("unexpected drafter tensor {name}")))?;
    let g = |s: &str| format!("blk.{i}.{s}");
    match (what, part) {
        ("self_attn.q_proj", _) => nv(g("attn_q"), part),
        ("self_attn.k_proj", _) => nv(g("attn_k"), part),
        ("self_attn.v_proj", _) => nv(g("attn_v"), part),
        ("self_attn.o_proj", _) => nv(g("attn_output"), part),
        ("mlp.gate_proj", _) => nv(g("ffn_gate"), part),
        ("mlp.up_proj", _) => nv(g("ffn_up"), part),
        ("mlp.down_proj", _) => nv(g("ffn_down"), part),
        ("input_layernorm", "weight") => Ok(Place::F32(g("attn_norm.weight"), vec![])),
        ("post_attention_layernorm", "weight") => Ok(Place::F32(g("ffn_norm.weight"), vec![])),
        ("self_attn.q_norm", "weight") => Ok(Place::F32(g("attn_q_norm.weight"), vec![])),
        ("self_attn.k_norm", "weight") => Ok(Place::F32(g("attn_k_norm.weight"), vec![])),
        ("attention_conv", "base") => Ok(Place::F32(g("attn_conv_base"), vec![0])),
        ("mlp_conv", "base") => Ok(Place::F32(g("ffn_conv_base"), vec![0])),
        ("attention_conv.kernel_projection", "weight") => {
            Ok(Place::Bf16(g("attn_conv_proj.weight")))
        }
        ("mlp_conv.kernel_projection", "weight") => Ok(Place::Bf16(g("ffn_conv_proj.weight"))),
        _ => Err(bad(format!("unexpected drafter tensor {name}"))),
    }
}

/// Open the drafter in `dir` as a `dflash` GGUF (module doc).
pub fn open_dflash_nvfp4(dir: &Path) -> Result<MappedGguf, ViewError> {
    let cfg = read_json(&dir.join("config.json"))?;
    let u = |k: &str| {
        cfg.get(k)
            .and_then(Json::as_u64)
            .ok_or_else(|| bad(format!("drafter config.{k}")))
    };
    let d = cfg
        .get("dflash_config")
        .ok_or_else(|| bad("drafter config has no dflash_config"))?;
    let du = |k: &str| {
        d.get(k)
            .and_then(Json::as_u64)
            .ok_or_else(|| bad(format!("dflash_config.{k}")))
    };
    let n_layer = u("num_hidden_layers")? as usize;
    let embd = u("hidden_size")?;
    let all_swa = cfg
        .get("layer_types")
        .and_then(Json::as_array)
        .is_some_and(|a| {
            a.len() == n_layer && a.iter().all(|v| v.as_str() == Some("sliding_attention"))
        });
    if !all_swa {
        return Err(bad(
            "drafter layer_types: the lane implements the all-SWA drafter",
        ));
    }
    let targets: Vec<u64> = d
        .get("target_layer_ids")
        .and_then(Json::as_array)
        .ok_or_else(|| bad("dflash_config.target_layer_ids"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| bad("dflash_config.target_layer_ids"))
        })
        .collect::<Result<_, _>>()?;
    // the selector's logit epilogue comes from dflash_config alone - absent,
    // the reference scores at scale 1 with no cap, never the target's
    if d.get("output_multiplier").is_some() || d.get("final_logit_softcapping").is_some() {
        return Err(bad("dflash_config logit epilogue keys: not this drafter"));
    }

    let path = dir.join("model.safetensors");
    let st =
        SafetensorsFile::open(&path).map_err(|e| ViewError::File(path.clone(), e.to_string()))?;
    let (mmap, data_off, tensors) = st.into_parts();
    let mut infos: Vec<TensorInfo> = Vec::new();
    let mut computed: Vec<(String, Vec<u64>, StTensor)> = Vec::new();
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    for name in names {
        let t = &tensors[name];
        let off = t.begin as u64;
        match place(name)? {
            Place::Nvf4(g, part) => {
                let info = match part {
                    "weight" | "weight_scale" => {
                        let want = if part == "weight" {
                            StDtype::U8
                        } else {
                            StDtype::F8E4m3
                        };
                        if t.dtype != want || t.shape.len() != 2 {
                            return Err(bad(format!("{name}: {:?} {:?}", t.dtype, t.shape)));
                        }
                        let dims = vec![t.shape[1] as u64, t.shape[0] as u64];
                        tensor_info(format!("{g}.{part}"), dims, GgmlType::I8, off)
                    }
                    _ => {
                        if t.dtype != StDtype::F32 || t.end - t.begin != 4 {
                            return Err(bad(format!("{name}: {:?} {:?}", t.dtype, t.shape)));
                        }
                        tensor_info(format!("{g}.scale"), vec![1], GgmlType::F32, off)
                    }
                };
                infos.push(info);
            }
            Place::Bf16(g) => {
                if t.dtype != StDtype::Bf16 || t.shape.len() != 2 {
                    return Err(bad(format!("{name}: {:?} {:?}", t.dtype, t.shape)));
                }
                let dims = vec![t.shape[1] as u64, t.shape[0] as u64];
                infos.push(tensor_info(g, dims, GgmlType::Bf16, off));
            }
            Place::F32(g, base) => {
                if t.dtype != StDtype::Bf16 {
                    return Err(bad(format!("{name}: {:?}", t.dtype)));
                }
                // a conv base [side, tap, channel] lands as GGUF [channel, tap, side]
                let dims: Vec<u64> = if base.is_empty() {
                    vec![t.shape.iter().product::<usize>() as u64]
                } else {
                    if t.shape.len() != 3 || t.shape[0] != 2 || t.shape[2] != embd as usize {
                        return Err(bad(format!("{name}: conv base {:?}", t.shape)));
                    }
                    vec![t.shape[2] as u64, t.shape[1] as u64, t.shape[0] as u64]
                };
                computed.push((g, dims, t.clone()));
            }
        }
    }

    // the first part: the computed f32 tensors, then the metadata
    let mut buf: Vec<u8> = Vec::new();
    let mut first_infos = Vec::new();
    computed.sort_by(|a, b| a.0.cmp(&b.0));
    for (g, dims, t) in &computed {
        let at = data_off + t.begin;
        let raw = &mmap[at..at + (t.end - t.begin)];
        let o = buf.len() as u64;
        for b in raw.as_chunks::<2>().0 {
            let w = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16);
            buf.extend_from_slice(&w.to_le_bytes());
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        first_infos.push(tensor_info(g.clone(), dims.clone(), GgmlType::F32, o));
    }

    let mut md: HashMap<String, Value> = HashMap::new();
    let mut put = |k: &str, v: Value| {
        md.insert(k.to_owned(), v);
    };
    let k = |s: &str| format!("dflash.{s}");
    let rope = cfg
        .pointer("/rope_parameters/rope_theta")
        .and_then(Json::as_f64)
        .ok_or_else(|| bad("drafter config.rope_parameters.rope_theta"))? as f32;
    let eps = cfg
        .get("rms_norm_eps")
        .and_then(Json::as_f64)
        .ok_or_else(|| bad("drafter config.rms_norm_eps"))? as f32;
    put("general.architecture", Value::Str("dflash".into()));
    put(
        "general.name",
        Value::Str("Muse-Glimmer-1.5-30B-NVFP4-assistant".into()),
    );
    put(&k("block_count"), Value::U32(n_layer as u32));
    put(&k("embedding_length"), Value::U32(embd as u32));
    put(
        &k("feed_forward_length"),
        Value::U32(u("intermediate_size")? as u32),
    );
    put(
        &k("attention.head_count"),
        Value::U32(u("num_attention_heads")? as u32),
    );
    put(
        &k("attention.head_count_kv"),
        Value::U32(u("num_key_value_heads")? as u32),
    );
    put(
        &k("attention.key_length"),
        Value::U32(u("head_dim")? as u32),
    );
    put(
        &k("attention.value_length"),
        Value::U32(u("head_dim")? as u32),
    );
    put(
        &k("attention.sliding_window"),
        Value::U32(u("sliding_window")? as u32),
    );
    put(
        &k("attention.sliding_window_pattern"),
        Value::Array(vec![Value::Bool(true); n_layer]),
    );
    put(&k("attention.layer_norm_rms_epsilon"), Value::F32(eps));
    put(&k("attention.causal"), Value::Bool(false));
    put(&k("rope.freq_base"), Value::F32(rope));
    put(
        &k("context_length"),
        Value::U32(u("max_position_embeddings")? as u32),
    );
    put(&k("block_size"), Value::U32(du("block_size")? as u32));
    put(
        &k("target_layers"),
        Value::Array(targets.iter().map(|&t| Value::U32(t as u32 + 1)).collect()),
    );
    put(
        &k("conv_kernel_size"),
        Value::U32(du("conv_kernel_size")? as u32),
    );
    put(
        &k("conv_group_size"),
        Value::U32(du("conv_group_size")? as u32),
    );
    put(&k("selector_rank"), Value::U32(du("selector_rank")? as u32));
    put(
        &k("selector_top_k"),
        Value::U32(du("selector_top_k")? as u32),
    );
    put(
        "tokenizer.ggml.mask_token_id",
        Value::U32(du("mask_token_id")? as u32),
    );
    put(KEY_DFLASH_MODELOPT, Value::Bool(true));

    let mut anon = memmap2::MmapMut::map_anon(buf.len().max(32))
        .map_err(|e| ViewError::File(dir.to_path_buf(), e.to_string()))?;
    anon[..buf.len()].copy_from_slice(&buf);
    let anon = anon
        .make_read_only()
        .map_err(|e| ViewError::File(dir.to_path_buf(), e.to_string()))?;
    let first = GgufFile {
        version: 3,
        alignment: 32,
        metadata: md,
        tensors: first_infos,
        data_offset: 0,
    };
    let shard = GgufFile {
        version: 3,
        alignment: 32,
        metadata: HashMap::new(),
        tensors: infos,
        data_offset: data_off as u64,
    };
    Ok(MappedGguf::from_parts(vec![
        (anon, first, dir.join("config.json")),
        (mmap, shard, path),
    ])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The drafter on disk (`MUSE15_DRAFT_DIR`): the reference loader's names,
    /// the tapped layers shifted to the GGUF convention, every NVFP4 plane a
    /// full triple.
    #[test]
    fn view_of_the_drafter() {
        let Some(dir) = std::env::var_os("MUSE15_DRAFT_DIR") else {
            eprintln!("SKIP: MUSE15_DRAFT_DIR");
            return;
        };
        let m = open_dflash_nvfp4(Path::new(&dir)).expect("view");
        assert_eq!(m.gguf().architecture(), Some("dflash"));
        let taps: Vec<u64> = match m.gguf().metadata.get("dflash.target_layers") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).collect(),
            _ => panic!("target_layers"),
        };
        assert_eq!(taps, [2, 14, 26, 38, 50]);
        let (fc, _) = m.tensor_bytes("fc.weight").expect("fc codes");
        assert_eq!(fc.dims, [16640, 6656]);
        assert!(m.tensor_info("fc.weight_scale").is_some() && m.tensor_info("fc.scale").is_some());
        let (b, bytes) = m.tensor_bytes("blk.4.ffn_conv_base").expect("conv base");
        assert_eq!(
            (b.dims.as_slice(), bytes.len()),
            ([6656u64, 2, 2].as_slice(), 6656 * 4 * 4)
        );
        let (p, _) = m
            .tensor_bytes("selector_predecessor.weight")
            .expect("codebook");
        assert_eq!(
            (p.dims.as_slice(), p.ggml_type),
            ([256u64, 202048].as_slice(), GgmlType::Bf16)
        );
        let (_, qn) = m.tensor_bytes("blk.0.attn_q_norm.weight").expect("q norm");
        assert_eq!(qn.len(), 128 * 4);
        for i in 0..5 {
            for p in [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ] {
                for s in ["weight", "weight_scale", "scale"] {
                    assert!(
                        m.tensor_info(&format!("blk.{i}.{p}.{s}")).is_some(),
                        "blk.{i}.{p}.{s}"
                    );
                }
            }
        }
    }
}
