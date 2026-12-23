//! Muse Glimmer 1.5's NVFP4 release - Meta's ModelOpt safetensors
//! (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) - seen as the `muse-glimmer`
//! GGUF the gemma4 lane loads, without copying a weight.
//!
//! The text tower is 1.0's architecture unchanged, and the lane that serves it
//! reads GGUF names and keys at ~100 sites. So the release is presented as a
//! GGUF ([`MappedGguf::from_parts`]): each safetensors shard is mapped as it
//! is, its text tensors listed under GGUF names over their own bytes, and an
//! anonymous first part carries the metadata (from config.json) and the few
//! tensors the conversion has to compute. Those are exactly what llama.cpp's
//! converter changes (`conversion/muse_glimmer.py`), taken from the reference
//! model's own definitions where the two differ:
//!
//! - the four layer norms are centered - the reference multiplies by `1.0 +
//!   w.float()` - so they land as f32 `1 + w` (exact: w is bf16), the final
//!   norm as `w`;
//! - q / k get no learned norm (a weightless RMSNorm, q then times
//!   `qk_scale_factor`): constant planes of 3.87 / 1.0, as the converter
//!   synthesizes;
//! - q / k rows stay in the checkpoint's rotate-half order, where the
//!   converter permutes them to interleaved pairs: the view says so
//!   ([`KEY_HALF_SPLIT_ROPE`]) and the lane ropes half-split.
//!
//! Every linear plane is a ModelOpt NVFP4 triple - e2m1 codes two to a byte
//! (`[out, in / 2]` U8), E4M3 scales a 16-block (`[out, in / 16]`), an f32
//! global scale - and the MLP's carry a static activation scale too (their
//! declared class is W4A4; attention, the embedding and the head are W4A16).
//! They are listed as raw `I8` tensors `<plane>.weight` / `.weight_scale`
//! plus f32 `.scale` (the global) / `.input_scale` - physical byte geometry,
//! so the logical input width is twice the codes' first dim. The vision
//! tower's tensors are left out: the lane's picture tower loads from its own
//! mmproj.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::Value as Json;

mod dflash;
pub use dflash::{KEY_DFLASH_MODELOPT, is_dflash_dir, open_dflash_nvfp4};

use crate::ggml_type::GgmlType;
use crate::gguf::{GgufFile, TensorInfo, Value};
use crate::mapped::MappedGguf;
use crate::safetensors::{SafetensorsFile, StDtype, StTensor};

/// Metadata key: the linear planes are ModelOpt NVFP4 triples (above).
pub const KEY_MODELOPT: &str = "muse-glimmer.modelopt_nvfp4";
/// Metadata key: q / k rows in rotate-half order - rope pairs `(k, k + d/2)`.
pub const KEY_HALF_SPLIT_ROPE: &str = "muse-glimmer.rope.half_split";

#[derive(Debug, thiserror::Error)]
pub enum ViewError {
    #[error("{0}: {1}")]
    File(PathBuf, String),
    #[error("muse view: {0}")]
    Bad(String),
    #[error(transparent)]
    Map(#[from] crate::mapped::MapError),
}

fn bad(s: impl Into<String>) -> ViewError {
    ViewError::Bad(s.into())
}

fn read_json(p: &Path) -> Result<Json, ViewError> {
    let b = std::fs::read(p).map_err(|e| ViewError::File(p.to_path_buf(), e.to_string()))?;
    serde_json::from_slice(&b).map_err(|e| ViewError::File(p.to_path_buf(), e.to_string()))
}

/// Whether `dir` holds a Muse Glimmer ModelOpt NVFP4 release.
pub fn is_nvfp4_dir(dir: &Path) -> bool {
    read_json(&dir.join("config.json")).is_ok_and(|c| {
        c.get("model_type").and_then(Json::as_str) == Some("muse_glimmer")
            && c.pointer("/quantization_config/quant_method")
                .and_then(Json::as_str)
                == Some("modelopt")
    })
}

/// The text geometry the view needs from config.json's `text_config`.
struct Text {
    n_embd: u64,
    n_ff: u64,
    n_layer: usize,
    n_head: u64,
    n_kv: u64,
    head_dim: u64,
    eps: f32,
    qk_scale: f32,
    logit_scale: f32,
    softcap: f32,
    swa: u64,
    ctx: u64,
    theta: f32,
    sliding: Vec<bool>,
}

impl Text {
    fn read(cfg: &Json) -> Result<Self, ViewError> {
        let t = cfg
            .get("text_config")
            .ok_or_else(|| bad("config.json has no text_config"))?;
        let u = |k: &str| {
            t.get(k)
                .and_then(Json::as_u64)
                .ok_or_else(|| bad(format!("text_config.{k}")))
        };
        let f = |k: &str| {
            t.get(k)
                .and_then(Json::as_f64)
                .map(|v| v as f32)
                .ok_or_else(|| bad(format!("text_config.{k}")))
        };
        let n_layer = u("num_hidden_layers")? as usize;
        let sliding: Vec<bool> = t
            .get("layer_types")
            .and_then(Json::as_array)
            .ok_or_else(|| bad("text_config.layer_types"))?
            .iter()
            .map(|v| v.as_str() == Some("sliding_attention"))
            .collect();
        if sliding.len() != n_layer {
            return Err(bad(format!(
                "{} layer types for {n_layer} layers",
                sliding.len()
            )));
        }
        let theta =
            t.pointer("/rope_parameters/rope_theta")
                .and_then(Json::as_f64)
                .ok_or_else(|| bad("text_config.rope_parameters.rope_theta"))? as f32;
        // the reference ropes the sliding layers only (theta 0 on the full
        // ones) - the lane's NoPE globals; anything else is not this model
        if let Some(per) = t.get("layer_rope_theta").and_then(Json::as_array) {
            for (i, (th, &sl)) in per.iter().zip(&sliding).enumerate() {
                let th = th.as_f64().unwrap_or(-1.0) as f32;
                if (sl && th != theta) || (!sl && th != 0.0) {
                    return Err(bad(format!("layer {i}: rope theta {th} (sliding {sl})")));
                }
            }
        }
        Ok(Self {
            n_embd: u("hidden_size")?,
            n_ff: u("intermediate_size")?,
            n_layer,
            n_head: u("num_attention_heads")?,
            n_kv: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            eps: f("rms_norm_eps")?,
            qk_scale: f("qk_scale_factor")?,
            logit_scale: f("output_multiplier")?,
            softcap: f("final_logit_softcapping")?,
            swa: u("sliding_window")?,
            ctx: u("max_position_embeddings")?,
            theta,
            sliding,
        })
    }
}

/// One NVFP4 triple's part.
#[derive(Clone, Copy)]
enum Part {
    Codes,
    Scales,
    Global,
    Input,
}

/// A checkpoint tensor's place in the GGUF directory: (plane, part), a norm
/// the view computes (GGUF name, centered), or None for what it leaves out.
enum Place {
    Plane(String, Part),
    Norm(String, bool),
    Skip,
}

fn place(name: &str) -> Result<Place, ViewError> {
    if name.starts_with("model.vision_") {
        return Ok(Place::Skip);
    }
    let (stem, part) = if let Some(s) = name.strip_suffix(".weight_scale_2") {
        (s, Some(Part::Global))
    } else if let Some(s) = name.strip_suffix(".weight_scale") {
        (s, Some(Part::Scales))
    } else if let Some(s) = name.strip_suffix(".input_scale") {
        (s, Some(Part::Input))
    } else if let Some(s) = name.strip_suffix(".weight") {
        (s, None)
    } else {
        return Err(bad(format!("unexpected tensor {name}")));
    };
    let plane = |g: String| Ok(Place::Plane(g, part.unwrap_or(Part::Codes)));
    match stem {
        "lm_head" => return plane("output".into()),
        "model.language_model.embed_tokens" => return plane("token_embd".into()),
        "model.language_model.norm" if part.is_none() => {
            return Ok(Place::Norm("output_norm.weight".into(), false));
        }
        _ => {}
    }
    let rest = stem
        .strip_prefix("model.language_model.layers.")
        .ok_or_else(|| bad(format!("unexpected tensor {name}")))?;
    let (i, what) = rest
        .split_once('.')
        .ok_or_else(|| bad(format!("unexpected tensor {name}")))?;
    let i: usize = i
        .parse()
        .map_err(|_| bad(format!("unexpected tensor {name}")))?;
    let g = |s: &str| format!("blk.{i}.{s}");
    let norm = |s: &str| {
        if part.is_some() {
            Err(bad(format!("unexpected tensor {name}")))
        } else {
            Ok(Place::Norm(g(s), true))
        }
    };
    match what {
        "self_attn.q_proj" => plane(g("attn_q")),
        "self_attn.k_proj" => plane(g("attn_k")),
        "self_attn.v_proj" => plane(g("attn_v")),
        "self_attn.o_proj" => plane(g("attn_output")),
        "self_attn.gate_proj" => plane(g("attn_gate")),
        "mlp.gate_proj" => plane(g("ffn_gate")),
        "mlp.up_proj" => plane(g("ffn_up")),
        "mlp.down_proj" => plane(g("ffn_down")),
        "input_layernorm" => norm("attn_norm.weight"),
        "post_attention_layernorm" => norm("post_attention_norm.weight"),
        "pre_feedforward_layernorm" => norm("ffn_norm.weight"),
        "post_feedforward_layernorm" => norm("post_ffw_norm.weight"),
        _ => Err(bad(format!("unexpected tensor {name}"))),
    }
}

fn tensor_info(name: String, dims: Vec<u64>, ty: GgmlType, offset: u64) -> TensorInfo {
    TensorInfo {
        name,
        dims,
        raw_type: ty.raw(),
        ggml_type: ty,
        offset,
    }
}

/// Open the release in `dir` as a `muse-glimmer` GGUF (module doc).
pub fn open_nvfp4(dir: &Path) -> Result<MappedGguf, ViewError> {
    let cfg = read_json(&dir.join("config.json"))?;
    let tx = Text::read(&cfg)?;
    let index = read_json(&dir.join("model.safetensors.index.json"))?;
    let mut files: Vec<String> = index
        .get("weight_map")
        .and_then(Json::as_object)
        .ok_or_else(|| bad("model.safetensors.index.json has no weight_map"))?
        .values()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    files.sort();
    files.dedup();

    // the shards, mapped as they are, their text tensors under GGUF names
    let mut parts = Vec::with_capacity(files.len() + 1);
    // norms the view computes: (GGUF name, centered, bf16 bytes' location)
    let mut norms: Vec<(String, bool, usize, StTensor)> = Vec::new();
    let mut seen: HashMap<String, u8> = HashMap::new();
    for (si, f) in files.iter().enumerate() {
        let path = dir.join(f);
        let st = SafetensorsFile::open(&path)
            .map_err(|e| ViewError::File(path.clone(), e.to_string()))?;
        let (mmap, data_off, tensors) = st.into_parts();
        let mut infos = Vec::new();
        let mut names: Vec<&String> = tensors.keys().collect();
        names.sort();
        for name in names {
            let t = &tensors[name];
            match place(name)? {
                Place::Skip => {}
                Place::Norm(g, centered) => {
                    if t.dtype != StDtype::Bf16 || t.shape != [tx.n_embd as usize] {
                        return Err(bad(format!("{name}: {:?} {:?}", t.dtype, t.shape)));
                    }
                    norms.push((g, centered, si, t.clone()));
                }
                Place::Plane(g, part) => {
                    let off = t.begin as u64;
                    let info = match part {
                        Part::Codes | Part::Scales => {
                            let want = if matches!(part, Part::Codes) {
                                StDtype::U8
                            } else {
                                StDtype::F8E4m3
                            };
                            if t.dtype != want || t.shape.len() != 2 {
                                return Err(bad(format!("{name}: {:?} {:?}", t.dtype, t.shape)));
                            }
                            let suffix = if matches!(part, Part::Codes) {
                                "weight"
                            } else {
                                "weight_scale"
                            };
                            let dims = vec![t.shape[1] as u64, t.shape[0] as u64];
                            tensor_info(format!("{g}.{suffix}"), dims, GgmlType::I8, off)
                        }
                        Part::Global | Part::Input => {
                            if t.dtype != StDtype::F32 || t.end - t.begin != 4 {
                                return Err(bad(format!("{name}: {:?} {:?}", t.dtype, t.shape)));
                            }
                            let suffix = if matches!(part, Part::Global) {
                                "scale"
                            } else {
                                "input_scale"
                            };
                            tensor_info(format!("{g}.{suffix}"), vec![1], GgmlType::F32, off)
                        }
                    };
                    *seen.entry(g).or_default() |= 1 << part as u8;
                    infos.push(info);
                }
            }
        }
        let gguf = GgufFile {
            version: 3,
            alignment: 32,
            metadata: HashMap::new(),
            tensors: infos,
            data_offset: data_off as u64,
        };
        parts.push((mmap, gguf, path));
    }

    // every plane complete: codes, scales, global; the MLP's with its static
    // activation scale (W4A4), nothing else with one (W4A16)
    let mut planes: Vec<String> = vec!["token_embd".into(), "output".into()];
    for i in 0..tx.n_layer {
        for p in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_gate",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            planes.push(format!("blk.{i}.{p}"));
        }
    }
    for p in &planes {
        let w4a4 = p.contains(".ffn_");
        let want = 0b0111u8 | if w4a4 { 0b1000 } else { 0 };
        if seen.get(p).copied() != Some(want) {
            return Err(bad(format!(
                "{p}: parts {:04b}, want {want:04b} (codes, scales, global{})",
                seen.get(p).copied().unwrap_or(0),
                if w4a4 { ", input scale" } else { "" }
            )));
        }
    }
    if seen.len() != planes.len() {
        return Err(bad(format!("{} planes, want {}", seen.len(), planes.len())));
    }
    if norms.len() != 4 * tx.n_layer + 1 {
        return Err(bad(format!(
            "{} norms, want {}",
            norms.len(),
            4 * tx.n_layer + 1
        )));
    }

    // the first part: the computed tensors, then the metadata
    let mut buf: Vec<u8> = Vec::new();
    let mut infos = Vec::new();
    let mut push_f32 = |name: String, vals: &[f32], buf: &mut Vec<u8>| {
        let off = buf.len() as u64;
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        infos.push(tensor_info(
            name,
            vec![vals.len() as u64],
            GgmlType::F32,
            off,
        ));
    };
    norms.sort_by(|a, b| a.0.cmp(&b.0));
    for (g, centered, si, t) in &norms {
        let (map, gguf, _) = &parts[*si];
        let at = gguf.data_offset as usize + t.begin;
        let raw = &map[at..at + (t.end - t.begin)];
        let vals: Vec<f32> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| {
                let w = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16);
                if *centered { 1.0 + w } else { w }
            })
            .collect();
        push_f32(g.clone(), &vals, &mut buf);
    }
    let hd = tx.head_dim as usize;
    for i in 0..tx.n_layer {
        push_f32(
            format!("blk.{i}.attn_q_norm.weight"),
            &vec![tx.qk_scale; hd],
            &mut buf,
        );
        push_f32(
            format!("blk.{i}.attn_k_norm.weight"),
            &vec![1.0; hd],
            &mut buf,
        );
    }

    let a = "muse-glimmer";
    let mut md: HashMap<String, Value> = HashMap::new();
    let mut put = |k: &str, v: Value| {
        md.insert(k.to_owned(), v);
    };
    put("general.architecture", Value::Str(a.into()));
    put(
        "general.name",
        Value::Str("Muse-Glimmer-1.5-30B-NVFP4".into()),
    );
    put(&format!("{a}.block_count"), Value::U32(tx.n_layer as u32));
    put(&format!("{a}.context_length"), Value::U32(tx.ctx as u32));
    put(
        &format!("{a}.embedding_length"),
        Value::U32(tx.n_embd as u32),
    );
    put(
        &format!("{a}.feed_forward_length"),
        Value::U32(tx.n_ff as u32),
    );
    put(
        &format!("{a}.attention.head_count"),
        Value::U32(tx.n_head as u32),
    );
    put(
        &format!("{a}.attention.head_count_kv"),
        Value::U32(tx.n_kv as u32),
    );
    put(
        &format!("{a}.attention.key_length"),
        Value::U32(tx.head_dim as u32),
    );
    put(
        &format!("{a}.attention.value_length"),
        Value::U32(tx.head_dim as u32),
    );
    put(
        &format!("{a}.attention.layer_norm_rms_epsilon"),
        Value::F32(tx.eps),
    );
    put(&format!("{a}.rope.freq_base"), Value::F32(tx.theta));
    put(
        &format!("{a}.final_logit_softcapping"),
        Value::F32(tx.softcap),
    );
    put(&format!("{a}.logit_scale"), Value::F32(tx.logit_scale));
    put(
        &format!("{a}.attention.sliding_window"),
        Value::U32(tx.swa as u32),
    );
    put(
        &format!("{a}.attention.sliding_window_pattern"),
        Value::Array(tx.sliding.iter().map(|&b| Value::Bool(b)).collect()),
    );
    put(KEY_MODELOPT, Value::Bool(true));
    put(KEY_HALF_SPLIT_ROPE, Value::Bool(true));
    // the vocabulary, for the lane's marker scan (the runner's tokenizer is
    // the release's tokenizer.json)
    put(
        "tokenizer.ggml.tokens",
        Value::Array(vocab(dir)?.into_iter().map(Value::Str).collect()),
    );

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
        tensors: infos,
        data_offset: 0,
    };
    let mut all = vec![(anon, first, dir.join("config.json"))];
    all.extend(parts);
    Ok(MappedGguf::from_parts(all)?)
}

/// tokenizer.json's tokens by id (added tokens included).
fn vocab(dir: &Path) -> Result<Vec<String>, ViewError> {
    let tj = read_json(&dir.join("tokenizer.json"))?;
    let mut by_id: Vec<Option<String>> = Vec::new();
    let mut set = |id: usize, s: &str| {
        if by_id.len() <= id {
            by_id.resize(id + 1, None);
        }
        by_id[id] = Some(s.to_owned());
    };
    if let Some(v) = tj.pointer("/model/vocab").and_then(Json::as_object) {
        for (s, id) in v {
            if let Some(id) = id.as_u64() {
                set(id as usize, s);
            }
        }
    }
    if let Some(a) = tj.get("added_tokens").and_then(Json::as_array) {
        for t in a {
            if let (Some(id), Some(s)) = (
                t.get("id").and_then(Json::as_u64),
                t.get("content").and_then(Json::as_str),
            ) {
                set(id as usize, s);
            }
        }
    }
    Ok(by_id
        .into_iter()
        .enumerate()
        .map(|(i, s)| s.unwrap_or_else(|| format!("<unused{i}>")))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The release on disk (`MUSE15_NVFP4_DIR`): every text plane present and
    /// complete, the norms computed, the geometry the lane expects.
    #[test]
    fn view_of_the_release() {
        let Some(dir) = std::env::var_os("MUSE15_NVFP4_DIR") else {
            eprintln!("SKIP: MUSE15_NVFP4_DIR");
            return;
        };
        let m = open_nvfp4(Path::new(&dir)).expect("view");
        assert_eq!(m.gguf().architecture(), Some("muse-glimmer"));
        let (q, _) = m.tensor_bytes("blk.0.attn_q.weight").expect("q codes");
        assert_eq!(q.dims, [3328, 4096]);
        let (s, b) = m
            .tensor_bytes("blk.51.ffn_down.input_scale")
            .expect("down input scale");
        assert_eq!((s.dims.as_slice(), b.len()), ([1u64].as_slice(), 4));
        let (_, n) = m.tensor_bytes("blk.0.attn_norm.weight").expect("norm");
        assert_eq!(n.len(), 6656 * 4);
        let (_, qn) = m.tensor_bytes("blk.3.attn_q_norm.weight").expect("q norm");
        assert_eq!(f32::from_le_bytes(qn[0..4].try_into().unwrap()), 3.87);
        assert!(m.tensor_info("v.blk.0.attn_q.weight").is_none());
    }
}
