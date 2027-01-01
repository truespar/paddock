//! Where the Qwen3.5-class picture tower's tensors come from: an mmproj GGUF
//! (llama.cpp's converter), or a checkpoint's own `model.visual.*` (Qwen4's
//! FP8 release ships its tower that way, in BF16). The two hold the same
//! tensors - on Qwen4-35B-A3B every one of the 333 is bit for bit the
//! mmproj's - under different names, with the GGUF's patch embedding split
//! into its two temporal slices. The loader asks for GGUF names and this
//! maps them, so both sources build the same tower through one code path.
//!
//! Hy4's tower is the same graph with other seams ([`Seams`]): one patch
//! convolution, no rotary, the exact GELU, an RMS norm ahead of a
//! convolutional merger, a learned newline behind every merged row.

use std::path::Path;

use half::f16;
use paddock_models::gguf::Value;
use paddock_models::mapped::MappedGguf;
use paddock_models::safetensors::{StDtype, TensorSource};

use super::vision::{PixelBudget, host_f32};
use crate::gpu::{GpuExecutor, HalfTensor};
use crate::gpu_model::gpt_oss::GpuModelError;

/// Where a patch grid of `n` samples the learned position grid of `side`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum PosGrid {
    /// corner to corner
    Corners,
    /// half-pixel centres, `side / (n + more)` grid cells a patch: torch's
    /// `interpolate(scale_factor = (n + more) / side)`
    Centres { more: f64 },
}

/// How a picture comes onto its canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fit {
    /// its aspect kept, black around it
    Letterbox,
    /// stretched over all of it
    Stretch,
}

/// What a family does its own way in the tower they share.
#[derive(Clone, Copy, Debug)]
pub(super) struct Seams {
    /// two temporal patch convolutions, summed for a still
    pub two_convs: bool,
    /// the erf GELU, not its tanh form
    pub exact_gelu: bool,
    /// the merger's norm is an RMS norm, without a bias
    pub rms_merger: bool,
    /// a learned row stands behind every merged row
    pub newline: bool,
    /// a patch's queries and keys turn by its place in the grid; a tower that
    /// does not hands the rotary zeros, which turn nothing
    pub turned: bool,
    pub positions: PosGrid,
    pub fit: Fit,
}

impl Seams {
    const QWEN: Self = Self {
        two_convs: true,
        exact_gelu: false,
        rms_merger: false,
        newline: false,
        turned: true,
        positions: PosGrid::Corners,
        fit: Fit::Letterbox,
    };
    const HY: Self = Self {
        two_convs: false,
        exact_gelu: true,
        rms_merger: true,
        newline: true,
        turned: false,
        positions: PosGrid::Centres { more: 0.1 },
        fit: Fit::Stretch,
    };
}

/// The tower's geometry and preprocessing constants, from the GGUF's `clip.*`
/// keys or the checkpoint's `vision_config` + `preprocessor_config.json`.
pub(super) struct TowerMeta {
    pub n_layers: usize,
    pub embd: usize,
    pub n_heads: usize,
    pub patch: usize,
    pub eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub budget: PixelBudget,
    /// tower blocks a DeepStack merger follows, ascending
    pub deepstack: Vec<usize>,
    pub seams: Seams,
}

fn read_json(dir: &Path, f: &str) -> Result<serde_json::Value, GpuModelError> {
    let p = dir.join(f);
    let bad = |e: String| GpuModelError::Unsupported(format!("vision tower: {}: {e}", p.display()));
    let s = std::fs::read_to_string(&p).map_err(|e| bad(e.to_string()))?;
    serde_json::from_str(&s).map_err(|e| bad(e.to_string()))
}

impl TowerMeta {
    pub fn from_gguf(map: &MappedGguf) -> Self {
        let meta = &map.gguf().metadata;
        let u = |k: &str| {
            meta.get(k)
                .and_then(Value::as_u64)
                .unwrap_or_else(|| panic!("missing vision meta {k}")) as usize
        };
        let arr3 = |k: &str| -> [f32; 3] {
            match meta.get(k) {
                Some(Value::Array(a)) => {
                    let v: Vec<f32> = a.iter().filter_map(Value::as_f32).collect();
                    [v[0], v[1], v[2]]
                }
                _ => [0.5, 0.5, 0.5],
            }
        };
        let patch = u("clip.vision.patch_size");
        let deepstack = match meta.get("clip.vision.is_deepstack_layers") {
            Some(Value::Array(flags)) => flags
                .iter()
                .enumerate()
                .filter(|(_, f)| matches!(f, Value::Bool(true)))
                .map(|(i, _)| i)
                .collect(),
            _ => Vec::new(),
        };
        Self {
            n_layers: u("clip.vision.block_count"),
            embd: u("clip.vision.embedding_length"),
            n_heads: u("clip.vision.attention.head_count"),
            patch,
            eps: meta
                .get("clip.vision.attention.layer_norm_epsilon")
                .and_then(Value::as_f32)
                .unwrap_or(1e-6),
            image_mean: arr3("clip.vision.image_mean"),
            image_std: arr3("clip.vision.image_std"),
            budget: PixelBudget::from_gguf(map, patch),
            deepstack,
            seams: Seams::QWEN,
        }
    }

    /// `config.json`'s `vision_config` and the processor's own file. The
    /// tower's LayerNorms are `nn.LayerNorm(eps=1e-6)` in the reference (no
    /// config key carries it); the pixel budget is the processor's `size`,
    /// which Qwen spells as pixel AREAS under edge names.
    pub fn from_hf(dir: &Path) -> Result<Self, GpuModelError> {
        let cfg = read_json(dir, "config.json")?;
        let vc = cfg.get("vision_config").ok_or_else(|| {
            GpuModelError::Unsupported("vision tower: config.json has no vision_config".into())
        })?;
        let u = |k: &str| -> Result<usize, GpuModelError> {
            vc.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| {
                    GpuModelError::Unsupported(format!("vision tower: vision_config.{k} missing"))
                })
        };
        let pp = read_json(dir, "preprocessor_config.json")?;
        let arr3 = |k: &str| -> [f32; 3] {
            pp.get(k)
                .and_then(serde_json::Value::as_array)
                .filter(|a| a.len() == 3)
                .map_or([0.5; 3], |a| {
                    let f = |i: usize| a[i].as_f64().unwrap_or(0.5) as f32;
                    [f(0), f(1), f(2)]
                })
        };
        let px = |k: &str| {
            pp.get("size")
                .and_then(|s| s.get(k))
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as usize)
        };
        let deepstack = vc
            .get("deepstack_visual_indexes")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().map(|v| v as usize))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            n_layers: u("depth")?,
            embd: u("hidden_size")?,
            n_heads: u("num_heads")?,
            patch: u("patch_size")?,
            eps: 1e-6,
            image_mean: arr3("image_mean"),
            image_std: arr3("image_std"),
            budget: PixelBudget {
                min_pixels: px("shortest_edge").unwrap_or(PixelBudget::QWEN_SPEC.min_pixels),
                max_pixels: px("longest_edge").unwrap_or(PixelBudget::QWEN_SPEC.max_pixels),
            },
            deepstack,
            seams: Seams::QWEN,
        })
    }

    /// Hy4's, from `config.json`'s `vision_config` and the `image_processor`
    /// of `processor_config.json`. A tower with another merger or other
    /// positions is refused.
    pub fn from_hy(dir: &Path) -> Result<Self, GpuModelError> {
        let lacks = |k: &str| GpuModelError::Unsupported(format!("vision tower: no usable {k}"));
        let cfg = read_json(dir, "config.json")?;
        let vc = cfg
            .get("vision_config")
            .ok_or_else(|| lacks("vision_config"))?;
        let pp = read_json(dir, "processor_config.json")?;
        let ip = pp
            .get("image_processor")
            .ok_or_else(|| lacks("image_processor"))?;
        let n = |v: &serde_json::Value, k: &str| {
            let n = v.get(k).and_then(serde_json::Value::as_u64);
            n.map(|n| n as usize).ok_or_else(|| lacks(k))
        };
        for (v, k, want) in [
            (
                vc,
                "projector_type",
                serde_json::json!("rmsnorm_mlp_adapter"),
            ),
            (vc, "hidden_act", serde_json::json!("gelu")),
            (vc, "interpolate_mode", serde_json::json!("bilinear")),
            (vc, "cat_extra_token", serde_json::json!(0)),
            (vc, "spatial_merge_size", serde_json::json!(2)),
            (vc, "spatial_patch_size", serde_json::json!(1)),
            (ip, "resize_mode", serde_json::json!("stretch")),
            (ip, "merge_size", serde_json::json!(2)),
        ] {
            if v.get(k) != Some(&want) {
                return Err(GpuModelError::Unsupported(format!(
                    "vision tower: {k} is {:?}, this graph is of {want}",
                    v.get(k)
                )));
            }
        }
        // the release names a `rope_2d_theta` and leaves the switch for it out
        if vc.get("use_2d_rope").is_some_and(|v| v != false) {
            return Err(GpuModelError::Unsupported(
                "vision tower: use_2d_rope, which no release had".into(),
            ));
        }
        let arr3 = |k: &str| -> Result<[f32; 3], GpuModelError> {
            let a = ip.get(k).and_then(serde_json::Value::as_array);
            let v: Option<Vec<f32>> =
                a.and_then(|a| a.iter().map(|x| Some(x.as_f64()? as f32)).collect());
            v.and_then(|v| v.try_into().ok()).ok_or_else(|| lacks(k))
        };
        Ok(Self {
            n_layers: n(vc, "num_hidden_layers")?,
            embd: n(vc, "hidden_size")?,
            n_heads: n(vc, "num_attention_heads")?,
            patch: n(vc, "patch_size")?,
            eps: vc
                .get("rms_norm_eps")
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| lacks("rms_norm_eps"))? as f32,
            image_mean: arr3("image_mean")?,
            image_std: arr3("image_std")?,
            budget: PixelBudget {
                min_pixels: n(ip, "min_pixels")?,
                max_pixels: n(ip, "max_pixels")?,
            },
            deepstack: Vec::new(),
            seams: Seams::HY,
        })
    }
}

/// The tensor source; every lookup takes the GGUF name (`v.blk.{i}.ln1.weight`).
pub(super) enum Src<'a> {
    Gguf(&'a MappedGguf),
    Hf(&'a dyn TensorSource),
    /// Hy4's `vit.*`
    Hy(&'a dyn TensorSource),
}

/// A tensor of Hy4's tower under its GGUF name, with GGUF dims.
fn hy_f32(st: &dyn TensorSource, name: &str) -> Result<(Vec<f32>, Vec<usize>), GpuModelError> {
    let odd = |s: &[usize]| GpuModelError::Unsupported(format!("vision tower: {name} is {s:?}"));
    let plain = |hf: &str| -> Result<(Vec<f32>, Vec<usize>), GpuModelError> {
        let (v, mut shape) = st_f32(st, &format!("vit.{hf}"))?;
        shape.reverse();
        Ok((v, shape))
    };
    if let Some(rest) = name.strip_prefix("v.blk.") {
        let split = rest.split_once('.').and_then(|(i, n)| {
            let (part, kind) = n.rsplit_once('.')?;
            Some((format!("layers.{i}"), part, kind))
        });
        let (at, part, kind) = split.ok_or_else(|| odd(&[]))?;
        let hf = match part {
            "ln1" => "input_layernorm",
            "ln2" => "post_attention_layernorm",
            "attn_out" => "self_attn.o_proj",
            "ffn_up" => "mlp.dense_h_to_4h",
            "ffn_down" => "mlp.dense_4h_to_h",
            // the loader's fused plane, one projection after the other
            "attn_qkv" => {
                let mut all = Vec::new();
                let mut dims = Vec::new();
                for p in ["q", "k", "v"] {
                    let (v, d) = plain(&format!("{at}.self_attn.{p}_proj.{kind}"))?;
                    all.extend(v);
                    dims = d;
                }
                *dims.last_mut().ok_or_else(|| odd(&[]))? *= 3;
                return Ok((all, dims));
            }
            _ => return Err(odd(&[])),
        };
        return plain(&format!("{at}.{hf}.{kind}"));
    }
    match name {
        "v.patch_embd.weight" => plain("embeddings.patch_embedding.weight"),
        "v.patch_embd.bias" => plain("embeddings.patch_embedding.bias"),
        "v.position_embd.weight" => {
            // row 0 is of a class token the tower does not have
            let (mut v, mut d) = plain("embeddings.position_embedding.weight")?;
            let [e, n] = d[..] else {
                return Err(odd(&d));
            };
            v.drain(..e);
            d[1] = n - 1;
            Ok((v, d))
        }
        "v.post_ln.weight" => plain("perceive.norm.weight"),
        "v.newline" => plain("perceive.image_newline"),
        // a 2x2 convolution of stride 2 is a projection of four patches side
        // by side: `[out][c][dy][dx]` to `[out][dy][dx][c]`
        "mm.0.weight" => {
            let (w, d) = plain("perceive.proj.0.weight")?;
            let [2, 2, c, out] = d[..] else {
                return Err(odd(&d));
            };
            let mut v = vec![0.0f32; w.len()];
            for (to, from) in v.chunks_exact_mut(4 * c).zip(w.chunks_exact(4 * c)) {
                for (ci, cell) in from.as_chunks::<4>().0.iter().enumerate() {
                    for (at, x) in cell.iter().enumerate() {
                        to[at * c + ci] = *x;
                    }
                }
            }
            Ok((v, vec![4 * c, out]))
        }
        "mm.0.bias" => plain("perceive.proj.0.bias"),
        "mm.2.weight" => {
            let (v, d) = plain("perceive.proj.2.weight")?;
            let [1, 1, mid, out] = d[..] else {
                return Err(odd(&d));
            };
            Ok((v, vec![mid, out]))
        }
        "mm.2.bias" => plain("perceive.proj.2.bias"),
        _ => Err(odd(&[])),
    }
}

/// The checkpoint name of a GGUF tower tensor (the patch embedding is a
/// slice, handled by the caller). None = no such tensor in a checkpoint.
fn hf_name(gguf: &str) -> Option<String> {
    let fixed = match gguf {
        "v.patch_embd.bias" => Some("patch_embed.proj.bias"),
        "v.position_embd.weight" => Some("pos_embed.weight"),
        "v.post_ln.weight" => Some("merger.norm.weight"),
        "v.post_ln.bias" => Some("merger.norm.bias"),
        "mm.0.weight" => Some("merger.linear_fc1.weight"),
        "mm.0.bias" => Some("merger.linear_fc1.bias"),
        "mm.2.weight" => Some("merger.linear_fc2.weight"),
        "mm.2.bias" => Some("merger.linear_fc2.bias"),
        _ => None,
    };
    if let Some(n) = fixed {
        return Some(format!("model.visual.{n}"));
    }
    let rest = gguf.strip_prefix("v.blk.")?;
    let (i, name) = rest.split_once('.')?;
    let (part, kind) = name.rsplit_once('.')?;
    let hf = match part {
        "ln1" => "norm1",
        "ln2" => "norm2",
        "attn_qkv" => "attn.qkv",
        "attn_out" => "attn.proj",
        "ffn_up" => "mlp.linear_fc1",
        "ffn_down" => "mlp.linear_fc2",
        _ => return None,
    };
    Some(format!("model.visual.blocks.{i}.{hf}.{kind}"))
}

fn st_f32(st: &dyn TensorSource, name: &str) -> Result<(Vec<f32>, Vec<usize>), GpuModelError> {
    let (t, bytes) = st.tensor(name).ok_or_else(|| {
        GpuModelError::Unsupported(format!("vision tower: checkpoint lacks {name}"))
    })?;
    let data = match t.dtype {
        // bf16 = the top half of the f32 bit pattern - exact widening
        StDtype::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
            .collect(),
        StDtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        StDtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect(),
        d => {
            return Err(GpuModelError::Unsupported(format!(
                "vision tower: {name} is {d:?}, not a float plane"
            )));
        }
    };
    Ok((data, t.shape.clone()))
}

impl Src<'_> {
    /// A tensor as host f32 with GGUF dims (innermost first).
    pub fn host(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), GpuModelError> {
        let st = match self {
            Src::Gguf(map) => return host_f32(map, name),
            Src::Hy(st) => return hy_f32(*st, name),
            Src::Hf(st) => *st,
        };
        // the GGUF splits the Conv3d's [out, c, t=2, p, p] weight into one
        // [out][c][p][p] plane per temporal slice: `.weight` is t = 0,
        // `.weight.1` is t = 1
        let slice = match name {
            "v.patch_embd.weight" => Some(0usize),
            "v.patch_embd.weight.1" => Some(1),
            _ => None,
        };
        if let Some(t) = slice {
            let (w, shape) = st_f32(st, "model.visual.patch_embed.proj.weight")?;
            let [out, c, nt, ph, pw] = shape[..] else {
                return Err(GpuModelError::Unsupported(format!(
                    "vision tower: patch embedding is {shape:?}, not [out, c, t, p, p]"
                )));
            };
            if nt != 2 {
                return Err(GpuModelError::Unsupported(format!(
                    "vision tower: {nt} temporal slices in the patch embedding (expected 2)"
                )));
            }
            let plane = ph * pw;
            let mut v = Vec::with_capacity(out * c * plane);
            for o in 0..out {
                for ci in 0..c {
                    let at = ((o * c + ci) * nt + t) * plane;
                    v.extend_from_slice(&w[at..at + plane]);
                }
            }
            return Ok((v, vec![pw, ph, c, out]));
        }
        let hf = hf_name(name).ok_or_else(|| {
            GpuModelError::Unsupported(format!("vision tower: no checkpoint name for {name}"))
        })?;
        let (v, mut shape) = st_f32(st, &hf)?;
        shape.reverse();
        Ok((v, shape))
    }

    /// An f16 GEMM plane: the file's 16-bit weights through the checked
    /// narrow (`narrow_to_f16`), the GGUF path's own upload on that source.
    pub fn half(&self, exec: &GpuExecutor, name: &str) -> Result<HalfTensor, GpuModelError> {
        match self {
            Src::Gguf(map) => Ok(exec.upload_f16(map, name)?),
            Src::Hf(_) | Src::Hy(_) => {
                let (h, dims) = self.host(name)?;
                Ok(HalfTensor {
                    buf: exec.to_device_f16(&h, name)?,
                    dims,
                })
            }
        }
    }
}
