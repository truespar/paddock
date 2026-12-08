//! Where the Qwen3.5-class picture tower's tensors come from: an mmproj GGUF
//! (llama.cpp's converter), or a checkpoint's own `model.visual.*` (Qwen4's
//! FP8 release ships its tower that way, in BF16). The two hold the same
//! tensors - on Qwen4-35B-A3B every one of the 333 is bit for bit the
//! mmproj's - under different names, with the GGUF's patch embedding split
//! into its two temporal slices. The loader asks for GGUF names and this
//! maps them, so both sources build the same tower through one code path.

use std::path::Path;

use half::f16;
use paddock_models::gguf::Value;
use paddock_models::mapped::MappedGguf;
use paddock_models::safetensors::{StDtype, TensorSource};

use super::vision::{PixelBudget, host_f32};
use crate::gpu::{GpuExecutor, HalfTensor};
use crate::gpu_model::gpt_oss::GpuModelError;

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
        }
    }

    /// `config.json`'s `vision_config` and the processor's own file. The
    /// tower's LayerNorms are `nn.LayerNorm(eps=1e-6)` in the reference (no
    /// config key carries it); the pixel budget is the processor's `size`,
    /// which Qwen spells as pixel AREAS under edge names.
    pub fn from_hf(dir: &Path) -> Result<Self, GpuModelError> {
        let read = |f: &str| -> Result<serde_json::Value, GpuModelError> {
            let p = dir.join(f);
            let s = std::fs::read_to_string(&p).map_err(|e| {
                GpuModelError::Unsupported(format!("vision tower: {}: {e}", p.display()))
            })?;
            serde_json::from_str(&s).map_err(|e| {
                GpuModelError::Unsupported(format!("vision tower: {}: {e}", p.display()))
            })
        };
        let cfg = read("config.json")?;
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
        let pp = read("preprocessor_config.json")?;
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
        })
    }
}

/// The tensor source; every lookup takes the GGUF name (`v.blk.{i}.ln1.weight`).
pub(super) enum Src<'a> {
    Gguf(&'a MappedGguf),
    Hf(&'a dyn TensorSource),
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
            Src::Hf(_) => {
                let (h, dims) = self.host(name)?;
                Ok(HalfTensor {
                    buf: exec.to_device_f16(&h, name)?,
                    dims,
                })
            }
        }
    }
}
