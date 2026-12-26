//! The picture path: mistral_common's processor, Pixtral's tower and
//! Mistral's projector, from a decoded picture to the rows its `[IMG]`
//! tokens take.
//!
//! - the processor (slot 1152): the picture resized to whole 28-pixel tokens
//!   exactly as mistral_common does it (cv2 INTER_AREA on float32, the
//!   longest side capped at 1540, the ratio rounded half to even), then
//!   CLIP's mean / std into 14 x 14 patch rows;
//! - the tower (30 blocks at 2048): the patch conv as a GEMM, `ln_pre`, pre-
//!   norm blocks (RMSNorm, fused q|k|v, the 2D rope at each patch's own grid
//!   cell, attention within each picture, o onto the residual, RMSNorm, the
//!   gated-SiLU FFN) on the f16 tensor cores - the ops of the Nemotron 3.5
//!   Embed lane's Pixtral tower (slots 895-902), the release's interleaved
//!   rope pairs re-laid at load into the rotate-half order they read;
//! - the projector: RMSNorm, the 2 x 2 merge (four patch rows gathered back
//!   to back into the re-laid merger GEMM), the adapter w_in -> GELU (tanh)
//!   -> w_out, f32 rows straight into the trunk's embedding.
//!
//! A pass packs as many pictures as [`TOWER_PATCHES`] holds; every op is row-
//! wise or per picture, so a picture's rows do not depend on what shared its
//! pass.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use half::f16;
use paddock_models::ggml_type::GgmlType;
use paddock_models::mapped::MappedGguf;
use paddock_models::mistral5 as m5;
use paddock_models::mistral5::vision as mv;
use paddock_models::safetensors::{ShardedSafetensors, StDtype};

use crate::gpu::{GpuExecutor, HalfTensor, NE_PATCH_K, NE_TILE_SHIFT, ne_attn_rows};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::st_load::{bf16_to_f16_exact, f32_tensor};

/// Patch rows a tower pass holds: two of the largest pictures (1540 x 1540
/// = 12100 patches) fit with room to spare.
pub const TOWER_PATCHES: usize = 32768;

/// One picture as the request delivered it: RGB8, `w` x `h`, upright.
pub struct Picture<'a> {
    pub rgb: &'a [u8],
    pub w: usize,
    pub h: usize,
}

/// A picture's projected rows (`n` x 3072 f32), in its `[IMG]` order.
pub struct PictureRows {
    pub rows: CudaSlice<f32>,
    pub n: usize,
}

struct Layer {
    ln1: CudaSlice<f32>,
    qkv: HalfTensor,
    o: HalfTensor,
    ln2: CudaSlice<f32>,
    gu: HalfTensor,
    down: HalfTensor,
}

struct TowerScratch {
    patches: usize,
    rows16: CudaSlice<f16>,
    x: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    xn16: CudaSlice<f16>,
    qkv16: CudaSlice<f16>,
    attn16: CudaSlice<f16>,
    ff16: CudaSlice<f16>,
    pos: CudaSlice<u32>,
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    cu: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    midx: CudaSlice<u32>,
    m16: CudaSlice<f16>,
    y16: CudaSlice<f16>,
    g16: CudaSlice<f16>,
    gscr: CudaSlice<f32>,
}

pub(crate) struct Tower {
    patch: HalfTensor,
    ln_pre: CudaSlice<f32>,
    layers: Vec<Layer>,
    proj_norm: CudaSlice<f32>,
    merge: HalfTensor,
    w_in: HalfTensor,
    w_out: HalfTensor,
    inv: Vec<f32>,
    zeros: CudaSlice<f32>,
    scratch: Option<TowerScratch>,
    /// the arriving picture's bytes, grown to the largest seen
    stage: Option<CudaSlice<u8>>,
    pub bytes: u64,
}

/// Where the tower's tensors come from: the release (its own names) or a
/// GGUF export's mmproj (llama.cpp's clip names; the planes the converter
/// widened to F32 narrow back to bf16 exactly).
enum Src<'a> {
    St(&'a ShardedSafetensors),
    Mmproj(&'a MappedGguf),
}

/// The mmproj's name for a release tensor of the tower.
fn mmproj_name(name: &str) -> Option<String> {
    let fixed = match name {
        "vision_encoder.patch_conv.weight" => Some("v.patch_embd.weight"),
        "vision_encoder.ln_pre.weight" => Some("v.pre_ln.weight"),
        "pre_mm_projector_norm.weight" => Some("mm.input_norm.weight"),
        "patch_merger.merging_layer.weight" => Some("mm.patch_merger.weight"),
        "vision_language_adapter.w_in.weight" => Some("mm.1.weight"),
        "vision_language_adapter.w_out.weight" => Some("mm.2.weight"),
        _ => None,
    };
    if let Some(f) = fixed {
        return Some(f.to_owned());
    }
    let rest = name.strip_prefix("vision_encoder.transformer.layers.")?;
    let (i, t) = rest.split_once('.')?;
    let t = match t {
        "attention.wq.weight" => "attn_q.weight",
        "attention.wk.weight" => "attn_k.weight",
        "attention.wv.weight" => "attn_v.weight",
        "attention.wo.weight" => "attn_out.weight",
        "feed_forward.w1.weight" => "ffn_gate.weight",
        "feed_forward.w3.weight" => "ffn_up.weight",
        "feed_forward.w2.weight" => "ffn_down.weight",
        "attention_norm.weight" => "ln1.weight",
        "ffn_norm.weight" => "ln2.weight",
        _ => return None,
    };
    Some(format!("v.blk.{i}.{t}"))
}

impl Src<'_> {
    /// A tensor's bf16 words, `shape` in the release's order.
    fn words(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>, GpuModelError> {
        let words = |b: &[u8]| -> Vec<u16> {
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()
        };
        match self {
            Src::St(st) => {
                let (t, b) = st
                    .bytes(name)
                    .ok_or_else(|| GpuModelError::MissingMeta(format!("mistral5 tensor {name}")))?;
                if t.dtype != StDtype::Bf16 || t.shape != shape {
                    return Err(GpuModelError::Unsupported(format!(
                        "mistral5 {name}: {:?} {:?} (want BF16 {shape:?})",
                        t.dtype, t.shape
                    )));
                }
                Ok(words(b))
            }
            Src::Mmproj(map) => {
                let g = mmproj_name(name)
                    .ok_or_else(|| GpuModelError::MissingMeta(format!("mmproj name of {name}")))?;
                let (info, b) = map
                    .tensor_bytes(&g)
                    .map_err(|e| GpuModelError::Unsupported(format!("mistral5 mmproj {g}: {e}")))?;
                let mut ne: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
                while ne.len() > shape.len() && ne.last() == Some(&1) {
                    ne.pop();
                }
                let dims: Vec<usize> = ne.into_iter().rev().collect();
                if dims != shape {
                    return Err(GpuModelError::Unsupported(format!(
                        "mistral5 mmproj {g}: dims {dims:?}, want {shape:?}"
                    )));
                }
                match info.ggml_type {
                    GgmlType::Bf16 => Ok(words(b)),
                    GgmlType::F32 => b
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| {
                            let bits = u32::from_le_bytes(*c);
                            if bits & 0xffff != 0 {
                                return Err(GpuModelError::Unsupported(format!(
                                    "mistral5 mmproj {g}: not the release's bf16 values"
                                )));
                            }
                            Ok((bits >> 16) as u16)
                        })
                        .collect(),
                    t => Err(GpuModelError::Unsupported(format!(
                        "mistral5 mmproj {g}: {t:?} - the tower reads the BF16 mmproj"
                    ))),
                }
            }
        }
    }

    /// A vector's values in f32.
    fn vec(&self, name: &str, n: usize) -> Result<Vec<f32>, GpuModelError> {
        match self {
            Src::St(st) => f32_tensor(st, name, n),
            Src::Mmproj(_) => Ok(self
                .words(name, &[n])?
                .into_iter()
                .map(|w| f32::from_bits(u32::from(w) << 16))
                .collect()),
        }
    }
}

/// `[out][in]` bf16 words as an f16 plane (exact where f16 holds the value;
/// an overflow refuses the plane).
fn plane(
    e: &GpuExecutor,
    w: &[u16],
    in_dim: usize,
    out_dim: usize,
    what: &str,
    bytes: &mut u64,
) -> Result<HalfTensor, GpuModelError> {
    debug_assert_eq!(w.len(), in_dim * out_dim);
    let raw: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let h = bf16_to_f16_exact(&raw, what)?;
    *bytes += (h.len() * 2) as u64;
    Ok(HalfTensor {
        buf: e.f16_to_device(&h)?,
        dims: vec![in_dim, out_dim],
    })
}

/// HF's rope permutation of a q / k plane `[heads x hd][in]`: within each
/// head, row `2 i + j` (the release's interleaved pair) goes to `j hd / 2 +
/// i` (the rotate-half halves the rope kernel reads).
fn rope_rows(w: &[u16], heads: usize, hd: usize, in_dim: usize) -> Vec<u16> {
    let mut out = vec![0u16; w.len()];
    for h in 0..heads {
        for i in 0..hd / 2 {
            for j in 0..2 {
                let src = (h * hd + 2 * i + j) * in_dim;
                let dst = (h * hd + j * (hd / 2) + i) * in_dim;
                out[dst..dst + in_dim].copy_from_slice(&w[src..src + in_dim]);
            }
        }
    }
    out
}

impl Tower {
    /// The release's tower and projector (`vision_encoder.*`,
    /// `pre_mm_projector_norm`, `patch_merger`, `vision_language_adapter`).
    pub(crate) fn load(e: &GpuExecutor, st: &ShardedSafetensors) -> Result<Self, GpuModelError> {
        Self::load_from(e, &Src::St(st))
    }

    /// The tower and projector from a GGUF export's BF16 mmproj (llama.cpp's
    /// `pixtral` clip layout): the release's planes under clip names, the
    /// F32-widened ones narrowed back exactly.
    pub(crate) fn load_mmproj(e: &GpuExecutor, map: &MappedGguf) -> Result<Self, GpuModelError> {
        let g = map.gguf();
        if g.metadata
            .get("clip.projector_type")
            .and_then(|v| v.as_str())
            != Some("pixtral")
            || g.metadata
                .get("clip.vision.block_count")
                .and_then(|v| v.as_i64())
                != Some(mv::LAYERS as i64)
        {
            return Err(GpuModelError::Unsupported(
                "mistral5 mmproj: not a 30-layer pixtral projector".into(),
            ));
        }
        Self::load_from(e, &Src::Mmproj(map))
    }

    fn load_from(e: &GpuExecutor, st: &Src<'_>) -> Result<Self, GpuModelError> {
        let (vd, vf, nh, hd) = (mv::WIDTH, mv::FF, mv::HEADS, mv::HEAD_DIM);
        let mut bytes = 0u64;
        let vec =
            |name: &str, n: usize, bytes: &mut u64| -> Result<CudaSlice<f32>, GpuModelError> {
                let v = st.vec(name, n)?;
                *bytes += (n * 4) as u64;
                Ok(e.to_device(&v)?)
            };
        let words = |name: &str, shape: &[usize]| st.words(name, shape);
        // the patch conv [2048][3][14][14] is [out][588]; four zero columns
        let k0 = 3 * mv::PATCH * mv::PATCH;
        let conv = words(
            "vision_encoder.patch_conv.weight",
            &[vd, 3, mv::PATCH, mv::PATCH],
        )?;
        let mut w = vec![0u16; vd * NE_PATCH_K];
        for o in 0..vd {
            w[o * NE_PATCH_K..o * NE_PATCH_K + k0].copy_from_slice(&conv[o * k0..(o + 1) * k0]);
        }
        let patch = plane(e, &w, NE_PATCH_K, vd, "vision patch conv", &mut bytes)?;
        let ln_pre = vec("vision_encoder.ln_pre.weight", vd, &mut bytes)?;
        let mut layers = Vec::with_capacity(mv::LAYERS);
        for i in 0..mv::LAYERS {
            let l = |s: &str| format!("vision_encoder.transformer.layers.{i}.{s}");
            let mut qkv = rope_rows(&words(&l("attention.wq.weight"), &[vd, vd])?, nh, hd, vd);
            qkv.extend(rope_rows(
                &words(&l("attention.wk.weight"), &[vd, vd])?,
                nh,
                hd,
                vd,
            ));
            qkv.extend(words(&l("attention.wv.weight"), &[vd, vd])?);
            // gate and up interleaved in 16-row blocks (gate 8, up 8) - the
            // fused SwiGLU GEMM's layout
            let g = words(&l("feed_forward.w1.weight"), &[vf, vd])?;
            let u = words(&l("feed_forward.w3.weight"), &[vf, vd])?;
            let mut gu = vec![0u16; 2 * vf * vd];
            for b in 0..vf / 8 {
                for r in 0..8 {
                    let src = (8 * b + r) * vd;
                    let dg = (16 * b + r) * vd;
                    let du = (16 * b + 8 + r) * vd;
                    gu[dg..dg + vd].copy_from_slice(&g[src..src + vd]);
                    gu[du..du + vd].copy_from_slice(&u[src..src + vd]);
                }
            }
            layers.push(Layer {
                ln1: vec(&l("attention_norm.weight"), vd, &mut bytes)?,
                qkv: plane(e, &qkv, vd, 3 * vd, "vision qkv", &mut bytes)?,
                o: plane(
                    e,
                    &words(&l("attention.wo.weight"), &[vd, vd])?,
                    vd,
                    vd,
                    "vision o",
                    &mut bytes,
                )?,
                ln2: vec(&l("ffn_norm.weight"), vd, &mut bytes)?,
                gu: plane(e, &gu, vd, 2 * vf, "vision gate|up", &mut bytes)?,
                down: plane(
                    e,
                    &words(&l("feed_forward.w2.weight"), &[vd, vf])?,
                    vf,
                    vd,
                    "vision down",
                    &mut bytes,
                )?,
            });
        }
        let proj_norm = vec("pre_mm_projector_norm.weight", vd, &mut bytes)?;
        // the merger: columns from unfold's c * 4 + k to k * vd + c
        let n4 = mv::MERGE * mv::MERGE;
        let mw = words("patch_merger.merging_layer.weight", &[vd, vd * n4])?;
        let mut rl = vec![0u16; mw.len()];
        for o in 0..vd {
            for c in 0..vd {
                for k in 0..n4 {
                    rl[o * vd * n4 + k * vd + c] = mw[o * vd * n4 + c * n4 + k];
                }
            }
        }
        let merge = plane(e, &rl, vd * n4, vd, "patch merger", &mut bytes)?;
        let d = m5::WIDTH;
        let w_in = plane(
            e,
            &words("vision_language_adapter.w_in.weight", &[d, vd])?,
            vd,
            d,
            "adapter w_in",
            &mut bytes,
        )?;
        let w_out = plane(
            e,
            &words("vision_language_adapter.w_out.weight", &[d, d])?,
            d,
            d,
            "adapter w_out",
            &mut bytes,
        )?;
        Ok(Self {
            patch,
            ln_pre,
            layers,
            proj_norm,
            merge,
            w_in,
            w_out,
            inv: mv::inv_freq(),
            zeros: e.to_device(&vec![0.0f32; d])?,
            scratch: None,
            stage: None,
            bytes,
        })
    }

    /// Gates: the last pass's tower output before the projector (`n` patch
    /// rows of 2048, f32).
    pub fn last_tower_rows(&self, e: &GpuExecutor, n: usize) -> Result<Vec<f32>, GpuModelError> {
        let s = self
            .scratch
            .as_ref()
            .ok_or_else(|| GpuModelError::Unsupported("no pass yet".into()))?;
        Ok(e.m5_to_host(&s.x, n * mv::WIDTH)?)
    }

    /// Drop the pass planes (never the weights).
    pub fn release(&mut self) {
        self.scratch = None;
        self.stage = None;
    }

    fn ensure(&mut self, e: &GpuExecutor, patches: usize) -> Result<(), GpuModelError> {
        if self.scratch.as_ref().is_some_and(|s| s.patches >= patches) {
            return Ok(());
        }
        let p = patches
            .next_multiple_of(1024)
            .min(TOWER_PATCHES)
            .max(patches);
        let (vd, vf, hd) = (mv::WIDTH, mv::FF, mv::HEAD_DIM);
        let d = m5::WIDTH;
        let tokens = p / 4;
        self.scratch = None;
        self.scratch = Some(TowerScratch {
            patches: p,
            rows16: e.alloc_f16(p * NE_PATCH_K)?,
            x: e.alloc(p * vd)?,
            proj: e.alloc(p * vd)?,
            xn16: e.alloc_f16(p * vd)?,
            qkv16: e.alloc_f16(p * 3 * vd)?,
            attn16: e.alloc_f16(p * vd)?,
            ff16: e.alloc_f16(p * vf)?,
            pos: e.alloc_u32(p)?,
            cos: e.alloc(p * hd / 2)?,
            sin: e.alloc(p * hd / 2)?,
            cu: e.alloc_u32(p / 4 + 2)?,
            tiles: e.alloc_u32(p / ne_attn_rows(1) + p / 4 + 2)?,
            midx: e.alloc_u32(p)?,
            m16: e.alloc_f16(tokens * 4 * vd)?,
            y16: e.alloc_f16(tokens * vd)?,
            g16: e.alloc_f16(tokens * d)?,
            gscr: e.alloc(tokens * d)?,
        });
        Ok(())
    }

    /// Encode `pics` in order: each picture's projected rows.
    pub fn encode(
        &mut self,
        e: &GpuExecutor,
        pics: &[Picture<'_>],
    ) -> Result<Vec<Arc<PictureRows>>, GpuModelError> {
        let bad = |m: String| GpuModelError::Unsupported(format!("mistral5 picture: {m}"));
        let targets: Vec<(usize, usize)> = pics
            .iter()
            .map(|p| {
                if p.rgb.len() != 3 * p.w * p.h {
                    return Err(bad("its bytes do not match its size".into()));
                }
                mv::target(p.w, p.h).map_err(bad)
            })
            .collect::<Result<_, _>>()?;
        let patches = |(tw, th): (usize, usize)| (tw / mv::PATCH) * (th / mv::PATCH);
        let mut out = Vec::with_capacity(pics.len());
        let mut i = 0usize;
        while i < pics.len() {
            let mut j = i;
            let mut n = 0usize;
            while j < pics.len() && (j == i || n + patches(targets[j]) <= TOWER_PATCHES) {
                n += patches(targets[j]);
                j += 1;
            }
            if n > TOWER_PATCHES {
                return Err(bad(format!(
                    "{n} patches are past one pass's {TOWER_PATCHES}"
                )));
            }
            out.extend(self.pass(e, &pics[i..j], &targets[i..j])?);
            i = j;
        }
        Ok(out)
    }

    /// One picture through the processor alone: its f16 patch rows
    /// (`[patches][592]`) - the gates' probe of the pixel path.
    pub fn patch_rows(
        &mut self,
        e: &GpuExecutor,
        pic: &Picture<'_>,
    ) -> Result<Vec<f16>, GpuModelError> {
        let t = mv::target(pic.w, pic.h).map_err(GpuModelError::Unsupported)?;
        let n = (t.0 / mv::PATCH) * (t.1 / mv::PATCH);
        self.ensure(e, n)?;
        self.processor(e, std::slice::from_ref(pic), &[t])?;
        let s = self.scratch.as_ref().expect("tower scratch");
        Ok(e.to_host_f16_len(&s.rows16, n * NE_PATCH_K)?)
    }

    fn processor(
        &mut self,
        e: &GpuExecutor,
        pics: &[Picture<'_>],
        targets: &[(usize, usize)],
    ) -> Result<(), GpuModelError> {
        let raw_b = pics.iter().map(|p| p.rgb.len()).max().unwrap_or(0);
        if self.stage.as_ref().is_none_or(|s| s.len() < raw_b) {
            self.stage = None;
            self.stage = Some(e.alloc_u8(raw_b)?);
        }
        let s = self.scratch.as_mut().expect("tower scratch");
        let stage = self.stage.as_mut().expect("tower staging");
        let mut row = 0usize;
        for (p, &(tw, th)) in pics.iter().zip(targets) {
            e.upload_u8_into(p.rgb, &mut stage.slice_mut(0..p.rgb.len()))?;
            e.m5_img_prep(
                stage,
                (p.w, p.h),
                (tw, th),
                &mv::MEAN,
                &mv::STD,
                &mut s.rows16,
                row,
            )?;
            row += (tw / mv::PATCH) * (th / mv::PATCH);
        }
        Ok(())
    }

    /// One tower pass over pictures whose patches fit [`TOWER_PATCHES`].
    fn pass(
        &mut self,
        e: &GpuExecutor,
        pics: &[Picture<'_>],
        targets: &[(usize, usize)],
    ) -> Result<Vec<Arc<PictureRows>>, GpuModelError> {
        let n: usize = targets
            .iter()
            .map(|&(w, h)| (w / mv::PATCH) * (h / mv::PATCH))
            .sum();
        self.ensure(e, n)?;
        let (vd, nh, hd) = (mv::WIDTH, mv::HEADS, mv::HEAD_DIM);
        let half = hd / 2;
        let d = m5::WIDTH;
        // host tables: per patch its rope angles' cos / sin, the pictures'
        // row offsets and attention tiles, the merge gather
        let mut cos = Vec::with_capacity(n * half);
        let mut sin = Vec::with_capacity(n * half);
        let mut cu = vec![0u32];
        let mut tiles = Vec::new();
        let mut midx = Vec::with_capacity(n);
        let mut ang = vec![0f32; half];
        let per = ne_attn_rows(1);
        let mut toks = Vec::with_capacity(targets.len());
        for (k, &(tw, th)) in targets.iter().enumerate() {
            let (pw, ph) = (tw / mv::PATCH, th / mv::PATCH);
            let first = *cu.last().expect("cu") as usize;
            for r in 0..ph {
                for col in 0..pw {
                    mv::rope_angles(&self.inv, r, col, &mut ang);
                    for &a in &ang {
                        cos.push((a as f64).cos() as f32);
                        sin.push((a as f64).sin() as f32);
                    }
                }
            }
            // merged token (i, j): patches (2i + dy, 2j + dx), dy-major
            for i in 0..ph / 2 {
                for j in 0..pw / 2 {
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        midx.push((first + (2 * i + dy) * pw + 2 * j + dx) as u32);
                    }
                }
            }
            for t in 0..(pw * ph).div_ceil(per) {
                tiles.push(((k as u32) << NE_TILE_SHIFT) | t as u32);
            }
            cu.push((first + pw * ph) as u32);
            toks.push((pw / 2) * (ph / 2));
        }
        let pos: Vec<u32> = (0..n as u32).collect();
        let tokens = n / 4;
        {
            let s = self.scratch.as_mut().expect("tower scratch");
            e.upload_u32(&pos, &mut s.pos)?;
            e.upload_u32(&cu, &mut s.cu)?;
            e.upload_u32(&tiles, &mut s.tiles)?;
            e.upload_u32(&midx, &mut s.midx)?;
            e.upload_f32(&cos, &mut s.cos)?;
            e.upload_f32(&sin, &mut s.sin)?;
        }
        self.processor(e, pics, targets)?;
        let s = self.scratch.as_mut().expect("tower scratch");
        e.f16_gemm_ring_rows(&self.patch, &s.rows16, 0, &mut s.x, 0, n, None)?;
        let eps = mv::EPS;
        e.rmsnorm_batch_inplace(&mut s.x, &self.ln_pre, vd, eps, n)?;
        let qscale = std::f32::consts::LOG2_E / (hd as f32).sqrt();
        e.ne_rms_h(&s.x, &self.layers[0].ln1, &mut s.xn16, n, vd, eps)?;
        for (li, l) in self.layers.iter().enumerate() {
            e.matvec_batch_f16_h(&l.qkv, &s.xn16, &mut s.qkv16, n)?;
            e.ne_rope_qk(
                &mut s.qkv16,
                &s.pos,
                &s.cos,
                &s.sin,
                n,
                n,
                nh,
                nh,
                hd,
                3 * vd,
                qscale,
                None,
            )?;
            e.ne_attn(
                &s.qkv16,
                &s.cu,
                &s.tiles,
                tiles.len(),
                &mut s.attn16,
                n,
                nh,
                nh,
                hd,
            )?;
            e.f16_gemm_ring_rows(&l.o, &s.attn16, 0, &mut s.proj, 0, n, None)?;
            e.ne_add_rms_h(&mut s.x, &s.proj, Some((&l.ln2, &mut s.xn16)), n, vd, eps)?;
            e.f16_gemm_h_swiglu(&l.gu, &s.xn16, &mut s.ff16, n)?;
            e.f16_gemm_ring_rows(&l.down, &s.ff16, 0, &mut s.proj, 0, n, None)?;
            // the residual add, then the next block's norm - or the
            // projector's after the last
            let w = match self.layers.get(li + 1) {
                Some(next) => &next.ln1,
                None => &self.proj_norm,
            };
            e.ne_add_rms_h(&mut s.x, &s.proj, Some((w, &mut s.xn16)), n, vd, eps)?;
        }
        // the projector (its norm is in xn16)
        e.gather_rows_f16(&s.xn16, &s.midx, &mut s.m16, n, vd)?;
        e.matvec_batch_f16_h(&self.merge, &s.m16, &mut s.y16, tokens)?;
        e.matvec_batch_f16_gelu_tanh(
            &self.w_in,
            &s.y16,
            &mut s.g16,
            &self.zeros,
            &mut s.gscr,
            tokens,
        )?;
        let mut out = Vec::with_capacity(toks.len());
        let mut row = 0usize;
        for t in toks {
            let mut rows = e.alloc(t * d)?;
            e.f16_gemm_ring_rows(&self.w_out, &s.g16, row, &mut rows, 0, t, None)?;
            out.push(Arc::new(PictureRows { rows, n: t }));
            row += t;
        }
        Ok(out)
    }
}
