//! Qwen3.5/3.6 vision tower (`clip` GGUF, projector `qwen3vl_merger`) - the P4
//! multimodal encoder. Reference: b9895 `tools/mtmd/models/qwen3vl.cpp` (graph)
//! + `clip.cpp` (positions / preprocessing). Dataflow:
//!
//!   patches (16×16, MERGED 2×2-block order) -> conv0+conv1 (+bias)
//!   -> +learned pos-embd (bilinear-resized to the grid, same merged order)
//!   -> 27 × [ LN1 -> QKV(+bias) -> vision M-RoPE(q,k) -> bidirectional attn
//!   -> out-proj(+bias) -> +res -> LN2 -> up(+bias) -> GELU -> down(+bias) -> +res ]
//!   -> post-LN -> reshape [N/4, 4·embd] -> mm0(+bias) -> GELU -> mm2(+bias)
//!   -> [N/4, llm_embd] image embeddings (this GGUF has no deepstack layers).
//!
//! f32 activations over f16 weight planes: every GEMM operand is
//! staged to f16 and accumulated in f32, so the tower is resident at the mmproj
//! file's own byte count (~0.9 GB, not the 1.8 GB the widen used to cost) and
//! the projections run on tensor cores instead of cuBLAS SGEMM. The mmproj
//! ships BF16; bf16->f16 is exact for every weight whose exponent fits - see
//! `narrow_to_f16`, which refuses the ones that don't rather than shipping an
//! `inf`. Norms and biases stay f32: their consumers are the f32 elementwise
//! ops, and they are a few KB each. The encoder runs once per image -
//! correctness first, the token-level gate vs llama-mtmd-cli is the arbiter.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use half::f16;
use paddock_models::ggml_type::GgmlType;
use paddock_models::gguf::Value;
use paddock_models::mapped::MappedGguf;

use super::vision_src::{Fit, PosGrid, Seams, Src, TowerMeta};
use crate::gpu::{GpuExecutor, HalfTensor};
use crate::gpu_model::gpt_oss::GpuModelError;

struct VBlock {
    ln1_w: CudaSlice<f32>,
    ln1_b: CudaSlice<f32>,
    // QKV split into three [embd, embd] projections at load (host slice of the
    // fused [embd, 3*embd] tensor - GGUF rows are per-output, so rows 0..embd = q).
    wq: HalfTensor,
    wk: HalfTensor,
    wv: HalfTensor,
    bq: CudaSlice<f32>,
    bk: CudaSlice<f32>,
    bv: CudaSlice<f32>,
    wo: HalfTensor,
    bo: CudaSlice<f32>,
    ln2_w: CudaSlice<f32>,
    ln2_b: CudaSlice<f32>,
    up_w: HalfTensor,
    up_b: CudaSlice<f32>,
    down_w: HalfTensor,
    down_b: CudaSlice<f32>,
}

/// A DeepStack merger (Qwen3-VL's `deepstack_merger_list`): the tower's
/// residual after one of its blocks, read as [N/4, 4·embd] (post-shuffle
/// norm), LayerNorm -> fc1 -> GELU -> fc2 into LLM space. Qwen3-VL-8B taps
/// blocks 8, 16, 24 for LLM layers 0, 1, 2; the Qwen3.5 mmproj carries none.
struct Merger {
    ln_w: CudaSlice<f32>,
    ln_b: CudaSlice<f32>,
    fc1: HalfTensor,
    fc1_b: CudaSlice<f32>,
    fc2: HalfTensor,
    fc2_b: CudaSlice<f32>,
}

/// The attention's planes for one tower pass: q/k/v as halves feeding
/// `vision_attn_h` (whose output is the wo GEMM's staging plane), or, on a
/// pack without slot 833, the f32 kernel's output plane.
enum AttnPlanes {
    Half([CudaSlice<f16>; 3]),
    F32(CudaSlice<f32>),
}

/// The encoded image: merged-grid embeddings ready for LLM injection.
/// Patch rows one batched tower pass takes before it splits (a picture
/// larger than this runs alone, at its own size): ~80 KB of activations per
/// row on the 27B's tower, so ~0.65 GB at this width.
pub(crate) const TOWER_PASS_ROWS: usize = 8192;

pub struct VisionOutput {
    /// [n_tokens, llm_embd] device-resident image embeddings.
    pub embd: CudaSlice<f32>,
    /// Output grid (post 2×2 merge): the LLM M-RoPE h/w extents. A tower's
    /// newline is a column of it.
    pub nx: usize,
    pub ny: usize,
    /// DeepStack streams, one `[n_tokens, llm_embd]` plane per tap in tap
    /// order, ADDED to the LLM's residual at the image rows after decoder
    /// layer 0, 1, 2, ... Empty for a tower without them.
    pub deepstack: Vec<CudaSlice<f32>>,
}

pub struct VisionModel {
    exec: Arc<GpuExecutor>,
    #[allow(dead_code)] // tower geometry record (layer count is implied by weights.len())
    n_layers: usize,
    embd: usize,
    n_heads: usize,
    head_dim: usize,
    patch: usize,
    eps: f32,
    /// learned position embeddings kept on host [n_side*n_side, embd] (row-major
    /// grid) - bilinearly resized + merge-reordered per image, then uploaded.
    pos_embd: Vec<f32>,
    n_side: usize,
    /// Learned pos-embd resized to a patch grid, keyed by (pw, ph): the
    /// resample costs 11-22 ms of the engine thread per image and the pages
    /// this serves come in a handful of grid sizes. Cleared when the resize
    /// semantics change (`set_align_corners`).
    pe_cache: std::sync::Mutex<std::collections::HashMap<(usize, usize), Arc<Vec<f32>>>>,
    /// The same planes resident on the device, keyed by (pw, ph, pictures in
    /// the pass) - a 1568 px page's plane is 32 MB, re-uploaded every encode
    /// until this (B200: most of the encode's 5.5 ms upload, engine thread).
    /// Bounded at `PE_DEV_ENTRIES`, oldest out; off with the host cache.
    pe_dev: std::sync::Mutex<Vec<((usize, usize, usize), Arc<CudaSlice<f32>>)>>,
    /// What this family does its own way. `positions` is the corner-aligned
    /// resize for the Qwen line since 2026-10-09, because that is the reference:
    /// transformers' Qwen3.5 tower samples `linspace(0, side - 1, n)`
    /// (`vision_utils::get_vision_bilinear_indices_and_weights`) and
    /// llama.cpp's qwen3vl graph resizes with `GGML_SCALE_FLAG_ALIGN_CORNERS`.
    /// The lane was first gated at half-pixel while its rotary was also wrong
    /// (contiguous instead of interleaved sections, see the loader), and plain
    /// answers hid both; LightOnOCR-3's grounding boxes exposed them - with
    /// both fixed its box streams agree with llama.cpp to near-tie flips.
    seams: Seams,
    /// (tower block index the tap follows, its merger), in tap order
    deepstack: Vec<(usize, Merger)>,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Source pixels smart-resize may keep - Qwen's spec, or the file's own
    /// limits when it states them. Not llama.cpp's quarter-cap.
    budget: PixelBudget,

    patch_w0: HalfTensor,
    patch_w1: Option<HalfTensor>,
    patch_bias: CudaSlice<f32>,
    blocks: Vec<VBlock>,
    post_ln_w: CudaSlice<f32>,
    /// None = the norm is an RMS norm
    post_ln_b: Option<CudaSlice<f32>>,
    /// stands behind every merged row
    newline: Option<CudaSlice<f32>>,
    mm0: HalfTensor,
    mm0_b: CudaSlice<f32>,
    mm2: HalfTensor,
    mm2_b: CudaSlice<f32>,
}

/// `PADDOCK_VIS_PHASES=1` prints a per-encode phase breakdown.
/// Read once - an encode is not a hot loop, but neither is it a place to pay
/// for an env lookup per image.
fn phase_timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_VIS_PHASES").is_some())
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Read a GGUF tensor (F32 / F16 / BF16) as host f32. Shared with the other
/// mmproj towers (qwen3_asr's audio tower loads through the same classes).
pub(crate) fn host_f32(
    map: &MappedGguf,
    name: &str,
) -> Result<(Vec<f32>, Vec<usize>), GpuModelError> {
    let (info, bytes) = map.tensor_bytes(name).map_err(crate::gpu::GpuError::from)?;
    let dims: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
    let data = match info.ggml_type {
        GgmlType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        GgmlType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect(),
        // bf16 = the top half of the f32 bit pattern - exact widening
        // (unsloth ships mmproj-BF16.gguf for the 9B/qwen3.5 family)
        GgmlType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
            .collect(),
        t => panic!("vision tensor {name}: unsupported type {t:?}"),
    };
    Ok((data, dims))
}

impl VisionModel {
    /// The stream that its passes are queued on.
    pub(crate) fn stream(&self) -> &Arc<cudarc::driver::CudaStream> {
        &self.exec.stream
    }

    /// The tower from its mmproj GGUF.
    pub fn load(exec: Arc<GpuExecutor>, map: &MappedGguf) -> Result<Self, GpuModelError> {
        Self::load_from(exec, &Src::Gguf(map), TowerMeta::from_gguf(map))
    }

    /// The tower from a checkpoint's own `model.visual.*` (`dir` holds its
    /// `config.json` and `preprocessor_config.json`): the same tensors as the
    /// mmproj under the transformers names, built through the same path.
    pub fn load_hf(
        exec: Arc<GpuExecutor>,
        st: &dyn paddock_models::safetensors::TensorSource,
        dir: &std::path::Path,
    ) -> Result<Self, GpuModelError> {
        Self::load_from(exec, &Src::Hf(st), TowerMeta::from_hf(dir)?)
    }

    /// Hy4's tower from its checkpoint's `vit.*` (`dir` holds its
    /// `config.json` and `processor_config.json`).
    pub fn load_hy(
        exec: Arc<GpuExecutor>,
        st: &dyn paddock_models::safetensors::TensorSource,
        dir: &std::path::Path,
    ) -> Result<Self, GpuModelError> {
        Self::load_from(exec, &Src::Hy(st), TowerMeta::from_hy(dir)?)
    }

    fn load_from(
        exec: Arc<GpuExecutor>,
        src: &Src<'_>,
        meta: TowerMeta,
    ) -> Result<Self, GpuModelError> {
        let TowerMeta {
            n_layers,
            embd,
            n_heads,
            patch,
            eps,
            image_mean,
            image_std,
            budget,
            deepstack: taps,
            seams,
        } = meta;
        let head_dim = embd / n_heads;

        // device upload helpers. `dt` = f16 GEMM plane (the file's F16/BF16
        // kept at 16 bits rather than widened); `vec1` = f32 norm/bias vector.
        // Cloned Arc so the closures don't hold a borrow across the struct move.
        let e = exec.clone();
        let dt = move |name: &str| -> Result<HalfTensor, GpuModelError> { src.half(&e, name) };
        let e = exec.clone();
        let vec1 = move |name: &str| -> Result<CudaSlice<f32>, GpuModelError> {
            let (host, _) = src.host(name)?;
            Ok(e.to_device(&host)?)
        };

        // patch conv weights [16,16,3,1152] -> flatten to [768, 1152] (in, out):
        // GGUF rows are per-output-channel with kw fastest - exactly the im2col
        // order this module builds (c-major, then ky, kx... see encode()).
        let mut patch_w0 = dt("v.patch_embd.weight")?;
        patch_w0.dims = vec![patch * patch * 3, embd];
        let mut patch_w1 = None;
        if seams.two_convs {
            let mut w = dt("v.patch_embd.weight.1")?;
            w.dims = vec![patch * patch * 3, embd];
            patch_w1 = Some(w);
        }

        let (pos_host, pos_dims) = src.host("v.position_embd.weight")?;
        let n_side = (pos_dims[1] as f64).sqrt() as usize;
        assert_eq!(n_side * n_side, pos_dims[1], "non-square pos-embd grid");

        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let t = |s: &str| format!("v.blk.{i}.{s}");
            // fused qkv [embd, 3*embd]: rows 0..embd = q, embd..2embd = k, rest v
            let (qkv_w, _) = src.host(&t("attn_qkv.weight"))?;
            let (qkv_b, _) = src.host(&t("attn_qkv.bias"))?;
            let n = embd * embd;
            // host slices of the fused QKV tensor: no named GGUF tensor to
            // upload, so these take the slice-based checked narrow
            let mk = |h: &[f32], which: &str| -> Result<HalfTensor, GpuModelError> {
                Ok(HalfTensor {
                    buf: exec.to_device_f16(h, &format!("v.blk.{i}.attn_qkv.weight[{which}]"))?,
                    dims: vec![embd, embd],
                })
            };
            blocks.push(VBlock {
                ln1_w: vec1(&t("ln1.weight"))?,
                ln1_b: vec1(&t("ln1.bias"))?,
                wq: mk(&qkv_w[..n], "q")?,
                wk: mk(&qkv_w[n..2 * n], "k")?,
                wv: mk(&qkv_w[2 * n..], "v")?,
                bq: exec.to_device(&qkv_b[..embd])?,
                bk: exec.to_device(&qkv_b[embd..2 * embd])?,
                bv: exec.to_device(&qkv_b[2 * embd..])?,
                wo: dt(&t("attn_out.weight"))?,
                bo: vec1(&t("attn_out.bias"))?,
                ln2_w: vec1(&t("ln2.weight"))?,
                ln2_b: vec1(&t("ln2.bias"))?,
                up_w: dt(&t("ffn_up.weight"))?,
                up_b: vec1(&t("ffn_up.bias"))?,
                down_w: dt(&t("ffn_down.weight"))?,
                down_b: vec1(&t("ffn_down.bias"))?,
            });
        }

        // DeepStack taps: the tower blocks a merger follows; their tensors are
        // named by that ABSOLUTE block index. A checkpoint's taps
        // (`deepstack_merger_list`) have no name map yet - refused, not guessed.
        if !taps.is_empty() && matches!(src, Src::Hf(_)) {
            return Err(GpuModelError::Unsupported(
                "vision tower: a checkpoint tower with DeepStack taps is not read yet".into(),
            ));
        }
        let mut deepstack = Vec::new();
        for i in taps {
            let t = |s: &str| format!("v.deepstack.{i}.{s}");
            deepstack.push((
                i,
                Merger {
                    ln_w: vec1(&t("norm.weight"))?,
                    ln_b: vec1(&t("norm.bias"))?,
                    fc1: dt(&t("fc1.weight"))?,
                    fc1_b: vec1(&t("fc1.bias"))?,
                    fc2: dt(&t("fc2.weight"))?,
                    fc2_b: vec1(&t("fc2.bias"))?,
                },
            ));
        }

        let me = Self {
            exec,
            n_layers,
            embd,
            n_heads,
            head_dim,
            patch,
            eps,
            pos_embd: pos_host,
            n_side,
            pe_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            pe_dev: std::sync::Mutex::new(Vec::new()),
            seams,
            deepstack,
            image_mean,
            image_std,
            budget,
            patch_w0,
            patch_w1,
            patch_bias: vec1("v.patch_embd.bias")?,
            blocks,
            post_ln_w: vec1("v.post_ln.weight")?,
            post_ln_b: (!seams.rms_merger)
                .then(|| vec1("v.post_ln.bias"))
                .transpose()?,
            newline: seams.newline.then(|| vec1("v.newline")).transpose()?,
            mm0: dt("mm.0.weight")?,
            mm0_b: vec1("mm.0.bias")?,
            mm2: dt("mm.2.weight")?,
            mm2_b: vec1("mm.2.bias")?,
        };
        tracing::info!(
            weight_mib = me.weight_bytes() / (1 << 20),
            deepstack_taps = me.deepstack.len(),
            source = if matches!(src, Src::Gguf(_)) {
                "mmproj"
            } else {
                "checkpoint"
            },
            "picture tower resident at f16 (f32 accumulate)"
        );
        Ok(me)
    }

    /// Resize the learned pos-embd grid with `align_corners` from now on
    /// (Qwen3-VL's tower; see the field).
    pub fn set_align_corners(&mut self, on: bool) {
        self.seams.positions = if on {
            PosGrid::Corners
        } else {
            PosGrid::Centres { more: 0.0 }
        };
        self.pe_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.pe_dev
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// How many DeepStack streams an encode returns.
    pub fn deepstack_taps(&self) -> usize {
        self.deepstack.len()
    }

    /// Device bytes the f16 weight planes hold - everything the GEMMs read,
    /// equal to the mmproj file's own weight bytes rather than
    /// twice them. Biases, norms and the pos table are excluded: a few MB of
    /// f32, and not what the estimator was getting wrong.
    pub fn weight_bytes(&self) -> usize {
        let blk: usize = self
            .blocks
            .iter()
            .map(|b| {
                b.wq.bytes()
                    + b.wk.bytes()
                    + b.wv.bytes()
                    + b.wo.bytes()
                    + b.up_w.bytes()
                    + b.down_w.bytes()
            })
            .sum();
        let taps: usize = self
            .deepstack
            .iter()
            .map(|(_, m)| m.fc1.bytes() + m.fc2.bytes())
            .sum();
        blk + self.patch_w0.bytes()
            + self.patch_w1.as_ref().map_or(0, HalfTensor::bytes)
            + self.mm0.bytes()
            + self.mm2.bytes()
            + taps
    }

    /// The pos-embd plane for a (pw, ph) grid, resampled once per grid size
    /// and shared from the cache after that (the plane is read-only once built).
    fn pos_embd_for(&self, pw: usize, ph: usize) -> Arc<Vec<f32>> {
        if !host_prep_on() {
            return Arc::new(self.pos_embd_resample(pw, ph));
        }
        if let Some(pe) = self
            .pe_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(pw, ph))
        {
            return pe.clone();
        }
        let pe = Arc::new(self.pos_embd_resample(pw, ph));
        let mut cache = self.pe_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= 16 {
            cache.clear();
        }
        cache.entry((pw, ph)).or_insert(pe).clone()
    }

    /// [`Self::pos_embd_for`]'s plane on the device, repeated per picture of a
    /// `b`-picture pass - uploaded once per (grid, b) instead of every encode.
    fn pos_embd_dev(
        &self,
        pw: usize,
        ph: usize,
        b: usize,
    ) -> Result<Arc<CudaSlice<f32>>, GpuModelError> {
        let key = (pw, ph, b);
        if let Some((_, d)) = self
            .pe_dev
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(k, _)| *k == key)
        {
            return Ok(d.clone());
        }
        let pe = self.pos_embd_for(pw, ph);
        let d = Arc::new(if b == 1 {
            self.exec.to_device(&pe)?
        } else {
            self.exec.to_device(&pe.repeat(b))?
        });
        if host_prep_on() {
            let mut cache = self.pe_dev.lock().unwrap_or_else(|e| e.into_inner());
            if cache.len() >= PE_DEV_ENTRIES {
                cache.remove(0);
            }
            cache.push((key, d.clone()));
        }
        Ok(d)
    }

    /// Bilinearly resize the learned pos-embd grid to (ph, pw), then reorder into
    /// the merged 2×2-block patch order. Identity gather when the grid matches.
    fn pos_embd_resample(&self, pw: usize, ph: usize) -> Vec<f32> {
        let (e, s) = (self.embd, self.n_side);
        // source grid row-major [s, s, e] -> target [ph, pw, e]
        let sample = |gy: usize, gx: usize| -> &[f32] {
            let idx = gy * s + gx;
            &self.pos_embd[idx * e..(idx + 1) * e]
        };
        let mut grid = vec![0f32; ph * pw * e];
        // a grid sampled at its own size is itself, unless the scale says more
        let whole = matches!(
            self.seams.positions,
            PosGrid::Corners | PosGrid::Centres { more: 0.0 }
        );
        if whole && pw == s && ph == s {
            grid.copy_from_slice(&self.pos_embd);
        } else {
            let src = |i: usize, n: usize| -> f32 {
                match self.seams.positions {
                    PosGrid::Corners if n > 1 => i as f32 * (s - 1) as f32 / (n - 1) as f32,
                    PosGrid::Corners => 0.0,
                    PosGrid::Centres { more } => {
                        let cells = (s as f64 / (n as f64 + more)) as f32;
                        ((i as f32 + 0.5) * cells - 0.5).clamp(0.0, (s - 1) as f32)
                    }
                }
            };
            for y in 0..ph {
                let sy = src(y, ph);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(s - 1);
                let fy = sy - y0 as f32;
                for x in 0..pw {
                    let sx = src(x, pw);
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min(s - 1);
                    let fx = sx - x0 as f32;
                    let (a, b, c, d) = (
                        sample(y0, x0),
                        sample(y0, x1),
                        sample(y1, x0),
                        sample(y1, x1),
                    );
                    let out = &mut grid[(y * pw + x) * e..(y * pw + x + 1) * e];
                    for j in 0..e {
                        let top = a[j] + (b[j] - a[j]) * fx;
                        let bot = c[j] + (d[j] - c[j]) * fx;
                        out[j] = top + (bot - top) * fy;
                    }
                }
            }
        }
        // merged 2×2-block order
        let mut out = vec![0f32; ph * pw * e];
        let mut ptr = 0usize;
        for yb in (0..ph).step_by(2) {
            for xb in (0..pw).step_by(2) {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let src = ((yb + dy) * pw + (xb + dx)) * e;
                        out[ptr * e..(ptr + 1) * e].copy_from_slice(&grid[src..src + e]);
                        ptr += 1;
                    }
                }
            }
        }
        out
    }

    /// Encode a normalized planar image ([3][h][w] f32, already (v-mean)/std) into
    /// LLM-space embeddings. `w`/`h` must be multiples of 2·patch (32).
    pub fn encode(&self, img: &[f32], w: usize, h: usize) -> Result<VisionOutput, GpuModelError> {
        let mut out = self.encode_batch(&[(img, w, h)])?;
        Ok(out.pop().expect("batch of one"))
    }

    /// Encode B same-size images in one tower pass (rows = B·n). Every tower op
    /// is row-independent except attention, which runs per image over its own
    /// row window (a group per image in `vision_attn_h`, or `vision_attn_at`
    /// per image on the f32 chain), so an image's rows are BITWISE independent
    /// of where it sits in the batch and of what else is in it - both gated in
    /// `batched_encode_matches_serial`. The tower weights are read once for the
    /// batch instead of B times.
    ///
    /// What is not bitwise is the comparison against B serial `encode` calls:
    /// cuBLAS picks its kernel off the row count, so the K-reduction order
    /// changes at B·n rows (measured rel 1.55e-6 for one 1280×1280 GEMM at 308
    /// vs 616 rows), and the tower rounds its activations to f16 between GEMMs,
    /// which parks that seed on the f16 quantization floor within a few layers
    /// - rel ~1e-3 out of 27 layers, and flat across wildly different images
    ///   because it is a floor, not propagation. That is below the tower's own
    ///   f16 resolution; the semantic arbiters are the serving greedy gates.
    ///   (The old "rel ~4e-6" figure here predates moving the tower off f32.)
    ///   This is the concurrent-image serving lever: a serial per-request
    ///   encode is what makes concurrent-image TTFT climb like a staircase.
    ///   Mixed-size batches are grouped by the CALLER; this asserts uniform
    ///   (w, h).
    pub fn encode_batch(
        &self,
        imgs: &[(&[f32], usize, usize)],
    ) -> Result<Vec<VisionOutput>, GpuModelError> {
        self.encode_pass(TowerIn::Planar(imgs))
    }

    /// [`Self::encode_batch`] from resized u8 canvases ([`Self::resize_rgb`]):
    /// the normalize and the im2col run on the device (slot 871) and land the
    /// host chain's bits, so the engine thread uploads 3 bytes a pixel instead
    /// of building and uploading 4 per channel. Callers check
    /// [`Self::device_patchify`].
    pub fn encode_batch_rgb(
        &self,
        imgs: &[(&[u8], usize, usize)],
    ) -> Result<Vec<VisionOutput>, GpuModelError> {
        self.encode_pass(TowerIn::Rgb(imgs))
    }

    /// Whether [`Self::encode_batch_rgb`] can run: the pack ships slot 871
    /// and `PADDOCK_NO_QWV_PATCHIFY` is unset.
    pub fn device_patchify(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.exec.has_qwv_patchify()
            && !*OFF
                .get_or_init(|| paddock_models::dev_var_os!("PADDOCK_NO_QWV_PATCHIFY").is_some())
    }

    fn encode_pass(&self, input: TowerIn<'_>) -> Result<Vec<VisionOutput>, GpuModelError> {
        let dims: Vec<(usize, usize, usize)> = match input {
            TowerIn::Planar(v) => v.iter().map(|(i, w, h)| (i.len(), *w, *h)).collect(),
            TowerIn::Rgb(v) => v.iter().map(|(i, w, h)| (i.len(), *w, *h)).collect(),
        };
        let b = dims.len();
        assert!(b > 0);
        let (_, w, h) = dims[0];
        let (patch, e) = (self.patch, self.embd);
        assert!(
            w % (patch * 2) == 0 && h % (patch * 2) == 0,
            "image must be 32-aligned"
        );
        for &(len, iw, ih) in &dims {
            assert_eq!((iw, ih), (w, h), "encode_batch group must share dims");
            assert_eq!(len, 3 * w * h);
        }
        let (pw, ph) = (w / patch, h / patch);
        let n = pw * ph;
        let rows = b * n;
        let exec = &self.exec;

        // host im2col in the merged 2×2-block order (+ the vision rope positions,
        // axis-major [4, n] per image = [y, x, y, x] - b9895 clip.cpp's exact
        // fill), images concatenated row-wise; pos/pos-embd repeat per image
        let t_phase = std::time::Instant::now();
        let k2 = patch * patch;
        let mut pos = vec![0u32; 4 * rows];
        // positions: axis-major over the whole batch ([4, rows]) - the mrope
        // kernel reads y at [row] and x at [rows+row] with the call's total row
        // count as the stride
        let turned = self.seams.turned || paddock_models::dev_var_os!("PADDOCK_VIT_TURN").is_some();
        for bi in (0..b).filter(|_| turned) {
            let mut ptr = bi * n;
            for yb in (0..ph).step_by(2) {
                for xb in (0..pw).step_by(2) {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            pos[ptr] = (yb + dy) as u32;
                            pos[rows + ptr] = (xb + dx) as u32;
                            pos[2 * rows + ptr] = (yb + dy) as u32;
                            pos[3 * rows + ptr] = (xb + dx) as u32;
                            ptr += 1;
                        }
                    }
                }
            }
        }
        // One f16 staging buffer for every GEMM's activations, sized by the
        // widest row this tower feeds a GEMM (the merger's 4·embd) and
        // rewritten in sequence. The conversions are the price of an f32
        // elementwise chain driving f16 tensor-core GEMMs: each is one
        // streaming pass over rows the GEMM then reads `out_dim` times over.
        let ffn = self.blocks[0].up_w.dims[1];
        // the merger consumes 4 tower rows per row, so its two GEMMs are sized
        // off rows/4 rather than rows - priced separately instead of folded
        // into the per-row max, which would over-allocate 4x for the 4·embd
        // input plane
        let stage = (rows * ffn.max(e).max(self.patch_w0.dims[0]))
            .max((rows / 4) * self.mm0.dims[0].max(self.mm0.dims[1]));
        let mut s16 = exec.alloc_f16(stage)?;
        // the patch rows into s16: the device patchify off the u8 canvases, or
        // the host im2col (a pair of patch rows of one image - 2·pw rows of
        // `patches`, in the merged order - is one independent band, fanned out
        // over scoped threads) uploaded as f32 and converted
        assert_eq!(
            self.patch_w0.dims[0],
            3 * k2,
            "patch GEMM input is 3 x patch^2"
        );
        let (t_im2col, t_upload_in) = match input {
            TowerIn::Rgb(imgs) => {
                let t_up = std::time::Instant::now();
                let parts: Vec<&[u8]> = imgs.iter().map(|(i, _, _)| &i[..]).collect();
                let d_rgb = exec.to_device_u8_staged(&parts)?;
                let t_up = t_up.elapsed();
                exec.qwv_patchify(
                    &d_rgb,
                    &mut s16,
                    (w, h, patch, b),
                    self.image_mean,
                    self.image_std,
                )?;
                (t_phase.elapsed() - t_up, t_up)
            }
            TowerIn::Planar(imgs) => {
                let mut patches = vec![0f32; rows * 3 * k2];
                let band_rows = 2 * pw;
                let band_fill = |band: usize, dst: &mut [f32]| {
                    let (bi, yb) = (band / (ph / 2), (band % (ph / 2)) * 2);
                    let img = imgs[bi].0;
                    let mut ptr = 0usize;
                    for xb in (0..pw).step_by(2) {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let (py, px) = (yb + dy, xb + dx);
                                let d = &mut dst[ptr * 3 * k2..(ptr + 1) * 3 * k2];
                                for c in 0..3 {
                                    for ky in 0..patch {
                                        let src = c * w * h + (py * patch + ky) * w + px * patch;
                                        d[c * k2 + ky * patch..c * k2 + ky * patch + patch]
                                            .copy_from_slice(&img[src..src + patch]);
                                    }
                                }
                                ptr += 1;
                            }
                        }
                    }
                };
                par_bands(&mut patches, band_rows * 3 * k2, &band_fill);
                let t_im2col = t_phase.elapsed();
                let t_up = std::time::Instant::now();
                let d_patches = exec.to_device(&patches)?;
                exec.convert_f32_f16(&d_patches, &mut s16, rows * 3 * k2)?;
                (t_im2col, t_up.elapsed())
            }
        };

        let t_phase = std::time::Instant::now();
        let d_pe = self.pos_embd_dev(pw, ph, b)?;
        let t_pos = t_phase.elapsed();

        let t_phase = std::time::Instant::now();
        let d_pos = exec.to_device_u32(&pos)?;
        let t_upload = t_upload_in + t_phase.elapsed();
        let t_phase = std::time::Instant::now();

        // dual patch conv (still image: both convs on the same pixels, summed)
        let mut d_x = exec.alloc(rows * e)?;
        exec.matvec_batch_f16(&self.patch_w0, &s16, &mut d_x, rows)?;
        if let Some(w1) = &self.patch_w1 {
            let mut d_t = exec.alloc(rows * e)?;
            exec.matvec_batch_f16(w1, &s16, &mut d_t, rows)?;
            exec.add(&mut d_x, &d_t, rows * e)?;
        }
        exec.bias_add(&mut d_x, &self.patch_bias, rows, e)?;
        exec.add(&mut d_x, &*d_pe, rows * e)?;

        // scratch
        let mut d_n = exec.alloc(rows * e)?;
        let mut d_q = exec.alloc(rows * e)?;
        let mut d_k = exec.alloc(rows * e)?;
        let mut d_v = exec.alloc(rows * e)?;
        // Attention on halves where the pack can (slots 833 + 620): q/k/v land
        // as f16 in one pass off the projection planes and the attention
        // writes the wo GEMM's f16 staging plane itself, so the f32 attention
        // plane and the convert behind it are gone - and the f32 kernel already
        // rounded q/k/v to f16 into its fragments, so it is the same math on
        // narrower planes. Bit-identical to the f32 chain, which an older pack
        // keeps.
        let mut attn = if exec.has_vision_qkv_h() {
            AttnPlanes::Half([
                exec.alloc_f16(rows * e)?,
                exec.alloc_f16(rows * e)?,
                exec.alloc_f16(rows * e)?,
            ])
        } else {
            AttnPlanes::F32(exec.alloc(rows * e)?)
        };
        let mut d_up = exec.alloc(rows * ffn)?;
        // The FFN's seams ride its GEMMs where the pack can (slots 834/835):
        // the up GEMM lands bias + GELU as halves and wo / down add onto the
        // residual stream, so the f32 up and projection planes never land -
        // bit-identical, d_up / d_n staying only as the pack's fallback scratch.
        // LN2 then stages into the attention's q plane, free until the next
        // layer's rope, because the up GEMM writes the staging plane.
        let fused_ffn = matches!(attn, AttnPlanes::Half(_))
            && exec.has_tower_ffn_fused()
            && (!self.seams.exact_gelu || exec.has_f16_gemm_h_gelu());
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        // Head dim 72 (the SigLIP-class towers - Qwen3.5 / 3.6 / 3.8 / 4)
        // takes Nemotron Parse's exact-hd72 FA2 attention: the generic
        // vision_attn ran ~52 TF/s here against its ~74 (a 1568 x 1176 page:
        // attention 125 of the tower's 281 ms). `PADDOCK_NO_VIT_HD72=1` keeps
        // the generic kernel (A/B).
        let hd72 = self.head_dim == 72
            && exec.has_np_vit_attn()
            && paddock_models::dev_var_os!("PADDOCK_NO_VIT_HD72").is_none();
        let theta_scale = 10000f32.powf(-2.0 / (self.head_dim / 2) as f32);

        // Per-op-class accounting for `PADDOCK_VIS_PHASES`. It
        // SYNCHRONIZES after each class, which serializes the layer - that is
        // the point (a launch queue tells you nothing about where the time
        // went) and it costs ~27 x 6 syncs against a multi-second encode.
        // Never on by default; the un-gated path launches exactly as before.
        let mut acc = [0f64; 6];
        let mut mark_t = std::time::Instant::now();
        macro_rules! mark {
            ($i:expr) => {
                if phase_timing() {
                    exec.stream
                        .synchronize()
                        .map_err(|e| crate::gpu::GpuError::Driver(e.to_string()))?;
                    acc[$i] += ms(mark_t.elapsed());
                    mark_t = std::time::Instant::now();
                }
            };
        }
        // DeepStack streams, image-major: every tap's merger runs on the
        // residual after its block, the same [rows/4, 4e] view + two GEMMs
        // as the final merger, and the result is split per image like `embd`
        let n4 = rows / 4;
        let mut ds_per_image: Vec<Vec<CudaSlice<f32>>> = (0..b).map(|_| Vec::new()).collect();
        // The elementwise chain between the GEMMs runs FUSED, as on the
        // PaddleOCR-VL tower: LN writes the f16 staging plane directly, the
        // q/k biases ride the rope load, the o/down biases ride the residual
        // add, and the FFN's bias+GELU+convert is one pass. Each fusion keeps
        // the unfused chain's IEEE order and its one f16 round (vision.cuh's
        // fusion header), so the tower's output is bit-identical. Unfused, a
        // 1440x2048 page (11520 rows) re-streamed ~1.3 GB a layer between the
        // GEMMs - about a fifth of the tower's time on GB10.
        for (bi, blk) in self.blocks.iter().enumerate() {
            // q, k and v all read the same normed rows - staged once, in f16
            exec.layernorm_f16(&d_x, &blk.ln1_w, &blk.ln1_b, &mut s16, rows, e, self.eps)?;
            mark!(0);
            exec.matvec_batch_f16(&blk.wq, &s16, &mut d_q, rows)?;
            exec.matvec_batch_f16(&blk.wk, &s16, &mut d_k, rows)?;
            exec.matvec_batch_f16(&blk.wv, &s16, &mut d_v, rows)?;
            // positions are axis-major over the whole pass ([4, rows]), so one
            // batched call reads every row's (y, x) as the serial call did
            match &mut attn {
                AttnPlanes::Half([q16, k16, v16]) => {
                    mark!(1);
                    exec.mrope_vision_qkv_h(
                        (&d_q, &d_k, &d_v),
                        (&blk.bq, &blk.bk, &blk.bv),
                        &d_pos,
                        (&mut *q16, &mut *k16, &mut *v16),
                        rows,
                        self.n_heads,
                        self.head_dim,
                        theta_scale,
                        if hd72 {
                            scale * std::f32::consts::LOG2_E
                        } else {
                            scale
                        },
                    )?;
                    mark!(2);
                    if hd72 {
                        // the exact-hd72 FA2 forward (slot 893), a picture a
                        // launch: q's rope pass folded log2(e) into its one
                        // f16 round, the kernel's score units
                        for bi in 0..b {
                            exec.np_vit_attn_planes(
                                q16,
                                k16,
                                v16,
                                &mut s16,
                                bi * n,
                                n,
                                self.n_heads,
                            )?;
                        }
                    } else {
                        // the pass's pictures share their dims, so one launch
                        // covers them all, a group per picture over its own rows
                        exec.vision_attn_h(
                            q16,
                            k16,
                            v16,
                            &mut s16,
                            n,
                            n,
                            self.n_heads,
                            self.head_dim,
                            b,
                        )?;
                    }
                    mark!(3);
                }
                AttnPlanes::F32(d_a) => {
                    exec.bias_add(&mut d_v, &blk.bv, rows, e)?;
                    mark!(1);
                    exec.mrope_vision_bias(
                        &mut d_q,
                        &blk.bq,
                        &d_pos,
                        rows,
                        self.n_heads,
                        self.head_dim,
                        theta_scale,
                    )?;
                    exec.mrope_vision_bias(
                        &mut d_k,
                        &blk.bk,
                        &d_pos,
                        rows,
                        self.n_heads,
                        self.head_dim,
                        theta_scale,
                    )?;
                    mark!(2);
                    for bi in 0..b {
                        exec.vision_attn_at(
                            &d_q,
                            &d_k,
                            &d_v,
                            d_a,
                            bi * n,
                            n,
                            self.n_heads,
                            self.head_dim,
                            scale,
                        )?;
                    }
                    mark!(3);
                    exec.convert_f32_f16(d_a, &mut s16, rows * e)?;
                }
            }
            match (&mut attn, fused_ffn) {
                (AttnPlanes::Half([ln16, _, _]), true) => {
                    exec.matvec_batch_f16_bias_res(
                        &blk.wo, &s16, &mut d_x, &blk.bo, &mut d_n, rows,
                    )?;
                    mark!(4);
                    exec.layernorm_f16(&d_x, &blk.ln2_w, &blk.ln2_b, ln16, rows, e, self.eps)?;
                    if self.seams.exact_gelu {
                        exec.matvec_batch_f16_h_gelu(&blk.up_w, ln16, &mut s16, &blk.up_b, rows)?;
                    } else {
                        // gelu_pytorch_tanh
                        exec.matvec_batch_f16_gelu_tanh(
                            &blk.up_w, ln16, &mut s16, &blk.up_b, &mut d_up, rows,
                        )?;
                    }
                    exec.matvec_batch_f16_bias_res(
                        &blk.down_w,
                        &s16,
                        &mut d_x,
                        &blk.down_b,
                        &mut d_n,
                        rows,
                    )?;
                }
                _ => {
                    exec.matvec_batch_f16(&blk.wo, &s16, &mut d_n, rows)?;
                    exec.add_bias_res(&mut d_x, &d_n, &blk.bo, rows, e)?;
                    mark!(4);
                    exec.layernorm_f16(&d_x, &blk.ln2_w, &blk.ln2_b, &mut s16, rows, e, self.eps)?;
                    exec.matvec_batch_f16(&blk.up_w, &s16, &mut d_up, rows)?;
                    if self.seams.exact_gelu {
                        exec.gelu_erf_bias_f16(&d_up, &blk.up_b, &mut s16, rows, ffn)?;
                    } else {
                        exec.gelu_bias_f16(&d_up, &blk.up_b, &mut s16, rows, ffn)?; // gelu_pytorch_tanh
                    }
                    exec.matvec_batch_f16(&blk.down_w, &s16, &mut d_n, rows)?;
                    exec.add_bias_res(&mut d_x, &d_n, &blk.down_b, rows, e)?;
                }
            }
            mark!(5);
            if let Some((_, m)) = self.deepstack.iter().find(|(at, _)| *at == bi) {
                let (mid, out_dim) = (m.fc1.dims[1], m.fc2.dims[1]);
                exec.layernorm(&d_x, &m.ln_w, &m.ln_b, &mut d_n, n4, 4 * e, self.eps)?;
                exec.convert_f32_f16(&d_n, &mut s16, n4 * 4 * e)?;
                let mut d_m = exec.alloc(n4 * mid)?;
                exec.matvec_batch_f16(&m.fc1, &s16, &mut d_m, n4)?;
                exec.bias_add(&mut d_m, &m.fc1_b, n4, mid)?;
                exec.gelu(&mut d_m, n4 * mid)?;
                exec.convert_f32_f16(&d_m, &mut s16, n4 * mid)?;
                let mut d_o = exec.alloc(n4 * out_dim)?;
                exec.matvec_batch_f16(&m.fc2, &s16, &mut d_o, n4)?;
                exec.bias_add(&mut d_o, &m.fc2_b, n4, out_dim)?;
                let per = (n / 4) * out_dim;
                for (img, streams) in ds_per_image.iter_mut().enumerate() {
                    let mut one = exec.alloc(per)?;
                    exec.copy_region(&d_o, img * per, &mut one, 0, per)?;
                    streams.push(one);
                }
            }
        }
        if phase_timing() {
            tracing::info!(
                "qwen35-vis: layers x{}  ln1 {:.0}  qkv {:.0}  mrope {:.0}  attn {:.0}  \
                 out {:.0}  ffn {:.0}  (ms, GPU, summed over layers)",
                self.blocks.len(),
                acc[0],
                acc[1],
                acc[2],
                acc[3],
                acc[4],
                acc[5]
            );
        }

        // merger: consecutive 2x2-block rows are contiguous -> [rows/4, 4e] is a
        // view, and image boundaries land on 4-row multiples (n % 4 == 0); the
        // post-LN lands in the f16 staging plane directly (n4 x 4e == rows x e)
        match &self.post_ln_b {
            Some(b) => exec.layernorm_f16(&d_x, &self.post_ln_w, b, &mut s16, rows, e, self.eps)?,
            None => {
                exec.rmsnorm_batch(&d_x, &self.post_ln_w, &mut d_n, e, self.eps, rows)?;
                exec.convert_f32_f16(&d_n, &mut s16, rows * e)?;
            }
        }
        let n4 = rows / 4;
        let mid = self.mm0.dims[1];
        let mut d_m = exec.alloc(n4 * mid)?;
        exec.matvec_batch_f16(&self.mm0, &s16, &mut d_m, n4)?;
        if self.seams.exact_gelu {
            exec.gelu_erf_bias_f16(&d_m, &self.mm0_b, &mut s16, n4, mid)?;
        } else {
            exec.gelu_bias_f16(&d_m, &self.mm0_b, &mut s16, n4, mid)?;
        }
        let out_dim = self.mm2.dims[1];
        let mut d_out = exec.alloc(n4 * out_dim)?;
        exec.matvec_batch_f16(&self.mm2, &s16, &mut d_out, n4)?;
        exec.bias_add(&mut d_out, &self.mm2_b, n4, out_dim)?;

        // split into per-image owned outputs, a newline behind every row where
        // the tower has one
        let (nx, ny) = (pw / 2, ph / 2);
        let wide = nx + usize::from(self.newline.is_some());
        let per = (n / 4) * out_dim;
        let mut outs = Vec::with_capacity(b);
        for (bi, deepstack) in ds_per_image.into_iter().enumerate() {
            let mut embd = exec.alloc(ny * wide * out_dim)?;
            match &self.newline {
                None => exec.copy_region(&d_out, bi * per, &mut embd, 0, per)?,
                Some(newline) => {
                    let row = nx * out_dim;
                    for y in 0..ny {
                        let to = y * wide * out_dim;
                        exec.copy_region(&d_out, bi * per + y * row, &mut embd, to, row)?;
                        exec.copy_region(newline, 0, &mut embd, to + row, out_dim)?;
                    }
                }
            }
            outs.push(VisionOutput {
                embd,
                nx: wide,
                ny,
                deepstack,
            });
        }
        if phase_timing() {
            // the tower phase is launches, not work, until the stream drains -
            // synchronize before reading the clock or the GPU column is a lie
            // and every millisecond it hides lands on whoever syncs next
            exec.stream
                .synchronize()
                .map_err(|e| crate::gpu::GpuError::Driver(e.to_string()))?;
            tracing::info!(
                "qwen35-vis: encode b={b} {w}x{h} rows={rows}  im2col {:.1} ms  pos-embd {:.1} ms  \
                 upload {:.1} ms  tower {:.1} ms",
                ms(t_im2col),
                ms(t_pos),
                ms(t_upload),
                ms(t_phase.elapsed())
            );
        }
        Ok(outs)
    }

    /// Normalize interleaved RGB u8 pixels into the planar f32 layout `encode`
    /// takes: out[c][y][x] = (px/255 - mean[c]) / std[c].
    pub fn normalize_rgb(&self, rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
        assert_eq!(rgb.len(), 3 * w * h);
        let mut out = vec![0f32; 3 * w * h];
        // one band = 64 rows of one channel plane; identical arithmetic per
        // element to the serial loop, fanned out over scoped threads
        let band_h = 64usize;
        let bands_per_plane = h.div_ceil(band_h);
        let (mean, std) = (self.image_mean, self.image_std);
        let fill = |band: usize, dst: &mut [f32]| {
            let (c, y0) = (band / bands_per_plane, (band % bands_per_plane) * band_h);
            for (i, row) in dst.chunks_mut(w).enumerate() {
                let y = y0 + i;
                for (x, o) in row.iter_mut().enumerate() {
                    let v = rgb[(y * w + x) * 3 + c] as f32 / 255.0;
                    *o = (v - mean[c]) / std[c];
                }
            }
        };
        // planes are h*w long; a band never crosses a plane because the last
        // band of a plane is short exactly when h % 64 != 0
        let mut off = 0usize;
        let mut slices: Vec<&mut [f32]> = Vec::with_capacity(3 * bands_per_plane);
        let mut rest: &mut [f32] = &mut out;
        for _ in 0..3 {
            for bnd in 0..bands_per_plane {
                let rows_here = band_h.min(h - bnd * band_h);
                let (a, r) = rest.split_at_mut(rows_here * w);
                slices.push(a);
                rest = r;
                off += rows_here * w;
            }
        }
        debug_assert_eq!(off, 3 * w * h);
        par_slices(slices, &fill);
        out
    }

    /// Grid geometry for a given pixel size (pre-merge patch grid).
    pub fn patch_grid(&self, w: usize, h: usize) -> (usize, usize) {
        (w / self.patch, h / self.patch)
    }

    /// The merged token grid `(nx, ny)` a `w`x`h` picture encodes to - what
    /// `encode` will report, known from the resize target alone, so a prompt's
    /// layout can be built before any of its pictures is encoded.
    pub fn merged_grid(&self, w: usize, h: usize) -> (usize, usize) {
        let (tw, th) = self.canvas(w, h);
        let (pw, ph) = self.patch_grid(tw, th);
        (pw / 2 + usize::from(self.newline.is_some()), ph / 2)
    }

    /// The size a `w`x`h` picture is brought to.
    fn canvas(&self, w: usize, h: usize) -> (usize, usize) {
        match self.seams.fit {
            Fit::Letterbox => smart_resize_target(w, h, self.patch, self.budget),
            Fit::Stretch => stretch_target(w, h, self.patch, self.budget),
        }
    }

    /// Device bytes one `encode_batch` pass over `rows` patch rows allocates,
    /// by the same arithmetic the pass allocates with: the patch upload,
    /// positions and position embeddings, the six `embd`-wide f32 activation
    /// planes and the attention's three f16 ones, the FFN plane and the f16
    /// staging plane, then the merger's two
    /// planes and the per-picture outputs it hands back (plus DeepStack's
    /// streams where the tower has taps). The plan reserves this for the
    /// largest pass the tower can be asked for, since the pass allocates on
    /// demand and hands everything back when it ends.
    pub fn pass_bytes(&self, rows: usize) -> u64 {
        let e = self.embd;
        let ffn = self.blocks[0].up_w.dims[1];
        let k_in = self.patch_w0.dims[0];
        let (mid, out) = (self.mm0.dims[1], self.mm2.dims[1]);
        let n4 = rows / 4;
        let stage = (rows * ffn.max(e).max(k_in)).max(n4 * self.mm0.dims[0].max(mid));
        // six embd-wide f32 planes plus the half attention's three f16 ones
        // (an older pack's f32 attention plane instead is half a plane less)
        let f32s = rows * (k_in + e + 6 * e + ffn) + n4 * (mid + 2 * out);
        let taps = self.deepstack.len();
        let deepstack = if taps == 0 {
            0
        } else {
            let widest = self
                .deepstack
                .iter()
                .map(|(_, m)| m.fc1.dims[1])
                .max()
                .unwrap_or(0);
            taps * n4 * out + n4 * (widest + out)
        };
        (4 * (f32s + deepstack) + 4 * 4 * rows + 2 * stage + 2 * 3 * rows * e) as u64
    }

    /// The largest image this tower can use. One vision token is a 2·patch
    /// square block, so the pixel budget divides straight into a token count.
    pub fn budget(&self) -> crate::generator::VisionBudget {
        let align = (self.patch * 2) as u64;
        let per_token = align * align;
        crate::generator::VisionBudget {
            max_pixels: self.budget.max_pixels as u64,
            min_pixels: self.budget.min_pixels as u64,
            // area-bounded only: smart_resize has no per-edge cap, so a very
            // long strip is legal as long as it fits the area
            max_edge: None,
            pixels_per_token: per_token,
            max_tokens: (self.budget.max_pixels as u64 / per_token) as u32,
            min_tokens: (self.budget.min_pixels as u64 / per_token) as u32,
        }
    }

    /// Cap one picture at `tokens` merged tokens by lowering the pixel budget
    /// smart-resize serves at (and so the budget every API surface reports).
    /// Returns `(was, now)` in tokens when it lowered it.
    ///
    /// The batched lane prefills a picture's rows in ONE pass - they attend to
    /// the picture's last row - so a picture longer than the planned prefill
    /// pass would regrow the serving scratch past the plan. Qwen's spec allows
    /// 16384 tokens (16.8 MP); the 27B's planned 8192-row pass still takes
    /// twice llama.cpp's 4096 cap, and a `detail: auto` picture is 4096.
    pub fn cap_image_tokens(&mut self, tokens: usize) -> Option<(usize, usize)> {
        let per_token = (self.patch * 2) * (self.patch * 2);
        let was = self.budget.max_pixels / per_token;
        if tokens >= was {
            return None;
        }
        self.budget.max_pixels = tokens * per_token;
        self.budget.min_pixels = self.budget.min_pixels.min(self.budget.max_pixels);
        Some((was, tokens))
    }

    /// llama.cpp's qwen3vl `dyn_size` preprocessing for an arbitrary-size RGB
    /// image: smart-resize target, aspect-preserving Pillow bicubic with a
    /// black letterbox (PAD_CEIL, [`resize_pad_black`]), then mean/std
    /// normalization. Returns the planar f32 image `encode` takes plus its
    /// (32-aligned) pixel dims.
    pub fn preprocess_rgb(&self, rgb: &[u8], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
        let (canvas, tw, th) = self.resize_rgb(rgb, w, h);
        let t1 = std::time::Instant::now();
        let img = self.normalize_rgb(&canvas, tw, th);
        if phase_timing() {
            tracing::info!("qwen35-vis: normalize {:.1} ms", ms(t1.elapsed()));
        }
        (img, tw, th)
    }

    /// [`Self::preprocess_rgb`]'s resize alone - the smart-resize target and the
    /// letterboxed Pillow bicubic - as the u8 canvas [`Self::encode_batch_rgb`]
    /// takes (borrowed when the picture already sits on its target).
    pub fn resize_rgb<'a>(
        &self,
        rgb: &'a [u8],
        w: usize,
        h: usize,
    ) -> (std::borrow::Cow<'a, [u8]>, usize, usize) {
        let t0 = std::time::Instant::now();
        let (tw, th) = self.canvas(w, h);
        let canvas = if (tw, th) == (w, h) {
            std::borrow::Cow::Borrowed(rgb)
        } else if self.seams.fit == Fit::Stretch {
            use crate::pillow::{Filter, resize_rgb8};
            std::borrow::Cow::Owned(resize_rgb8(rgb, w, h, tw, th, Filter::Bicubic))
        } else {
            std::borrow::Cow::Owned(resize_pad_black(rgb, w, h, tw, th))
        };
        if phase_timing() {
            tracing::info!(
                "qwen35-vis: preprocess {w}x{h} -> {tw}x{th}  resize {:.1} ms",
                ms(t0.elapsed())
            );
        }
        (canvas, tw, th)
    }
}

/// How many source pixels smart-resize may keep. Separate from the resize
/// ALGORITHM deliberately - the algorithm is llama.cpp-parity material, the
/// budget is a policy input, and conflating them is how we shipped a quarter
/// of Qwen's real resolution without noticing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelBudget {
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl PixelBudget {
    /// QWEN'S own SPEC, and what we serve at. `preprocessor_config.json` for
    /// Qwen3.5-9B and Qwen3.6-27B both carry:
    ///
    /// ```json
    /// "size": { "longest_edge": 16777216, "shortest_edge": 65536 },
    /// "patch_size": 16, "merge_size": 2
    /// ```
    ///
    /// Those two numbers are PIXEL AREAS despite the `edge` names (the
    /// Qwen2VLImageProcessorFast convention that replaced `max_pixels` /
    /// `min_pixels`) - 16777216 = 16384 tokens x 32², 65536 = 64 x 32².
    pub const QWEN_SPEC: Self = Self {
        min_pixels: 65_536,
        max_pixels: 16_777_216,
    };

    /// What llama.cpp's mtmd uses: `set_limit_image_tokens(8, 4096)`, i.e. a
    /// QUARTER of the spec ceiling, in a branch whose own comment cites the
    /// config that permits 16384. Kept only so the preprocessing parity test
    /// can state which budget it is comparing under; never used to serve.
    pub const LLAMACPP: Self = Self {
        min_pixels: 8 * 1024,
        max_pixels: 4096 * 1024,
    };

    /// The budget for a tower with this patch size, read from the file when it
    /// says (llama.cpp defines `clip.vision.image_{min,max}_pixels` and writes
    /// them for some architectures) and falling back to Qwen's published spec
    /// when it does not - which is the case for the mmproj files we serve.
    pub fn from_gguf(map: &MappedGguf, patch: usize) -> Self {
        let px = |k: &str| {
            map.gguf()
                .metadata
                .get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
        };
        let _ = patch; // spec values are already absolute pixel areas
        Self {
            min_pixels: px("clip.vision.image_min_pixels").unwrap_or(Self::QWEN_SPEC.min_pixels),
            max_pixels: px("clip.vision.image_max_pixels").unwrap_or(Self::QWEN_SPEC.max_pixels),
        }
    }
}

/// Port of llama.cpp b9895 `img_tool::calc_size_preserved_ratio` (transformers
/// "smart_resize"): round both edges to the 2·patch grid, then floor-rescale
/// over the pixel budget / ceil-rescale under it.
///
/// The BUDGET is a parameter rather than a constant so the divergence from
/// llama.cpp is visible at every call site: we serve at [`PixelBudget::QWEN_SPEC`]
/// and the parity test compares under [`PixelBudget::LLAMACPP`].
pub fn smart_resize_target(
    w: usize,
    h: usize,
    patch: usize,
    budget: PixelBudget,
) -> (usize, usize) {
    let align = patch * 2;
    let PixelBudget {
        min_pixels,
        max_pixels,
    } = budget;

    let f = align as f32;
    let round_by = |x: f32| ((x / f).round() * f) as usize;
    let ceil_by = |x: f32| ((x / f).ceil() * f) as usize;
    let floor_by = |x: f32| ((x / f).floor() * f) as usize;

    let mut h_bar = round_by(h as f32).max(align);
    let mut w_bar = round_by(w as f32).max(align);
    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) as f32 / max_pixels as f32).sqrt();
        h_bar = floor_by(h as f32 / beta).max(align);
        w_bar = floor_by(w as f32 / beta).max(align);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f32 / (h * w) as f32).sqrt();
        h_bar = ceil_by(h as f32 * beta);
        w_bar = ceil_by(w as f32 * beta);
    }
    (w_bar, h_bar)
}

/// Transformers' `smart_resize` as Hy4's processor has it: the halves of the
/// rounding go to the even multiple, and an edge that rounds to nothing counts
/// as nothing until the budget is settled.
pub fn stretch_target(w: usize, h: usize, patch: usize, budget: PixelBudget) -> (usize, usize) {
    let align = 2 * patch;
    let f = align as f64;
    let (wf, hf) = (w as f64, h as f64);
    let to = |x: f64| x as usize * align;
    let (mut tw, mut th) = (
        to((wf / f).round_ties_even()),
        to((hf / f).round_ties_even()),
    );
    if tw * th > budget.max_pixels {
        let beta = (hf * wf / budget.max_pixels as f64).sqrt();
        (tw, th) = (to((wf / beta / f).floor()), to((hf / beta / f).floor()));
    } else if tw * th < budget.min_pixels {
        let beta = (budget.min_pixels as f64 / (hf * wf)).sqrt();
        (tw, th) = (to((wf * beta / f).ceil()), to((hf * beta / f).ceil()));
    }
    // an edge lifted to its one block can leave a strip over the budget, which
    // the processor turns away: here its length gives
    let (tw, th) = (tw.max(align), th.max(align));
    let most = |short: usize| budget.max_pixels / short / align * align;
    if tw >= th {
        (tw.min(most(th)), th)
    } else {
        (tw, th.min(most(tw)))
    }
}

/// llama.cpp's `img_tool::resize` with the qwen3vl settings (b11516:
/// RESIZE_ALGO_BICUBIC through `resize_pillow`, PAD_CEIL, black): scale = min
/// over both axes, new dims ceil-clamped, Pillow's exact bicubic (our
/// [`crate::pillow`] port), centered composite (floor offsets). Until
/// 2026-10-09 this was b9895's align-corners BILINEAR - llama.cpp has since
/// moved to Pillow bicubic, which is also the filter Qwen's own processor
/// names (`resample: 3`), and the parity gate is the newest release.
pub use crate::pillow::resize_pad_black;

/// Run `f(band, chunk)` over `buf` split into `chunk_len`-long bands, fanned
/// out over scoped threads when there is enough work to pay for them. Each
/// band is independent, so the bytes are identical to the serial order.
fn par_bands(buf: &mut [f32], chunk_len: usize, f: &(impl Fn(usize, &mut [f32]) + Sync)) {
    let slices: Vec<&mut [f32]> = buf.chunks_mut(chunk_len).collect();
    par_slices(slices, f);
}

fn par_slices(slices: Vec<&mut [f32]>, f: &(impl Fn(usize, &mut [f32]) + Sync)) {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let nt = if host_prep_on() {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(8)
    } else {
        1
    };
    if nt < 2 || slices.len() < 2 || total < 262_144 {
        for (i, s) in slices.into_iter().enumerate() {
            f(i, s);
        }
        return;
    }
    let per = slices.len().div_ceil(nt);
    std::thread::scope(|sc| {
        let mut slices = slices;
        let mut first = 0usize;
        while !slices.is_empty() {
            let take = per.min(slices.len());
            let mine: Vec<&mut [f32]> = slices.drain(..take).collect();
            let start = first;
            first += take;
            sc.spawn(move || {
                for (i, s) in mine.into_iter().enumerate() {
                    f(start + i, s);
                }
            });
        }
    });
}

/// `PADDOCK_VIS_HOSTPREP=0` runs the picture host prep the old way (serial
/// loops, the pos-embd plane resampled per image) for an A/B against the
/// cached, fanned-out path.
/// What one tower pass encodes: normalized planar f32 pictures (the host
/// chain) or resized u8 canvases (normalized and patched on the device).
#[derive(Clone, Copy)]
enum TowerIn<'a> {
    Planar(&'a [(&'a [f32], usize, usize)]),
    Rgb(&'a [(&'a [u8], usize, usize)]),
}

/// Device pos-embd planes kept (`pe_dev`): a serve's pages come in a few grids.
const PE_DEV_ENTRIES: usize = 4;

fn host_prep_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_VIS_HOSTPREP")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The resize ALGORITHM, held against llama.cpp's budget - the shape math
    /// is what mtmd parity is about, and it must not drift.
    #[test]
    fn smart_resize_matches_llama_semantics() {
        let b = PixelBudget::LLAMACPP;
        // aligned in-budget image: identity (the historical gate's no-op case)
        assert_eq!(smart_resize_target(768, 768, 16, b), (768, 768));
        // 600 rounds up to 608 (19 blocks); width already aligned
        assert_eq!(smart_resize_target(800, 600, 16, b), (800, 608));
        // over budget: floor-by-factor after beta = sqrt(6e6 / 4194304)
        assert_eq!(smart_resize_target(3000, 2000, 16, b), (2496, 1664));
        // under budget: ceil-by-factor up to >= 8 tokens
        assert_eq!(smart_resize_target(50, 40, 16, b), (128, 96));
        // degenerate tiny input clamps to one block before the budget check
        let (w, h) = smart_resize_target(1, 1, 16, b);
        assert!(w >= 32 && h >= 32 && w * h >= b.min_pixels);
    }

    /// The budget we actually SERVE at is Qwen's, and it is 4x llama.cpp's.
    ///
    /// This is the bug the split exists for: `preprocessor_config.json` on
    /// Qwen3.5-9B and Qwen3.6-27B both say `size.longest_edge = 16777216`,
    /// while llama.cpp's mtmd calls `set_limit_image_tokens(8, 4096)` in a
    /// branch whose own comment cites that config. We had inherited the cap,
    /// so a 3000x2000 photo lost three quarters of its pixels before the tower
    /// ever saw it.
    #[test]
    fn the_served_budget_is_qwens_spec_not_llamacpps_quarter() {
        let (spec, llama) = (PixelBudget::QWEN_SPEC, PixelBudget::LLAMACPP);
        assert_eq!(
            spec.max_pixels,
            4 * llama.max_pixels,
            "spec is 4x mtmd's cap"
        );
        // 16777216 = 16384 tokens x (2*16)^2, straight off the config
        assert_eq!(spec.max_pixels, 16_384 * 32 * 32);

        // a 3000x2000 photo: mtmd cuts it, Qwen's spec keeps every pixel
        // (6e6 < 16.7e6), so the only rounding is the 32-grid alignment
        assert_eq!(smart_resize_target(3000, 2000, 16, llama), (2496, 1664));
        assert_eq!(smart_resize_target(3000, 2000, 16, spec), (3008, 2016));

        // and the ceiling still binds when it should
        let (w, h) = smart_resize_target(8000, 6000, 16, spec);
        assert!(w * h <= spec.max_pixels, "{w}x{h} = {} over budget", w * h);
        assert!(w * h > llama.max_pixels, "should exceed the old cap");
    }

    /// `detail: auto` lands exactly on the cap qwen was serving under before
    /// the spec fix - the whole reason the default is a token count and the
    /// number is 4096.
    ///
    /// If someone widens AUTO_MAX_TOKENS, this fails and they have to decide
    /// consciously that every existing client's images just got bigger. That is
    /// the property worth pinning; the arithmetic is incidental.
    #[test]
    fn detail_auto_is_the_resolution_clients_already_had() {
        // one vision token = a (2*patch)^2 = 32x32 block at patch 16
        let per_token = (2 * 16u64) * (2 * 16);
        assert_eq!(
            crate::generator::AUTO_MAX_TOKENS as u64 * per_token,
            PixelBudget::LLAMACPP.max_pixels as u64,
            "auto must reproduce the cap clients already had, not merely approximate it"
        );
    }

    /// Against Python's `round` and the processor's own budget.
    #[test]
    fn stretch_follows_the_processor() {
        let b = PixelBudget {
            min_pixels: 4096,
            max_pixels: 4_194_304,
        };
        let t = |w, h| stretch_target(w, h, 16, b);
        assert_eq!(t(768, 768), (768, 768));
        // 2.5 and 1.5 multiples of 32 both round to two
        assert_eq!(t(80, 48), (64, 64));
        assert_eq!(t(3000, 2000), (2496, 1664));
        // 10 / 32 rounds to nothing, so the budget lifts the picture
        assert_eq!(t(1000, 10), (640, 32));
        assert_eq!(t(1, 1), (64, 64));
        // a strip whose short edge the budget would round away
        assert_eq!(t(40_000, 200), (28_960, 128));
        assert_eq!(t(1_000_000, 20), (131_072, 32));
    }

    #[test]
    fn resize_pad_letterboxes_the_short_axis() {
        // 100x50 -> target 128x64 (smart target for the aspect): scale = min(1.28)
        // = 1.28 exactly both ways here, so no padding; use a skewed target
        let src = vec![255u8; 3 * 100 * 50];
        let out = resize_pad_black(&src, 100, 50, 128, 96);
        // scale = min(1.28, 1.92) = 1.28 -> new = 128 x ceil(64) = 128x64,
        // centered vertically at offset (96-64)/2 = 16
        let px = |x: usize, y: usize| out[(y * 128 + x) * 3];
        assert_eq!(px(0, 0), 0, "top pad row must be black");
        assert_eq!(px(64, 15), 0, "last pad row above the image");
        assert_eq!(px(64, 16), 255, "first image row");
        assert_eq!(px(64, 79), 255, "last image row");
        assert_eq!(px(64, 80), 0, "first pad row below the image");
    }

    #[test]
    fn resize_is_identity_when_same_size() {
        let src: Vec<u8> = (0..3 * 8 * 4).map(|i| (i * 7 % 251) as u8).collect();
        assert_eq!(resize_pad_black(&src, 8, 4, 8, 4), src);
    }

    #[test]
    fn dump_500x300_canvas_probes() {
        // cross-checked against an independent float32 Python replication of
        // the b9895 C++ (scratchpad ref_resize.py) - prints for manual diff
        let (w, h) = (500usize, 300usize);
        let mut rgb = vec![0u8; 3 * w * h];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                rgb[i] = ((x * 255) / w) as u8;
                rgb[i + 1] = ((y * 255) / h) as u8;
                rgb[i + 2] = (((x / 64 + y / 64) % 2) * 200 + 25) as u8;
            }
        }
        let canvas = resize_pad_black(&rgb, w, h, 512, 288);
        let mut hash = 2166136261u32;
        for &b in &canvas {
            hash = (hash ^ b as u32).wrapping_mul(16777619);
        }
        tracing::info!("fnv {hash:#x}");
        for (x, y) in [
            (0, 0),
            (16, 0),
            (17, 0),
            (100, 100),
            (256, 144),
            (495, 287),
            (300, 7),
            (300, 8),
        ] {
            let i = (y * 512 + x) * 3;
            tracing::info!(
                "canvas[{x},{y}] = ({}, {}, {})",
                canvas[i],
                canvas[i + 1],
                canvas[i + 2]
            );
        }
    }
}
