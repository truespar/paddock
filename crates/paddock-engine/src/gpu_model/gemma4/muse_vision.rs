//! Muse Glimmer vision tower (`clip` GGUF, projector `muse-glimmer`) - a
//! 50-layer ViT-G/14 Perception Encoder with 3:1 window attention, then the
//! adapter MLP and the LLM's vision projection.
//!
//! Reference graph: `tools/mtmd/models/muse-glimmer.cpp` + the
//! `PROJECTOR_TYPE_MUSE_GLIMMER` branches of `clip.cpp` (hparams, set_input)
//! and `mtmd-image.cpp` (the grid fit). Dataflow:
//!
//!   pixels (LANCZOS stretch onto an aspect-fitted 28-px grid, ×2-1)
//!   -> 14×14 conv (no bias, as a GEMM over im2row patches)
//!   -> + learned 32×32 pos table, bilinearly resized to the grid
//!   -> 50 × [ LN1 -> q/k/v(+bias) -> 2D NORM rope (x half by width, y half by
//!            height, θ=10000) -> attention: 32×32 WINDOWS except every 4th
//!            layer and the last, which are global -> out(+bias) -> +res
//!            -> LN2 -> up(+bias) -> erf-GELU -> down(+bias) -> +res ]
//!   -> post-LN -> 2×2 pixel shuffle, CHANNEL-outer -> [n/4, 4·1536]
//!   -> mm0 -> erf-GELU -> mm1 -> erf-GELU -> mm2 -> [n/4, 6656]
//!
//! Deltas from every other tower we serve, all of them silent when wrong and
//! none of them stated in the mmproj file:
//!   * rope pairs are NORM (2i, 2i+1), not NEOX - gemma4v's tower is NEOX.
//!   * the FFN is a plain MLP with **exact-erf** GELU, not GEGLU and not the
//!     tanh approximation.
//!   * window attention is BLOCK-DIAGONAL over 32×32 patch tiles, and the
//!     window size comes from the POS TABLE's side length (√1024), not from
//!     any window-size key.
//!   * the 3:1 sparse/global pattern lives in config.json's `layer_types`;
//!     the mmproj carries no trace of it.
//!   * the merge is channel-outer (`out[c*4 + s]`), the transpose of qwen3vl's.
//!
//! f32 activations over f16 weight planes, the class the other towers already
//! run: every GEMM operand is staged to f16 and accumulated in
//! f32, so the tower is resident at the mmproj file's own byte count.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use paddock_models::gguf::Value;
use paddock_models::mapped::MappedGguf;

use crate::gpu::{GpuError, GpuExecutor, HalfTensor};
use crate::gpu_model::pillow::{Filter, resize_rgb8};

/// Sparse/global period. config.json's `vision_config.layer_types` is
/// `[window, window, window, full] × 12` then `[window, full]`, i.e. every 4th
/// layer is global and so is the last. It is not in the mmproj - llama.cpp
/// hardcodes the same 4 in its `PROJECTOR_TYPE_MUSE_GLIMMER` load branch.
const SPARSE_FACTOR: usize = 4;
/// `vision_config.rope_parameters.rope_theta`. Also absent from the mmproj.
const ROPE_THETA: f32 = 10000.0;
/// `processor_config.image_processor.max_image_tokens`, in MERGED tokens (one
/// per 28×28 source block). llama.cpp's `set_limit_image_tokens(1, 4096)`
/// agrees. The floor really is 1: the grid fit never upscales.
const MAX_TOKENS: usize = 4096;
/// `video_processor.max_video_frame_tokens`: soft tokens of one frame PAIR
/// (Meta's runtime: `min(256, max_image_tokens / 4)`, the same 256).
const PAIR_TOKENS: usize = 256;
/// `video_processor.fps` and `.num_frames`: frames sampled a second, and the
/// most a video is sampled to.
const VIDEO_FPS: f64 = 2.0;
const VIDEO_MAX_FRAMES: u32 = 600;
/// √`vision_config.video_compression_ratio` (4 on 1.5): the 2×2 average pool a
/// frame pair's grid takes after the post-LN, before the pixel shuffle. Not in
/// the mmproj either.
const VIDEO_POOL: usize = 2;

/// A layer's q / k / v projection, as the walk consumes it.
enum Qkv {
    /// slot 1099's: the three planes stacked into one `[in, 3 d]` GEMM, the
    /// biases end to end - the rope and the half landing ride its epilogue
    Stacked { w: HalfTensor, b: CudaSlice<f32> },
    /// three GEMMs into f32 planes, then slot 1097 (or the f32 chain)
    Split(Box<SplitQkv>),
}

struct SplitQkv {
    wq: HalfTensor,
    wk: HalfTensor,
    wv: HalfTensor,
    bq: CudaSlice<f32>,
    bk: CudaSlice<f32>,
    bv: CudaSlice<f32>,
}

impl Qkv {
    fn bytes(&self) -> usize {
        match self {
            Qkv::Stacked { w, .. } => w.bytes(),
            Qkv::Split(p) => p.wq.bytes() + p.wk.bytes() + p.wv.bytes(),
        }
    }
}

struct VBlock {
    ln1_w: CudaSlice<f32>,
    ln1_b: CudaSlice<f32>,
    qkv: Qkv,
    wo: HalfTensor,
    bo: CudaSlice<f32>,
    ln2_w: CudaSlice<f32>,
    ln2_b: CudaSlice<f32>,
    up_w: HalfTensor,
    up_b: CudaSlice<f32>,
    down_w: HalfTensor,
    down_b: CudaSlice<f32>,
}

/// Encoded image: [n_tokens, llm_embd] rows ready for the splice. Same shape as
/// the gemma4v tower's output so `multimodal.rs` does not care which ran.
pub struct VisionOutput {
    pub embd: CudaSlice<f32>,
    pub n_tokens: usize,
}

pub struct VisionModel {
    exec: Arc<GpuExecutor>,
    n_layers: usize,
    embd: usize,
    n_heads: usize,
    head_dim: usize,
    patch: usize,
    merge: usize,
    eps: f32,
    /// learned pos table on host, [n_side², embd] row-major grid
    pos_embd: Vec<f32>,
    /// 1.5's row-major position grid (`use_ij_pos_encoding`): patch (h, w)
    /// reads the table at (h, w). 1.0 reads it TRANSPOSED, at (w, h) - its
    /// reference meshgrids with `indexing="xy"` - which only shows on a
    /// non-square grid.
    ij_pos: bool,
    /// √(pos table rows) - 32, and also the window side (llama.cpp derives the
    /// window from this very number: `pgrid = sqrt(position_embeddings->ne[1])`)
    n_side: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],

    conv: HalfTensor, // [3·patch², embd]
    /// 1.5's Conv3d as one GEMM over a frame PAIR: per output channel, the
    /// frame-0 slab's row then the frame-1 slab's - [2·3·patch², embd], the
    /// patch rows laid out `[frame 0 | frame 1]` to match. None on 1.0, whose
    /// mmproj carries the temporal sum alone.
    conv_video: Option<HalfTensor>,
    pre_ln_w: CudaSlice<f32>,
    pre_ln_b: CudaSlice<f32>,
    blocks: Vec<VBlock>,
    post_ln_w: CudaSlice<f32>,
    post_ln_b: CudaSlice<f32>,
    mm0: HalfTensor, // [4·embd, 4096]
    mm1: HalfTensor, // [4096, 4096]
    mm2: HalfTensor, // [4096, llm_embd]
    /// `exec` is a sibling of the model's on its own stream (the model sets
    /// it): outputs cross to the compute stream through `adopt`
    pub(crate) side_stream: bool,
}

/// `PADDOCK_MUSE_VIS_DUMP=1` prints a per-stage sum of the tower's activations,
/// to be diffed against `llama-mtmd-debug -p encode`, which prints exactly the
/// same quantity for every node of the reference clip graph. Eight of this
/// tower's constants are silent when wrong, so a stage-resolved oracle is what
/// separates "the rope pairing is wrong" from "the window mask is wrong" -
/// end-to-end tokens only say "something is".
///
/// It SYNCHRONIZES per stage. That is the point, and it is why it is off by
/// default.
fn dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_MUSE_VIS_DUMP").is_some())
}

/// Shared with the qwen35 tower: read a GGUF tensor (F32/F16/BF16) as host f32.
fn host_f32(map: &MappedGguf, name: &str) -> Result<(Vec<f32>, Vec<usize>), GpuError> {
    crate::gpu_model::qwen35::vision::host_f32(map, name)
        .map_err(|e| GpuError::Driver(e.to_string()))
}

/// The aspect-fitted grid in `cell`-px units (a merged token for a picture,
/// a pooled + merged one for a frame pair): the reference's `smart_resize`.
/// Shrinks to the token cap and never upscales; the image is then STRETCHED
/// onto it (no letterbox, unlike qwen).
///
/// Equal-cost candidates go the way the reference's
/// `min(list(set(product([floor, ceil], [floor, ceil]))), key=cost)` takes
/// them - CPython's set iteration order - which Meta's own C++ runtime
/// reproduces hash for hash. llama.cpp's port prefers the larger grid instead,
/// and the two part on every exact tie: a 1024 px square is 37×37 either way,
/// but a 34×31 picture is 1×1 here and 2×2 there, an 812 px square frame
/// pair 14×14 here and 15×15 there.
pub(crate) fn grid_tokens(
    img_w: usize,
    img_h: usize,
    cell: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let mut i_nph = img_h as f64 / cell as f64;
    let mut i_npw = img_w as f64 / cell as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    // candidates enter the set UNCLAMPED (a floor may be 0) and are filtered
    // afterwards - clamping first would change both the set and its order
    let cands = py_set_order(
        [i_nph.floor() as i64, i_nph.ceil() as i64],
        [i_npw.floor() as i64, i_npw.ceil() as i64],
    );
    let target_ar = img_h as f64 / img_w as f64;
    let mut best: Option<(i64, i64, f64)> = None;
    for (nph, npw) in cands {
        if nph < 1 || npw < 1 || nph * npw > max_tokens as i64 {
            continue;
        }
        let d = (nph as f64 / npw as f64 - target_ar).abs();
        // strict <, walking the set order: exactly what Python's min() does
        if best.is_none_or(|(_, _, bd)| d < bd) {
            best = Some((nph, npw, d));
        }
    }
    let (best_h, best_w) = match best {
        Some((h, w, _)) => (h, w),
        // nothing fit under the cap: Python's round() (half to even), clamped
        None => (
            (i_nph.round_ties_even() as i64).max(1),
            (i_npw.round_ties_even() as i64).max(1),
        ),
    };
    (best_w as usize, best_h as usize)
}

/// `hash((a, b))` of two small non-negative ints under CPython 3.8+ (the
/// xxHash-shaped tuple hash; `hash(n) == n` in this range).
fn py_tuple2_hash(a: i64, b: i64) -> u64 {
    const P1: u64 = 11_400_714_785_074_694_791;
    const P2: u64 = 14_029_467_366_897_019_727;
    const P5: u64 = 2_870_177_450_012_600_261;
    let mut acc = P5;
    for lane in [a, b] {
        acc = acc.wrapping_add((lane as u64).wrapping_mul(P2));
        acc = acc.rotate_left(31);
        acc = acc.wrapping_mul(P1);
    }
    acc = acc.wrapping_add(2 ^ (P5 ^ 3_527_539));
    if acc == u64::MAX { 1_546_275_796 } else { acc }
}

/// `set(itertools.product(hs, ws))` in the order CPython iterates it. Four
/// entries never grow the table past its 8 minimum slots, where the linear
/// probe never applies, so insertion is the plain perturbed probe.
fn py_set_order(hs: [i64; 2], ws: [i64; 2]) -> Vec<(i64, i64)> {
    const MASK: u64 = 7;
    let mut table: [Option<(i64, i64)>; 8] = [None; 8];
    for &h in &hs {
        for &w in &ws {
            let mut perturb = py_tuple2_hash(h, w);
            let mut i = perturb & MASK;
            while let Some(t) = table[i as usize] {
                if t == (h, w) {
                    break;
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & MASK;
            }
            table[i as usize] = Some((h, w));
        }
    }
    table.into_iter().flatten().collect()
}

impl VisionModel {
    pub fn load(exec: Arc<GpuExecutor>, map: &MappedGguf) -> Result<Self, GpuError> {
        let u = |k: &str| -> Result<usize, GpuError> {
            map.gguf()
                .metadata
                .get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| GpuError::Driver(format!("mmproj missing {k}")))
        };
        let n_layers = u("clip.vision.block_count")?;
        let embd = u("clip.vision.embedding_length")?;
        let n_heads = u("clip.vision.attention.head_count")?;
        let patch = u("clip.vision.patch_size")?;
        let merge = u("clip.vision.spatial_merge_size").unwrap_or(2);
        let head_dim = embd / n_heads;
        let eps = map
            .gguf()
            .metadata
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(Value::as_f32)
            .unwrap_or(1e-5);
        let arr3 = |k: &str| -> [f32; 3] {
            match map.gguf().metadata.get(k) {
                Some(Value::Array(a)) => {
                    let v: Vec<f32> = a.iter().filter_map(Value::as_f32).collect();
                    if v.len() == 3 {
                        [v[0], v[1], v[2]]
                    } else {
                        [0.5, 0.5, 0.5]
                    }
                }
                _ => [0.5, 0.5, 0.5],
            }
        };
        // hd/2 must be even for the NORM pair split to cover the half exactly,
        // and hd/4 is what the rope kernel's thread mapping counts in.
        if !head_dim.is_multiple_of(4) {
            return Err(GpuError::Driver(format!(
                "muse vision head_dim {head_dim} is not a multiple of 4"
            )));
        }

        // `muse-glimmer` is 1.0's projector, `muse-glimmer-1.5` 1.5's: the
        // same tower with the row-major position grid and the Conv3d patch
        // embedding kept as its two temporal slabs
        let ij_pos = match map
            .gguf()
            .metadata
            .get("clip.vision.projector_type")
            .and_then(Value::as_str)
        {
            Some("muse-glimmer") | None => false,
            Some("muse-glimmer-1.5") => true,
            Some(other) => {
                return Err(GpuError::Driver(format!(
                    "muse tower: projector {other:?} is not a Muse Glimmer projector"
                )));
            }
        };

        let e = exec.clone();
        let dt = move |name: &str| -> Result<HalfTensor, GpuError> { e.upload_f16(map, name) };
        let e = exec.clone();
        let vf = move |name: &str| -> Result<CudaSlice<f32>, GpuError> {
            let (host, _) = host_f32(map, name)?;
            e.to_device(&host)
        };

        // The conv weight is stored [kx, ky, c, oc] with kx fastest, which read
        // as rows-per-output-channel is the im2row order `c*patch² + ky*patch +
        // kx` this module builds. So it only needs re-labelling, not a permute.
        // 1.5 keeps the kt = 2 Conv3d as two slabs (`.weight` = frame 0,
        // `.weight.1` = frame 1). A picture is its frame twice, so the
        // conv over it is the slabs' SUM over one frame - folded in f32
        // once, then narrowed like every other plane.
        let want = patch * patch * 3;
        let (mut conv, conv_video) = if map.tensor_info("v.patch_embd.weight.1").is_some() {
            let (a, da) = host_f32(map, "v.patch_embd.weight")?;
            let (b, db) = host_f32(map, "v.patch_embd.weight.1")?;
            if da != db || a.len() != want * embd {
                return Err(GpuError::Driver(format!(
                    "patch embedding slabs are {da:?} and {db:?}, expected {want}x{embd}"
                )));
            }
            let sum: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
            let mut pair = Vec::with_capacity(2 * a.len());
            for (ra, rb) in a.chunks_exact(want).zip(b.chunks_exact(want)) {
                pair.extend_from_slice(ra);
                pair.extend_from_slice(rb);
            }
            (
                HalfTensor {
                    buf: exec.to_device_f16(&sum, "v.patch_embd.weight")?,
                    dims: da,
                },
                Some(HalfTensor {
                    buf: exec.to_device_f16(&pair, "v.patch_embd.weight (pair)")?,
                    dims: vec![2 * want, embd],
                }),
            )
        } else {
            (dt("v.patch_embd.weight")?, None)
        };
        if conv.bytes() / 2 != want * embd {
            return Err(GpuError::Driver(format!(
                "v.patch_embd.weight is {} elements, expected {}",
                conv.bytes() / 2,
                want * embd
            )));
        }
        conv.dims = vec![want, embd];

        let (pos_embd, pos_dims) = host_f32(map, "v.position_embd.weight")?;
        let n_side = (pos_dims[1] as f64).sqrt() as usize;
        if n_side * n_side != pos_dims[1] {
            return Err(GpuError::Driver(format!(
                "muse pos table is {} rows, not a square grid",
                pos_dims[1]
            )));
        }

        // the stacked q | k | v GEMM when the walk can take it (the split
        // planes are not kept beside it - same bytes either way)
        let stacked = Self::fused_on(&exec)
            && exec.has_qkv_rope2d()
            && paddock_models::dev_var_os!("PADDOCK_MUSE_VIS_SPLIT_QKV").is_none();
        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let t = |s: &str| format!("v.blk.{i}.{s}");
            let (wq, wk, wv) = (
                dt(&t("attn_q.weight"))?,
                dt(&t("attn_k.weight"))?,
                dt(&t("attn_v.weight"))?,
            );
            let (bq, bk, bv) = (
                vf(&t("attn_q.bias"))?,
                vf(&t("attn_k.bias"))?,
                vf(&t("attn_v.bias"))?,
            );
            let qkv = if stacked {
                let (pn, bn) = (wq.bytes() / 2, bq.len());
                let mut w = exec.alloc_f16(3 * pn)?;
                let mut b = exec.alloc(3 * bn)?;
                for (j, (pw, pb)) in [(&wq, &bq), (&wk, &bk), (&wv, &bv)].into_iter().enumerate() {
                    exec.copy_region_f16(&pw.buf, 0, &mut w, j * pn, pn)?;
                    exec.copy_region(pb, 0, &mut b, j * bn, bn)?;
                }
                Qkv::Stacked {
                    w: HalfTensor {
                        buf: w,
                        dims: vec![wq.dims[0], 3 * wq.dims[1]],
                    },
                    b,
                }
            } else {
                Qkv::Split(Box::new(SplitQkv {
                    wq,
                    wk,
                    wv,
                    bq,
                    bk,
                    bv,
                }))
            };
            blocks.push(VBlock {
                ln1_w: vf(&t("ln1.weight"))?,
                ln1_b: vf(&t("ln1.bias"))?,
                qkv,
                wo: dt(&t("attn_out.weight"))?,
                bo: vf(&t("attn_out.bias"))?,
                ln2_w: vf(&t("ln2.weight"))?,
                ln2_b: vf(&t("ln2.bias"))?,
                up_w: dt(&t("ffn_up.weight"))?,
                up_b: vf(&t("ffn_up.bias"))?,
                down_w: dt(&t("ffn_down.weight"))?,
                down_b: vf(&t("ffn_down.bias"))?,
            });
        }

        let me = Self {
            exec,
            n_layers,
            embd,
            n_heads,
            head_dim,
            patch,
            merge,
            eps,
            pos_embd,
            ij_pos,
            n_side,
            image_mean: arr3("clip.vision.image_mean"),
            image_std: arr3("clip.vision.image_std"),
            conv,
            conv_video,
            pre_ln_w: vf("v.pre_ln.weight")?,
            pre_ln_b: vf("v.pre_ln.bias")?,
            blocks,
            post_ln_w: vf("v.post_ln.weight")?,
            post_ln_b: vf("v.post_ln.bias")?,
            mm0: dt("mm.0.weight")?,
            mm1: dt("mm.1.weight")?,
            mm2: dt("mm.2.weight")?,
            side_stream: false,
        };
        if me.mm0.dims[0] != embd * me.merge * me.merge {
            return Err(GpuError::Driver(format!(
                "adapter takes {} inputs but the shuffle produces {}",
                me.mm0.dims[0],
                embd * me.merge * me.merge
            )));
        }
        tracing::info!(
            weight_mib = me.weight_bytes() / (1 << 20),
            layers = me.n_layers,
            window = me.n_side,
            "muse-glimmer mmproj resident at f16 (f32 accumulate)"
        );
        Ok(me)
    }

    /// Device bytes the f16 weight planes hold - what the estimator prices.
    pub fn weight_bytes(&self) -> usize {
        let blk: usize = self
            .blocks
            .iter()
            .map(|b| b.qkv.bytes() + b.wo.bytes() + b.up_w.bytes() + b.down_w.bytes())
            .sum();
        blk + self.conv.bytes()
            + self.conv_video.as_ref().map_or(0, HalfTensor::bytes)
            + self.mm0.bytes()
            + self.mm1.bytes()
            + self.mm2.bytes()
    }

    /// The executor the tower runs on.
    pub fn exec(&self) -> &Arc<GpuExecutor> {
        &self.exec
    }

    /// llm-side embedding width (the projector's output).
    pub fn llm_embd(&self) -> usize {
        self.mm2.dims[1]
    }

    /// One vision token per (patch·merge)² source block, capped at the
    /// processor's own `max_image_tokens`. There is no minimum worth stating:
    /// the grid fit shrinks and never grows, so a small image stays small.
    pub fn budget(&self) -> crate::generator::VisionBudget {
        let per = (self.patch * self.merge) as u64;
        crate::generator::VisionBudget {
            max_pixels: MAX_TOKENS as u64 * per * per,
            min_pixels: per * per,
            max_edge: None,
            pixels_per_token: per * per,
            max_tokens: MAX_TOKENS as u32,
            min_tokens: 1,
        }
    }

    /// The patch grid this image will be resized onto (pre-merge).
    fn grid_for(&self, w: usize, h: usize) -> (usize, usize) {
        let (tw, th) = grid_tokens(w, h, self.patch * self.merge, MAX_TOKENS);
        (tw * self.merge, th * self.merge)
    }

    /// Soft tokens a `w`x`h` picture encodes to - what `encode` will report,
    /// from the grid alone.
    pub fn tokens_for(&self, w: usize, h: usize) -> usize {
        let (gw, gh) = self.grid_for(w, h);
        (gw / self.merge) * (gh / self.merge)
    }

    /// Whether this tower embeds video frame pairs: 1.5's two temporal slabs.
    pub fn has_video(&self) -> bool {
        self.conv_video.is_some()
    }

    /// The patch grid a pair of `w`x`h` frames is resized onto: whole pooled
    /// + merged cells (56 px on 1.5), at most [`PAIR_TOKENS`] of them.
    fn video_grid_for(&self, w: usize, h: usize) -> (usize, usize) {
        let side = self.merge * VIDEO_POOL;
        let (tw, th) = grid_tokens(w, h, self.patch * side, PAIR_TOKENS);
        (tw * side, th * side)
    }

    /// The video budget the runner samples and prices against.
    pub fn video_budget(&self) -> Option<crate::generator::VideoBudget> {
        self.has_video().then(|| crate::generator::VideoBudget {
            cell_px: (self.patch * self.merge * VIDEO_POOL) as u32,
            pair_tokens: PAIR_TOKENS as u32,
            fps: VIDEO_FPS,
            max_frames: VIDEO_MAX_FRAMES,
        })
    }

    /// Soft tokens one pair of `w`x`h` frames encodes to.
    pub fn video_tokens_for(&self, w: usize, h: usize) -> usize {
        let (gw, gh) = self.video_grid_for(w, h);
        let side = self.merge * VIDEO_POOL;
        (gw / side) * (gh / side)
    }

    /// Tower rows (patches) of one pair of `w`x`h` frames - the unit a batch
    /// of pairs is budgeted in.
    pub fn video_pair_rows(&self, w: usize, h: usize) -> usize {
        let (gw, gh) = self.video_grid_for(w, h);
        gw * gh
    }

    /// Tower rows of the largest picture: the pass the plan's tower reserve
    /// was measured on, so a batch of pairs held under it fits the reserve.
    pub fn max_tower_rows(&self) -> usize {
        MAX_TOKENS * self.merge * self.merge
    }

    /// Window layout in the permuted token order: the run length of each
    /// 32×32 patch tile, windows walked row-major. A block-diagonal mask over
    /// contiguous runs is exactly a batch of independent attentions, which is
    /// why the mask never materializes.
    fn window_runs(&self, gw: usize, gh: usize) -> Vec<usize> {
        let win = self.n_side;
        let mut runs = Vec::new();
        for wy in 0..gh.div_ceil(win) {
            let rows = win.min(gh - wy * win);
            for wx in 0..gw.div_ceil(win) {
                let cols = win.min(gw - wx * win);
                runs.push(rows * cols);
            }
        }
        runs
    }

    /// Original grid index of each row, in window order (llama.cpp's
    /// `sp_perm`).
    fn window_perm(&self, gw: usize, gh: usize) -> Vec<usize> {
        let win = self.n_side;
        let mut perm = Vec::with_capacity(gw * gh);
        for wy in 0..gh.div_ceil(win) {
            for wx in 0..gw.div_ceil(win) {
                for hh in 0..win {
                    for ww in 0..win {
                        let (gy, gx) = (wy * win + hh, wx * win + ww);
                        if gy < gh && gx < gw {
                            perm.push(gy * gw + gx);
                        }
                    }
                }
            }
        }
        perm
    }

    /// Bilinearly resize the learned pos table to (gh, gw): half-pixel
    /// centres with ZERO padding - the reference's `F.grid_sample(
    /// align_corners=False, padding_mode="zeros")`. A tap that falls off the
    /// table weighs nothing and the rest are not renormalized, so on any grid
    /// wider than the table the border patches carry an attenuated position
    /// (x0.65 on the first column of a 104-wide grid). Clamping to the edge
    /// - `ggml_interpolate`'s BILINEAR - differs from the reference there.
    fn pos_embd_for(&self, gw: usize, gh: usize) -> Vec<f32> {
        let (e, s) = (self.embd, self.n_side);
        if gw == s && gh == s {
            return self.pos_embd.clone();
        }
        // one axis: the two taps and their weights, an off-table tap at 0
        let taps = |i: usize, g: usize| -> [(usize, f32); 2] {
            let src = (i as f32 + 0.5) * s as f32 / g as f32 - 0.5;
            let lo = src.floor();
            let w1 = src - lo;
            let tap = |t: i64, w: f32| match usize::try_from(t) {
                Ok(t) if t < s => (t, w),
                _ => (0, 0.0),
            };
            [tap(lo as i64, 1.0 - w1), tap(lo as i64 + 1, w1)]
        };
        let mut grid = vec![0f32; gh * gw * e];
        for y in 0..gh {
            let ty = taps(y, gh);
            for x in 0..gw {
                let tx = taps(x, gw);
                let out = &mut grid[(y * gw + x) * e..(y * gw + x + 1) * e];
                for &(yi, wy) in &ty {
                    for &(xi, wx) in &tx {
                        let w = wy * wx;
                        if w == 0.0 {
                            continue;
                        }
                        let row = &self.pos_embd[(yi * s + xi) * e..(yi * s + xi + 1) * e];
                        for (o, v) in out.iter_mut().zip(row) {
                            *o += w * v;
                        }
                    }
                }
            }
        }
        grid
    }

    /// LANCZOS stretch onto the aspect-fitted grid, mean/std normalization, and
    /// im2row patches emitted directly in WINDOW order (the reference applies
    /// the permutation as a `get_rows` right after the pos-embd add; both are
    /// row-wise, so folding it into the emit order is the same graph).
    /// Returns (patches [n, 3·patch²], grid_w, grid_h).
    pub fn preprocess_rgb(&self, rgb: &[u8], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
        let (gw, gh) = self.grid_for(w, h);
        let (tw, th) = (gw * self.patch, gh * self.patch);
        let img = self.scaled(rgb, w, h, tw, th);
        (self.patch_rows_raw(&img, tw, th), gw, gh)
    }

    /// One frame pair (two same-size RGB8 frames) as tower patches: each
    /// frame LANCZOS-stretched onto the pair grid and normalized, then every
    /// patch row laid out `[frame 0 | frame 1]` (the processor's `(temporal,
    /// channel, y, x)` flattening), in window order. Returns (patches
    /// [n, 2·3·patch²], grid_w, grid_h).
    pub fn preprocess_video_pair(
        &self,
        a: &[u8],
        b: &[u8],
        w: usize,
        h: usize,
    ) -> (Vec<f32>, usize, usize) {
        let (gw, gh) = self.video_grid_for(w, h);
        let (tw, th) = (gw * self.patch, gh * self.patch);
        let ra = self.patch_rows_raw(&self.scaled(a, w, h, tw, th), tw, th);
        let rb = self.patch_rows_raw(&self.scaled(b, w, h, tw, th), tw, th);
        let k = 3 * self.patch * self.patch;
        let mut out = Vec::with_capacity(2 * ra.len());
        for (pa, pb) in ra.chunks_exact(k).zip(rb.chunks_exact(k)) {
            out.extend_from_slice(pa);
            out.extend_from_slice(pb);
        }
        (out, gw, gh)
    }

    /// Pillow LANCZOS onto (tw, th), then mean/std into f32 interleaved RGB.
    fn scaled(&self, rgb: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<f32> {
        let resized = resize_rgb8(rgb, w, h, tw, th, Filter::Lanczos3);
        let mut img = vec![0f32; tw * th * 3];
        for (i, px) in resized.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                img[i * 3 + c] = (px[c] as f32 / 255.0 - self.image_mean[c]) / self.image_std[c];
            }
        }
        img
    }

    /// im2row into WINDOW order from an interleaved-RGB f32 image that is
    /// already at the grid's pixel size and already scaled - no resize, no
    /// normalization. `preprocess_rgb` funnels into this, and so does the stage
    /// oracle, which feeds `llama-mtmd-debug`'s raw 0..1 values straight in
    /// (that tool skips preprocessing too, which is what makes the two
    /// comparable).
    pub fn patch_rows_raw(&self, img: &[f32], w: usize, h: usize) -> Vec<f32> {
        let p = self.patch;
        assert_eq!(img.len(), 3 * w * h);
        assert!(
            w.is_multiple_of(p) && h.is_multiple_of(p),
            "{w}x{h} is not a whole number of {p}px patches"
        );
        let (gw, gh) = (w / p, h / p);
        let pp = p * p;
        let perm = self.window_perm(gw, gh);
        let mut out = vec![0f32; perm.len() * 3 * pp];
        for (row, &orig) in perm.iter().enumerate() {
            let (px, py) = (orig % gw, orig / gw);
            let dst = &mut out[row * 3 * pp..(row + 1) * 3 * pp];
            for c in 0..3 {
                for ky in 0..p {
                    let sy = py * p + ky;
                    for kx in 0..p {
                        let sx = px * p + kx;
                        dst[c * pp + ky * p + kx] = img[(sy * w + sx) * 3 + c];
                    }
                }
            }
        }
        out
    }

    /// Patch edge in pixels, and the post-tower spatial merge factor.
    pub fn patch_size(&self) -> usize {
        self.patch
    }

    pub fn merge_size(&self) -> usize {
        self.merge
    }

    /// Encode window-ordered patches into LLM-space embeddings.
    pub fn encode(&self, patches: &[f32], gw: usize, gh: usize) -> Result<VisionOutput, GpuError> {
        self.encode_grid(patches, gw, gh, 1, &self.conv, 1)
    }

    /// `n_pairs` frame pairs of one grid (`preprocess_video_pair` patches,
    /// concatenated) through the tower as one batch - each pair its own
    /// attention segment, as the reference's per-frame `cu_seqlens` and
    /// windows have it - then the 2×2 average pool over each pair's raster
    /// grid and the shuffle over the pooled grid. One output per pair, in
    /// order ([`Self::video_tokens_for`] rows each): the batch's rows are
    /// split so each pair has its own owner in the picture store.
    pub fn encode_video_pairs(
        &self,
        patches: &[f32],
        gw: usize,
        gh: usize,
        n_pairs: usize,
    ) -> Result<Vec<VisionOutput>, GpuError> {
        let conv = self.conv_video.as_ref().ok_or_else(|| {
            GpuError::Driver(
                "this Muse Glimmer mmproj has no temporal patch slabs - video needs 1.5's".into(),
            )
        })?;
        let o = self.encode_grid(patches, gw, gh, n_pairs, conv, VIDEO_POOL)?;
        if n_pairs == 1 {
            return Ok(vec![o]);
        }
        let per = o.n_tokens / n_pairs;
        let row = self.llm_embd();
        (0..n_pairs)
            .map(|i| {
                let mut embd = self.exec.alloc(per * row)?;
                self.exec
                    .copy_region(&o.embd, i * per * row, &mut embd, 0, per * row)?;
                Ok(VisionOutput {
                    embd,
                    n_tokens: per,
                })
            })
            .collect()
    }

    /// The tower over `n_img` same-grid inputs at once: `conv` is the stem
    /// (the folded picture conv or the pair conv), `pool` the post-LN average
    /// pool (1 = none, a picture).
    fn encode_grid(
        &self,
        patches: &[f32],
        gw: usize,
        gh: usize,
        n_img: usize,
        conv: &HalfTensor,
        pool: usize,
    ) -> Result<VisionOutput, GpuError> {
        let exec = &self.exec;
        let (e, heads, hd) = (self.embd, self.n_heads, self.head_dim);
        let np = gw * gh;
        let n = np * n_img;
        let m = self.merge;
        let side = m * pool;
        if n_img == 0 || !gw.is_multiple_of(side) || !gh.is_multiple_of(side) {
            return Err(GpuError::Driver(format!(
                "muse tower: {n_img} input(s) of {gw}x{gh} patches do not pool and merge by {side}"
            )));
        }
        let n_out = (gw / side) * (gh / side) * n_img;
        let k_in = conv.dims[0];
        assert_eq!(patches.len(), n * k_in);

        let perm = self.window_perm(gw, gh);
        // rope positions are 1-INDEXED grid coordinates of each row's ORIGINAL
        // cell (clip.cpp's rpos_w/rpos_h), so they follow the permutation.
        let mut pos_x = vec![0u32; np];
        let mut pos_y = vec![0u32; np];
        let mut inv = vec![0u32; np];
        for (row, &orig) in perm.iter().enumerate() {
            pos_x[row] = (orig % gw) as u32 + 1;
            pos_y[row] = (orig / gw) as u32 + 1;
            inv[orig] = row as u32;
        }
        // The pool (frame pairs): each pooled cell averages its 2×2 block of
        // the RASTER grid, gathered from window order through `inv`; pooled
        // rows come out raster.
        let (pgw, pgh) = (gw / pool, gh / pool);
        let mut pool_idx: Vec<u32> = Vec::new();
        if pool > 1 {
            pool_idx.reserve(n);
            for img in 0..n_img {
                let at = (img * np) as u32;
                for py in 0..pgh {
                    for px in 0..pgw {
                        for dy in 0..pool {
                            for dx in 0..pool {
                                pool_idx.push(at + inv[(py * pool + dy) * gw + px * pool + dx]);
                            }
                        }
                    }
                }
            }
        }
        // pixel-shuffle gather. Unpooled, it is composed with the inverse
        // permutation so the reference's un-permute is free: `ds_perm` names
        // ORIGINAL cells and our rows sit in window order. Pooled, it reads
        // the raster pooled grid directly.
        let mut ds = Vec::with_capacity(n_out * m * m);
        for img in 0..n_img {
            for oy in 0..pgh / m {
                for ox in 0..pgw / m {
                    for ry in 0..m {
                        for rx in 0..m {
                            let cell = (oy * m + ry) * pgw + (ox * m + rx);
                            ds.push(if pool > 1 {
                                (img * pgw * pgh + cell) as u32
                            } else {
                                (img * np) as u32 + inv[cell]
                            });
                        }
                    }
                }
            }
        }
        let pe = {
            // 1.0's transposed read: the table resized to gw rows of gh,
            // then taken in raster order
            let grid = if self.ij_pos {
                self.pos_embd_for(gw, gh)
            } else {
                self.pos_embd_for(gh, gw)
            };
            let mut v = vec![0f32; n * e];
            for (row, &orig) in perm.iter().enumerate() {
                v[row * e..(row + 1) * e].copy_from_slice(&grid[orig * e..(orig + 1) * e]);
            }
            for img in 1..n_img {
                v.copy_within(0..np * e, img * np * e);
            }
            v
        };
        let (pos_x, pos_y) = (pos_x.repeat(n_img), pos_y.repeat(n_img));

        // The stem's input as two f16 halves, hi + lo: one f16 round of the
        // normalized pixels alone sends this tower 9% off float64 on screen
        // content (the reference's f64 tower fed f16-rounded patches lands
        // exactly there), and its weights are exact in f16 (a BF16 mmproj),
        // so the split recovers f32-class input for a second K-thin GEMM.
        let lo: Vec<f32> = patches
            .iter()
            .map(|&v| v - half::f16::from_f32(v).to_f32())
            .collect();
        let d_hi = exec.to_device_f16(patches, "muse tower patches")?;
        let d_lo = exec.to_device_f16(&lo, "muse tower patch residue")?;
        let d_pe = exec.to_device(&pe)?;
        let d_px = exec.to_device_u32(&pos_x)?;
        let d_py = exec.to_device_u32(&pos_y)?;
        let d_ds = exec.to_device_u32(&ds)?;

        let ffn = self.blocks[0].up_w.dims[1];
        let stage = (n * ffn.max(e).max(k_in)).max(n_out * self.mm0.dims[0].max(self.mm0.dims[1]));
        let mut s16 = exec.alloc_f16(stage)?;

        // conv stem (no patch bias in this file) + learned positions
        let mut x = exec.alloc(n * e)?;
        let mut nrm = exec.alloc(n * e)?;
        exec.matvec_batch_f16(conv, &d_hi, &mut x, n)?;
        exec.matvec_batch_f16(conv, &d_lo, &mut nrm, n)?;
        exec.add(&mut x, &nrm, n * e)?;
        exec.add(&mut x, &d_pe, n * e)?;
        self.stage("after_sp_perm", &x, n * e);

        // the f32 q / k / v planes only where a split projection lands them
        let split = self
            .blocks
            .first()
            .is_some_and(|b| matches!(b.qkv, Qkv::Split(_)));
        let (mut q, mut k, mut v) = if split {
            (exec.alloc(n * e)?, exec.alloc(n * e)?, exec.alloc(n * e)?)
        } else {
            (exec.alloc(1)?, exec.alloc(1)?, exec.alloc(1)?)
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let theta_scale = ROPE_THETA.powf(-2.0 / (hd / 2) as f32);
        // the stacked landing reads every rotation from one table a pass (the
        // positions, 1-indexed grid cells up to max(gw, gh), are every
        // layer's): the numbers it would form per element, so the same bits
        let rope_tab = if !split
            && exec.has_rope2d_table()
            && paddock_models::dev_var_os!("PADDOCK_MUSE_NO_ROPE_TAB").is_none()
        {
            Some(exec.rope2d_table(gw.max(gh) + 1, hd, theta_scale)?)
        } else {
            None
        };

        // pre-LN sits outside the loop (build_vit applies it to the stream once
        // before layer 0), so it becomes the residual stream rather than a
        // per-layer temp - normalize into the scratch and swap, since the
        // kernel is not in-place safe.
        exec.layernorm(&x, &self.pre_ln_w, &self.pre_ln_b, &mut nrm, n, e, self.eps)?;
        std::mem::swap(&mut x, &mut nrm);
        self.stage("pre_ln", &x, n * e);

        // consecutive windows of equal size share one attention launch; the
        // ragged right/bottom edges become their own runs: (row, len, count).
        // A batch repeats each input's windows, and equal windows of two
        // inputs merge like any other.
        let runs = self.window_runs(gw, gh).repeat(n_img);
        let mut win_runs: Vec<(usize, usize, usize)> = Vec::new();
        {
            let (mut off, mut i) = (0usize, 0usize);
            while i < runs.len() {
                let len = runs[i];
                let mut cnt = 1usize;
                while i + cnt < runs.len() && runs[i + cnt] == len {
                    cnt += 1;
                }
                win_runs.push((off, len, cnt));
                off += len * cnt;
                i += cnt;
            }
        }

        if self.fused() {
            // The half interface: every seam between the GEMMs rides a kernel
            // it already has to run - LN writes the f16 staging plane, the
            // q/k/v biases and the rope ride their landing as halves (slot
            // 1097), the attention writes the wo GEMM's staging plane, the o
            // and down biases ride the residual add (835) and the FFN's bias +
            // erf-GELU the up GEMM's epilogue (624). One f16 round per seam,
            // where the f32 chain rounded at the same places.
            let mut q16 = exec.alloc_f16(n * e)?;
            let mut k16 = exec.alloc_f16(n * e)?;
            let mut v16 = exec.alloc_f16(n * e)?;
            for (il, blk) in self.blocks.iter().enumerate() {
                exec.layernorm_f16(&x, &blk.ln1_w, &blk.ln1_b, &mut s16, n, e, self.eps)?;
                match &blk.qkv {
                    Qkv::Stacked { w, b } => exec.qkv_rope2d_h(
                        w,
                        &s16,
                        b,
                        (&d_px, &d_py),
                        rope_tab.as_ref(),
                        (&mut q16, &mut k16, &mut v16),
                        n,
                        (heads, hd),
                        theta_scale,
                        scale,
                    )?,
                    Qkv::Split(p) => {
                        exec.matvec_batch_f16(&p.wq, &s16, &mut q, n)?;
                        exec.matvec_batch_f16(&p.wk, &s16, &mut k, n)?;
                        exec.matvec_batch_f16(&p.wv, &s16, &mut v, n)?;
                        exec.rope2d_qkv_h(
                            (&q, &k, &v),
                            (&p.bq, &p.bk, &p.bv),
                            (&d_px, &d_py),
                            (&mut q16, &mut k16, &mut v16),
                            n,
                            (heads, hd),
                            theta_scale,
                            scale,
                        )?;
                    }
                }
                if Self::is_global(il, self.n_layers) {
                    // global = the whole input: one segment per input
                    exec.vision_attn_h_at((&q16, &k16, &v16), &mut s16, 0, np, n_img, (heads, hd))?;
                } else {
                    for &(off, len, cnt) in &win_runs {
                        exec.vision_attn_h_at(
                            (&q16, &k16, &v16),
                            &mut s16,
                            off,
                            len,
                            cnt,
                            (heads, hd),
                        )?;
                    }
                }
                exec.matvec_batch_f16_bias_res(&blk.wo, &s16, &mut x, &blk.bo, &mut nrm, n)?;
                // LN2 stages into q16 (the attention is done with it), the up
                // GEMM lands its GELU into the staging plane
                exec.layernorm_f16(&x, &blk.ln2_w, &blk.ln2_b, &mut q16, n, e, self.eps)?;
                exec.matvec_batch_f16_h_gelu(&blk.up_w, &q16, &mut s16, &blk.up_b, n)?;
                exec.matvec_batch_f16_bias_res(
                    &blk.down_w,
                    &s16,
                    &mut x,
                    &blk.down_b,
                    &mut nrm,
                    n,
                )?;
                if dump_on() {
                    self.stage(&format!("layer_out-{il}"), &x, n * e);
                }
            }
        } else {
            let mut a = exec.alloc(n * e)?;
            let mut up = exec.alloc(n * ffn)?;
            for (il, blk) in self.blocks.iter().enumerate() {
                exec.layernorm(&x, &blk.ln1_w, &blk.ln1_b, &mut nrm, n, e, self.eps)?;
                exec.convert_f32_f16(&nrm, &mut s16, n * e)?;
                let Qkv::Split(p) = &blk.qkv else {
                    unreachable!("the f32 chain loads the split projection");
                };
                exec.matvec_batch_f16(&p.wq, &s16, &mut q, n)?;
                exec.matvec_batch_f16(&p.wk, &s16, &mut k, n)?;
                exec.matvec_batch_f16(&p.wv, &s16, &mut v, n)?;
                exec.bias_add(&mut q, &p.bq, n, e)?;
                exec.bias_add(&mut k, &p.bk, n, e)?;
                exec.bias_add(&mut v, &p.bv, n, e)?;
                // NORM pairing, width half then height half - see the module note
                exec.rope2d(&mut q, &d_px, &d_py, n, heads, hd, theta_scale, false)?;
                exec.rope2d(&mut k, &d_px, &d_py, n, heads, hd, theta_scale, false)?;

                if Self::is_global(il, self.n_layers) {
                    for img in 0..n_img {
                        exec.vision_attn_at(&q, &k, &v, &mut a, img * np, np, heads, hd, scale)?;
                    }
                } else {
                    for &(off, len, cnt) in &win_runs {
                        exec.vision_attn_x_at(&q, &k, &v, &mut a, off, len, heads, hd, cnt, scale)?;
                    }
                }

                exec.convert_f32_f16(&a, &mut s16, n * e)?;
                exec.matvec_batch_f16(&blk.wo, &s16, &mut nrm, n)?;
                exec.bias_add(&mut nrm, &blk.bo, n, e)?;
                exec.add(&mut x, &nrm, n * e)?;

                exec.layernorm(&x, &blk.ln2_w, &blk.ln2_b, &mut nrm, n, e, self.eps)?;
                exec.convert_f32_f16(&nrm, &mut s16, n * e)?;
                exec.matvec_batch_f16(&blk.up_w, &s16, &mut up, n)?;
                exec.bias_add(&mut up, &blk.up_b, n, ffn)?;
                // Exact erf GELU (FFN_GELU_ERF in the reference graph), not the
                // tanh approximation `gelu` - silently different features.
                exec.gelu_erf(&mut up, n * ffn)?;
                exec.convert_f32_f16(&up, &mut s16, n * ffn)?;
                exec.matvec_batch_f16(&blk.down_w, &s16, &mut nrm, n)?;
                exec.bias_add(&mut nrm, &blk.down_b, n, e)?;
                exec.add(&mut x, &nrm, n * e)?;
                if dump_on() {
                    self.stage(&format!("layer_out-{il}"), &x, n * e);
                }
            }
        }

        exec.layernorm(
            &x,
            &self.post_ln_w,
            &self.post_ln_b,
            &mut nrm,
            n,
            e,
            self.eps,
        )?;

        // pairs: the 2×2 average pool, f32 like the reference's `.float().mean()`
        let pooled = if pool > 1 {
            let d_pool = exec.to_device_u32(&pool_idx)?;
            let rows = n / (pool * pool);
            let mut p = exec.alloc(rows * e)?;
            exec.gather_rows_avg(&nrm, &d_pool, &mut p, rows, pool * pool, e)?;
            Some(p)
        } else {
            None
        };

        // 2×2 pixel shuffle, channel-outer, un-permuting on the way
        let wide = e * m * m;
        let mut merged = exec.alloc(n_out * wide)?;
        exec.pixel_shuffle_rows(
            pooled.as_ref().unwrap_or(&nrm),
            &d_ds,
            &mut merged,
            n_out,
            m * m,
            e,
        )?;
        self.stage("encoder_out", &merged, n_out * wide);

        // adapter: fc1 -> erf-GELU -> fc2 -> erf-GELU -> vision_projection
        let mid = self.mm0.dims[1];
        let mut h0 = exec.alloc(n_out * mid)?;
        exec.convert_f32_f16(&merged, &mut s16, n_out * wide)?;
        exec.matvec_batch_f16(&self.mm0, &s16, &mut h0, n_out)?;
        exec.gelu_erf(&mut h0, n_out * mid)?;
        let mut h1 = exec.alloc(n_out * self.mm1.dims[1])?;
        exec.convert_f32_f16(&h0, &mut s16, n_out * mid)?;
        exec.matvec_batch_f16(&self.mm1, &s16, &mut h1, n_out)?;
        exec.gelu_erf(&mut h1, n_out * self.mm1.dims[1])?;
        let out_dim = self.llm_embd();
        let mut out = exec.alloc(n_out * out_dim)?;
        exec.convert_f32_f16(&h1, &mut s16, n_out * self.mm1.dims[1])?;
        exec.matvec_batch_f16(&self.mm2, &s16, &mut out, n_out)?;
        self.stage("projected", &out, n_out * out_dim);

        Ok(VisionOutput {
            embd: out,
            n_tokens: n_out,
        })
    }

    /// See [`dump_on`]. f64 accumulation so the sum of ~6M f32 activations is
    /// comparable against ggml's own (which also accumulates in a wider type);
    /// an f32 running sum would lose the low bits and invent a mismatch.
    fn stage(&self, tag: &str, buf: &CudaSlice<f32>, n: usize) {
        if !dump_on() {
            return;
        }
        match self.exec.to_host_len(buf, n) {
            Ok(h) => {
                let s: f64 = h.iter().map(|&v| v as f64).sum();
                eprintln!("muse-vis {tag:>18}: n={n:<9} sum={s:.4}");
            }
            Err(e) => eprintln!("muse-vis {tag:>18}: readback failed: {e}"),
        }
    }

    /// The half-interface walk: slots 1097 (q/k/v landing), 620 (the half
    /// attention), 624 (up + bias + erf-GELU) and 834/835 (the residual
    /// seams). A pack without any of them keeps the f32 chain.
    fn fused(&self) -> bool {
        Self::fused_on(&self.exec)
    }

    fn fused_on(x: &GpuExecutor) -> bool {
        x.has_rope2d_qkv_h()
            && x.has_vision_qkv_h()
            && x.has_f16_gemm_h_gelu()
            && x.has_tower_ffn_fused()
            && paddock_models::dev_var_os!("PADDOCK_MUSE_VIS_F32").is_none()
    }

    /// Every 4th layer and the last one attend globally; the rest see only
    /// their own 32×32 window. Straight off `vision_config.layer_types`, and
    /// identical to the reference graph's
    /// `(il == n_layer - 1) || ((il + 1) % sf == 0)`.
    fn is_global(il: usize, n_layers: usize) -> bool {
        il + 1 == n_layers || (il + 1).is_multiple_of(SPARSE_FACTOR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published pattern is `[w, w, w, full] × 12` then `[w, full]` - 50
    /// layers, 13 of them global. Pinning the list rather than the rule so a
    /// re-derivation cannot quietly shift the phase.
    #[test]
    fn global_layers_match_config_layer_types() {
        let globals: Vec<usize> = (0..50).filter(|&i| VisionModel::is_global(i, 50)).collect();
        assert_eq!(
            globals,
            vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49],
            "3:1 window/full pattern with a global last layer"
        );
    }

    /// The grid fit shrinks to the token cap, keeps the aspect, and never
    /// upscales - the property that separates it from qwen's smart_resize.
    #[test]
    fn grid_fit_caps_and_never_grows() {
        // square, well under the cap: 1024/28 = 36.57 -> 37x37 = 1369 tokens
        assert_eq!(grid_tokens(1024, 1024, 28, 4096), (37, 37));
        // tiny image stays tiny (1 token minimum, no upscale)
        assert_eq!(grid_tokens(20, 20, 28, 4096), (1, 1));
        // way over the cap: shrinks under it while holding the 2:1 aspect
        let (w, h) = grid_tokens(8000, 4000, 28, 4096);
        assert!(w * h <= 4096, "{w}x{h} = {} over the cap", w * h);
        assert!(
            (w as f64 / h as f64 - 2.0).abs() < 0.05,
            "aspect drifted: {w}x{h}"
        );
    }

    /// Ties go the reference's way - CPython's set order, which Meta's own
    /// runtime reproduces - not to the larger grid. Expected values are the
    /// reference `smart_resize` run on each case, as (w, h) units.
    #[test]
    fn grid_fit_ties_follow_the_reference() {
        for (w, h, cell, cap, want) in [
            (1024, 1024, 28, 4096, (37, 37)),
            (34, 31, 28, 4096, (1, 1)),
            (41, 53, 28, 4096, (1, 1)),
            (294, 294, 28, 4096, (10, 10)),
            (1078, 1078, 28, 4096, (39, 39)),
            (1000, 1000, 28, 4096, (36, 36)),
            (3000, 3000, 28, 4096, (64, 64)),
            (20, 20, 28, 4096, (1, 1)),
            (8000, 4000, 28, 4096, (90, 45)),
            (588, 588, 56, 256, (10, 10)),
            (812, 812, 56, 256, (14, 14)),
            (1920, 1080, 56, 256, (21, 12)),
            (1280, 720, 56, 256, (21, 12)),
            (640, 480, 56, 256, (12, 9)),
        ] {
            assert_eq!(
                grid_tokens(w, h, cell, cap),
                want,
                "{w}x{h} @{cell}px cap {cap}"
            );
        }
    }

    /// A grid that fits inside one window is one run - window attention
    /// degenerates to full attention, which is what a 32×32-or-smaller grid
    /// gets in the reference too (its mask is all-zeros).
    #[test]
    fn window_runs_cover_every_row_exactly() {
        for (gw, gh) in [(32usize, 32usize), (74, 74), (128, 8), (33, 65)] {
            let win = 32usize;
            let runs: Vec<usize> = (0..gh.div_ceil(win))
                .flat_map(|wy| {
                    let rows = win.min(gh - wy * win);
                    (0..gw.div_ceil(win)).map(move |wx| rows * win.min(gw - wx * win))
                })
                .collect();
            assert_eq!(
                runs.iter().sum::<usize>(),
                gw * gh,
                "{gw}x{gh} runs lost rows"
            );
        }
    }
}
