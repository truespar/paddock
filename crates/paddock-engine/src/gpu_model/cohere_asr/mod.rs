//! Cohere Transcribe 2 (`CohereLabs/cohere-transcribe-2.0` and Nano;
//! transformers `cohere_asr_v2`) on CUDA: a FastConformer encoder over the
//! log-mel, a small pre-RMSNorm decoder cross-attending to the projected
//! encoder rows, and two alignment heads on the encoder that time the words.
//!
//! Precision class: the encoder and decoder run the f16 class - the
//! checkpoint's bf16 weights as f16 (exact but for the 0.12% under 2^-14,
//! each off by at most 2^-25), activations rounded once to f16 where a
//! tensor-core GEMM or the attention reads them, f32 accumulation, the
//! residual streams, norms, rope and softmax in f32 - three mantissa bits
//! finer at every GEMM input than the reference's own bf16 inference.
//! The alignment heads run the F32 class on the stored bf16 weights (the
//! diarization lane's GEMM with each activation split in three bf16 parts),
//! as the reference keeps them in fp32: their logits reach 8e4, where an
//! f16 input would move them by tens of nats.
//!
//! The encoder has a second class, the one the checkpoint ships scales for
//! (fp8_scales.safetensors, Cohere's FP8 recipe): every block linear but
//! pointwise_conv2 as e4m3 rows with one scale per output channel (the
//! row's amax / 448), its input e4m3 at a static scale (the calibrated
//! amax / 448), e4m3 x e4m3 into f32. The inputs are quantized where they
//! are produced (the RMSNorm, the SwiGLU landing, the attention output), so
//! no plane is written 16-bit and read back to quantize. Static scales keep
//! it batch-invariant. It is the serving class wherever it runs
//! ([`EncoderClass::elect`]); the 16-bit class is the exact one the gates
//! hold to the f32 reference, and the fallback.
//!
//! Layout: `load` reads and re-lays the checkpoint, `encoder` runs packed
//! passes over whole chunks, `decoder` runs batched steps over slots (the
//! self-attention cache and the cross K/V arena), `heads` the alignment
//! heads over one chunk's saved block outputs.

mod decoder;
mod encoder;
mod heads;
mod load;

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use half::f16;
use paddock_models::cohere_asr::CohereAsrConfig;

use crate::gpu::{GpuExecutor, HalfTensor};
use crate::gpu_model::gpt_oss::GpuModelError;

pub use decoder::{DecodeOut, DecodeRow};
pub use encoder::{EncodedChunk, PassPlan};

fn bad(what: impl std::fmt::Display) -> GpuModelError {
    GpuModelError::Unsupported(format!("Cohere Transcribe 2: {what}"))
}

/// Encoder rows one chunk can hold: 35 s at 10 ms frames through x8 (438),
/// rounded up.
pub const MAX_CHUNK_ROWS: usize = 448;
/// Decoder positions a sequence can reach (prompt included): the
/// checkpoint's `max_length`, never more than the rope table's.
pub const MAX_DEC_POS: usize = 512;

/// One encoder block's planes (the four norms, both FFNs with their SwiGLU
/// re-lay and the 0.5 Macaron factor folded into the down projections, the
/// attention, the conv module with its BatchNorm folded into the depthwise),
/// the seven quantizable linears in the loaded class.
pub(crate) struct EncLayer {
    pub n_ff1: CudaSlice<f32>,
    pub n_att: CudaSlice<f32>,
    pub n_conv: CudaSlice<f32>,
    pub n_ff2: CudaSlice<f32>,
    pub ff1_gu_b: CudaSlice<f32>,
    pub ff1_dn_b: CudaSlice<f32>,
    pub qn: CudaSlice<f32>,
    pub kn: CudaSlice<f32>,
    pub o_b: CudaSlice<f32>,
    pub pw1_b: CudaSlice<f32>,
    pub dw_w: CudaSlice<f32>,
    pub dw_b: CudaSlice<f32>,
    /// pointwise_conv2 stays 16-bit in both classes (the FP8 recipe keeps it)
    pub pw2: HalfTensor,
    pub pw2_b: CudaSlice<f32>,
    pub ff2_gu_b: CudaSlice<f32>,
    pub ff2_dn_b: CudaSlice<f32>,
    pub lin: EncLins,
}

/// A block's quantizable linears: FFN 1 gate|up and down, q|k|v, o,
/// pointwise_conv1, FFN 2 gate|up and down. (One per block, built once at
/// load: the variants' size difference costs nothing.)
#[allow(clippy::large_enum_variant)]
pub(crate) enum EncLins {
    F16 {
        ff1_gu: HalfTensor,
        ff1_dn: HalfTensor,
        qkv: HalfTensor,
        o: HalfTensor,
        pw1: HalfTensor,
        ff2_gu: HalfTensor,
        ff2_dn: HalfTensor,
    },
    Fp8 {
        ff1_gu: Fp8Lin,
        ff1_dn: Fp8Lin,
        qkv: Fp8Lin,
        o: Fp8Lin,
        pw1: Fp8Lin,
        ff2_gu: Fp8Lin,
        ff2_dn: Fp8Lin,
    },
}

/// One linear in the FP8 class: e4m3 rows `[out][in]` (re-laid for a gated
/// landing), each row's scale, and the input's static scale.
pub(crate) struct Fp8Lin {
    pub w: CudaSlice<u8>,
    pub sw: CudaSlice<f32>,
    pub sx: f32,
    pub inp: usize,
    pub out: usize,
}

/// The encoder's precision class (module note).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderClass {
    F16,
    /// Cohere's FP8 recipe from the checkpoint's fp8_scales.safetensors
    Fp8,
}

impl EncoderClass {
    /// The serving class: the checkpoint's own FP8 recipe wherever it can
    /// run - an e4m3 die (sm_89 and up), a pack with slots 1169-1170, the
    /// checkpoint's fp8_scales.safetensors - and the 16-bit class otherwise.
    /// Measured on GB10 over FLEURS en / de / es / fr and 82 min of long
    /// audio: the WER of the two classes within 0.2 points either way, the
    /// FP8 class 21-36% faster under load.
    pub fn elect(exec: &GpuExecutor, dir: &Path) -> Self {
        let (major, minor) = exec.compute_capability();
        if major * 10 + minor >= 89
            && exec.has_cohere_fp8()
            && dir.join("fp8_scales.safetensors").is_file()
        {
            EncoderClass::Fp8
        } else {
            EncoderClass::F16
        }
    }
}

/// One decoder layer's planes (cross K / V live layer-batched on the model).
pub(crate) struct DecLayer {
    pub n_self: CudaSlice<f32>,
    pub n_cross: CudaSlice<f32>,
    pub n_ffn: CudaSlice<f32>,
    /// q | k | v on the out axis: `[d, (hq + 2 hk) hd]`
    pub qkv: HalfTensor,
    pub qn: CudaSlice<f32>,
    pub kn: CudaSlice<f32>,
    pub o: HalfTensor,
    pub cq: HalfTensor,
    pub cqn: CudaSlice<f32>,
    pub co: HalfTensor,
    pub gu: HalfTensor,
    pub dn: HalfTensor,
}

/// The subsampler: the first conv, two depthwise / pointwise stages, the
/// flattening linear (its columns re-laid to the `[f][C]` order the
/// pointwise GEMM lands).
pub(crate) struct Subsampler {
    pub stem_w: CudaSlice<f32>,
    pub stem_b: CudaSlice<f32>,
    pub dw: [(CudaSlice<f32>, CudaSlice<f32>); 2],
    pub pw: [(HalfTensor, CudaSlice<f32>); 2],
    pub out: HalfTensor,
    pub out_b: CudaSlice<f32>,
}

/// One block of the word boundary head (F32 class: bf16 bytes for the GEMMs).
pub(crate) struct BndBlock {
    pub gn_w: CudaSlice<f32>,
    pub gn_b: CudaSlice<f32>,
    /// the dilated conv re-laid `[H][k * H]` (tap-major), bf16 bytes
    pub conv: CudaSlice<u8>,
    pub conv_b: CudaSlice<f32>,
    pub pw: CudaSlice<u8>,
    pub pw_b: CudaSlice<f32>,
    pub dil: usize,
}

/// The alignment heads.
pub(crate) struct Heads {
    /// CTC classes padded to a multiple of 4 rows (the F32 GEMM's tile)
    pub ctc: CudaSlice<u8>,
    pub ctc_b: CudaSlice<f32>,
    pub ctc_rows: usize,
    pub enc_proj: CudaSlice<u8>,
    pub enc_proj_b: CudaSlice<f32>,
    pub sub: CudaSlice<f32>,
    pub mel_w: CudaSlice<f32>,
    pub mel_b: CudaSlice<f32>,
    pub blocks: Vec<BndBlock>,
    pub cls_w: CudaSlice<f32>,
    pub cls_b: CudaSlice<f32>,
}

/// The diarization frontend's constant planes for this front end.
pub(crate) struct Frontend {
    pub window: CudaSlice<f32>,
    pub fb: CudaSlice<f32>,
    pub spans: CudaSlice<u32>,
    pub twiddle: CudaSlice<f32>,
}

/// Rope tables `[positions][hd / 2]`, cos and sin.
pub(crate) struct Rope {
    pub cos: CudaSlice<f32>,
    pub sin: CudaSlice<f32>,
}

pub struct GpuCohereAsr {
    pub(crate) exec: Arc<GpuExecutor>,
    pub cfg: CohereAsrConfig,
    pub(crate) front: Frontend,
    pub(crate) sub: Subsampler,
    pub(crate) layers: Vec<EncLayer>,
    pub class: EncoderClass,
    pub(crate) final_norm: CudaSlice<f32>,
    pub(crate) proj: HalfTensor,
    pub(crate) enc_rope: Rope,
    /// the tied embedding as the logits plane `[d, vocab]` (rows = tokens)
    pub(crate) embed: HalfTensor,
    pub(crate) dec: Vec<DecLayer>,
    pub(crate) dec_norm: CudaSlice<f32>,
    /// every layer's cross K and V projections on the out axis, `[d,
    /// L * 2 * d]`, so a chunk's cross rows are one GEMM
    pub(crate) cross_kv: HalfTensor,
    pub(crate) cross_kn: CudaSlice<f32>,
    pub(crate) dec_rope: Rope,
    pub(crate) zero_bias: CudaSlice<f32>,
    pub(crate) heads: Heads,
    pub(crate) weight_bytes: u64,
    pub(crate) ws: Option<encoder::PassWs>,
    pub(crate) dws: Option<decoder::DecodeWs>,
    pub(crate) hws: Option<heads::HeadsWs>,
    /// kept word timestamp head inputs, `MAX_CHUNK_ROWS` rows a slot
    pub(crate) kept: Option<CudaSlice<f32>>,
    /// gates only: copy the residual of every row of a pass to the host
    /// after the subsampler (`trace_after` holding `usize::MAX`) and after
    /// the blocks it names, into `traced` as (block, rows x d)
    pub trace_after: Vec<usize>,
    pub traced: Vec<(usize, Vec<f32>)>,
}

impl GpuCohereAsr {
    pub fn weights_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn exec(&self) -> &Arc<GpuExecutor> {
        &self.exec
    }

    /// Halves of cross K / V one slot holds: `MAX_CHUNK_ROWS` rows of every
    /// layer's K and V.
    pub fn cross_slot_halves(&self) -> usize {
        MAX_CHUNK_ROWS * self.dec.len() * 2 * self.cfg.decoder.d
    }
}

/// Rows of a weight plane re-laid in 16-row blocks: rows 0-7 of block b the
/// first half's features 8b..8b+7, rows 8-15 the second half's - the layout
/// the gated landings (SwiGLU / GLU) pair in one thread. `rows` = 2F, each
/// `cols` wide.
pub(crate) fn relay16<T: Copy>(src: &[T], rows: usize, cols: usize) -> Vec<T> {
    debug_assert!(rows.is_multiple_of(16) && src.len() == rows * cols);
    let f = rows / 2;
    let mut out = Vec::with_capacity(src.len());
    for b in 0..rows / 16 {
        for half in 0..2 {
            for j in 0..8 {
                let r = half * f + 8 * b + j;
                out.extend_from_slice(&src[r * cols..(r + 1) * cols]);
            }
        }
    }
    out
}

/// The f16 rope table the encoder's / decoder's rope reads, in the
/// reference's own arithmetic up to the trig: `inv_freq = 1 / theta^(2i /
/// hd)` and `pos * inv_freq` in f32 as torch forms them, cos / sin of that
/// f32 angle in f64 rounded once.
pub(crate) fn rope_table(theta: f64, hd: usize, positions: usize) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / (theta as f32).powf((2 * i) as f32 / hd as f32))
        .collect();
    let mut cos = Vec::with_capacity(positions * half);
    let mut sin = Vec::with_capacity(positions * half);
    for p in 0..positions {
        for &f in &inv {
            let a = f64::from(p as f32 * f);
            cos.push(a.cos() as f32);
            sin.push(a.sin() as f32);
        }
    }
    (cos, sin)
}

/// Halves for an f16 plane.
pub(crate) fn halves(exec: &GpuExecutor, v: &[f16]) -> Result<CudaSlice<f16>, GpuModelError> {
    Ok(exec.f16_to_device(v)?)
}
