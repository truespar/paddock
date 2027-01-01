//! Mistral 5 Nano (NemoChonk 95B-A7B Preview, `mistralai/NemoChonk-Nano-95B-
//! A7B-Preview`) on CUDA. One lane serves the single stream and the batch:
//! every call is a list of per-slot row runs (a prompt chunk, a decode row
//! each) through the 40 blocks over the slots' state (kv.rs).
//!
//! The model (Mistral's vLLM model and llama.cpp's `nemochonk` graph are the
//! study references; paddock_models::mistral5 checks the geometry): 72
//! sublayers as 40 blocks - 32 Gated DeltaProduct mixers and 8 sparse MQA
//! mixers with a lightning indexer, each followed by a latent MoE (28), a
//! dense clamped squared-ReLU FFN (4) or nothing (8) - over a 3-stream wide
//! residual (sigmoid read / write / retention gates per sublayer). Planes in
//! the checkpoint's classes: routed experts MXFP4 x MXFP8; the MQA, indexer
//! query, shared-expert, dense-FFN and MTP-input planes MXFP8 (folded at load
//! from bf16 + the power-of-two `qscale_weight`); everything else bf16.

mod forward;
mod generate;
mod kv;
mod load;
mod load_gguf;
mod mm;
mod mtp;
mod prefix;
mod spec;
mod vision;

pub(crate) use forward::pack_plans;

use cudarc::driver::CudaSlice;

use crate::gpu::{GpuExecutor, M5Gates};
use crate::gpu_model::qwen4exp::{DensePlane, DenseStage};

/// A sublayer's wide-residual read: the 3 read gates and the norm weight.
pub(crate) struct Read {
    pub logit: M5Gates,
    pub norm: CudaSlice<half::bf16>,
}

/// A sublayer's wide-residual write: write and retention gates.
pub(crate) struct Write {
    pub write: M5Gates,
    pub retention: M5Gates,
}

pub(crate) struct Gdp {
    /// q 3072 | k 9216 | v 4608 | output gate 1536 rows over the mixer read
    pub qkvz: DensePlane,
    /// beta 72 | decay 24 rows (landed f32, unrounded); None where they ride
    /// `qkvz` as its last 96 rows (a GGUF export's Q8_0 planes: one launch
    /// and one activation quantize fewer a layer)
    pub bd: Option<DensePlane>,
    /// q | k | v conv taps `[16896][4]`
    pub conv: CudaSlice<half::bf16>,
    /// per head A_log (the release), or A = -exp(A_log) (`a_direct`: a GGUF
    /// export's ssm_a)
    pub a: CudaSlice<f32>,
    pub a_direct: bool,
    pub dt_bias: CudaSlice<f32>,
    pub o_norm: CudaSlice<half::bf16>,
    pub wo: DensePlane,
    /// index into the state arrays (0..32)
    pub at: usize,
}

pub(crate) struct Mqa {
    /// q 4096 | k 256 | v 256 (MXFP8)
    pub qkv: DensePlane,
    pub wo: DensePlane,
    pub idx_wk: DensePlane,
    pub idx_k_norm: (CudaSlice<half::bf16>, CudaSlice<half::bf16>),
    pub idx_q_norm: (CudaSlice<half::bf16>, CudaSlice<half::bf16>),
    pub idx_wq: DensePlane,
    pub idx_wproj: DensePlane,
    /// index into the KV arrays (0..8)
    pub at: usize,
}

pub(crate) enum Mixer {
    Gdp(Box<Gdp>),
    Mqa(Box<Mqa>),
}

/// One layer's routed experts, the checkpoint's bytes stacked by expert.
pub(crate) struct Experts {
    pub w1: CudaSlice<u8>,
    pub s1: CudaSlice<u8>,
    pub w2: CudaSlice<u8>,
    pub s2: CudaSlice<u8>,
}

pub(crate) struct Moe {
    /// the trunk's shortcut read (the MTP head's MoE reads a plain norm)
    pub shortcut: Option<Read>,
    pub gate: DensePlane,
    pub bias: CudaSlice<f32>,
    pub down: DensePlane,
    pub up: DensePlane,
    pub routed_norm: CudaSlice<half::bf16>,
    /// the shared expert's w1 / w2 (every MoE of the release has one; kept
    /// optional so a checkpoint without fails loud only where it is read)
    pub shared: Option<(DensePlane, DensePlane)>,
    pub experts: Experts,
}

pub(crate) enum FfnKind {
    Dense(Box<(DensePlane, DensePlane)>),
    Moe(Box<Moe>),
}

pub(crate) struct Ffn {
    pub read: Read,
    pub write: Write,
    pub kind: FfnKind,
}

/// The MTP head (depth 3 at serving): `x = mtp_linear([rmsnorm(embed(t)) |
/// rmsnorm(h)])`, one MQA layer over a plain residual, the latent MoE (its
/// shortcut reading the pre-attention x), `mtp_norm`; the trunk's head
/// scores its rows. Its K / V rows are the KV store's MQA layer `mqa.at`.
pub(crate) struct Mtp {
    pub norm_e: CudaSlice<half::bf16>,
    pub norm_h: CudaSlice<half::bf16>,
    /// 6144 -> 3072 (MXFP8)
    pub linear: DensePlane,
    pub attn_norm: CudaSlice<half::bf16>,
    pub mqa: Mqa,
    pub ffn_norm: CudaSlice<half::bf16>,
    pub shortcut_norm: CudaSlice<half::bf16>,
    pub moe: Moe,
    pub out_norm: CudaSlice<half::bf16>,
    /// a GGUF export's Q8_0 head re-quantized to NVFP4 (e4m3 per 16) on the
    /// lm-head GEMVs: what its drafts are picked over, half the head's bytes
    /// (three reads a round). The release drafts from its bf16 head. Either
    /// way over the vocab prefix (`Spec::draft_vocab`); a draft only ever
    /// moves the acceptance, never an output.
    pub draft_nv4: Option<crate::gpu::Nvf4Plane>,
}

pub(crate) struct Block {
    pub read: Read,
    pub write: Write,
    pub mixer: Mixer,
    pub ffn: Option<Ffn>,
}

/// Per-pass working planes for up to `rows` rows (f32 unless named).
pub(crate) struct Scratch {
    pub rows: usize,
    pub ids: CudaSlice<u32>,
    pub row_sp: CudaSlice<u32>,
    pub run_of: CudaSlice<u32>,
    pub run_first: CudaSlice<u32>,
    pub run_len: CudaSlice<u32>,
    pub run_slot: CudaSlice<u32>,
    pub groups: CudaSlice<u32>,
    pub singles: CudaSlice<u32>,
    pub sparse: CudaSlice<u32>,
    /// the indexer's score groups and their score-row bases (a sparse block)
    pub sgroups: CudaSlice<u32>,
    pub gout: CudaSlice<u32>,
    pub head_rows: CudaSlice<u32>,
    pub streams: CudaSlice<half::bf16>,
    pub xn: CudaSlice<f32>,
    pub xs: CudaSlice<f32>,
    pub xf: CudaSlice<f32>,
    pub proj: CudaSlice<f32>,
    pub bd: CudaSlice<f32>,
    pub conv: CudaSlice<f32>,
    pub beta: CudaSlice<f32>,
    pub g: CudaSlice<f32>,
    pub o: CudaSlice<f32>,
    pub y: CudaSlice<f32>,
    pub upd: CudaSlice<f32>,
    pub upd2: CudaSlice<f32>,
    pub att: CudaSlice<f32>,
    pub ik: CudaSlice<f32>,
    pub ikn: CudaSlice<f32>,
    pub qn: CudaSlice<f32>,
    pub iq: CudaSlice<f32>,
    pub iw: CudaSlice<f32>,
    pub q8: CudaSlice<u8>,
    pub wq: CudaSlice<f32>,
    pub topk: CudaSlice<i32>,
    pub count: CudaSlice<u32>,
    /// the sparse MQA's split-form partials (`MQA_SPLIT_ROWS` rows)
    pub mqa_part: CudaSlice<f32>,
    /// indexer scores, grown on demand ([rows a block][keys])
    pub scores: Option<CudaSlice<f32>>,
    /// a bf16 plane's input rows narrowed for the prefill pair
    pub x16: CudaSlice<half::bf16>,
    /// the MXFP8 K-split MMA's partials (8 x out x rows, the widest trunk
    /// plane at 16 rows)
    pub ks_part: CudaSlice<f32>,
    /// a pass's picture rows: the pass rows they land on, and their features
    pub img_rows: CudaSlice<u32>,
    pub img_feats: CudaSlice<f32>,
    // MoE / FFN over the pass's rows
    pub logits: CudaSlice<f32>,
    pub eids: CudaSlice<u32>,
    pub ewts: CudaSlice<f32>,
    pub lat: CudaSlice<f32>,
    pub lat_out: CudaSlice<f32>,
    pub lat_n: CudaSlice<f32>,
    /// the latent's MXFP8 codes + scales (the w1 GEMM's input)
    pub lat8: CudaSlice<u8>,
    pub lat8s: CudaSlice<u8>,
    pub off: CudaSlice<u32>,
    pub list: CudaSlice<u32>,
    pub active: CudaSlice<u32>,
    pub n_active: CudaSlice<u32>,
    pub tiles: CudaSlice<u32>,
    pub n_tiles: CudaSlice<u32>,
    /// the routed activation's MXFP8 codes + scales, a row a pair
    pub hq: CudaSlice<u8>,
    pub hs: CudaSlice<u8>,
    /// the CUDA-core arms' f32 activation plane (allocated on first use)
    pub h: Option<CudaSlice<f32>>,
    pub ey: CudaSlice<f32>,
    pub ff: CudaSlice<f32>,
    /// the final read of the wanted rows, and their logits (HEAD_ROWS a GEMM)
    pub head_in: CudaSlice<f32>,
    pub head_out: CudaSlice<f32>,
    /// greedy / sampled picks of the wanted rows, HEAD_ROWS
    pub picks: CudaSlice<u32>,
    /// the draft picks' runner-ups and stats (log p(top1) first, 4 a row)
    pub alt: CudaSlice<u32>,
    pub stats: CudaSlice<f32>,
    /// the split pick's slice partials (slot 1154), HEAD_ROWS rows
    pub top2_part: CudaSlice<u32>,
    /// the device samplers' per-row plan words (4 a row) and truncation words
    pub d_par: CudaSlice<u32>,
    pub d_tpar: CudaSlice<u32>,
    /// per run: the verify stash base (u32::MAX = none)
    pub run_stash: CudaSlice<u32>,
    /// per run: the prefix capture (row << 12 | checkpoint, u32::MAX = none)
    pub run_cap: CudaSlice<u32>,
    // the MTP head's pass: its input hiddens, the 6144-wide input rows, x,
    // the residual and the normed output (the next depth's hidden)
    pub mh: CudaSlice<f32>,
    pub mx6: CudaSlice<f32>,
    pub mx: CudaSlice<f32>,
    pub mres: CudaSlice<f32>,
    pub mout: CudaSlice<f32>,
}

pub struct GpuMistral5 {
    pub(crate) exec: std::sync::Arc<GpuExecutor>,
    pub(crate) embed: CudaSlice<half::bf16>,
    pub(crate) head: DensePlane,
    pub(crate) readout: Read,
    pub(crate) blocks: Vec<Block>,
    pub(crate) stage: DenseStage,
    pub(crate) kv: kv::Kv,
    pub(crate) scratch: Scratch,
    pub(crate) max_ctx: usize,
    pub(crate) chunk: usize,
    pub(crate) weights_bytes: u64,
    /// The routed experts on the block-scale tensor cores (slots 1146-1149);
    /// off = the CUDA-core arms (`PADDOCK_M5_NO_TC`, a dev A/B switch).
    pub(crate) moe_tc: bool,
    /// The release's MTP head, when loaded (spec decoding's drafter).
    pub(crate) mtp: Option<Box<Mtp>>,
    /// Per-slot drafter + verify bookkeeping (spec.rs).
    pub(crate) spec: spec::Spec,
    /// The picture tower + projector, when the release and pack carry it.
    pub(crate) vision: Option<vision::Tower>,
    /// Picture rows the next pass writes over its `[IMG]` rows (mm.rs).
    pub(crate) overlay: Vec<mm::Overlay>,
    /// The prefix cache (prefix.rs), seated with the batch.
    pub(crate) prefix: Option<prefix::Prefix>,
    /// Projected picture rows by digest (mm.rs).
    pub(crate) pic_store: mm::PictureStore,
    /// The dense planes are a GGUF export's Q8_0 (the spec cost model and
    /// the draft vocabulary go by it).
    pub(crate) gguf: bool,
    /// Gates only: the three streams after every block of the next pass
    /// (`[rows][3][width]` bf16 a block), when on.
    pub trace: Option<Vec<Vec<half::bf16>>>,
}

impl GpuMistral5 {
    /// The spec round cost model of this lane's artifact class.
    pub(crate) fn round_cost(&self) -> &'static spec::RoundCost {
        if self.gguf {
            &spec::RoundCost::GGUF
        } else {
            &spec::RoundCost::RELEASE
        }
    }
}
