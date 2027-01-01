//! Hy4.1-flash (`hy_v4_flash`) on CUDA, from the NVFP4 safetensors release.
//! One lane serves the single stream and the batch: every call is a list of
//! per-slot row runs (a prompt chunk, a decode row each) through the 42
//! layers over the slots' pages (kv.rs).
//!
//! The model (Tencent's release; transformers' and vLLM's graphs are the
//! study references, paddock_models::hyv4flash reads the config): a residual
//! state of four streams that a sublayer reads and writes through gates of
//! the whole state; gated latent attention, on twelve layers over the groups
//! a pooled index picks and on thirty over the last 512 tokens; 512 experts
//! in a 1536-wide latent space beside one shared expert; and ahead of four
//! layers an Engram, 16 rows of a table hashed from the last tokens.
//!
//! It is sized for two cards, so tensor parallelism is in the graph from the
//! start: a rank holds its share of the heads and of every feed-forward's
//! inner width, each sublayer's output is summed once across the ranks before
//! its norm, and what is cached or decided for a token is whole on both.
//! Projections that read the same rows are stacked into one plane.

mod chunked;
mod draft;
mod engram;
mod forward;
mod generate;
mod kv;
mod load;
mod pictures;
mod prefix;

use cudarc::driver::CudaSlice;
use half::bf16;
use paddock_models::hyv4flash::HyV4FlashConfig;

use crate::gpu::{GpuExecutor, Hy4Read, Nvf4MoePlane, QuantTensor};
use crate::gpu_model::qwen4exp::{DensePlane, Nvf4MoeCal};

pub use forward::Kind;
pub use load::LoadOpts;

/// The pooled index of a sparse layer: its keys' pooling and norms.
pub(crate) struct Index {
    pub token_norm: CudaSlice<bf16>,
    pub value: CudaSlice<f32>,
    pub gate: CudaSlice<f32>,
    pub ape: CudaSlice<f32>,
    pub key_norm: CudaSlice<f32>,
}

pub(crate) struct Attn {
    /// off the sublayer's input: query latent | key / value latent and rotary
    /// key | output gate | (sparse) index token key | index head weights
    pub inp: DensePlane,
    pub q_norm: CudaSlice<bf16>,
    pub c_norm: CudaSlice<bf16>,
    /// off the normed query latent: queries | (sparse) index queries
    pub qb: DensePlane,
    /// `[heads][512][192]`, transposed: a query into the latent
    pub k: CudaSlice<bf16>,
    /// `[heads][256][512]`
    pub v: CudaSlice<bf16>,
    pub sink: CudaSlice<f32>,
    pub out: DensePlane,
    pub post: CudaSlice<bf16>,
    pub index: Option<Index>,
    pub heads: usize,
    /// its place among the layers of its kind (kv.rs)
    pub at: usize,
    /// the plane of `Scratch::sel` its picks go to
    pub sel: usize,
}

pub(crate) struct Moe {
    /// router | shared gate | shared up | latent down
    pub inp: DensePlane,
    pub bias: CudaSlice<f32>,
    pub gate: Nvf4MoePlane,
    pub up: Nvf4MoePlane,
    pub down: Nvf4MoePlane,
    pub cal: Nvf4MoeCal,
    /// off [the experts' sum | the shared expert's activations]
    pub out: DensePlane,
}

pub(crate) enum Ffn {
    /// gate | up, then down
    Dense(Box<(DensePlane, DensePlane)>),
    Moe(Box<Moe>),
}

/// An Engram layer's planes; its table stays on the host (engram.rs).
pub(crate) struct Engram {
    /// its place among the Engram layers
    pub at: usize,
    pub norm: CudaSlice<bf16>,
    /// value | a key a stream
    pub kv: DensePlane,
    /// a column's biases, norms and scales (slot 1197)
    pub cols: CudaSlice<f32>,
}

pub(crate) struct Layer {
    pub il: usize,
    pub engram: Option<Engram>,
    pub attn_in: Hy4Read,
    pub attn: Attn,
    pub ffn_in: Hy4Read,
    pub ffn: Ffn,
    pub ffn_post: CudaSlice<bf16>,
}

/// Working planes of a pass of up to `rows` rows (f32 unless named).
pub(crate) struct Scratch {
    pub rows: usize,
    // the pass's tables
    pub ids: CudaSlice<u32>,
    pub row_sp: CudaSlice<u32>,
    pub pos3: CudaSlice<u32>,
    pub run_of: CudaSlice<u32>,
    pub run_len: CudaSlice<u32>,
    /// every row's number
    pub every: CudaSlice<u32>,
    /// rows that see all of their groups / that pick among them, and the
    /// latter's slot and last complete group by pass row
    pub near: CudaSlice<u32>,
    pub far: CudaSlice<u32>,
    pub far_sp: CudaSlice<u32>,
    // the state (of a dealt walk's own rows, from the front) and a sublayer's
    // ends
    pub h: CudaSlice<f32>,
    pub gates: CudaSlice<f32>,
    /// a tick's turns: the parts of its rows' dots
    pub turn: CudaSlice<f32>,
    pub x: CudaSlice<bf16>,
    pub y: CudaSlice<f32>,
    /// a dealt walk's own rows of `y`, summed
    pub sums: Option<CudaSlice<f32>>,
    // the attention
    pub pa: CudaSlice<f32>,
    pub qc: CudaSlice<bf16>,
    pub pb: CudaSlice<f32>,
    pub q: CudaSlice<bf16>,
    pub lat: CudaSlice<bf16>,
    /// the last projection's input: attended values, or a feed-forward's
    /// activations
    pub mid: CudaSlice<bf16>,
    pub part: CudaSlice<f32>,
    /// index scores, grown on demand
    pub scores: Option<CudaSlice<f32>>,
    /// picked groups: a plane for each layer the drafter follows, one for the rest
    pub sel: CudaSlice<i32>,
    pub count: CudaSlice<u32>,
    // the experts
    pub eids: CudaSlice<u32>,
    pub ewts: CudaSlice<f32>,
    pub xq: CudaSlice<i8>,
    pub xs: CudaSlice<u8>,
    pub srow: CudaSlice<u32>,
    pub sslot: CudaSlice<u32>,
    pub bexp: CudaSlice<u32>,
    pub fq: CudaSlice<u8>,
    pub fs: CudaSlice<u8>,
    pub epart: CudaSlice<f32>,
    // the Engram: the pass rows it updates, their table rows and planes
    pub eg_at: CudaSlice<u32>,
    pub eg_raw: CudaSlice<bf16>,
    pub eg_in: CudaSlice<f32>,
    pub eg_in16: CudaSlice<bf16>,
    pub eg_kv: CudaSlice<f32>,
    // the head
    pub head_x: CudaSlice<bf16>,
    /// a rank's columns, where the vocabulary is split
    pub head_part: Option<CudaSlice<f32>>,
    pub logits: CudaSlice<f32>,
    pub picks: CudaSlice<u32>,
    pub d_par: CudaSlice<u32>,
    pub d_tpar: CudaSlice<u32>,
}

pub struct HyV4FlashGpu {
    pub(crate) exec: std::sync::Arc<GpuExecutor>,
    pub(crate) cfg: HyV4FlashConfig,
    pub(crate) embed: QuantTensor,
    pub(crate) layers: Vec<Layer>,
    pub(crate) exit: Hy4Read,
    /// this rank's rows of the vocabulary, and every rank's count
    pub(crate) head: DensePlane,
    pub(crate) head_widths: Vec<u32>,
    /// rotary frequencies of the sparse and of the window layers
    pub(crate) inv: [CudaSlice<f32>; 2],
    pub(crate) tables: engram::Tables,
    pub(crate) kv: kv::Kv,
    pub(crate) prefix: Option<prefix::Prefix>,
    pub(crate) draft: Option<draft::Drafter>,
    /// None = the model takes no pictures
    pub(crate) tower: Option<pictures::Tower>,
    /// prompts on their way in, oldest first
    pub(crate) queue: Vec<chunked::Queued>,
    pub(crate) scratch: Scratch,
    /// stops masked on device inside a reasoning block
    pub(crate) stop: crate::gpu::StopMaskLane,
    pub(crate) max_ctx: usize,
    pub(crate) weights_bytes: u64,
}
