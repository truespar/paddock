//! Qwen3.8-Flash-Next forward graph - stage 3.
//!
//! Prompt-at-once (every token of the prompt in one pass per layer), which is
//! the shape the parity gate needs and the shape a chunked-prefill serving
//! lane grows from. What it is not yet: incremental decode off carried state,
//! CUDA-graph capture, continuous batching, or the QSA sparse walk - those are
//! the perf/serving rungs, each with its own gate.
//!
//! The gate this file answers to is `examples/q38fn_host_forward.rs`, the
//! host-exact forward that holds ARBITER parity (docs/qwen38-flash-next-
//! bringup.md stage 2). Every op here is either an existing pack lane
//! whose semantics were source-verified for this family, or one of the new
//! `q4x_*` slots - no formula is re-derived in this file.
//!
//! PLE residency: the 51.2 GB n-gram table is DEVICE-RESIDENT and the rows
//! are gathered by slot 532 (`load_ple_table` + `q4x_ple_gather`), with the
//! host mmap gather kept as the fallback for a card that cannot hold it
//! (`PADDOCK_Q4X_PLE_HOST=1` forces it for A/Bs).
//!
//! The host lane was the original design and it was wrong on measurement: a
//! token needs 16 rows of 160 B drawn uniformly from 320M rows, so every row
//! is a 4 KB page fault carrying 160 useful bytes, and the page cache only
//! helps once the whole 51.2 GB is resident. On the first serve ladder it
//! showed as prefill ticks of 891-48697 ms and a c8 TTFT p50 of 7858 ms. The
//! rival never made that trade: vLLM's `NgramEmbedding` holds the table in a
//! `VocabParallelEmbedding` (a device Parameter) and gathers it with an
//! index_select - `vllm/model_executor/models/longcat_flash_ngram.py`,
//! `embed_batched`. On device the same access is 2560 B/token of coalesced
//! HBM.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use cudarc::driver::sys::CUstreamCaptureMode;

use crate::gpu::{DeviceTensor, ExpertCache, GpuExecutor, KvDtype, QuantTensor, S8Land, S8Rows};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::prefix_cache::BLOCK_TOKENS;
use crate::gpu_model::st_load::bf16_bytes;
use paddock_models::ggml_type::GgmlType;
use paddock_models::mapped::{MapAccess, MappedGguf};
use paddock_models::qwen4exp::{Qwen4ExpBlock, Qwen4ExpConfig};
use paddock_models::safetensors::ShardedSafetensors;

use super::load::{
    dense_class_rounds, dense_class_served, dense_head, experts_take_q8_seat, f8g_elected,
    hc_weights, load_layer, load_ple_projections, load_ple_table,
};
use super::{DensePlane, DenseStage, Embed, ExpertSeats, HcW, KqSeat, MixerW, PleW, Qwen4ExpLayer};
use attn::{ChainSee, attn_pass};
pub(super) use attn_walk::attends_by_groups;
use bi_q::{attn_gate_out, bi_matmul, bi_preq, gdn_norm_out, qg_split};
use gdn_state::alloc_recur;
pub(super) use gdn_state::st_words;
use hc::{
    BiReads, Combined, Left, NextMix, combine, dump_inj, final_mix_pass, final_mix_rows,
    hc_mix_pass, hs, mix_sums, tick_chain,
};
use moe_kq::kq_moe_routed;
use moe_layer::{GateAt, moe_pass};
pub(super) use ple::ple_row_bytes;
use ple::{ple_device_table, warm_ple_table};
use ple_layer::ple_pass;

/// Attention KV element type: fp8-e4m3 (KV8) by default since 2026-10-04 -
/// half the KV bytes, and the pool class the tcgen05 decode arm (slot 431)
/// requires; ppl 2.01838 -> 2.02698 against f16, imax +12.3%. The runner's
/// `kv_cache_dtype` arrives as `PADDOCK_KV_CACHE_DTYPE` (this lane skips
/// serving.rs's apply_kv_dtype; the pick is process-global because every
/// pool and graph is sized from it) - before, the catalog's pin was a silent
/// no-op. `PADDOCK_Q38FN_KV8` (1 fp8, 0 f16) wins; the exact gates pin f16.
#[allow(non_snake_case)]
fn KV() -> KvDtype {
    use std::sync::OnceLock;
    static V: OnceLock<KvDtype> = OnceLock::new();
    *V.get_or_init(|| {
        match std::env::var("PADDOCK_Q38FN_KV8").as_deref() {
            Ok("1") => return KvDtype::Fp8E4m3,
            Ok("0") => return KvDtype::Fp16,
            _ => {}
        }
        match std::env::var("PADDOCK_KV_CACHE_DTYPE").as_deref() {
            Ok("f16") => KvDtype::Fp16,
            _ => KvDtype::Fp8E4m3,
        }
    })
}

/// NVFP4 KV (`kv_cache_dtype = "nvfp4"`, the format Qwen4 was trained
/// against - attn/kv_nvf4.cuh): the trunk's attention pools hold 144-byte
/// head rows (e2m1 codes + e4m3 scales per 16) instead of e4m3's 256, and
/// every trunk walk attends through QSA - below `QSA_DENSE_EXACT` visible
/// tokens the selection is every block, so that IS the dense answer, and the
/// dense kernels never see an NVFP4 pool. The MTP head's own planes keep
/// `KV()` (fp8 then): it drafts, the trunk verifies. Process-global like
/// `KV()`; needs 256-wide heads, the QSA ops and slots 1048-1049.
#[allow(non_snake_case)]
pub(crate) fn KV4() -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("PADDOCK_Q38FN_KV8").is_none()
            && std::env::var("PADDOCK_KV_CACHE_DTYPE").as_deref() == Ok("nvfp4")
    })
}

/// Bytes of one NVFP4 head row: 128 code bytes and 16 scales.
const KV4_ROW: usize = 144;

/// The most tokens a row can see and still select everything under QSA:
/// 512 complete blocks of 4 plus a tail of at most 3 - the dense walk is
/// exact up to here and only up to here (bring-up §3.5).
const QSA_DENSE_EXACT: usize = 512 * 4 + 3;

/// Depth of the per-slot ring of raw QSA indexer keys: a block's first keys
/// may come from earlier walks, and a verify chunk's rejected drafts must
/// never alias a committed position the next pool reads - so the ring holds
/// QSA_BLOCK + the deepest verify chunk, rounded up to whole blocks (the
/// shape vLLM sizes its ring by). 16 covers chunks up to 12 rows.
const QSA_RING: usize = 16;
use crate::gpu::qsa::{QSA_BLOCK, QsaRoute};

pub use qsa::QsaMode;
use qsa::qsa_mode_env;

/// PLE conv dilation - a k=4 kernel over a 9-token receptive ring.
pub(super) const PLE_DILATION: usize = 3;

/// Query-tile height of the prefill attention family (`PD_APF_TQ` in the
/// pack): the batched entry takes one (row0, slot) per tile.
const PD_APF_TQ: usize = 16;

/// Tiles a `PrefillRuns` wave needs: each run is tiled from its own first row,
/// so no tile has to serve two slots.
fn n_qtiles(runs: &[Run]) -> usize {
    runs.iter().map(|r| r.len.div_ceil(PD_APF_TQ)).sum()
}

/// M-RoPE sections: the checkpoint's `[11,11,10]` plus the zero extra axis, applied
/// INTERLEAVED (`imrope`, HF `mrope_interleaved`; llama.cpp uses ROPE_TYPE_IMROPE).
/// Text rotates the same either way (all axes equal); image rows do not.
const MROPE_SECTIONS: [u32; 4] = [11, 11, 10, 0];

/// A captured decode-step graph. The raw CUDA handles are only ever used from
/// the engine thread that owns the context and stream - the same
/// single-owner-thread contract every other family's `SendGraph` carries, and
/// what lets `Qwen4ExpGpu` satisfy `Generator: Send` for the serving seam.
pub struct Q4xSendGraph(pub crate::gpu::CapturedGraph);
// SAFETY: see above - single-owner-thread usage, never shared or moved across
// threads while a replay is in flight.
unsafe impl Send for Q4xSendGraph {}

impl std::ops::Deref for Q4xSendGraph {
    type Target = crate::gpu::CapturedGraph;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Where the host lane gathers PLE n-gram rows from: the safetensors shards
/// (e4m3 rows, `weight_scale`), or the GGUF's own table tensor (quantized
/// 32-wide blocks, decoded per row on the CPU).
pub enum PleSource {
    St(ShardedSafetensors),
    Gguf {
        map: Arc<MappedGguf>,
        name: String,
        ty: GgmlType,
        /// bytes per table row (`width` elements)
        row_bytes: usize,
    },
}

pub struct Qwen4ExpGpu {
    exec: Arc<GpuExecutor>,
    cfg: Qwen4ExpConfig,
    /// where the host-side PLE n-gram gather reads its rows
    /// Resident WEIGHT bytes, stamped once at load by `settled_mem_used()`
    /// before anything pool-sized allocates - the number `will-it-fit` prices
    /// this model with. It excludes what this family deliberately keeps off
    /// the device: the n-gram table (51B of the parameter count, read from the
    /// GGUF mmap) and any host-mapped experts, which is why the honest figure
    /// is far under the download size.
    weights_bytes: Option<u64>,
    st: Arc<PleSource>,
    /// per layer: the host lane's view of its PLE table (None on the device
    /// lane, and on layers without a table)
    ple_host: Vec<Option<Arc<ple::PleHostTable>>>,
    /// the host lane's raw rows as staged, and their device plane (slot 697)
    ple_stage: Vec<u8>,
    /// the next walk's host-lane rows, gathered while this walk runs
    /// (`ple_prefetch`)
    ple_pre: Option<ple::PlePrefetch>,
    ple_raw: CudaSlice<u8>,
    /// decode the staged rows on the host (`set_ple_host_decode`, a gate
    /// instrument; slot 697 serves)
    ple_host_decode: bool,
    layers: Vec<Qwen4ExpLayer>,
    embed: Embed,
    lm_head: DensePlane,
    final_mix: HcW,
    /// the context: KV, state and index caches hold this many positions a slot
    max_tokens: usize,
    /// the most rows one device walk carries - every per-row scratch plane's
    /// size (`load_walk_rows`: `super::walk_rows`, capped at the context's
    /// pages); longer walks split
    walk_rows: usize,
    sc: Scratch,
    /// per-layer GDN recurrent state `[v_heads][k_dim][v_dim]`, None on attn layers
    recur: Vec<Option<CudaSlice<f32>>>,
    /// where decode walks keep that state (forward/gdn_band.rs): a slot in it
    /// has `recur` and `gdn_win` as of its first decode walk, until it leaves
    band: Option<Box<gdn_band::GdnBand>>,
    /// per attention layer, the K and V pool planes `[pool blocks, 16,
    /// kv_dim]` (`pages` addresses them), None on GDN layers
    kv_k: Vec<Option<CudaSlice<u8>>>,
    kv_v: Vec<Option<CudaSlice<u8>>>,
    /// per attention layer, the QSA indexer's compressed key plane
    /// `[pool blocks, 4, 128]` bf16 on the same block ids - one normed,
    /// rotated key per 4-token block, written as each block completes
    /// (attn/qsa.cuh). None on GDN layers and on a pack without the indexer.
    idx_cache: Vec<Option<CudaSlice<half::bf16>>>,
    /// per attention layer, the raw indexer keys the next pool may still need
    /// `[slots, QSA_RING, 128]` f32 (a ring by position)
    idx_ring: Vec<Option<CudaSlice<f32>>>,
    /// the KV pool's bookkeeping, the slots' block tables and the device
    /// table every trunk attention launch reads (pages.rs)
    pages: super::pages::KvPages,
    /// per-GDN-layer conv window: the last `k-1` PRE-conv rows, oldest first
    /// (`conv_step`'s contract - it shifts the window itself)
    gdn_win: Vec<Option<CudaSlice<f32>>>,
    /// the PLE conv's window: the last `(k-1)*dilation` pre-conv rows of
    /// `norm_conv(gv)`, oldest first. `q4x_conv_dil_step` is stateless by
    /// design (graph-safe), so this side advances it.
    ple_win: Option<CudaSlice<f32>>,
    /// slot id of each ROW of the walk currently staged (len == rows). The
    /// single-sequence lane leaves this `[0]`.
    cur_slots: Vec<usize>,
    /// the run table the CURRENT walk carries; empty outside `PrefillRuns`
    cur_runs: Vec<Run>,
    /// A MIXED walk (forward/chunked.rs): the first `walk_lead` rows of a
    /// `PrefillRuns` walk are decode rows - one token each for distinct
    /// slots at their own positions, the first `walk_lead` entries of
    /// `cur_runs` as length-1 runs. Their three carried-state ops and their
    /// attention take the batched DECODE entries (one launch for all of
    /// them, the decode tick's class) and the prompt runs behind them keep
    /// the per-run arms; everything row-parallel runs once over all rows.
    /// 0 outside a mixed tick.
    walk_lead: usize,
    /// The walk in flight ends inside its prompts: nobody reads a row's logits
    walk_mid: bool,
    /// QSA sparse attention serves the next walk - set by each walk's caller
    /// from its rows' positions (`qsa_for`), read by `device_walk`
    walk_qsa: bool,
    /// the pack carries the QSA selection and attention, and the lane keeps
    /// the index caches they read
    qsa_ready: bool,
    /// which attention the walks take (`QsaMode::Auto` serves)
    qsa_mode: QsaMode,
    /// the routed experts sit on the NVFP4 seat, on a GB10: what was measured
    /// on that lane is elected on it alone. Measured on GB10 only; other
    /// boards keep the Q8_0 lane's elections until measured.
    nvf4_lane: bool,
    /// how many independent sequences this instance carries. 1 is the
    /// single-sequence lane every gate is stamped against; > 1 sizes every
    /// carried-state buffer per slot and unlocks `decode_step_batch`.
    slots: usize,
    /// next position to write, per SLOT - the cursor prefill leaves behind and
    /// decode advances. 0 means "no sequence started" in that slot.
    pos: Vec<usize>,
    /// each slot's token stream with the 2-token EOS priming already on the
    /// front, carried so a decode step can hash its n-gram window.
    stream: Vec<Vec<i64>>,
    /// The vision tower, and each slot's picture-prompt plan (rope rows and
    /// decode delta; forward/multimodal.rs) - `mm_pending` carries one into
    /// `prefill_from`, `walk_splice` a walk's picture rows.
    vision: Option<crate::gpu_model::qwen35::vision::VisionModel>,
    mm: Vec<Option<Arc<multimodal::MmPlan>>>,
    mm_pending: Option<Arc<multimodal::MmPlan>>,
    walk_splice: Vec<multimodal::Splice>,
    /// encoded pictures a later request may send again
    pictures: crate::gpu_model::picture_store::PictureStore<
        crate::gpu_model::qwen35::pictures::PictureEmbd,
    >,
    /// sorted-expert scratch for a trunk whose experts are all Q8_0 (a Q8_0
    /// GGUF): prefill walks route through it (`q8_moe_routed`)
    trunk_wide: Option<Q8Wide>,
    /// The captured decode tick. Every per-token INPUT (token id, positions,
    /// the PLE n-gram rows) is staged into address-stable buffers before the
    /// replay, and every kernel in the tick reads its position from the device
    /// - so one capture is valid at every position, exactly as in the qwen3.5
    ///   lane. `None` until the first decode step builds it, or forever under
    ///   `PADDOCK_Q38FN_NO_GRAPH`.
    ///
    /// Indexed by attention mode (0 dense, 1 QSA): a walk's kernels differ by
    /// mode, so each captures its own graph.
    decode_graph: [Option<Q4xSendGraph>; 2],
    /// one captured batched tick per WIDTH. Valid only for the dense slot set
    /// `0..n`: the PLE window advance bakes per-slot copy offsets into the
    /// graph, so a different slot set must not replay it.
    batch_graphs: Vec<[Option<Q4xSendGraph>; 2]>,
    /// staging the 8-bit classes need on their batch > 1 arm
    stage: DenseStage,
    /// Whether decode ticks may be captured at all. Defaults to the env gate;
    /// `set_graph_capture` lets one process A/B the two paths, which is how
    /// the capture gate proves the graph and the eager walk agree.
    graph_capture: bool,
    /// The prefix cache (prefix.rs): `None` when the model has nothing to
    /// cache or the engine-wide switch is off.
    prefix: Option<super::prefix::PrefixCache>,
    /// The walk in flight CONTINUES a sequence: rows at positions
    /// `walk_row0..` of a slot whose carried state was restored. The two
    /// causal convs re-stage their windows in front of the span's first rows
    /// (`resume_gdn_conv` / `resume_ple_conv`); 0 = a fresh sequence.
    walk_row0: usize,
    /// in-walk prefix-cache checkpoints for the span `device_walk` runs next:
    /// (row within the span, staging blob), ascending - the GDN and PLE
    /// passes write each one's carried state as it stands at that row into
    /// the prefix cache's staging blob
    walk_cuts: Vec<(usize, u32)>,
    /// the reserved checkpoint index each staging blob of the walk just run
    /// commits into (`commit_walk_cuts`), blob order
    walk_ckpts: Vec<u32>,
    /// Stage F, the reply checkpoint (`reply_snapshot`): per slot the cut
    /// and pool index of its live in-reply checkpoint, and whether the
    /// slot's reply is tracked at all (a prompt admitted through the cache,
    /// long enough to be worth a checkpoint).
    reply_ckpt: Vec<Option<(usize, u32)>>,
    /// The reply checkpoint held at the reply's first tool call
    /// (`reply_pin`); the rolling one moves on past the call.
    reply_pinned: Vec<Option<(usize, u32)>>,
    reply_track: Vec<bool>,
    /// The MTP drafter (forward/mtp.rs), once a head GGUF is attached.
    mtp: Option<Box<mtp::Mtp>>,
    /// The verify round's planes (forward/spec.rs), built at its first round.
    verify: Option<Box<spec::Verify>>,
    /// the host-sampled verify round between its walk and its commit
    /// (`verify_open` / `verify_close`)
    spec_open: Option<Vec<Run>>,
    /// the reasoning stop mask's lane (forward/sample.rs)
    stop: crate::gpu::StopMaskLane,
    /// Prompts queued for chunked prefill (forward/chunked.rs), FIFO.
    chunked: Vec<chunked::ChunkedPrefill>,
    /// The decode lane (forward/lane.rs, `lane_on`): its stream
    /// and walk planes - this lane's while `with_lane` has them swapped in.
    lane: Option<Box<lane::DecodeLane>>,
    /// `with_lane` has swapped the lanes
    lane_swapped: bool,
    /// the prompt span launched beside the decode lane, until its finish
    flight: Option<lane::SpanFlight>,
    /// a span launch is under way: its first device walk fences the decode
    /// lane behind everything the main lane queued before it
    /// (`lane_fence`)
    lane_fence_due: bool,
    /// what a span finished ahead of its `span_finish` (`settle_flight`)
    flight_settled: Vec<(usize, crate::generator::FinishSample, usize)>,
    /// why a span did not land ahead of its `span_finish`
    flight_lost: Option<GpuModelError>,
    /// Canonical RS (PADDOCK_SPEC_RS): this round's per-slot chain draws, put
    /// here by the service immediately before it arms the chain. The backend
    /// has no sampler access, so the inverse temperature and the per-step draft
    /// uniforms have to arrive from the slot's own seed stream or the draw is
    /// not the one the request asked for. Cleared as the chain consumes it.
    spec_rs_draws: Option<Vec<crate::generator::SpecRsDraw>>,
}

/// Every device buffer the walk touches, allocated once at `max_tokens`.
/// Address-stable by construction - the graph-capture rung depends on it.
/// Split factor for the batch-1 split-K matvec arm (slot 519).
///
/// DEFAULT off, and that is a measured verdict, not caution. The two planes it
/// targets - the GDN alpha||beta plane (96 blocks) and the MoE router (513) -
/// look starved per-kernel, but both sit on a FORKED branch or opposite one,
/// so the stream forks already hide them: swept split 4/8/16 against off and
/// the wall does not move (121.4 tok/s at off and at 8, 118.8 at 4 and 16).
/// Once concurrency is matched, per-kernel starvation stops predicting wall
/// time for anything that is not on the critical path. The arm is kept because
/// it is correct and deterministic and a future batched lane may want it.
const SK_SPLIT: u32 = 0;

fn sk_split() -> u32 {
    use std::sync::OnceLock;
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("PADDOCK_Q38FN_SK").ok().as_deref() {
        None => SK_SPLIT,
        Some("off") | Some("0") => 0,
        Some(v) => v.parse().unwrap_or(SK_SPLIT),
    })
}

/// The planes of a prompt walk whose blocks run over halves, in f16 from one
/// mix to the next, for walks of up to `t` rows.
struct Halves {
    /// `[t, hidden]` a block's input
    bi: CudaSlice<half::f16>,
    /// `[t, hidden]` ...and its output
    out: CudaSlice<half::f16>,
    /// `[t, z rows]` a GDN layer's output gate, then the rows it gated; or an
    /// attention layer's gated heads
    zg: CudaSlice<half::f16>,
    /// what the dense planes read where they do so in eight bits
    /// ([`super::walks_in_s8`])
    codes: Option<Codes>,
}

/// Rows of [`Halves`] in s8.
struct Codes {
    /// `[t, hidden]` a block's input
    bi: S8Rows,
    /// `[t, its inputs]` what the output projection of a GDN or an attention
    /// layer reads
    wide: S8Rows,
}

impl Halves {
    fn new(e: &GpuExecutor, c: &Qwen4ExpConfig, t: usize) -> Result<Self, GpuModelError> {
        let codes = if super::walks_in_s8(e, c) {
            Some(Codes {
                bi: e.s8_rows(t, c.hidden)?,
                wide: e.s8_rows(t, c.gdn_z_rows().max(c.attn_o_in()))?,
            })
        } else {
            None
        };
        Ok(Self {
            bi: e.alloc_f16(t * c.hidden)?,
            out: e.alloc_f16(t * c.hidden)?,
            zg: e.alloc_f16(t * c.gdn_z_rows())?,
            codes,
        })
    }
}

struct Scratch {
    d_tok: CudaSlice<u32>,
    d_pos: CudaSlice<u32>,
    d_mrope: CudaSlice<u32>,
    d_slots: CudaSlice<u32>,
    /// QSA indexer planes (`qsa_index`): the fused q|k projection
    /// `[t, (idx_heads+idx_kv_heads)*idx_head_dim]`, the normed+rotated query
    /// `[t, idx_heads*idx_head_dim]`, the pooled keys staged for their rotary
    /// `[t, idx_head_dim]` and those keys' block positions `[4, t]`
    d_idx_qk: CudaSlice<f32>,
    d_idx_q: CudaSlice<f32>,
    d_idx_stage: CudaSlice<f32>,
    d_idx_spos: CudaSlice<u32>,
    /// the block-start positions the rotation reads, host-staged per walk
    d_idx_bpos: CudaSlice<u32>,
    /// QSA selection + attention planes (`qsa_attend`): block scores for a
    /// batch of `qsa_rb` rows `[qsa_rb, cap]`, each row's selected blocks
    /// `[t, k]` and count `[t]`, and the split partials `[t, heads, hd]` /
    /// `[t, heads, 2]` (rows x splits never exceed t)
    d_qsa_scores: CudaSlice<f32>,
    /// each score row's group maxima, [qsa_rb, ceil(qsa_cap / 16)] (the
    /// one-read selection; 1 element without it)
    d_qsa_gmax: CudaSlice<u32>,
    d_qsa_sel: CudaSlice<u32>,
    d_qsa_cnt: CudaSlice<u32>,
    d_qsa_po: CudaSlice<f32>,
    d_qsa_pml: CudaSlice<f32>,
    /// What a decode walk's attention works in where it goes by rows
    /// (`qsa_row`)
    qsa_room: Option<CudaSlice<u8>>,
    qsa_rb: usize,
    d_x: CudaSlice<f32>,
    d_h: CudaSlice<f32>,
    /// the same state in f16, a prompt walk's (`h16`; hc.rs) - None where
    /// the pack lacks the f16 hc passes
    d_h16: Option<CudaSlice<half::f16>>,
    /// the walk under way keeps its hc state in `d_h16`
    h16: bool,
    d_xn: CudaSlice<f32>,
    /// What a prompt walk's mixes work in where each runs in one launch over
    /// the f16 state ([`walk_chain`]); `None` off the device's election and on
    /// the GGUF lanes
    hc_room: Option<crate::gpu::F16HcRoom>,
    /// What the blocks of such a walk take and leave; `None` as `hc_room` is
    halves: Option<Halves>,
    /// the block's output the next combine reads is in `halves`, not `d_mix`
    out_h16: bool,
    /// What the launches of a decode walk's mixes meet in ([`tick_chain`]);
    /// `None` where no walk runs them so: in a class without images, off the
    /// device's election, on the GGUF lanes, and under a dump, which reads a
    /// plane between two of a mix's passes
    hc_words: Option<crate::gpu::Nvf4HcWords>,
    d_m: CudaSlice<f32>,
    d_gate: CudaSlice<f32>,
    d_bi: CudaSlice<f32>,
    d_inj: CudaSlice<f32>,
    d_mix: CudaSlice<f32>,
    // GDN
    d_qkv: CudaSlice<f32>,
    d_zg: CudaSlice<f32>,
    d_ab: CudaSlice<f32>,
    d_g: CudaSlice<f32>,
    d_beta: CudaSlice<f32>,
    d_conv: CudaSlice<f32>,
    d_dq: CudaSlice<f32>,
    d_dk: CudaSlice<f32>,
    d_dv: CudaSlice<f32>,
    d_dattn: CudaSlice<f32>,
    d_core: CudaSlice<f32>,
    // attention
    d_qg: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_agate: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_qn: CudaSlice<f32>,
    d_kn: CudaSlice<f32>,
    d_attn: CudaSlice<f32>,
    d_sinks: CudaSlice<f32>,
    // MoE
    d_logits: CudaSlice<f32>,
    /// pre-norm scalars for the slot-541 walk: [t, hv, 2] f32
    d_dnrn: CudaSlice<f32>,
    d_moe_part: CudaSlice<f32>,
    /// slot-544 warmup's dummy output (kept alive; also marks warmup done)
    #[allow(dead_code)]
    d_lowm_warm: CudaSlice<f32>,
    /// The low-M cluster warm-up was refused on this card (sm_120 consumer
    /// Blackwell answers cudaErrorNotSupported): the lane stays off, whatever
    /// the opt-in says - a refused warm-up used to only print and leave the
    /// decode gate to elect the lane anyway.
    lowm_refused: bool,
    /// split-KV fmha partials (slot 545): [rows<=64][n_heads][S<=16][hd+2],
    /// caller-owned and address-stable (graph capture)
    d_fmha_part: CudaSlice<f32>,
    d_zero_bias: CudaSlice<f32>,
    /// split-K matvec scratch (slot 519), caller-owned and address-stable so
    /// nothing allocates inside the captured decode tick
    d_skp: CudaSlice<f32>,
    d_skc: CudaSlice<u32>,
    d_idx: CudaSlice<u32>,
    /// the grouped gate|up's routing columns (slot 1177): 1 + rows * k
    /// u32 pairs, address-stable for graph capture
    d_gu_cols: CudaSlice<u32>,
    /// the routing front's tickets (slot 1179): this scratch's stream's
    /// alone - a forked lane holds its own scratch, so its own tickets
    d_route_tk: CudaSlice<u32>,
    d_topw: CudaSlice<f32>,
    d_act: CudaSlice<f32>,
    /// GGUF expert seats: the int8 block input + per-32 scales, the per-16
    /// sums (Q4/Q5 min term, sized for the wider of the two stages), and the
    /// quantized swiglu output the down stage reads
    d_xq: CudaSlice<i8>,
    d_xs: CudaSlice<f32>,
    d_ssums: CudaSlice<f32>,
    d_fq: CudaSlice<i8>,
    d_fs: CudaSlice<f32>,
    /// expert-grouped prefill MoE (slot 586): the moe_align CSR over the
    /// walk's routed pairs. Sized for the SMALLEST group (8) because that is
    /// the one that pads the most blocks; a wider group needs fewer.
    d_msrow: CudaSlice<u32>,
    d_msslot: CudaSlice<u32>,
    d_mbexp: CudaSlice<u32>,
    /// per-(pair, column) partials for the grouped down (slot 589), one COLUMN
    /// CHUNK wide - a full [pairs, hidden] plane would be 419 MB at a 4096-row
    /// wave, and the fold consumes a chunk at a time anyway
    d_dpart: CudaSlice<f32>,
    // the tensor-core gate/up's moe_align (bm = 32) CSR and its fused-quantize
    // output in that SORTED layout: [blocks][32][moe_ff] int8 + per-32 scales
    /// NVFP4 activation pair for the W4A4 routed arm (slot 631): packed e2m1
    /// over an i8 plane plus its per-16 e4m3 scales. Only the PREFILL arm
    /// stages these - the decode GEMV eats f32 straight.
    d_xq4: CudaSlice<i8>,
    d_xs4: CudaSlice<u8>,
    /// They hold the block input already: the mix in front of the experts
    /// landed them ([`BiReads`]). Set by that launch, taken by the experts.
    xq4_ready: bool,
    /// What the experts of a walk over halves work in (moe_walk.rs); `None` as
    /// `hc_room` is, and where the pack does not take them
    moe_walk: Option<crate::gpu::MoeWalkRoom>,
    /// ...and what its attention layers do (attn_walk.rs)
    attn_walk: Option<crate::gpu::QsaWalk>,
    /// the W4A4 pair's intermediate: SwiGLU output requantized to nvf4,
    /// sorted-position indexed, which is nvf4_moe_down_bs's direct B input
    d_nfq: CudaSlice<u8>,
    d_nfs: CudaSlice<u8>,
    /// Per-(token, slot) f32 partials for the W4A4 down half. Its OWN plane,
    /// not `d_moe_part`: that one is a decode-band buffer (64 rows x the
    /// z-split's halved slots, ~3 MB) and `nvf4_moe_down_bs` lands
    /// n * (k+1) * hidden floats, so a 128-token prefill overran it 4x and
    /// took the serve down with CUDA_ERROR_ILLEGAL_ADDRESS.
    ///
    /// Sized to a whole walk (up to `NVF4_BS_MAX_ROWS`), 461 MB at 4096 rows
    /// out of the headroom the KV pool sizes from: the pair then reads every
    /// expert once per walk. A walk wider than the plane runs the pair in
    /// token sub-waves of its width (the `_at` twins of the four wrappers read
    /// one token range and land its partials here), and the dispatch reads the
    /// wave width off this length.
    d_nvf4_part: CudaSlice<f32>,
    /// What a decode walk's experts work in as one launch
    /// ([`GpuExecutor::moe_band`]), where they run so
    moe_band: Option<crate::gpu::MoeBandRoom>,
    d_srow32: CudaSlice<u32>,
    d_sslot32: CudaSlice<u32>,
    d_bexp32: CudaSlice<u32>,
    d_sfq: CudaSlice<i8>,
    d_sfs: CudaSlice<f32>,
    /// Per-expert (first, end) sorted positions the expert-major tensor-core
    /// down (slot 603) derives from the bm = 32 layout: 2 x n_expert.
    d_emap: CudaSlice<u32>,
    /// One [norm_w (hc * hidden) | 1/rms (max_tokens * hc)] plane per
    /// hyper-connection mix (attention mix of layer l at 2l, MLP mix at 2l +
    /// 1): the norm prefix is copied once at load, and a combine that stores
    /// no normalized state (slot 606) writes the 1/rms tail its next mix's
    /// rebuild consumers read (slots 607 / 608). Empty without those slots.
    d_hcaux: Vec<CudaSlice<f32>>,
    /// Slot 609's (row, stream, output) inject partials, [max_tokens][hc][hc].
    d_injp: CudaSlice<f32>,
    /// the next hyper-connection down's mmq rows, emitted by the quantizing
    /// combine (slot 602) as one group padded to 128 rows, for walks up to
    /// `HC_PREQ_MAX_ROWS` (a stub without the slot)
    d_hcq: CudaSlice<u8>,
    /// device-sampling scratch (slots 4-wide each): the packed per-row plan,
    /// the truncation params, and the sampled ids. Caller-owned and
    /// address-stable like everything else the decode graph can see.
    d_par: CudaSlice<u32>,
    d_tpar: CudaSlice<u32>,
    d_ids: CudaSlice<u32>,
    d_shg: CudaSlice<f32>,
    d_shu: CudaSlice<f32>,
    d_shd: CudaSlice<f32>,
    d_shgate: CudaSlice<f32>,
    // PLE
    d_emb: CudaSlice<f32>,
    /// run table for a `PrefillRuns` walk: [runs] row offset / row count /
    /// slot, device-side because the batched recurrence reads them per block
    d_run_off: CudaSlice<u32>,
    d_run_len: CudaSlice<u32>,
    d_run_slot: CudaSlice<u32>,
    /// per run: 1 where it continues a sequence (slot 1077 reads its window);
    /// and its in-walk cuts, [runs][3] local rows / staging blobs (slot 1078)
    d_run_cont: CudaSlice<u32>,
    d_run_cut_row: CudaSlice<u32>,
    d_run_cut_blob: CudaSlice<u32>,
    /// the same runs as a prefix table, [runs + 1] row offsets: the run table
    /// the tensor-core prefill's batched-runs arm reads (`pf_runs_register`)
    d_run_offs: CudaSlice<u32>,
    /// per-q-tile (row0, slot) for the batched prefill attention - the
    /// single-slot twin reads `slots[0]` for every row, so a wave needs the
    /// per-tile entry
    d_tile_row0: CudaSlice<u32>,
    d_tile_slot: CudaSlice<u32>,
    /// [max_tokens, ple_heads] global n-gram row ids for the device gather
    /// (slot 532). 64 B per row against the 10 KB/row f32 plane the host
    /// gather used to push across PCIe every tick.
    d_ple_ids: CudaSlice<u32>,
    d_pkey: CudaSlice<f32>,
    d_pval: CudaSlice<f32>,
    /// resumed-conv staging: `[window ; first rows]` in, the conv of it out
    /// (GDN: 2(k-1) x qkv rows; PLE: 2 x ring rows x hc width)
    d_gdn_ext_in: CudaSlice<f32>,
    d_gdn_ext_out: CudaSlice<f32>,
    d_ple_ext_in: CudaSlice<f32>,
    d_ple_ext_out: CudaSlice<f32>,
    d_pkn: CudaSlice<f32>,
    d_pqn: CudaSlice<f32>,
    d_pgv: CudaSlice<f32>,
    d_pconv: CudaSlice<f32>,
    // head
    d_fin: CudaSlice<f32>,
    d_out: CudaSlice<f32>,
    /// a mixed tick's decode logits, parked while its prompt walk takes
    /// `d_out` (chunked.rs) - one row per slot, like `d_out`
    d_band: CudaSlice<f32>,
}

impl Qwen4ExpGpu {
    /// Load the whole text model. `max_tokens` sizes every scratch plane and
    /// the KV caches - a longer prompt is a loud refusal, never a silent
    /// truncation.
    pub fn load(
        exec: &Arc<GpuExecutor>,
        dir: &std::path::Path,
        max_tokens: usize,
    ) -> Result<Self, GpuModelError> {
        Self::load_with_slots(exec, dir, max_tokens, 1)
    }

    /// Load sized for `slots` concurrent sequences. Every carried-state buffer
    /// (GDN recurrence, both conv windows, the KV cache) is allocated per slot;
    /// the GDN recurrence dominates at
    /// `v_heads * k_dim * v_dim * 4 B` per layer. `slots == 1` is byte-for-byte
    /// the single-sequence lane.
    pub fn load_with_slots(
        exec: &Arc<GpuExecutor>,
        dir: &std::path::Path,
        max_tokens: usize,
        slots: usize,
    ) -> Result<Self, GpuModelError> {
        if slots == 0 {
            return Err(GpuModelError::Unsupported("slots must be >= 1".into()));
        }
        if !exec.has_delta_gate_ab() {
            return Err(GpuModelError::Unsupported(
                "pack has no delta_gate_ab - the folded GDN a||b plane needs it".into(),
            ));
        }
        if !exec.has_qwen4exp_ops() {
            return Err(GpuModelError::Unsupported(
                "kernel pack has no qwen4exp family (slots 506-516) - rebuild packs/cuda".into(),
            ));
        }
        if !exec.has_q4x_conv_dil_step_ring() {
            // the PLE window is a position-indexed ring end to end (prefill
            // seed and decode step agree on `q % wrows`); there is no second
            // convention to fall back to
            return Err(GpuModelError::Unsupported(
                "kernel pack has no q4x_conv_dil_step_ring (slot 533) - rebuild packs/cuda".into(),
            ));
        }
        let cfg = Qwen4ExpConfig::read(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("qwen4exp config: {e}")))?;
        dense_class_served(exec, &cfg)?;
        let st = ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("qwen4exp shards: {e}")))?;
        dense_class_rounds(&st, &cfg)?;

        let h = cfg.hidden;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for li in 0..cfg.n_layer {
            let mut layer = load_layer(exec, &st, &cfg, li)?;
            if cfg.ple_layers.contains(&li) {
                layer.ple = Some(load_ple_projections(exec, &st, &cfg, li)?);
            }
            layers.push(layer);
        }

        // The 51.2 GB n-gram table goes to the device unless it will not fit
        // (or the host lane is forced). The host mmap gather it replaces is a
        // uniform random read at 160 useful bytes per 4 KB page over a 51.2 GB
        // file: it put prefill ticks of 891-48697 ms and a c8 TTFT p50 of
        // 7858 ms on the serve ladder. vLLM has always kept this table
        // device-resident (`NgramEmbedding.oe_embedder`, a
        // `VocabParallelEmbedding`).
        //
        // After the layer loop, deliberately. `ple_device_table` prices the
        // table against memory free at the moment it runs, which is only a
        // sound test if the table is the last big claim - and inside the loop
        // it is not: `ple_layer_ids` puts it at decoder layer 1 of 48, so the
        // check saw a nearly empty device, took the table, and the remaining
        // 46 layers then ran the box out of memory. On a unified-memory board
        // that is not a CUDA OOM the loader can catch and fall back from - it
        // is the kernel's OOM killer taking the process, with nothing in the
        // log but the "resident on device" line it had just printed
        // (measured 2026-09-19: NVIDIA's official NVFP4 checkpoint, 132.7 GB
        // over 10 shards, killed at layer ~1 of 48 on a 121 GiB GB10).
        // Loading it last makes the comment above true on every board and
        // costs nothing: the projections are already seated, and the table is
        // a single contiguous claim either way.
        for li in cfg.ple_layers.clone() {
            let Some(ple) = layers.get_mut(li).and_then(|l| l.ple.as_mut()) else {
                continue;
            };
            if ple_device_table(exec, &cfg) {
                match load_ple_table(exec, &st, &cfg, li, ple) {
                    Ok(()) => {
                        tracing::info!(
                            "qwen4exp: PLE n-gram table resident on device ({} rows)",
                            ple.table_rows
                        );
                        eprintln!("[q4x-ple] device table: {} rows", ple.table_rows);
                    }
                    // Never silent: the host lane is the same answer at
                    // ~100x the prefill cost, and the bench that measures
                    // it looks identical from the outside
                    Err(e) => {
                        tracing::warn!("qwen4exp: PLE table stays on the host: {e}");
                        eprintln!("[q4x-ple] HOST lane (device table refused): {e}");
                        warm_ple_table(&st, &cfg, li);
                    }
                }
            } else {
                // Host lane by election, not by failure - fault the table in
                // now rather than one disk seek at a time on the critical path
                warm_ple_table(&st, &cfg, li);
            }
        }

        let embed = Embed::Bf16(bf16_plane(
            exec,
            &st,
            "model.language_model.embed_tokens.weight",
            cfg.vocab,
            h,
        )?);
        let lm_head = dense_head(exec, &st, "lm_head.weight", cfg.vocab, h)?;
        let final_mix = hc_weights(
            exec,
            &st,
            &cfg,
            "model.language_model.hyper_connection_mixer",
            false,
        )?;
        Self::from_parts(
            exec,
            cfg,
            PleSource::St(st),
            layers,
            embed,
            lm_head,
            final_mix,
            max_tokens,
            slots,
        )
    }

    /// The same model off a llama.cpp `qwen4exp` GGUF (see `load_gguf.rs`):
    /// dense planes on the k-quant streams, experts as k-quant / i-quant
    /// seats (host-mapped under `[moe_offload]` - call `enable_moe_cache`
    /// after the KV plan to seat the slot cache), the PLE table gathered
    /// from the mmap. `path` is the first shard of a split family or the
    /// single file.
    pub fn load_gguf_with_slots(
        exec: &Arc<GpuExecutor>,
        path: &std::path::Path,
        max_tokens: usize,
        slots: usize,
    ) -> Result<Self, GpuModelError> {
        if slots == 0 {
            return Err(GpuModelError::Unsupported("slots must be >= 1".into()));
        }
        if !exec.has_delta_gate_ab() {
            return Err(GpuModelError::Unsupported(
                "pack has no delta_gate_ab - the folded GDN a||b plane needs it".into(),
            ));
        }
        if !exec.has_qwen4exp_ops() {
            return Err(GpuModelError::Unsupported(
                "kernel pack has no qwen4exp family (slots 506-516) - rebuild packs/cuda".into(),
            ));
        }
        if !exec.has_q4x_conv_dil_step_ring() {
            return Err(GpuModelError::Unsupported(
                "kernel pack has no q4x_conv_dil_step_ring (slot 533) - rebuild packs/cuda".into(),
            ));
        }
        let map = Arc::new(
            MappedGguf::open(path)
                .map_err(|e| GpuModelError::Unsupported(format!("qwen4exp gguf: {e}")))?,
        );
        let cfg = Qwen4ExpConfig::from_gguf(map.gguf(), |name| {
            map.tensor_info(name)
                .map(|t| t.dims.iter().map(|&d| d as usize).collect())
        })
        .map_err(|e| GpuModelError::Unsupported(format!("qwen4exp gguf config: {e}")))?;
        let hash = Qwen4ExpConfig::ple_hash_from_gguf(map.gguf())
            .map_err(|e| GpuModelError::Unsupported(format!("qwen4exp gguf ple: {e}")))?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for li in 0..cfg.n_layer {
            tracing::debug!("qwen4exp gguf: layer {li} ({:?})", cfg.blocks[li]);
            let mut layer = super::load_gguf::load_layer(exec, &map, &cfg, li)?;
            if cfg.ple_layers.contains(&li) {
                layer.ple = Some(super::load_gguf::load_ple(exec, &map, &cfg, li, &hash)?);
                tracing::info!("qwen4exp: PLE n-gram table stays in the GGUF mmap (host lane)");
            }
            layers.push(layer);
        }
        let embed = super::load_gguf::load_embed(exec, &map, &cfg)?;
        let lm_head = super::load_gguf::load_head(exec, &map, &cfg)?;
        let final_mix = super::load_gguf::hc_weights(exec, &map, &cfg, "output_hc", false)?;
        let src = {
            let name = super::load_gguf::PLE_TABLE.to_owned();
            let (info, _) = map
                .tensor_bytes(&name)
                .map_err(|e| GpuModelError::Unsupported(format!("{name}: {e}")))?;
            let width = cfg.ple_embed / cfg.ple_heads();
            let row_bytes = ple_row_bytes(info.ggml_type, width).ok_or_else(|| {
                GpuModelError::Unsupported(format!("{name}: type {:?}", info.ggml_type))
            })?;
            // the host gather reads single rows at hashed offsets: a fault
            // should bring in its page, not the readahead window around it
            // (the gather hints its own batch - see gather_ple_rows_gguf)
            let len = map.tensor_bytes(&name).map(|(_, b)| b.len()).unwrap_or(0);
            let _ = map.advise_tensor(&name, MapAccess::Random, &[(0, len)]);
            PleSource::Gguf {
                ty: info.ggml_type,
                row_bytes,
                name,
                map: map.clone(),
            }
        };
        Self::from_parts(
            exec, cfg, src, layers, embed, lm_head, final_mix, max_tokens, slots,
        )
    }

    /// `[moe_offload]`: seat the VRAM slot cache over the host-mapped expert
    /// planes (`gpu/moe_cache.rs`) inside `budget` bytes. Returns the number
    /// of layers seated; 0 when no layer is host-mapped, the pack lacks the
    /// cache kernels, or the budget does not fit 8 slots per layer (the
    /// experts then serve zero-copy over PCIe). Mirrors qwen35's.
    pub fn enable_moe_cache(&mut self, budget: u64) -> Result<usize, GpuModelError> {
        fn host_seats(
            l: &Qwen4ExpLayer,
        ) -> Option<(
            &crate::gpu::HostMappedKq,
            &crate::gpu::HostMappedKq,
            &crate::gpu::HostMappedKq,
        )> {
            match &l.moe.seats {
                ExpertSeats::Kq {
                    gate,
                    up,
                    down,
                    cache: None,
                } => Some((gate.host()?, up.host()?, down.host()?)),
                _ => None,
            }
        }
        let price: u64 = self
            .layers
            .iter()
            .filter_map(host_seats)
            .map(|(g, u, d)| ExpertCache::slot_bytes(g, u, d))
            .sum();
        if price == 0 || !self.exec.has_moe_cache() {
            return Ok(0);
        }
        let cfg = crate::gpu::moe_offload();
        let budget = cfg.vram_bytes.map_or(budget, |cap| budget.min(cap));
        let auto = (budget / price) as usize;
        let slots = crate::gpu::moe_cache_slots_pin().unwrap_or(auto);
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if slots < 8 {
            tracing::warn!(
                slots,
                budget_gib = gib(budget),
                "qwen4exp MoE expert offload: no room for a slot cache - experts serve \
                 zero-copy over PCIe (slow); lower max_ctx or max_batch"
            );
            return Ok(0);
        }
        let n_expert = self.cfg.n_expert;
        let slots = slots.min(n_expert);
        let max_rows = self.walk_rows * self.cfg.n_active;
        let mut seated = 0usize;
        let mut vram = 0u64;
        for l in self.layers.iter_mut() {
            let cache = match &l.moe.seats {
                ExpertSeats::Kq {
                    gate: KqSeat::Host(g),
                    up: KqSeat::Host(u),
                    down: KqSeat::Host(d),
                    cache: None,
                } => self.exec.new_expert_cache(g, u, d, slots, max_rows)?,
                _ => continue,
            };
            vram += cache.vram_bytes();
            if let ExpertSeats::Kq { cache: c, .. } = &mut l.moe.seats {
                *c = Some(Box::new(cache));
            }
            seated += 1;
        }
        tracing::info!(
            layers = seated,
            slots,
            vram_gib = gib(vram),
            budget_gib = gib(budget),
            "qwen4exp MoE expert offload: slot cache seated"
        );
        eprintln!(
            "[q4x-moe] slot cache: {seated} layers x {slots} slots, {:.2} GiB of {:.2} GiB budget",
            gib(vram),
            gib(budget)
        );
        Ok(seated)
    }

    /// Slot-cache counters summed over the layers: (rows resolved, misses).
    pub fn moe_cache_stats(&self) -> Result<(u64, u64), GpuModelError> {
        let mut acc = (0u64, 0u64);
        for l in &self.layers {
            if let ExpertSeats::Kq { cache: Some(c), .. } = &l.moe.seats {
                let (r, m) = c.stats(&self.exec)?;
                acc.0 += r;
                acc.1 += m;
            }
        }
        Ok(acc)
    }

    /// Host bytes the expert planes hold (device-mapped), for the load log.
    pub fn expert_host_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| match &l.moe.seats {
                ExpertSeats::Kq { gate, up, down, .. } => {
                    gate.bytes().1 + up.bytes().1 + down.bytes().1
                }
                ExpertSeats::Nvf4 { .. } | ExpertSeats::Q8 { .. } | ExpertSeats::F8g { .. } => 0,
            })
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        exec: &Arc<GpuExecutor>,
        cfg: Qwen4ExpConfig,
        st: PleSource,
        mut layers: Vec<Qwen4ExpLayer>,
        embed: Embed,
        lm_head: DensePlane,
        final_mix: HcW,
        max_tokens: usize,
        slots: usize,
    ) -> Result<Self, GpuModelError> {
        // the walks read every KV and index plane through the pool's table
        if !exec.has_attn_paged_modes()
            || !exec.has_attn_prefill_paged()
            || (exec.has_qsa_indexer() && !exec.has_qsa_paged())
        {
            return Err(GpuModelError::Unsupported(
                "qwen4exp needs the paged attention modes (pack slots 688-696) - rebuild packs/cuda"
                    .into(),
            ));
        }
        // the GDN state's class (f16 for Qwen4) before any plane is sized
        gdn_state::elect_class(&cfg);
        let recur = alloc_recur(exec, &cfg, slots)?;
        let band = gdn_band::GdnBand::new(exec, &cfg, &layers, slots)?.map(Box::new);
        // QSA indexer state beside every attention layer's KV (tiny: 64 B a
        // token a layer, plus a 16-deep raw ring per slot). Written on every
        // walk, dense or not, so a sequence crossing the dense-exact window
        // already has every block key the sparse path will score.
        let qsa = exec.has_qsa_indexer();
        let qsa_ready = qsa && exec.has_qsa_select() && exec.has_qsa_attn();
        if KV4() && !cfg.qwen4 {
            return Err(GpuModelError::Unsupported(
                "qwen4exp: an NVFP4 KV cache is the format Qwen4 was trained against; this \
                 checkpoint (Qwen3.8-Flash-Next) was not - pick kv_cache_dtype fp8_e4m3"
                    .into(),
            ));
        }
        if KV4() && !(qsa_ready && exec.has_kv_nvf4() && cfg.head_dim == 256) {
            return Err(GpuModelError::Unsupported(format!(
                "qwen4exp: an NVFP4 KV cache needs 256-wide attention heads (this model's are {}) \
                 and a pack with the QSA ops and the NVFP4 KV kernels (slots 1048-1049) - pick \
                 kv_cache_dtype fp8_e4m3, or rebuild packs/cuda",
                cfg.head_dim
            )));
        }
        if max_tokens > QSA_DENSE_EXACT && !qsa_ready {
            tracing::warn!(
                max_ctx = max_tokens,
                "qwen4exp: this pack has no QSA sparse attention, so attention is served DENSE - \
                 rows past {QSA_DENSE_EXACT} visible tokens will not be the reference model's (they \
                 attend to every token, the model to its indexer's selection)"
            );
        }
        let mut idx_ring = Vec::new();
        for b in &cfg.blocks {
            let attn = qsa && matches!(b, Qwen4ExpBlock::Attention);
            idx_ring.push(if attn {
                Some(exec.alloc(slots * QSA_RING * cfg.idx_head_dim)?)
            } else {
                None
            });
        }
        let mut gdn_win = Vec::with_capacity(cfg.n_layer);
        for li in 0..cfg.n_layer {
            gdn_win.push(match cfg.blocks[li] {
                Qwen4ExpBlock::Gdn => {
                    Some(exec.alloc(slots * (cfg.gdn_conv - 1) * cfg.gdn_qkv_rows())?)
                }
                Qwen4ExpBlock::Attention => None,
            });
        }
        let ple_win = if cfg.ple_layers.is_empty() {
            None
        } else {
            Some(exec.alloc(slots * (cfg.ple_conv - 1) * PLE_DILATION * cfg.hc_width())?)
        };
        // only the GGUF lane seats k-quant DENSE planes (safetensors is bf16 /
        // MXFP8 there)
        let kq_lanes = matches!(st, PleSource::Gguf { .. });
        // ...but expert seats follow the checkpoint, and a Q8_0 seat's walks
        // quantize their activations into the int8 scratch. The trunk's seats
        // say so below; the in-file MTP head is seated after this scratch, if
        // at all, so it answers as the loader would seat it - NVIDIA's NVFP4
        // export keeps the head's experts at 128x128 FP8, RadixArk's as fused
        // BF16, and either can land on the Q8_0 seat. Sized off the seats, not
        // the container: a 1-element stub there fails every such walk
        // (`q8_room`; before that check it was an out-of-bounds write).
        let mtp_q8 = match &st {
            PleSource::St(s) => {
                cfg.mtp_layers > 0 && experts_take_q8_seat(s, f8g_elected(exec), "mtp.layers.0")
            }
            _ => false,
        };
        let q8_experts = kq_lanes
            || mtp_q8
            || layers
                .iter()
                .any(|l| matches!(l.moe.seats, ExpertSeats::Q8 { .. } | ExpertSeats::Kq { .. }));
        let nvf4_experts = layers
            .iter()
            .any(|l| matches!(l.moe.seats, ExpertSeats::Nvf4 { .. }));
        // a prompt walk's rows stay in the L2 while a layer's experts pass
        // through it (an A/B: PADDOCK_Q4X_L2_STAY=0)
        if layers.iter().any(|l| l.moe.walk.is_some())
            && !paddock_models::dev_var!("PADDOCK_Q4X_L2_STAY").is_ok_and(|v| v == "0")
        {
            exec.l2_stay_half();
        }
        // The PUBLISHED resident-weight line, stamped exactly here: every
        // plane is uploaded, and the scratch below is the first pool-sized
        // claim. The moe slot cache the runner seats afterwards is a CACHE
        // sized from leftover headroom, not weights, and is correctly outside
        // this number.
        let weights_bytes = exec.settled_mem_used();
        // the wide walk: measured on GB10 alone, over the experts' launches for
        // prompt walks; other loads keep the older election until measured
        let wide = cfg.qwen4
            && exec.compute_capability() == (12, 1)
            && layers.iter().all(|l| l.moe.walk.is_some());
        let mut walk_rows = load_walk_rows(max_tokens, super::walk_rows(wide));
        let (q8, f8) = moe_q8::wide_kinds(layers.iter().map(|l| &l.moe.seats));
        let trunk_wide = (q8 || f8)
            .then(|| Q8Wide::new(exec, &cfg, walk_rows, q8, f8))
            .transpose()?;
        // the host lane's view of each PLE table it reads (see forward/ple.rs),
        // and the staging plane of one walk's raw rows
        let mut ple_host: Vec<Option<Arc<ple::PleHostTable>>> = vec![None; cfg.n_layer];
        for (li, layer) in layers.iter_mut().enumerate() {
            let Some(p) = layer.ple.as_mut().filter(|p| p.table.is_none()) else {
                continue;
            };
            let host = match &st {
                PleSource::St(s) => ple::PleHostTable::of_st(s, &cfg, li)?,
                PleSource::Gguf {
                    map,
                    name,
                    ty,
                    row_bytes,
                } => {
                    let (_, b) = map
                        .tensor_bytes(name)
                        .map_err(|e| GpuModelError::Unsupported(format!("{name}: {e}")))?;
                    let width = cfg.ple_embed / cfg.ple_heads();
                    ple::PleHostTable::of_gguf(name, *ty, *row_bytes, b.len() / row_bytes, width)?
                }
            };
            // the bound the n-gram hash checks every row id against
            p.table_rows = host.rows();
            ple_host[li] = Some(Arc::new(host));
        }
        let raw_row = ple_host.iter().flatten().map(|h| h.row_bytes()).max();
        // what a walk of `rows` rows works in: its scratch, the dense planes'
        // staging, the n-gram layer's raw rows
        let walk_planes = |rows: usize| -> Result<_, GpuModelError> {
            let mut sc = Scratch::new(
                exec,
                &cfg,
                rows,
                max_tokens,
                slots,
                kq_lanes,
                q8_experts,
                nvf4_experts,
            )?;
            hcaux_init(exec, &cfg, &layers, &mut sc)?;
            let stage = dense_stage(exec, &cfg, rows, kq_lanes)?;
            let raw = raw_row.unwrap_or(0) * rows * cfg.ple_heads();
            Ok((sc, stage, exec.alloc_u8(raw.max(1))?))
        };
        let (mut sc, mut stage, mut ple_raw) = walk_planes(walk_rows)?;
        // the decode lane's walk planes, in the ledger before the pool plans;
        // a lane that cannot be built (no memory left for it, no room in the
        // pack's table of streams) leaves the load without one: speed is all
        // it adds
        let mut lane = (slots > 1 && lane::lane_on(exec, &cfg, &layers))
            .then(|| {
                lane::DecodeLane::new(
                    exec,
                    &cfg,
                    &layers,
                    slots,
                    max_tokens,
                    kq_lanes,
                    q8_experts,
                    nvf4_experts,
                    raw_row.unwrap_or(0),
                )
            })
            .and_then(|built| {
                built.unwrap_or_else(|e| {
                    tracing::warn!("qwen4exp: no decode lane - building it failed: {e}");
                    None
                })
            })
            .map(Box::new);
        // The KV pool, planned last against what is left: weights, per-slot
        // state and the walk scratch are in the ledger by now, so the grant
        // is exactly what the pool may take (pages.rs) - its pages hold the
        // live KV, the prefix cache's retained pages and its checkpoints.
        let kv_row_bytes = if KV4() {
            cfg.n_kv_heads * KV4_ROW
        } else {
            cfg.n_kv_heads * cfg.head_dim * KV().bytes()
        };
        let idx_row_bytes = if qsa { cfg.idx_head_dim * 2 } else { 0 };
        let n_attn = cfg
            .blocks
            .iter()
            .filter(|b| matches!(b, Qwen4ExpBlock::Attention))
            .count();
        let mut geo = (slots >= 1 && !super::prefix::prefix_disabled())
            .then(|| super::prefix::CkptGeometry::of(&cfg, lane.is_some()));
        let planned = |geo: Option<super::prefix::CkptGeometry>| {
            super::pages::plan_pool(
                exec,
                max_tokens,
                slots,
                n_attn,
                kv_row_bytes,
                idx_row_bytes,
                geo.map(|g| (g.bytes(), 4 * g.staging_f32(slots) as u64)),
            )
        };
        let mut plan = planned(geo);
        // the wide walk saves time and nothing else, and less than the lane: a
        // window that fits only beside the narrower one's planes gets those
        let narrow = load_walk_rows(max_tokens, super::walk_rows(false));
        if narrow < walk_rows && matches!(plan, Err(GpuModelError::WontFit(_))) {
            drop((sc, stage, ple_raw));
            exec.trim_mem_pool();
            tracing::warn!(
                "qwen4exp: prompt walks of {narrow} rows, not {walk_rows} - the KV pool needs the \
                 memory; a smaller max_ctx or max_batch leaves room for the wider ones"
            );
            walk_rows = narrow;
            (sc, stage, ple_raw) = walk_planes(narrow)?;
            plan = planned(geo);
        }
        // two walks' worth of picture rows, as the qwen35 lane budgets its store
        let picture_budget = (2 * walk_rows * cfg.hidden * std::mem::size_of::<f32>()) as u64;
        let plan = match (plan, lane.take()) {
            // the lane saves time and nothing else: a window that fits only
            // without its planes is served without it
            (Err(GpuModelError::WontFit(_)), Some(l)) => {
                l.give_up()?;
                exec.trim_mem_pool();
                tracing::warn!(
                    "qwen4exp: no decode lane - the KV pool needs the memory its planes take; a \
                     smaller max_ctx or max_batch leaves room for it"
                );
                if let Some(g) = geo.as_mut() {
                    g.beside = false;
                }
                planned(geo)?
            }
            (plan, built) => {
                lane = built;
                plan?
            }
        };
        let (kv_k, kv_v, idx_cache) =
            super::pages::alloc_pool_planes(exec, &cfg, plan.blocks, kv_row_bytes, qsa)?;
        let pages = super::pages::KvPages::new(exec, slots, max_tokens, &plan)?;
        let prefix = match (geo, plan.ckpt) {
            (Some(geo), Some((n_ckpt, _))) => {
                let layout = super::pages::checkpoint_layout(
                    exec,
                    &kv_k,
                    &kv_v,
                    &idx_cache,
                    kv_row_bytes,
                    idx_row_bytes,
                );
                Some(super::prefix::PrefixCache::new(
                    exec, geo, layout, slots, n_ckpt,
                )?)
            }
            _ => None,
        };
        if let Some(Err(e)) = lane.as_mut().map(|l| l.bind(&pages, prefix.as_ref())) {
            tracing::warn!("qwen4exp: no decode lane - binding it to the KV pool failed: {e}");
            lane = None;
        }
        let me = Self {
            exec: exec.clone(),
            cfg,
            weights_bytes,
            st: Arc::new(st),
            ple_host,
            ple_stage: Vec::new(),
            ple_pre: None,
            ple_raw,
            ple_host_decode: false,
            layers,
            embed,
            lm_head,
            final_mix,
            max_tokens,
            walk_rows,
            sc,
            recur,
            band,
            kv_k,
            kv_v,
            idx_cache,
            idx_ring,
            pages,
            gdn_win,
            ple_win,
            slots,
            cur_slots: vec![0usize],
            cur_runs: Vec::new(),
            walk_lead: 0,
            walk_mid: false,
            walk_qsa: false,
            qsa_ready,
            // NVFP4 pools are read by the QSA kernels only (see `KV4`)
            qsa_mode: if KV4() {
                QsaMode::Sparse
            } else {
                qsa_mode_env()
            },
            // measured on GB10 only; other boards keep the older election
            // until measured
            nvf4_lane: nvf4_experts && exec.compute_capability() == (12, 1),
            pos: vec![0usize; slots],
            stream: vec![Vec::new(); slots],
            vision: None,
            mm: vec![None; slots],
            mm_pending: None,
            walk_splice: Vec::new(),
            pictures: crate::gpu_model::picture_store::PictureStore::new(picture_budget),
            trunk_wide,
            batch_graphs: (0..=slots).map(|_| [None, None]).collect(),
            stage,
            decode_graph: [None, None],
            graph_capture: capture_wanted(),
            prefix,
            walk_row0: 0,
            walk_cuts: Vec::new(),
            walk_ckpts: Vec::new(),
            reply_ckpt: vec![None; slots],
            reply_pinned: vec![None; slots],
            reply_track: vec![false; slots],
            mtp: None,
            verify: None,
            spec_open: None,
            stop: Default::default(),
            chunked: Vec::new(),
            lane,
            lane_swapped: false,
            flight: None,
            lane_fence_due: false,
            flight_settled: Vec::new(),
            flight_lost: None,
            spec_rs_draws: None,
        };
        Ok(me)
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    /// Whether decode walks keep the GDN state in the band (forward/gdn_band.rs),
    /// which holds it in f16: never under another state class.
    pub fn gdn_state_banded(&self) -> bool {
        self.band.is_some()
    }

    /// Whether the output head has its copy in two bits
    /// (`load::seat_head_copy`), which comes with the draft head.
    pub fn head_copied(&self) -> bool {
        matches!(&self.lm_head, DensePlane::Dual { copy: Some(_), .. })
    }

    /// Prefill a fresh prompt: resets every carried state, runs all prompt
    /// tokens, and leaves the cursor, conv windows, GDN recurrence and KV
    /// ready for [`Self::decode_step`]. Returns the FINAL position's logits.
    pub fn forward_prompt(&mut self, ids: &[u32]) -> Result<Vec<f32>, GpuModelError> {
        let n = ids.len();
        if n == 0 || n > self.max_tokens {
            return Err(GpuModelError::Unsupported(format!(
                "prompt of {n} tokens; this lane is sized for 1..={}",
                self.max_tokens
            )));
        }
        self.reset()?;
        // the PLE hash reads a 2-token EOS-primed stream (vLLM `ngram_context`)
        self.stream[0] = vec![self.cfg.bos_id as i64; 2];
        self.stream[0].extend(ids.iter().map(|&i| i as i64));
        let logits = self.walk(ids, Phase::Prefill)?;
        self.pos[0] = n;
        Ok(logits)
    }

    /// Continue the live sequence by one token off the carried state - the
    /// GDN recurrence, both conv windows, the KV cache and the position
    /// cursor all pick up where the prefill (or the previous step) left them.
    pub fn decode_step(&mut self, id: u32) -> Result<Vec<f32>, GpuModelError> {
        if self.pos[0] == 0 {
            return Err(GpuModelError::Unsupported(
                "decode_step before any prompt - call forward_prompt first".into(),
            ));
        }
        if self.pos[0] >= self.max_tokens {
            return Err(GpuModelError::Unsupported(format!(
                "sequence reached {} tokens, the size this lane was built for",
                self.max_tokens
            )));
        }
        let timing = std::env::var_os("PADDOCK_Q38FN_TIMING").is_some();
        let t_stage = std::time::Instant::now();
        self.stream[0].push(id as i64);
        self.stage_inputs(&[id])?;
        self.gdn_tick(&[(0, id)])?;
        let d_stage = t_stage.elapsed();
        self.walk_qsa = self.qsa_for(self.pos[0]);
        let mode = self.walk_qsa as usize;
        if self.decode_graph[mode].is_none() && self.graph_capture {
            self.capture_decode_tick()?;
        }
        let t_launch = std::time::Instant::now();
        // a replayed tick is a decode walk: its hc state is the f32 plane
        // (read by the drafter's row notes), whatever the last walk kept
        self.sc.h16 = false;
        match self.decode_graph[mode].as_ref() {
            Some(g) => g
                .launch()
                .map_err(|e| crate::gpu::GpuError::Driver(format!("decode graph replay: {e}")))?,
            None => self.device_walk(1, Phase::Decode)?,
        }
        let d_launch = t_launch.elapsed();
        let t_copy = std::time::Instant::now();
        let logits = self.exec.to_host_len(&self.sc.d_out, self.cfg.vocab)?;
        let d_copy = t_copy.elapsed();
        if timing {
            eprintln!(
                "[tick] stage_inputs {:7.3} ms | graph_launch {:7.3} ms | logits_d2h+wait {:7.3} ms",
                d_stage.as_secs_f64() * 1e3,
                d_launch.as_secs_f64() * 1e3,
                d_copy.as_secs_f64() * 1e3,
            );
        }
        self.pos[0] += 1;
        Ok(logits)
    }

    /// Zero just one slot's carried state, leaving every other slot alone.
    fn reset_slot(&mut self, slot: usize) -> Result<(), GpuModelError> {
        if let Some(b) = self.band.as_mut() {
            b.forget(slot);
        }
        self.gdn_settle_slot(slot)?; // this slot's pending commit (spec.rs) first
        self.reply_track[slot] = false;
        self.reply_ckpt[slot] = None;
        self.reply_pinned[slot] = None;
        // a fresh sequence writes its own pages: the old ones may be the
        // radix's too (a publish retains a slot's pages), and a page it
        // shares must never be written
        self.pages.release(slot);
        let st = st_words(self.cfg.gdn_v_heads * self.cfg.gdn_k_dim * self.cfg.gdn_v_dim);
        for r in self.recur.iter_mut().flatten() {
            self.exec.zero_region(r, slot * st, st)?;
        }
        let wl = (self.cfg.gdn_conv - 1) * self.cfg.gdn_qkv_rows();
        for w in self.gdn_win.iter_mut().flatten() {
            self.exec.zero_region(w, slot * wl, wl)?;
        }
        if let Some(w) = self.ple_win.as_mut() {
            let pl = (self.cfg.ple_conv - 1) * PLE_DILATION * self.cfg.hc_width();
            self.exec.zero_region(w, slot * pl, pl)?;
        }
        self.mtp_clear(slot); // reads the stream it is about to lose
        self.pos[slot] = 0;
        self.stream[slot].clear();
        self.mm[slot] = None;
        Ok(())
    }

    /// Prefill walk for one slot: `ids[from..to]` of one sequence at positions
    /// `from..to`, all rows carrying that slot id. `from > 0` continues a
    /// sequence whose carried state (KV rows, recurrence, conv windows) is
    /// already the state after `from` tokens - a prefix-cache resume or the
    /// chunk after a checkpoint cut; the stream must hold the whole prompt.
    fn walk_span(
        &mut self,
        slot: usize,
        ids: &[u32],
        from: usize,
        to: usize,
    ) -> Result<Vec<f32>, GpuModelError> {
        self.walk_span_dev(slot, ids, from, to, true)?;
        Ok(self.exec.to_host_len(&self.sc.d_out, self.cfg.vocab)?)
    }

    /// [`Self::walk_span`] without the logits readback: the span's last row
    /// is left in `d_out` row 0 where `reads` says somebody has a use for it
    /// (a span that ends inside its prompt has none).
    fn walk_span_dev(
        &mut self,
        slot: usize,
        ids: &[u32],
        from: usize,
        to: usize,
        reads: bool,
    ) -> Result<(), GpuModelError> {
        self.gdn_settle_for(&[slot])?;
        let n = to - from;
        self.back_rows([(slot, to)])?;
        // the PLE rows first: their host gather overlaps whatever the device
        // still runs (a mixed tick's decode band), which the first pageable
        // upload below waits out
        self.stage_ple(&[(slot, 2 + from, n)])?;
        let pos: Vec<u32> = (from as u32..to as u32).collect();
        let slots: Vec<u32> = vec![slot as u32; n];
        self.exec.upload_u32(&ids[from..to], &mut self.sc.d_tok)?;
        self.exec.upload_u32(&pos, &mut self.sc.d_pos)?;
        self.stage_rope((from..to).map(|p| (slot, p, 0)))?;
        self.exec.upload_u32(&slots, &mut self.sc.d_slots)?;
        self.cur_slots = vec![slot; n];
        self.walk_row0 = from;
        self.walk_qsa = self.qsa_for(to - 1);
        self.walk_splice = multimodal::splices(self.mm[slot].as_deref(), from, to);
        self.walk_mid = !reads;
        let walked = self.device_walk(n, Phase::Prefill);
        self.walk_mid = false;
        self.walk_splice.clear();
        self.walk_row0 = 0;
        walked
    }

    /// The prefix-cache consult for `slot`: the resume point - the slot's
    /// table pointed at the cached pages under it, its carried state restored
    /// from the checkpoint's pages - or 0 (nothing touched). A continued
    /// conversation resumes the same way wherever its last turn ran: the
    /// radix holds that turn's pages and its reply checkpoint.
    fn prefix_resume(&mut self, slot: usize, ids: &[u32]) -> Result<usize, GpuModelError> {
        if let Some(b) = self.band.as_mut() {
            b.forget(slot);
        }
        self.gdn_settle_slot(slot)?; // this slot's pending commit (spec.rs) first
        let Some(pc) = self.prefix.as_mut() else {
            return Ok(0);
        };
        pc.resume(
            &self.exec,
            slot,
            ids,
            &mut self.pages,
            super::prefix::SlotState {
                recur: &mut self.recur,
                gdn_win: &mut self.gdn_win,
                ple_win: self.ple_win.as_mut(),
            },
        )
    }

    /// File checkpoint cut `c` of `ids` in `slot`, whose carried state is the
    /// state after `c` right now, under the radix.
    fn prefix_cut(&mut self, slot: usize, ids: &[u32], c: usize) -> Result<(), GpuModelError> {
        self.gdn_settle_slot(slot)?; // this slot's pending commit (spec.rs) first
        self.prefix_publish(slot, ids, c, true)?;
        Ok(())
    }

    /// The walk about to start at `a` in `slot` takes checkpoint cuts inside
    /// itself: name where an exact re-send can start it again
    /// (`PrefixCache::walk_starts`), filing a checkpoint at `a` when the walk
    /// before ended on a piece boundary rather than at the resume point or a
    /// cut. The slot's state must be the state after `a`.
    fn walk_origin(&mut self, slot: usize, ids: &[u32], a: usize) -> Result<(), GpuModelError> {
        let Some(pc) = self.prefix.as_mut() else {
            return Ok(());
        };
        if !pc.walk_starts(slot, a) {
            self.prefix_cut(slot, ids, a)?;
            if let Some(pc) = self.prefix.as_mut() {
                pc.walk_starts(slot, a);
            }
        }
        Ok(())
    }

    /// Attach the in-walk checkpoints a walk of `ids` in `slot` wrote
    /// (`reserved`: cut, checkpoint index - their staging blobs already
    /// committed into the checkpoints' pages); a miss gives the index and its
    /// pages back.
    fn attach_cuts(&mut self, slot: usize, ids: &[u32], reserved: &[(usize, u32)]) {
        let ids = multimodal::keyed(self.mm[slot].as_deref(), ids);
        if let Some(pc) = self.prefix.as_mut() {
            for &(c, idx) in reserved {
                pc.attach_reserved(slot, &ids, c, idx, &mut self.pages);
            }
        }
    }

    /// Retire the walk just run's in-walk checkpoints (`walk_ckpts`): the
    /// walk filed them into their pages itself, each GDN layer as it ran
    /// (`CkptSink::commit_layer`) and the PLE rings at its end.
    fn commit_walk_cuts(&mut self) -> Result<(), GpuModelError> {
        self.walk_ckpts.clear();
        Ok(())
    }

    /// Give back reserved checkpoints a failed walk never filed.
    fn recycle_reserved(&mut self, reserved: &[(usize, u32)]) {
        if let Some(pc) = self.prefix.as_mut() {
            for &(_, idx) in reserved {
                pc.recycle_ckpt(idx, &mut self.pages);
            }
        }
    }

    fn prefix_publish(
        &mut self,
        slot: usize,
        ids: &[u32],
        upto: usize,
        snapshot: bool,
    ) -> Result<Option<u32>, GpuModelError> {
        if snapshot {
            self.gdn_settle_slot(slot)?; // this slot's pending commit (spec.rs) first
        }
        let ids = multimodal::keyed(self.mm[slot].as_deref(), ids);
        let Some(pc) = self.prefix.as_mut() else {
            return Ok(None);
        };
        pc.publish(
            &self.exec,
            slot,
            &ids,
            upto,
            snapshot,
            &mut self.pages,
            super::prefix::SlotState {
                recur: &mut self.recur,
                gdn_win: &mut self.gdn_win,
                ple_win: self.ple_win.as_mut(),
            },
        )
    }

    // ---- stage F: the reply checkpoint (the qwen35 / nemotron design) ----
    //
    // A prompt's two cuts are filed during its prefill; without more, the
    // next turn - the same history plus this reply plus a new message -
    // resumes at the prompt's last cut and re-walks the whole reply. So a
    // tracked slot checkpoints its reply too: every time a decode tick or a
    // verify round reaches a multiple of `reply_ckpt_every` (four 16-token
    // pages for Qwen4 on the NVFP4 lane of a GB10, one elsewhere), the
    // reply's pages are filed under the radix (the slot's pages already hold
    // their rows) and the carried state is snapshotted there, replacing the
    // slot's previous reply checkpoint. One rolling checkpoint per reply; the
    // next turn prefills at most `reply_ckpt_every - 1` reply tokens (63 at
    // four pages) plus its new message, in one walk. Kill:
    // PADDOCK_NO_REPLY_CKPT=1.
    //
    // Four pages, not one: a snapshot moves the slot's whole carried state
    // (~35 MB on Qwen4: 30 GDN layers' recurrence in f16, and their conv
    // window), a launch a layer off the band's rows (`reply_snapshot_mid`). At
    // every page that is a snapshot nearly every round at eight streams, and
    // the round's commit waits for it. Only the newest checkpoint (and the one
    // a tool call holds) is kept, so the cadence costs only the reply tail the
    // next turn re-walks: up to 48 rows more, in the walk that prefills its new
    // message anyway. Measured with Qwen4 on GB10's NVFP4 lane: Flash-Next,
    // other lanes and other boards keep every page.

    /// Admission: the prompt just landed in `slot`. Track its reply when the
    /// cache is on and the sequence is long enough to be worth a checkpoint.
    fn reply_track_admit(&mut self, slot: usize) {
        self.qsa_dense_guard(slot);
        self.reply_ckpt[slot] = None;
        self.reply_pinned[slot] = None;
        self.reply_track[slot] = self.prefix.is_some()
            && !crate::gpu_model::prefix_cache::reply_ckpt_disabled()
            && self.pos[slot] >= super::prefix::MIN_SNAPSHOT_LEN;
    }

    /// Tokens between two of a reply's checkpoints on this model's lane
    /// (`reply_ckpt_tokens`).
    pub fn reply_ckpt_every(&self) -> usize {
        super::reply_ckpt_tokens(self.cfg.qwen4 && self.nvf4_lane)
    }

    /// A decode tick advanced `rows` (its copies queue behind the walk on
    /// the stream): every tracked slot whose new position reaches a multiple
    /// of `reply_ckpt_every` gets its reply checkpoint there.
    fn reply_after_rows(&mut self, rows: &[(usize, u32)]) -> Result<(), GpuModelError> {
        let every = self.reply_ckpt_every();
        for &(sl, _) in rows {
            self.qsa_dense_guard(sl);
            if self.reply_track[sl] && self.pos[sl].is_multiple_of(every) {
                self.reply_snapshot(sl)?;
            }
        }
        Ok(())
    }

    /// File the reply so far (the pages the prompt's publish did not already
    /// hold) and snapshot the slot's carried state at its position; the
    /// slot's previous reply checkpoint is dropped. The prompt's own cuts
    /// stay - the prefill filed those, not this.
    fn reply_snapshot(&mut self, slot: usize) -> Result<(), GpuModelError> {
        let cut = self.pos[slot];
        let banded = self.band.as_ref().is_some_and(|b| b.holds(slot));
        if !banded {
            self.gdn_settle_slot(slot)?; // this slot's pending commit (spec.rs) first
        }
        if self.stream[slot].len() != cut + 2 {
            // the stream and the position parted (a reset the tracking did
            // not see): stop rather than file a mismatched sequence
            self.reply_track[slot] = false;
            return Ok(());
        }
        if banded {
            // past no row of a round: the slot's live n-gram ring is the record's
            let run = Run {
                slot,
                off: 0,
                len: 0,
                row0: cut,
            };
            return self.reply_snapshot_mid(&run, cut);
        }
        let tokens: Vec<u32> = self.stream[slot][2..].iter().map(|&t| t as u32).collect();
        let tokens = multimodal::keyed(self.mm[slot].as_deref(), &tokens).into_owned();
        let Some(idx) = self.prefix_publish(slot, &tokens, cut, true)? else {
            return Ok(());
        };
        self.reply_filed(slot, &tokens, cut, idx);
        Ok(())
    }

    /// Reply checkpoint `idx` is filed at `cut` of `tokens` (the slot's
    /// sequence up to there): it becomes the slot's rolling one and the
    /// previous rolling one is dropped.
    fn reply_filed(&mut self, slot: usize, tokens: &[u32], cut: usize, idx: u32) {
        if let Some((old_cut, old_idx)) = self.reply_ckpt[slot].replace((cut, idx))
            && let Some(pc) = self.prefix.as_mut()
        {
            pc.drop_ckpt(tokens, old_cut, old_idx, &mut self.pages);
        }
        if paddock_models::dev_var_os!("PADDOCK_PREFIX_STATS").is_some() {
            tracing::info!("qwen4exp-reply-ckpt: slot {slot} cut {cut} idx {idx}");
        }
    }

    /// The reply just started its first tool call (see
    /// `Generator::reply_pin`): the rolling checkpoint becomes the held one
    /// and the next snapshot opens a new rolling one instead of dropping it.
    /// Once per reply.
    fn reply_pin(&mut self, slot: usize) {
        if slot >= self.reply_pinned.len() || self.reply_pinned[slot].is_some() {
            return;
        }
        self.reply_pinned[slot] = self.reply_ckpt[slot].take();
    }

    /// Idle slots give their pages back to the pool - the radix keeps what
    /// it filed (the prompt's pages, the reply's closed pages and their
    /// checkpoints), so the conversation resumes from there wherever it
    /// lands next. The slot's cursor and stream go too: nothing may address
    /// its empty table before the next admission resumes or resets it. A
    /// slot with a prompt still queued for chunked prefill is not idle.
    pub fn release_inactive_slots(&mut self, occupied: &[bool]) {
        for slot in 0..self.slots {
            // every scheduler pass calls this: the cheap checks first
            if occupied.get(slot).copied() == Some(true)
                || self.pages.blocks(slot).is_empty()
                || self.prefill_queue_impl().iter().any(|q| q.0 == slot)
            {
                continue;
            }
            self.reply_track[slot] = false;
            self.reply_ckpt[slot] = None;
            self.reply_pinned[slot] = None;
            // the head keeps the rows this sequence fed, for its next turn
            // (it reads the stream that is cleared below)
            self.mtp_clear(slot);
            self.pages.release(slot);
            if let Some(b) = self.band.as_mut() {
                b.forget(slot);
            }
            self.pos[slot] = 0;
            self.stream[slot].clear();
        }
    }

    /// The latest end of the walk that starts at row `a` of a prompt
    /// ([`piece_bound`]).
    pub(super) fn piece_bound(&self, a: usize) -> usize {
        piece_bound(self.walk_rows, a)
    }

    /// Walk `ids[from..to]` of `slot` - its state already the state after
    /// `from` - in walks of at most `walk_rows` from `from` on
    /// (`piece_bound`): a cold prompt splits at the absolute multiples of it,
    /// a resumed one at its resume point's, and a re-send of either meets
    /// the boundaries its first run did. Each walk seeds the MTP head with
    /// its own rows. `cuts` are the in-walk checkpoints (absolute position,
    /// reserved pool index): each rides the walk it falls strictly inside,
    /// and that walk starts from a state an exact re-send can start it from
    /// again (`walk_origin`); one landing ON a boundary is the state that
    /// walk ends in - filed by a snapshot publish there, and its reservation
    /// given back (removed from `cuts`). The last walk's final-row logits
    /// are returned.
    fn walk_bounded(
        &mut self,
        slot: usize,
        ids: &[u32],
        from: usize,
        to: usize,
        cuts: &mut Vec<(usize, u32)>,
    ) -> Result<Vec<f32>, GpuModelError> {
        let mut a = from;
        loop {
            let b = to.min(self.piece_bound(a));
            let inside: Vec<(usize, u32)> = cuts
                .iter()
                .filter(|&&(c, _)| c > a && c < b)
                .copied()
                .collect();
            if !inside.is_empty() {
                self.walk_origin(slot, ids, a)?;
            }
            self.walk_cuts = inside
                .iter()
                .enumerate()
                .map(|(blob, &(c, _))| (c - a, blob as u32))
                .collect();
            self.walk_ckpts = inside.iter().map(|&(_, idx)| idx).collect();
            let walked = if b == to {
                self.walk_span(slot, ids, a, b).map(Some)
            } else {
                self.walk_span_dev(slot, ids, a, b, false).map(|()| None)
            };
            self.walk_cuts.clear();
            let logits = match walked {
                Ok(l) => {
                    self.commit_walk_cuts()?;
                    l
                }
                Err(e) => {
                    self.walk_ckpts.clear();
                    return Err(e);
                }
            };
            self.mtp_seed(slot, 0, a, b, ids)?;
            self.pos[slot] = b;
            if b == to {
                return Ok(logits.expect("the last walk reads its logits back"));
            }
            if let Some(i) = cuts.iter().position(|&(c, _)| c == b) {
                let (_, idx) = cuts.remove(i);
                self.recycle_reserved(&[(b, idx)]);
                self.prefix_cut(slot, ids, b)?;
            }
            a = b;
        }
    }

    /// Prefill `ids[start..]` into `slot` whose state is already the state
    /// after `start` tokens (0 = fresh: reset first). Splits at the prompt's
    /// checkpoint cuts so the state can be snapshotted there - the cold and
    /// the resumed walks of one prompt then share the same chunk geometry,
    /// which is what makes a resume bit-identical to the cold run.
    fn prefill_from(
        &mut self,
        slot: usize,
        ids: &[u32],
        start: usize,
    ) -> Result<Vec<f32>, GpuModelError> {
        let n = ids.len();
        if start == 0 {
            self.reset_slot(slot)?;
        }
        // a picture prompt's plan (None for text)
        self.mm[slot] = self.mm_pending.take();
        let cache = self.prefix.is_some();
        self.stream[slot] = vec![self.cfg.bos_id as i64; 2];
        self.stream[slot].extend(ids.iter().map(|&i| i as i64));
        let cuts = if cache {
            super::prefix::ckpt_cuts(n)
        } else {
            [0, 0, 0]
        };
        let mut pos = start;
        let text = self.mm[slot].is_none();
        self.mtp_begin(slot, start, text.then_some(ids))?;
        // The checkpoints taken inside the one walk: a cut walk on this
        // routed-expert family costs rows, not a weight pass (~290 ms of a
        // 1024-token prompt as two 16-row walks), so the cut-walk fallback
        // (no pn recurrence to stop at a cut row) skips the back-off cut.
        if cache
            && super::inwalk_ckpt_enabled()
            && self.exec.has_gated_delta_recurrent_pn()
            && super::gdn_pn_enabled()
        {
            let mut reserved: Vec<(usize, u32)> = Vec::new();
            if let Some(pc) = self.prefix.as_mut() {
                for c in cuts {
                    if c > pos
                        && c < n
                        && let Some(idx) = pc.reserve_ckpt(&mut self.pages)
                    {
                        reserved.push((c, idx));
                    }
                }
            }
            let walked = self.walk_bounded(slot, ids, pos, n, &mut reserved);
            let logits = match walked {
                Ok(l) => l,
                Err(err) => {
                    self.recycle_reserved(&reserved);
                    return Err(err);
                }
            };
            self.pos[slot] = n;
            self.prefix_publish(slot, ids, n, false)?;
            self.attach_cuts(slot, ids, &reserved);
            self.reply_track_admit(slot);
            return Ok(logits);
        }
        for c in cuts.into_iter().skip(1) {
            if c <= pos || c >= n {
                continue;
            }
            self.walk_bounded(slot, ids, pos, c, &mut Vec::new())?;
            self.pos[slot] = c;
            self.prefix_cut(slot, ids, c)?;
            pos = c;
        }
        let logits = self.walk_bounded(slot, ids, pos, n, &mut Vec::new())?;
        self.pos[slot] = n;
        if cache {
            self.prefix_publish(slot, ids, n, false)?;
            self.reply_track_admit(slot);
        }
        Ok(logits)
    }

    /// Advance `rows` INDEPENDENT slots by one token each, in one walk.
    ///
    /// Each row carries its own GDN recurrence, both conv windows, its KV cache
    /// and its own position cursor - the three carried-state kernels route to
    /// their `_slots` entries and everything else in the walk is already
    /// row-parallel because prefill uses it that way. Returns one logit vector
    /// per row, in the order given.
    ///
    /// Runs eager: the captured tick is shaped for the single-sequence lane,
    /// and a batched capture wants one graph per WIDTH (a later rung).
    pub fn decode_step_batch(
        &mut self,
        rows: &[(usize, u32)],
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if rows.len() > self.walk_rows {
            return Err(GpuModelError::Unsupported(format!(
                "{} rows; scratch is sized for {}",
                rows.len(),
                self.walk_rows
            )));
        }
        let mut seen = vec![false; self.slots];
        for &(sl, _) in rows {
            if sl >= self.slots {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} but this instance carries {}",
                    self.slots
                )));
            }
            if seen[sl] {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} appears twice in one batched step"
                )));
            }
            seen[sl] = true;
            if self.pos[sl] == 0 {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} has no prompt - prefill it first"
                )));
            }
            if self.pos[sl] >= self.max_tokens {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} reached {} tokens",
                    self.max_tokens
                )));
            }
        }
        let timing = std::env::var_os("PADDOCK_Q38FN_TIMING").is_some();
        let t_stage = std::time::Instant::now();
        for &(sl, id) in rows {
            self.stream[sl].push(id as i64);
        }
        self.stage_inputs_rows(rows)?;
        self.gdn_tick(rows)?;
        let d_stage = t_stage.elapsed();
        let n = rows.len();
        // One capture per WIDTH serves every slot set: since the PLE window
        // became a position-indexed ring (slot 533) nothing in the batched
        // walk reads the slot set on the host - the slots and positions ride
        // `d_slots`/`d_pos`, which the graph names rather than bakes. Before
        // that the capture was pinned to a dense slot set, so any hole in the
        // scheduler's occupied prefix dropped the tick to an eager walk.
        self.walk_qsa = self.qsa_for(rows.iter().map(|&(sl, _)| self.pos[sl]).max().unwrap_or(0));
        let mode = self.walk_qsa as usize;
        if self.graph_capture && self.batch_graphs[n][mode].is_none() {
            self.capture_batch_tick(n)?;
        }
        let t_launch = std::time::Instant::now();
        self.sc.h16 = false; // a replayed tick: the f32 plane, as above
        match self.batch_graphs[n][mode].as_ref() {
            Some(g) => g
                .launch()
                .map_err(|e| crate::gpu::GpuError::Driver(format!("batched graph replay: {e}")))?,
            None => self.device_walk(n, Phase::DecodeBatch)?,
        }
        let d_launch = t_launch.elapsed();
        let t_copy = std::time::Instant::now();
        let all = self
            .exec
            .to_host_len(&self.sc.d_out, rows.len() * self.cfg.vocab)?;
        let d_copy = t_copy.elapsed();
        if timing {
            eprintln!(
                "[tick{n}] stage {:7.3} | launch {:7.3} | logits_d2h+wait {:7.3} ms",
                d_stage.as_secs_f64() * 1e3,
                d_launch.as_secs_f64() * 1e3,
                d_copy.as_secs_f64() * 1e3,
            );
        }
        for &(sl, _) in rows {
            self.pos[sl] += 1;
        }
        self.mtp_note_rows(rows)?;
        self.reply_after_rows(rows)?;
        Ok(all.chunks(self.cfg.vocab).map(|c| c.to_vec()).collect())
    }

    /// The batched decode tick without the logits readback - every validation,
    /// stage and replay `decode_step_batch` does, stopping at the point where
    /// `d_out` holds `[rows, vocab]` on device. Split out so the device-sampled
    /// path never pays the readback: at this model's 248,320-wide vocab that is
    /// 0.99 MB per token at c1 and 31.8 MB per step at c32, which dominated the
    /// first serving measurement (27.6 ms/tok through the server against 7.9
    /// in a bare loop).
    fn decode_batch_walk(&mut self, rows: &[(usize, u32)]) -> Result<(), GpuModelError> {
        self.main_lane_free("decode tick")?;
        if rows.len() > self.walk_rows {
            return Err(GpuModelError::Unsupported(format!(
                "{} rows; scratch is sized for {}",
                rows.len(),
                self.walk_rows
            )));
        }
        let mut seen = vec![false; self.slots];
        for &(sl, _) in rows {
            if sl >= self.slots {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} but this instance carries {}",
                    self.slots
                )));
            }
            if seen[sl] {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} appears twice in one batched step"
                )));
            }
            seen[sl] = true;
            if self.pos[sl] == 0 {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} has no prompt - prefill it first"
                )));
            }
            if self.pos[sl] >= self.max_tokens {
                return Err(GpuModelError::Unsupported(format!(
                    "slot {sl} reached {} tokens",
                    self.max_tokens
                )));
            }
        }
        for &(sl, id) in rows {
            self.stream[sl].push(id as i64);
        }
        self.stage_inputs_rows(rows)?;
        self.gdn_tick(rows)?;
        let n = rows.len();
        // One capture per WIDTH serves every slot set: since the PLE window
        // became a position-indexed ring (slot 533) nothing in the batched
        // walk reads the slot set on the host - the slots and positions ride
        // `d_slots`/`d_pos`, which the graph names rather than bakes. Before
        // that the capture was pinned to a dense slot set, so any hole in the
        // scheduler's occupied prefix dropped the tick to an eager walk.
        self.walk_qsa = self.qsa_for(rows.iter().map(|&(sl, _)| self.pos[sl]).max().unwrap_or(0));
        let mode = self.walk_qsa as usize;
        if self.graph_capture && self.batch_graphs[n][mode].is_none() {
            self.capture_batch_tick(n)?;
        }
        self.sc.h16 = false; // a replayed tick: the f32 plane (see decode_step)
        match self.batch_graphs[n][mode].as_ref() {
            Some(g) => g
                .launch()
                .map_err(|e| crate::gpu::GpuError::Driver(format!("batched graph replay: {e}")))?,
            None => self.device_walk(n, Phase::DecodeBatch)?,
        }
        for &(sl, _) in rows {
            self.pos[sl] += 1;
        }
        self.mtp_note_rows(rows)?;
        self.reply_after_rows(rows)?;
        Ok(())
    }

    /// While a prompt span is in flight the main lane is its (forward/lane.rs):
    /// a walk or a replay here would interleave with the decode lane's ticks.
    /// The service asks for none; this keeps a mistake loud.
    fn main_lane_free(&self, what: &str) -> Result<(), GpuModelError> {
        if self.flight.is_some() && !self.lane_swapped {
            return Err(GpuModelError::Unsupported(format!(
                "a {what} on the main lane while a prompt span is in flight"
            )));
        }
        Ok(())
    }

    /// The scheduler passes positions explicitly while this model tracks them
    /// per slot; they are CHECKED rather than trusted, so a desync fails
    /// loudly instead of silently decoding at the wrong position - the
    /// failure mode a wrong-position KV read gives is PLAUSIBLE TEXT, which
    /// no gate would catch. Only the rows that actually decode are checked:
    /// hole rows carry a placeholder (0, 0) that means nothing.
    fn check_positions(
        pos: &[usize],
        rows: &[(usize, u32)],
        positions: &[u32],
    ) -> Result<(), crate::generator::GenError> {
        for &(i, _) in rows {
            if pos[i] != positions[i] as usize {
                return Err(crate::generator::GenError::Backend(format!(
                    "slot {i}: scheduler says position {}, model is at {}",
                    positions[i], pos[i]
                )));
            }
        }
        Ok(())
    }

    /// Back the pool pages a walk's rows reach - `(slot, positions up to)` -
    /// and upload the table if it grew. Every walk stages through one of the
    /// `stage_inputs*` entries or `walk_span_dev`, which call this before
    /// the walk (or the captured replay) reads the table; a verify span is
    /// backed whole, so a draft row past a page boundary never lands on
    /// another slot's page.
    fn back_rows(
        &mut self,
        reach: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<(), GpuModelError> {
        // A page a table takes may hold anything - with checkpoints in the
        // pool, a dropped checkpoint's f32 record (Inf / NaN read as f16).
        // No attention kernel of this lane lets a row past its keys into a
        // product (P6i and tc5 zero the V rows past the last key as they
        // stage them, the rest never load them), so nothing is cleared here.
        for (slot, upto) in reach {
            self.pages.back(slot, upto)?;
        }
        self.pages.sync(&self.exec)
    }

    /// Stage one token per row, each against its own slot and position.
    fn stage_inputs_rows(&mut self, rows: &[(usize, u32)]) -> Result<(), GpuModelError> {
        let reach: Vec<(usize, usize)> = rows.iter().map(|&(s, _)| (s, self.pos[s] + 1)).collect();
        self.back_rows(reach)?;
        let ids: Vec<u32> = rows.iter().map(|&(_, t)| t).collect();
        let slots: Vec<u32> = rows.iter().map(|&(s, _)| s as u32).collect();
        let pos: Vec<u32> = rows.iter().map(|&(s, _)| self.pos[s] as u32).collect();
        self.cur_slots = rows.iter().map(|&(s, _)| s).collect();
        self.exec.upload_u32(&ids, &mut self.sc.d_tok)?;
        self.exec.upload_u32(&pos, &mut self.sc.d_pos)?;
        let at: Vec<(usize, usize, usize)> =
            rows.iter().map(|&(s, _)| (s, self.pos[s], 0)).collect();
        self.stage_rope(at.into_iter())?;
        self.exec.upload_u32(&slots, &mut self.sc.d_slots)?;
        let ple_runs: Vec<(usize, usize, usize)> = rows
            .iter()
            .map(|&(sl, _)| (sl, self.pos[sl] + 2, 1))
            .collect();
        self.stage_ple(&ple_runs)?;
        Ok(())
    }

    /// [`Self::stage_inputs_runs`] over an already-assembled token plane (row
    /// order = run order): the verify round stages its chunks without the
    /// whole sequence in hand. The PLE hash still reads each slot's stream,
    /// which must already hold the rows being staged. A mixed walk's leading
    /// `lead` decode runs (see `walk_lead`) stage their rows like any other
    /// but stay out of the tile and run tables - their attention and
    /// carried-state ops take the decode entries, which read `d_slots` and
    /// `d_pos` per row.
    fn stage_inputs_runs_ids(
        &mut self,
        ids: &[u32],
        runs: &[Run],
        lead: usize,
    ) -> Result<(), GpuModelError> {
        let n: usize = runs.iter().map(|r| r.len).sum();
        self.back_rows(runs.iter().map(|r| (r.slot, r.row0 + r.len)))?;
        // the PLE rows first (see `walk_span_dev`)
        let ple_runs: Vec<(usize, usize, usize)> =
            runs.iter().map(|r| (r.slot, 2 + r.row0, r.len)).collect();
        self.stage_ple(&ple_runs)?;
        let mut pos = Vec::with_capacity(n);
        let mut slots = Vec::with_capacity(n);
        for r in runs {
            pos.extend(r.row0 as u32..(r.row0 + r.len) as u32);
            slots.extend(std::iter::repeat_n(r.slot as u32, r.len));
        }
        self.exec.upload_u32(ids, &mut self.sc.d_tok)?;
        self.exec.upload_u32(&pos, &mut self.sc.d_pos)?;
        self.stage_rope(
            slots
                .iter()
                .zip(&pos)
                .map(|(&s, &p)| (s as usize, p as usize, 0)),
        )?;
        self.exec.upload_u32(&slots, &mut self.sc.d_slots)?;
        let seq = &runs[lead.min(runs.len())..];
        let mut t_row0: Vec<u32> = Vec::with_capacity(n_qtiles(seq));
        let mut t_slot: Vec<u32> = Vec::with_capacity(n_qtiles(seq));
        for r in seq {
            let mut row = r.off;
            while row < r.off + r.len {
                t_row0.push(row as u32);
                t_slot.push(r.slot as u32);
                row += PD_APF_TQ;
            }
        }
        self.exec.upload_u32(&t_row0, &mut self.sc.d_tile_row0)?;
        self.exec.upload_u32(&t_slot, &mut self.sc.d_tile_slot)?;
        let roff: Vec<u32> = seq.iter().map(|r| r.off as u32).collect();
        let rlen: Vec<u32> = seq.iter().map(|r| r.len as u32).collect();
        let rslot: Vec<u32> = seq.iter().map(|r| r.slot as u32).collect();
        self.exec.upload_u32(&roff, &mut self.sc.d_run_off)?;
        self.exec.upload_u32(&rlen, &mut self.sc.d_run_len)?;
        self.exec.upload_u32(&rslot, &mut self.sc.d_run_slot)?;
        let rcont: Vec<u32> = seq.iter().map(|r| u32::from(r.row0 > 0)).collect();
        self.exec.upload_u32(&rcont, &mut self.sc.d_run_cont)?;
        // the runs are contiguous in walk rows, so the prefix table is each
        // run's first row and the last run's end
        if let Some(last) = seq.last() {
            let mut offs = roff.clone();
            offs.push((last.off + last.len) as u32);
            self.exec.upload_u32(&offs, &mut self.sc.d_run_offs)?;
        }
        Ok(())
    }

    /// Prefill slot `slot` with `ids`, leaving its carried state ready for
    /// `decode_step_batch`. Slot 0 is what `forward_prompt` drives.
    pub fn prefill_slot(&mut self, slot: usize, ids: &[u32]) -> Result<Vec<f32>, GpuModelError> {
        if slot >= self.slots {
            return Err(GpuModelError::Unsupported(format!(
                "slot {slot} but this instance carries {}",
                self.slots
            )));
        }
        let n = ids.len();
        if n == 0 || n > self.max_tokens {
            return Err(GpuModelError::Unsupported(format!(
                "prompt of {n} tokens; this lane is sized for 1..={}",
                self.max_tokens
            )));
        }
        let start = self.prefix_resume(slot, ids)?;
        self.prefill_from(slot, ids, start)
    }

    /// Record the decode tick as a CUDA graph. Capture RECORDS without
    /// executing, so the caller still has to replay once for the step to
    /// happen. Valid at every position: each per-token input was staged into
    /// an address-stable buffer beforehand, and every kernel reads its
    /// position from the device.
    fn capture_decode_tick(&mut self) -> Result<(), GpuModelError> {
        self.exec
            .stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| crate::gpu::GpuError::Driver(format!("begin_capture: {e}")))?;
        let walked = self.device_walk(1, Phase::Decode);
        // end the capture even if the walk failed, or the stream stays in
        // capture mode and every later launch fails with a confusing error
        let graph = crate::gpu::end_capture_no_flags(&self.exec.stream)
            .map_err(|e| crate::gpu::GpuError::Driver(format!("end_capture: {e}")));
        walked?;
        self.decode_graph[self.walk_qsa as usize] = graph?.map(Q4xSendGraph);
        Ok(())
    }

    /// Record one batched tick of width `n` as a CUDA graph. Only valid for the
    /// dense slot set `0..n` - see `batch_graphs`.
    fn capture_batch_tick(&mut self, n: usize) -> Result<(), GpuModelError> {
        self.exec
            .stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| crate::gpu::GpuError::Driver(format!("begin_capture: {e}")))?;
        let walked = self.device_walk(n, Phase::DecodeBatch);
        let graph = crate::gpu::end_capture_no_flags(&self.exec.stream)
            .map_err(|e| crate::gpu::GpuError::Driver(format!("end_capture: {e}")));
        walked?;
        self.batch_graphs[n][self.walk_qsa as usize] = graph?.map(Q4xSendGraph);
        Ok(())
    }

    /// Greedy continuation: prefill `prompt`, then take up to `n_new` steps,
    /// stopping at any configured EOS. Returns the generated ids.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        n_new: usize,
    ) -> Result<Vec<u32>, GpuModelError> {
        let mut logits = self.forward_prompt(prompt)?;
        let mut out = Vec::with_capacity(n_new);
        for _ in 0..n_new {
            let id = argmax(&logits) as u32;
            out.push(id);
            if self.cfg.eos_ids.contains(&id) {
                break;
            }
            logits = self.decode_step(id)?;
        }
        Ok(out)
    }

    /// Turn decode-tick graph capture on or off. Dropping an existing capture
    /// is safe at any time - it is a pure accelerator over the eager walk, and
    /// the two are gated against each other in
    /// `tests/gpu_qwen4exp_forward.rs`.
    pub fn set_graph_capture(&mut self, on: bool) {
        self.graph_capture = on;
        if !on {
            self.decode_graph = [None, None];
            // the batched ticks too: a width already captured would otherwise
            // keep replaying, and an "eager" A/B would silently time the graph
            for g in self.batch_graphs.iter_mut() {
                *g = [None, None];
            }
        }
    }

    /// Whether the decode tick is currently running as a captured graph.
    pub fn graph_active(&self) -> bool {
        self.decode_graph.iter().any(|g| g.is_some())
    }

    /// Resident weight bytes measured at load - see the `weights_bytes` field.
    /// `Generator::weights_mem_bytes` forwards to this, which is what
    /// `/api/stats` publishes and the catalog shape survey measures a
    /// shape from; without it the picker prices this family by FILE size and
    /// refuses a card that serves it (76 GB of download against ~60 resident).
    pub fn weights_mem_bytes(&self) -> Option<u64> {
        self.weights_bytes
    }

    /// The dense weight class this model actually loaded - for benchmarks and
    /// the PPL gate, so the class is never implicit in a number. Read off the
    /// first layer's mixer, whose planes every class seats in its own form: a
    /// folded mix's down is a bf16 byte concat in the classes that round too.
    pub fn dense_class(&self) -> &'static str {
        self.layers
            .first()
            .map(|l| match &l.mixer {
                MixerW::Gdn(g) => g.qkv.class(),
                MixerW::Attn(a) => a.q.class(),
            })
            .unwrap_or("none")
    }

    /// Whether the routed experts sit on NVFP4 planes - for a gate whose arm
    /// is elected over them alone, so that what it expects of a load is what
    /// the load holds and not what its path looks like.
    pub fn nvf4_experts(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.moe.seats, ExpertSeats::Nvf4 { .. }))
    }

    /// How many tokens the live sequence holds (0 = nothing started).
    pub fn position(&self) -> usize {
        self.pos[0]
    }

    /// Position cursor of one slot.
    pub fn slot_position(&self, slot: usize) -> usize {
        self.pos[slot]
    }

    /// The most rows one walk of this load carries: what the load elected
    /// (`super::walk_rows`) and its KV pool left the memory for, or what
    /// `cap_walk_rows` lowered it to.
    pub fn walk_rows(&self) -> usize {
        self.walk_rows
    }

    /// The layers whose prompt walks the load left to the passes over f32 rows:
    /// none on GB10 over NVFP4 experts with the KV pools in fp8. For the gates,
    /// since no row tells it: such a layer is slower and nothing else.
    pub fn layers_off_halves(&self) -> Vec<usize> {
        let (e, c, sc) = (&self.exec, &self.cfg, &self.sc);
        let over = |l: &Qwen4ExpLayer| {
            let mixer = match &l.mixer {
                MixerW::Gdn(w) => w.walk.is_some(),
                MixerW::Attn(w) => sc.attn_walk.is_some() && attn_walk::reads(e, w, sc).is_some(),
            };
            let ple = l.ple.as_ref();
            mixer && l.moe.walk.is_some() && ple.is_none_or(|p| ple_layer::over_halves(e, c, p, sc))
        };
        let off = (0..).zip(&self.layers).filter(|(_, l)| !over(l));
        off.map(|(i, _)| i).collect()
    }

    /// Lower the walk budget - a GATE instrument, so one loaded model can
    /// hold the whole walk against the bounded walks a long context takes.
    /// Only down (the scratch was sized at load) and in whole KV pages.
    pub fn cap_walk_rows(&mut self, w: usize) -> Result<(), GpuModelError> {
        if w == 0 || !w.is_multiple_of(16) || w > self.walk_rows {
            return Err(GpuModelError::Unsupported(format!(
                "walk budget {w}: a multiple of 16 no larger than {}",
                self.walk_rows
            )));
        }
        self.walk_rows = w;
        Ok(())
    }

    /// Diagnostic read of the QSA compressed key cache: attention layer
    /// `layer`'s keys for `slot`, blocks `b0..b1`, as `[b1-b0, idx_head_dim]`
    /// f32. None when the lane keeps no indexer cache there (a GDN layer, a
    /// pack without the indexer). For gates; the serving path never reads
    /// the cache back.
    pub fn qsa_index_keys(
        &self,
        layer: usize,
        slot: usize,
        b0: usize,
        b1: usize,
    ) -> Result<Option<Vec<f32>>, GpuModelError> {
        let Some(cache) = self.idx_cache.get(layer).and_then(|c| c.as_ref()) else {
            return Ok(None);
        };
        let (hd, cap) = (self.cfg.idx_head_dim, self.max_tokens.div_ceil(QSA_BLOCK));
        if slot >= self.slots || b0 > b1 || b1 > cap {
            return Err(GpuModelError::Unsupported(format!(
                "qsa_index_keys: slot {slot} blocks {b0}..{b1} outside {} x {cap}",
                self.slots
            )));
        }
        // block b of the slot is row table[b / 4] * 4 + b % 4 of the plane
        let pages = self.pages.blocks(slot);
        if b1.div_ceil(super::pages::IDX_ROWS_PER_PAGE) > pages.len() {
            return Err(GpuModelError::Unsupported(format!(
                "qsa_index_keys: slot {slot} backs {} blocks, asked for {b1}",
                pages.len() * super::pages::IDX_ROWS_PER_PAGE
            )));
        }
        let all = self.exec.to_host_bf16(cache)?;
        let rpp = super::pages::IDX_ROWS_PER_PAGE;
        let mut out = Vec::with_capacity((b1 - b0) * hd);
        for b in b0..b1 {
            let row = pages[b / rpp] as usize * rpp + b % rpp;
            out.extend(all[row * hd..(row + 1) * hd].iter().map(|v| v.to_f32()));
        }
        Ok(Some(out))
    }

    /// How many sequences this instance is sized for.
    pub fn slot_count(&self) -> usize {
        self.slots
    }

    /// Drop every per-sequence state. The allocations stay - a later capture
    /// rung bakes these addresses.
    fn reset(&mut self) -> Result<(), GpuModelError> {
        // fresh sequences write their own pages (see `reset_slot`)
        for slot in 0..self.slots {
            self.pages.release(slot);
            if let Some(b) = self.band.as_mut() {
                b.forget(slot);
            }
        }
        self.gdn_settle()?; // the fold's pending commits (spec.rs) land before any read
        let state_len =
            st_words(self.slots * self.cfg.gdn_v_heads * self.cfg.gdn_k_dim * self.cfg.gdn_v_dim);
        for r in self.recur.iter_mut().flatten() {
            self.exec.zero_region(r, 0, state_len)?;
        }
        let win_len = self.slots * (self.cfg.gdn_conv - 1) * self.cfg.gdn_qkv_rows();
        for w in self.gdn_win.iter_mut().flatten() {
            self.exec.zero_region(w, 0, win_len)?;
        }
        if let Some(w) = self.ple_win.as_mut() {
            let n = self.slots * (self.cfg.ple_conv - 1) * PLE_DILATION * self.cfg.hc_width();
            self.exec.zero_region(w, 0, n)?;
        }
        for p in self.pos.iter_mut() {
            *p = 0;
        }
        for st in self.stream.iter_mut() {
            st.clear();
        }
        self.mm.iter_mut().for_each(|m| *m = None);
        self.mtp_reset();
        // the captured tick survives: it names buffers, not values, and every
        // one of them is address-stable for the life of this model
        Ok(())
    }

    /// The layer walk, shared by both phases. `ids` are the tokens to run and
    /// they start at the current cursor; the KV cache and both conv windows
    /// are read AND advanced, so a prefill of n then k decode steps is the
    /// same arithmetic as a prefill of n+k (that equality is the gate in
    /// `tests/gpu_qwen4exp_forward.rs`).
    fn walk(&mut self, ids: &[u32], phase: Phase) -> Result<Vec<f32>, GpuModelError> {
        self.gdn_settle_for(&[0])?;
        self.stage_inputs(ids)?;
        self.walk_qsa = self.qsa_for(self.pos[0] + ids.len().max(1) - 1);
        self.device_walk(ids.len(), phase)?;
        Ok(self.exec.to_host_len(&self.sc.d_out, self.cfg.vocab)?)
    }

    /// Stage the walk's rope planes (`multimodal::rope_planes`): `rows` are
    /// `(slot, kv position, base)` in row order.
    fn stage_rope(
        &mut self,
        rows: impl ExactSizeIterator<Item = (usize, usize, usize)>,
    ) -> Result<(), GpuModelError> {
        let (rope, block) = multimodal::rope_planes(&self.mm, rows, QSA_BLOCK);
        self.exec.upload_u32(&rope, &mut self.sc.d_mrope)?;
        self.exec.upload_u32(&block, &mut self.sc.d_idx_bpos)?;
        Ok(())
    }

    /// Everything a tick reads from the host: the token ids, the position and
    /// mrope planes, the zero slot map, and the PLE n-gram rows (a pure
    /// function of the token stream, so it is known before the tick runs).
    /// Kept out of the device walk because an H2D copy from pageable memory is
    /// capture-illegal - and because staging is what makes one captured tick
    /// valid at every position.
    fn stage_inputs(&mut self, ids: &[u32]) -> Result<(), GpuModelError> {
        let n = ids.len();
        let base = self.pos[0];
        self.back_rows([(0, base + n)])?;
        let pos: Vec<u32> = (0..n).map(|i| (base + i) as u32).collect();
        self.exec.upload_u32(ids, &mut self.sc.d_tok)?;
        self.exec.upload_u32(&pos, &mut self.sc.d_pos)?;
        self.stage_rope((base..base + n).map(|p| (0, p, 0)))?;
        self.exec.upload_u32(&vec![0u32; n], &mut self.sc.d_slots)?;
        self.stage_ple(&[(0, base + 2, n)])?;
        Ok(())
    }

    /// One walk over the staged rows (`walk_layers`). A pass that fails between
    /// its fork and its join leaves its branch open: whatever is launched next
    /// would go to the side stream, or not wait for it. So the branch is ended
    /// here, and waited for, before the error goes up.
    fn device_walk(&mut self, n: usize, phase: Phase) -> Result<(), GpuModelError> {
        let walked = self.walk_layers(n, phase);
        if walked.is_err()
            && std::mem::take(&mut self.stage.forked)
            && let Err(e) = self.exec.side_end().and_then(|()| self.exec.side_join())
        {
            // (the walk's own error is the one to return)
            tracing::warn!("qwen4exp: a failed walk's side branch was not joined: {e}");
        }
        walked
    }

    /// The device-only layer walk. Contains no host reads, no allocation and
    /// no data-dependent host branching, so a decode-shaped call is capturable
    /// as-is (the `Dump` triage path is the one exception, and it refuses to
    /// coexist with capture).
    fn walk_layers(&mut self, n: usize, phase: Phase) -> Result<(), GpuModelError> {
        self.main_lane_free("walk")?;
        if self.lane_fence_due && !self.lane_swapped {
            self.lane_fence()?;
        }
        let Self {
            exec: e,
            cfg: c,
            layers,
            embed,
            lm_head,
            final_mix,
            max_tokens,
            sc,
            recur,
            band,
            kv_k,
            kv_v,
            idx_cache,
            idx_ring,
            gdn_win,
            ple_win,
            stage,
            cur_slots,
            cur_runs,
            walk_lead,
            walk_mid,
            walk_qsa,
            qsa_ready,
            qsa_mode,
            walk_row0,
            walk_cuts,
            walk_ckpts,
            prefix,
            verify,
            pages,
            walk_splice,
            trunk_wide,
            ..
        } = self;
        let row0 = *walk_row0;
        // a mixed walk's decode rows lead; the per-run arms see the prompts
        let lead = if matches!(phase, Phase::PrefillRuns) {
            (*walk_lead).min(cur_runs.len())
        } else {
            0
        };
        let seq_runs = &cur_runs[lead..];
        // the prompts of a walk that has nothing else, one in a single-slot walk
        let one = [Run {
            slot: cur_slots.first().copied().unwrap_or(0),
            off: 0,
            len: n,
            row0,
        }];
        let prompts = if matches!(phase, Phase::PrefillRuns) {
            seq_runs
        } else {
            &one[..]
        };
        // a decode tick's and a verify walk's GDN layers run on the band, its
        // table staged by their callers
        let verifying = verify.as_ref().is_some_and(|v| v.active);
        let band_runs = if verifying { cur_runs.len() } else { n };
        let mut band = band
            .as_deref_mut()
            .filter(|_| verifying || matches!(phase, Phase::Decode | Phase::DecodeBatch));
        let n_gdn = c
            .blocks
            .iter()
            .filter(|b| matches!(b, Qwen4ExpBlock::Gdn))
            .count();
        // in-walk checkpoints: the staging slots the passes write them into,
        // filed into their pages a GDN layer at a time, and each GDN layer's
        // place among the GDN layers (the checkpoint layout)
        let mut sink = if walk_cuts.is_empty() {
            None
        } else {
            prefix
                .as_mut()
                .map(|p| p.walk_sink(e, pages, walk_ckpts, n_gdn))
        };
        let mut gdn_ord = 0usize;
        let (h, hw, hc, eps) = (c.hidden, c.hc_width(), c.hc_count, c.eps);
        // Fork eligibility. The two branches both call `DensePlane::matmul`,
        // and only the F8Row class stages activations through the shared
        // `DenseStage` - the bf16 class never touches it, so its branches
        // cannot contend and the forks are safe at any width.
        // `gdn_fork_enabled()` belongs in this conjunction: the two gates
        // below are hazard bounds that exist only because a side-stream
        // kernel may be resident. With forks off no side stream is ever
        // created, so clamping the f16 K-split then costs occupancy and buys
        // nothing -- hc down (320 rows out of K=10240) falls to a 5-CTA
        // launch on a 148-SM machine.
        let fork_class = super::gdn_fork_enabled()
            && layers
                .first()
                .map(|l| matches!(l.attn_hc.down, super::DensePlane::Bf16(_)))
                .unwrap_or(false)
            // the k-quant dense class stages its batched activations in the
            // one DenseStage; a side-stream twin would race it at width > 1
            && !matches!(lm_head, DensePlane::Kq { .. });
        let fork_ok = matches!(phase, Phase::Decode | Phase::DecodeBatch) && fork_class;
        // Declare co-residency to the f16 lane for this walk. A forked walk
        // may have a side-stream kernel resident, and the lane's K-split is a
        // cross-CTA spin whose factor assumes it owns the machine - so the
        // gate clamps that split rather than the lane being refused outright.
        // Read at dispatch, so a graph captured here bakes the election.
        // Two gates, both hazard bounds on the shared f16 lane, both set per
        // walk and read at dispatch so a captured graph bakes the election.
        //
        //  * K-SPLIT (535): the tc5g split is a cross-CTA spin whose factor is
        //    elected from `2*nsm / U0`, i.e. assuming this launch owns the
        //    machine. A forked walk breaks that and the device hangs.
        //  * MMAF (411): the fine-tile arm is RACY. `bench/q4x_dense_probe.cu`
        //    runs it back to back with the shipped bf16 route, one
        //    cudaDeviceSynchronize apart, and it returns garbage on a set of
        //    (plane, batch) pairs that MOVES between runs - hc up rel 7.5e+02
        //    at b8 in one run and clean at b8 in the next; gdn z and ple val
        //    likewise. Always inside its own batch 5..32 window, never at
        //    b2/b4/b6 or b64/b128, and it disappears completely and stably
        //    over three runs with the arm declined. That is a race inside a
        //    SHIPPED kernel other families call, not something this lane
        //    introduced; declining it here is a bound, and the race wants its
        //    own fix.
        // lowm (543) is a DECODE lever: serial prefill at batch<=8 would
        // elect it while the wave (n>8) cannot, splitting the two prefill
        // paths into different f32 orders - prefill_wave_matches_serial
        // FAILED exactly there in the round-4b battery.
        stage.lowm_ok = matches!(phase, Phase::Decode | Phase::DecodeBatch) && !sc.lowm_refused;
        stage.prefill = matches!(phase, Phase::Prefill | Phase::PrefillRuns);
        // A verify walk's dense planes run row-exact against the decode tick
        // (see `DenseStage::row_exact`). `PADDOCK_Q38FN_VERIFY_EXACT=0` keeps
        // them on the batched GEMMs (A/B).
        stage.row_exact = verify.as_ref().is_some_and(|v| v.active) && spec::verify_exact_on();
        stage.inv = inv::walk(phase, lead, verify.as_ref().is_some_and(|v| v.active));
        // the trunk's planes keep their own election (an MTP head pass sets it)
        stage.draft_b12 = false;
        // A verify walk forks its MoE layers' shared expert as a decode tick
        // does (`moe_pass`): the shared rows and their scalar gate read only
        // the block input, so on the side stream they run beside the routed
        // experts instead of after them. The same kernels on the same inputs
        // either way, so every row keeps its bits. The hazard bounds below
        // then hold for the whole walk.
        // Measured on GB10 only; other boards keep the older election (one
        // stream) until measured. PADDOCK_Q38FN_VERIFY_FORK=0 is the A/B arm.
        let moe_fork_ok = fork_ok
            || (fork_class
                && stage.row_exact
                && n <= super::DECODE_BAND_ROWS
                && e.compute_capability() == (12, 1)
                && super::verify_fork_on());
        // ... and its GDN and attention layers' side branches (`gdn_pass`,
        // `attn_pass`): GDN's z [2048 -> 4096] is 128 CTAs at two an SM, a
        // part wave whose tail the qkv plane's CTAs then fill instead of
        // queueing behind it; the attention's k / v chain hides under q. The
        // same kernels on the same inputs, so the same bits; a pass whose
        // planes would run their one-row entries row by row keeps one stream
        // (`DensePlane::exact_twin`). PADDOCK_Q38FN_VERIFY_MIX_FORK=0 is the
        // A/B arm.
        let mix_fork_ok = fork_ok || (moe_fork_ok && super::verify_mix_fork_on());
        // MIRROR EXPIRY (walk-scoped). A bf16 mirror is valid only inside the
        // walk that wrote it. The buffers never move, so a pointer match alone
        // survives across walks: a mirror written on an n==1 walk was matched
        // by a later batch walk and read as fresh, which corrupted every
        // batched cell and faked two wins (+16.5%, +8.6%) on 2026-09-01
        // before the next measurement contradicted them. Clearing here makes
        // that class impossible instead of relying on every writer to
        // invalidate; `mir_*_n` still bounds the row count within a walk.
        stage.f16_ok = e.has_f16_ksplit_set() && e.has_f16_mmaf_gate();
        if stage.f16_ok {
            e.f16_ksplit_set(!moe_fork_ok)?;
            // MMAF RE-ENABLED 2026-08-29. The arm was declined because it
            // returned garbage on a MOVING set of (plane, batch) pairs inside
            // its own 5..32 window. Root-caused with bench/mmaf_race.cu:
            // a warp PAIR is two warps (rg=0,1) sharing the pair's ring slot,
            // and the park that ends the kernel overwrites that slot -- but
            // the loop's only synchronisation is the per-slot mbarrier pair,
            // which orders each warp against the PRODUCER and not against its
            // sibling. rg=0 could start parking while rg=1 still had ldmatrix
            // in flight on the same slot (racecheck: read f16_dense.cuh:2468
            // vs writes 2499-2502). Fixed by a CTA-wide barrier before the
            // park, off the K loop. Bit gate over 600 (plane,batch) runs:
            // 155 bad -> 0 bad. `PADDOCK_Q38FN_MMAF=0` declines it again.
            e.f16_mmaf_set(super::mmaf_enabled());
        }
        stage.f16_max = if moe_fork_ok {
            super::f16_fork_max_batch()
        } else {
            usize::MAX
        };
        let dump = Dump::arm(n);
        let mut pm = PhaseMs::arm(phase);
        PHASE_MS.with(|p| *p.borrow_mut() = pm.on.then(|| PhaseMs::arm(phase)));
        // where a block over halves left its output for the next combine, and
        // whether the mix landed the experts' rows: this walk's alone (one
        // that failed between the two would leave them set)
        sc.out_h16 = false;
        sc.xq4_ready = false;
        // a prompt walk keeps its hc state in f16 (hc.rs); a decode tick, a
        // verify round and a mixed tick's leading decode rows keep f32 - each
        // must stay the decode tick's class
        sc.h16 = sc.d_h16.is_some()
            && matches!(phase, Phase::Prefill | Phase::PrefillRuns)
            && lead == 0
            && !verify.as_ref().is_some_and(|v| v.active)
            && !dump.on();
        let sparse = *qsa_ready && *qsa_mode != QsaMode::Dense;
        let by_groups = attn_walk::stage(e, sc, stage, sparse, prompts)?;

        // The rows whose logits somebody reads, of a prompt walk: each run's
        // last, and none of a walk that ends inside its prompts. The final
        // mixer and the head go over those alone, their planes in one
        // association at every row count (inv.rs). The rows' norm is then a
        // launch of its own (256 threads a group) where the last combine
        // carried it (a float4 a thread): a row's squares are added in
        // another order, and its logits are not to the last bit those of the
        // mixer over all rows. Elected on GB10, where it was measured; a walk
        // in which no prompt ends has no such row, and skips the two on every
        // board.
        let elected = *walk_mid || e.compute_capability() == (12, 1);
        let ends: Option<Vec<usize>> = (stage.inv && !dump.on() && elected).then(|| match phase {
            _ if *walk_mid => Vec::new(),
            Phase::PrefillRuns => cur_runs.iter().map(|r| r.off + r.len - 1).collect(),
            _ => vec![n - 1],
        });

        // ---- embed -> the 4-stream hyper-connection state -----------------
        match embed {
            Embed::Bf16(t) => e.embed_gather_bf16(t, &sc.d_tok, &mut sc.d_x, h, n, 1.0)?,
            Embed::Kq(t) => e.kquant_gather(t, &sc.d_tok, &mut sc.d_x, h, n)?,
            Embed::Q8(t) => e.embed_gather_q8(t, &sc.d_tok, &mut sc.d_x, h, n, 1.0)?,
        }
        for s in walk_splice.iter() {
            e.copy_region(&s.pic.embd, s.src * h, &mut sc.d_x, s.dst * h, s.len * h)?;
        }
        // the broadcast: one strided launch per stream (slot 999), not one
        // copy per row and stream - 16K copies on a 4096-row walk
        if let Some(h16) = sc.d_h16.as_mut().filter(|_| sc.h16) {
            e.q4x_hc_bcast_h16(&sc.d_x, h16, n, hc, h)?;
        } else if e.kernels().is_ok_and(|k| k.inkling2_copy2d.is_some()) {
            for s in 0..hc {
                e.inkling2_copy2d((&sc.d_x, 0, h), (&mut sc.d_h, s * h, hw), h, n)?;
            }
        } else {
            for t in 0..n {
                for s in 0..hc {
                    e.copy_region(&sc.d_x, t * h, &mut sc.d_h, t * hw + s * h, h)?;
                }
            }
        }
        pm_lap(e, "embed");
        pm.lap(e, "embed");
        dump.put(e, usize::MAX, "h_embed", &sc.d_h, n * hw)?;

        // What the previous combine left the next mix: nothing at entry - the
        // first mix reads the freshly broadcast embedding, which no combine
        // produced.
        let mut pre = Combined::default();
        // A verify walk's rows are few and each is its slot's next position, so
        // the decode attention (per-row position and slot, KV appended before
        // it reads) is exact for them. It is also the class a decode tick
        // runs - which is what a verify row has to agree with - and at 2 rows
        // it cost half of the prefill tile (phase census 2026-09-14: 3.4 ms
        // decode, 7.4-8.3 ms tile at 2-8 rows). Prefill keeps its tile.
        let attn_phase = if verify.as_ref().is_some_and(|v| v.active) && n <= 64 {
            Phase::DecodeBatch
        } else {
            phase
        };
        for li in 0..c.n_layer {
            let layer = &layers[li];
            if let Some(ple) = layer.ple.as_ref() {
                // rows already staged into d_emb by `stage_inputs`
                ple_pass(
                    e,
                    c,
                    ple,
                    sc,
                    stage,
                    n,
                    phase,
                    ple_win.as_mut().expect("ple window"),
                    cur_slots,
                    seq_runs,
                    lead,
                    row0,
                    walk_cuts,
                    sink.as_mut(),
                    n_gdn,
                )?;
                pm_lap(e, "ple");
                pm.lap(e, "ple");
                debug_assert!(
                    !pre.normed,
                    "a PLE layer must never be handed a pre-normed state"
                );
                if dump.on() {
                    dump.put(e, li, "ple_gv", &sc.d_pgv, n * hw)?;
                    dump.put(e, li, "ple_conv", &sc.d_pconv, n * hw)?;
                    dump.put(e, li, "h_ple", &sc.d_h, n * hw)?;
                }
            }

            // a prompt walk's GDN and attention layers run over halves
            // (gdn_walk.rs, attn_walk.rs)
            let walked = match &layer.mixer {
                MixerW::Gdn(w) => gdn_walk::reads(w, sc, stage),
                MixerW::Attn(w) if by_groups => attn_walk::reads(e, w, sc),
                MixerW::Attn(_) => None,
            };
            let reads = walked.unwrap_or(BiReads::WIDE);
            let attn_inj = hc_mix_pass(e, c, &layer.attn_hc, sc, stage, n, pre, reads)?;
            pm.lap(e, "hc_attn");
            dump.put(e, li, "hc_bi_attn", &sc.d_bi, n * h)?;
            dump.put(e, li, "hc_m_attn", &sc.d_m, n * c.hc_lowrank)?;
            dump.put(e, li, "hc_inj_attn", &sc.d_inj, n * hc)?;
            if dump.on() {
                dump.put(e, li, "attn_bi", &sc.d_bi, n * h)?;
                dump_inj(e, &dump, li, "attn_inj", sc, attn_inj, n, hc)?;
            }
            let next = NextMix::block(&layer.mlp_hc, 2 * li + 1);
            match c.blocks[li] {
                Qwen4ExpBlock::Gdn => {
                    let MixerW::Gdn(w) = &layer.mixer else {
                        return Err(GpuModelError::Unsupported(
                            "gdn layer has an attn mixer".into(),
                        ));
                    };
                    let state = recur[li].as_mut().expect("gdn state");
                    let win = gdn_win[li].as_mut().expect("gdn conv window");
                    if walked.is_some() {
                        gdn_walk::run(
                            e,
                            c,
                            w,
                            sc,
                            stage,
                            state,
                            win,
                            n,
                            prompts,
                            walk_cuts,
                            sink.as_mut(),
                            gdn_ord,
                        )?;
                    } else {
                        gdn_pass(
                            e,
                            c,
                            w,
                            sc,
                            stage,
                            state,
                            win,
                            n,
                            phase,
                            cur_slots.first().copied().unwrap_or(0),
                            seq_runs,
                            lead,
                            mix_fork_ok,
                            row0,
                            band.as_deref_mut().map(|band| gdn_band::Walk {
                                band,
                                li,
                                n_runs: band_runs,
                            }),
                            verify
                                .as_mut()
                                .filter(|v| v.active && spec::verify_exact_on())
                                .map(|v| v.walk_parts(li)),
                            walk_cuts,
                            sink.as_mut(),
                            gdn_ord,
                        )?;
                    }
                    if let Some(sk) = sink.as_mut() {
                        // this layer's part of every in-walk cut into its
                        // checkpoint, before the next GDN layer reuses the slots
                        sk.commit_layer(e, gdn_ord)?;
                    }
                    gdn_ord += 1;
                    if let Some(vf) = verify.as_mut().filter(|v| v.active && band.is_none()) {
                        // a verify round keeps what a rejecting commit replays
                        vf.capture_gdn(e, c, sc, li, n)?;
                    }
                    pm_lap(e, "gdn-tail");
                    pm.lap(e, "gdn");
                    if dump.on() {
                        dump.put(e, li, "gdn_qkv", &sc.d_qkv, n * c.gdn_qkv_rows())?;
                        dump.put(e, li, "gdn_z", &sc.d_zg, n * c.gdn_z_rows())?;
                    }
                    if dump.on() && band.is_none() {
                        let (hv, vdim) = (c.gdn_v_heads, c.gdn_v_heads * c.gdn_v_dim);
                        dump.put(e, li, "gdn_conv", &sc.d_conv, n * c.gdn_qkv_rows())?;
                        dump.put(e, li, "gdn_ab", &sc.d_ab, n * 2 * hv)?;
                        dump.put(e, li, "gdn_g", &sc.d_g, n * hv)?;
                        dump.put(e, li, "gdn_beta", &sc.d_beta, n * hv)?;
                        dump.put(e, li, "gdn_core", &sc.d_core, n * vdim)?;
                        dump.put(e, li, "gdn_final", &sc.d_dattn, n * vdim)?;
                    }
                }
                Qwen4ExpBlock::Attention => {
                    let MixerW::Attn(w) = &layer.mixer else {
                        return Err(GpuModelError::Unsupported(
                            "attn layer has a gdn mixer".into(),
                        ));
                    };
                    let idx = idx_cache[li].as_mut().zip(idx_ring[li].as_mut());
                    let kc = kv_k[li].as_mut().expect("kv k");
                    let vc = kv_v[li].as_mut().expect("kv v");
                    if walked.is_some() {
                        attn_walk::run(
                            e,
                            c,
                            w,
                            sc,
                            stage,
                            (kc, vc),
                            idx.expect("the indexer's caches"),
                            *max_tokens,
                            (&pages.d_tab, pages.bps),
                            n,
                        )?;
                    } else {
                        // NVFP4 pools are the indexer's layers' (see `KV4`)
                        let kv4 = KV4() && idx.is_some();
                        attn_pass(
                            e,
                            c,
                            w,
                            sc,
                            stage,
                            kc,
                            vc,
                            idx,
                            *walk_qsa,
                            kv4,
                            *max_tokens,
                            &pages.d_tab,
                            pages.bps,
                            n,
                            attn_phase,
                            seq_runs,
                            lead,
                            row0,
                            mix_fork_ok,
                            false,
                            None,
                        )?;
                    }
                    pm_lap(e, "attn");
                    pm.lap(e, "attn");
                }
            }
            dump.put(e, li, "mix_out", &sc.d_mix, n * h)?;
            // the mlp mix always reads this combine's own output
            let mlp_pre = combine(e, sc, attn_inj, next, n, hc, h, eps, stage)?;
            pm_lap(e, "combine");
            pm.lap(e, "combine");
            dump.put(e, li, "h_mid", &sc.d_h, n * hw)?;

            // ...and its MoE layers do (moe_walk.rs)
            let walked = moe_walk::reads(&layer.moe, sc, stage);
            let reads = walked.unwrap_or(BiReads::WIDE);
            let mlp_inj = hc_mix_pass(e, c, &layer.mlp_hc, sc, stage, n, mlp_pre, reads)?;
            pm.lap(e, "hc_mlp");
            dump.put(e, li, "hc_bi_mlp", &sc.d_bi, n * h)?;
            if dump.on() {
                dump.put(e, li, "mlp_bi", &sc.d_bi, n * h)?;
                dump_inj(e, &dump, li, "mlp_inj", sc, mlp_inj, n, hc)?;
            }
            // Whoever reads the state next: the following layer's attention
            // mix, or the final mixer, which projects the normalized state on
            // its own silu arm. Not fusable when the next layer carries a PLE -
            // that layer ADDS to the state before its mix reads it, so a norm
            // taken here would be of the wrong thing.
            let next = match layers.get(li + 1) {
                Some(l) if l.ple.is_some() => NextMix::default(),
                Some(l) => NextMix::block(&l.attn_hc, 2 * (li + 1)),
                // (which takes its rows out of the state itself)
                None if ends.is_some() => NextMix::default(),
                None => NextMix::mixer(final_mix),
            };
            // ORDER: (.., fork_ok, decode, ..). Those two were swapped once, which
            // pinned `decode` false for the whole batch band - the folded
            // router, the fused shared gate|up and the low-M dense arms all
            // sat behind it.
            let leave = !dump.on() && mix_sums(e, sc, mlp_inj, next, n, hc, h, c.n_active, stage);
            let parts = if walked.is_some() {
                moe_walk::run(e, c, &layer.moe, sc, stage, n)?;
                None
            } else {
                moe_pass(
                    e,
                    c,
                    &layer.moe,
                    sc,
                    stage,
                    n,
                    moe_fork_ok,
                    matches!(phase, Phase::Decode | Phase::DecodeBatch),
                    leave,
                    trunk_wide.as_mut(),
                )?
            };
            pm_lap(e, "moe-tail");
            pm.lap(e, "moe");
            dump.put(e, li, "moe_out", &sc.d_mix, n * h)?;
            pre = combine(e, sc, mlp_inj, next, n, hc, h, eps, stage)?.with_parts(parts)?;
            pm_lap(e, "combine");
            pm.lap(e, "combine");
            dump.put(e, li, "h_out", &sc.d_h, n * hw)?;
        }
        if let Some(sk) = sink.as_mut() {
            // every in-walk cut's PLE ring, the last part of its record
            sk.commit_ple(e)?;
        }
        drop(sink);

        // ---- final mixer (no inject) -> lm_head on the last position -----
        match &ends {
            Some(at) => final_mix_rows(e, c, final_mix, sc, stage, at)?,
            None => final_mix_pass(e, c, final_mix, sc, stage, n, pre)?,
        }
        pm.lap(e, "final_mix");
        if let Some(at) = &ends {
            if !at.is_empty() {
                inv::head(e, lm_head, &sc.d_bi, &mut sc.d_out, at.len(), stage)?;
            }
        } else if matches!(phase, Phase::DecodeBatch) {
            // every row is a live sequence's next-token distribution
            lm_head.matmul(e, &sc.d_bi, &mut sc.d_out, n, stage)?;
        } else if let Some(vf) = verify.as_mut().filter(|v| v.active) {
            // a verify round: every row is a position the round compares
            if !vf.read_best(e, lm_head, &sc.d_bi, c.vocab, stage)? {
                lm_head.matmul(e, &sc.d_bi, &mut vf.logits, n, stage)?;
                dump.put(e, usize::MAX, "vlogits", &vf.logits, n * c.vocab)?;
            }
        } else if matches!(phase, Phase::PrefillRuns) {
            // one row per RUN - its own last position - so the head runs once
            // over `runs.len()` rows instead of once per prompt
            for (i, r) in cur_runs.iter().enumerate() {
                e.copy_region(&sc.d_bi, (r.off + r.len - 1) * h, &mut sc.d_fin, i * h, h)?;
            }
            inv::head(e, lm_head, &sc.d_fin, &mut sc.d_out, cur_runs.len(), stage)?;
        } else {
            // prefill and the single-sequence tick want only the last position
            e.copy_region(&sc.d_bi, (n - 1) * h, &mut sc.d_fin, 0, h)?;
            dump.put(e, usize::MAX, "fin", &sc.d_fin, h)?;
            inv::head(e, lm_head, &sc.d_fin, &mut sc.d_out, 1, stage)?;
        }
        pm.lap(e, "lm_head");
        dump.put(e, usize::MAX, "logits", &sc.d_out, c.vocab)?;
        let nested = PHASE_MS.with(|p| p.borrow_mut().take());
        pm.report(e, n);
        if let Some(np) = nested {
            np.report_as(n, "moe-split");
        }
        Ok(())
    }
}

/// Which shape the walk runs in. Prefill sees the whole span at once and can
/// use the sequence-form convs and the tiled prefill attention; decode sees
/// one token and reads its history out of the carried windows and the KV.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Prefill,
    /// one token for one sequence, against slot 0's carried state
    Decode,
    /// one token each for `n` different slots, in one walk. Routes the three
    /// carried-state kernels (GDN recurrence, GDN conv window, PLE conv
    /// window) to their `_slots` entries; every other kernel in the walk is
    /// already row-parallel because prefill uses it that way.
    DecodeBatch,
    /// `n_runs` INDEPENDENT prompts in one walk - the scheduler's whole
    /// admitted wave. Every row-parallel op runs once over all rows; only the
    /// three sequence-shaped ones (GDN conv, GDN recurrence, PLE conv) are
    /// per-run, and two of those are just the Prefill entry at a row offset
    /// (their left-pad guard is relative to the offset base, which is a fresh
    /// sequence's zero pad). Prefill attention already takes a per-row
    /// position AND slot vector, so it needs nothing.
    PrefillRuns,
}

/// One prompt inside a `PrefillRuns` walk: rows `off .. off+len` of the staged
/// planes belong to `slot`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Run {
    pub slot: usize,
    pub off: usize,
    pub len: usize,
    /// the sequence position of the run's first row: 0 = a fresh prompt,
    /// otherwise the run continues a slot whose carried state is the state
    /// after `row0` tokens (a prefix-cache resume, or the span after a cut)
    pub row0: usize,
}

/// Graph capture is on unless killed, and never while the triage dump is
/// armed - the dump reads device memory back mid-walk, which is
/// capture-illegal and would poison the whole tick.
fn capture_wanted() -> bool {
    std::env::var_os("PADDOCK_Q38FN_NO_GRAPH").is_none()
        && std::env::var_os("PADDOCK_Q38FN_DUMP").is_none()
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// Gated DeltaNet mixer. Writes `d_mix` `[n, hidden]` and advances `state`.
#[allow(clippy::too_many_arguments)]
fn gdn_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::GdnW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    state: &mut CudaSlice<f32>,
    win: &mut CudaSlice<f32>,
    n: usize,
    phase: Phase,
    // slot this PREFILL belongs to; ignored in the decode arms, which carry a
    // slot per row in `sc.d_slots`
    slot: usize,
    // run table; non-empty only in `PrefillRuns`
    runs: &[Run],
    // a mixed walk's leading decode rows (see `walk_lead`); `runs` is then
    // just the prompt runs behind them
    lead: usize,
    fork_ok: bool,
    // the sequence position of the span's first row (`walk_row0`): a
    // continued sequence re-stages its conv window in front of the span
    row0: usize,
    // a decode tick or a verify walk on the band (gdn_band.rs): all between
    // the projections in one launch
    band: Option<gdn_band::Walk<'_>>,
    // a decode-exact verify walk's one-row staging and, when folding, the
    // layer's carries (see `spec::verify_gdn_rows`)
    vrows: Option<(&mut spec::VerifyRows, Option<spec::GdnCarry<'_>>)>,
    // in-walk prefix-cache checkpoints (Prefill): (row in the span, pool
    // index), where their blobs sit, and this layer's place among the GDN
    // layers
    cuts: &[(usize, u32)],
    mut sink: Option<&mut super::prefix::CkptSink<'_>>,
    gdn_ord: usize,
) -> Result<(), GpuModelError> {
    let (h, hv, kd, vd) = (c.hidden, c.gdn_v_heads, c.gdn_k_dim, c.gdn_v_dim);
    let qkv_rows = c.gdn_qkv_rows();
    // Two independent chains hang off `d_bi` and only meet at the recurrence:
    //   MAIN:  qkv -> conv -> split_widen -> (dq,dk,dv)
    //   SIDE:  z;  ab -> delta_gate_ab     -> (g,beta)
    // Both are under-occupied on their own (the a||b plane is out=96, i.e. 96
    // blocks on a 148-SM die, measured 65 GB/s), so running them concurrently
    // costs nothing and hides one behind the other. Under graph capture the
    // fork/join record+wait pair lowers to plain DAG edges, which is how the
    // rival's decode graph reaches 17 streams and 30% overlap against our 1
    // stream and 13%.
    // One-launch z|qkv (2-segment plane, the rival's in_proj_qkvz shape).
    // Runs on the MAIN stream before any fork so both branches see the
    // results; per-segment output is the fused export's documented
    // bit-identity contract with the separate launches. Only where the
    // separate calls would take the bf16 route (the f16/tc5 election above
    // this width must keep its own class).
    let bf16_route = !(stage.f16_ok && n >= super::f16_min_batch() && n <= stage.f16_max);
    let fused_zq = n >= 2
        && bf16_route
        && !stage.inv
        && !stage.exact_band
        && super::fuse_gdn_zq_on()
        && match &w.zqkv {
            Some(f) => e.bf16_gemm_2seg(
                f,
                &sc.d_bi,
                &mut sc.d_zg,
                &mut sc.d_qkv,
                c.gdn_z_rows(),
                c.gdn_qkv_rows(),
                n,
            )?,
            None => false,
        };
    // ...or both off one stream of words, where a decode walk reads them so
    let fused_zq = fused_zq
        || band.is_some()
            && DensePlane::matmul_together(
                e,
                &mut [(&w.qkv, &mut sc.d_qkv), (&w.z, &mut sc.d_zg)],
                &sc.d_bi,
                n,
                stage,
            )?;
    // a row-exact walk forks only where both branches' planes run their
    // multi-row twins (a one-row fallback stages through `stage`)
    let twins = !stage.row_exact || (w.z.exact_twin(e) && w.qkv.exact_twin(e));
    // (the band's side branch is z alone)
    let forked = fork_ok
        && twins
        && super::gdn_fork_enabled()
        && !(band.is_some() && fused_zq)
        && e.side_fork().is_ok();
    // until the join no plane may stage rows one at a time (`DenseStage::forked`)
    stage.forked = forked;
    let bq = !forked && !fused_zq && bi_preq(e, sc, &[&w.z, &w.qkv], h, n, stage)?;
    if !forked {
        if !fused_zq {
            bi_matmul(
                e,
                &w.z,
                &sc.d_bi,
                bq.then_some(&sc.d_hcq),
                &mut sc.d_zg,
                n,
                stage,
            )?;
        }
        // This is the branch prefill actually takes (the fork is decode-side),
        // and the lap that follows covers the z matmul AND the ab matvec. Price
        // them apart: if z is skipped (fused_zq) this reads ~0 and the whole
        // lap is the ab pair.
        pm_lap(e, "gdn-z");
        // one plane, one launch: rows [0,h) are alpha and [h,2h) beta, which is
        // delta_gate_ab's own layout
        if band.is_none() {
            // [in=2560, out=96] is 96 blocks on a 148-SM die under the
            // one-block-per-row matvec; split-K refills the wave.
            let sp = sk_split();
            let done = inv::ab(e, w, sc, stage, h, 2 * hv, n)?
                || n == 1
                    && sp >= 2
                    && e.matvec_f32_sk(
                        &w.ab.buf,
                        h,
                        2 * hv,
                        &sc.d_bi,
                        &mut sc.d_ab,
                        &mut sc.d_skp,
                        &mut sc.d_skc,
                        sp,
                    )?;
            if !done && stage.row_exact {
                // a verify walk: the tick's sub-16-row kernel, row for row
                e.matvec_f32_rows_exact(&w.ab.buf, 0, h, 2 * hv, &sc.d_bi, &mut sc.d_ab, n)?;
            } else if !done {
                e.matvec_f32_raw(&w.ab.buf, h, 2 * hv, &sc.d_bi, &mut sc.d_ab, n)?;
            }
        }
    } else {
        if !fused_zq {
            w.z.matmul(e, &sc.d_bi, &mut sc.d_zg, n, stage)?;
        }
        if band.is_none() {
            // [in=2560, out=96] is 96 blocks on a 148-SM die under the
            // one-block-per-row matvec; split-K refills the wave.
            //
            // NOTE (2026-09-16): this is the FORKED branch, which prefill does
            // not take - `forked` is decode-side. A fused ab+gate election
            // (`matvec_ab_gate`, bit-identical) was tried here and measured
            // nothing because it never ran. Elect it on the branch above if it
            // is ever worth it; at 1024 rows the ab matvec is 0.094 ms a layer
            // (47% of the bus), so it is not.
            let sp = sk_split();
            let done = inv::ab(e, w, sc, stage, h, 2 * hv, n)?
                || n == 1
                    && sp >= 2
                    && e.matvec_f32_sk(
                        &w.ab.buf,
                        h,
                        2 * hv,
                        &sc.d_bi,
                        &mut sc.d_ab,
                        &mut sc.d_skp,
                        &mut sc.d_skc,
                        sp,
                    )?;
            if !done && stage.row_exact {
                // a verify walk: the tick's sub-16-row kernel, row for row
                e.matvec_f32_rows_exact(&w.ab.buf, 0, h, 2 * hv, &sc.d_bi, &mut sc.d_ab, n)?;
            } else if !done {
                e.matvec_f32_raw(&w.ab.buf, h, 2 * hv, &sc.d_bi, &mut sc.d_ab, n)?;
            }
        }
        // g = ssm_a * softplus(a + dt_bias), beta = sigmoid(b) - depends only
        // on d_ab, so it belongs on this branch, not after the join.
        if band.is_none() {
            e.delta_gate_ab(
                &sc.d_ab,
                &w.ssm_a.buf,
                &w.dt_bias.buf,
                &mut sc.d_g,
                &mut sc.d_beta,
                n,
                hv,
            )?;
        }
        e.side_end()?;
    }
    // Without this the qkv matmul's lap swallowed the z + ab work too, and
    // "gdn-proj" read as one 1.109 ms kernel when it is three things. Measured
    // a layer at 1024 rows: z 0.408, ab 0.094, qkv 0.653.
    pm_lap(e, "gdn-ab");
    if !fused_zq {
        bi_matmul(
            e,
            &w.qkv,
            &sc.d_bi,
            bq.then_some(&sc.d_hcq),
            &mut sc.d_qkv,
            n,
            stage,
        )?;
    }
    if let Some(b) = band {
        if forked {
            e.side_join()?;
            stage.forked = false;
        }
        pm_lap(e, "gdn-proj");
        b.run(e, c, w, sc, (&*state, &*win), n)?;
        pm_lap(e, "gdn-recur");
        gdn_norm_out(e, sc, &w.norm.buf, &w.out, false, n, hv, vd, c.eps, stage)?;
        pm_lap(e, "gdn-out");
        return Ok(());
    }
    let mut split_done = false;
    // slot 1060 wrote the operands and the walk's records (gdn_in.rs)
    let mut inpass = false;
    // the runs walk's GDN on slots 1077 / 1078 (gdn_runs.rs)
    let mut runs_in = false;
    pm_lap(e, "gdn-proj");
    match phase {
        Phase::Prefill => {
            inpass = gdn_in::inpass_route(e, c, n, forked, stage.inv);
            let sk = sink.as_deref_mut();
            split_done =
                gdn_in::prefill_inputs(e, c, w, sc, win, n, slot, row0, inpass, cuts, sk, gdn_ord)?;
            inpass &= split_done;
        }
        Phase::PrefillRuns => {
            // A mixed walk's decode rows: the decode tick's per-slot conv step
            // over rows [0, lead) - the UNFUSED entry, so the split+widen below
            // runs once over every row of the walk.
            if lead > 0 {
                let Scratch {
                    d_qkv,
                    d_conv,
                    d_slots,
                    ..
                } = sc;
                e.conv_step_slots(
                    win,
                    d_qkv,
                    &w.conv.buf,
                    d_conv,
                    d_slots,
                    lead,
                    qkv_rows,
                    c.gdn_conv,
                )?;
            }
            // the prompt runs on the single-sequence lane a run where the
            // pack has it (gdn_runs.rs), else the older per-run chain
            let sk = sink.as_deref_mut();
            runs_in = gdn_runs::route(e, c, n, lead, vrows.is_some(), runs)
                && gdn_runs::inputs(e, c, w, sc, win, n, runs, cuts, sk, gdn_ord)?;
            if runs_in {
                (split_done, inpass) = (true, true);
            } else if cuts.is_empty() {
                gdn_runs::conv_legacy(e, c, w, sc, win, runs)?;
            } else {
                return Err(GpuModelError::Unsupported(
                    "qwen4exp: in-walk cuts in a runs walk off slots 1077 / 1078".into(),
                ));
            }
        }
        // conv_step shifts the window itself
        Phase::Decode => e.conv_step(
            win,
            &sc.d_qkv,
            &w.conv.buf,
            &mut sc.d_conv,
            qkv_rows,
            c.gdn_conv,
        )?,
        // same contract, one window per slot. slot 563 folds the q/k/v
        // split+widen below into this kernel's epilogue (the conv row's only
        // consumer), retiring a launch on every GDN layer's critical branch.
        Phase::DecodeBatch => {
            let Scratch {
                d_qkv,
                d_conv,
                d_dq,
                d_dk,
                d_dv,
                d_slots,
                ..
            } = sc;
            // the fused conv+split widens with the interleave map; the tiled
            // lane takes the unfused conv and its own split below
            if w.tiled_heads
                || !e.conv_step_slots_split(
                    win,
                    d_qkv,
                    &w.conv.buf,
                    d_dq,
                    d_dk,
                    d_dv,
                    d_slots,
                    n,
                    qkv_rows,
                    c.gdn_conv,
                    (c.gdn_k_heads, hv, kd, vd),
                )?
            {
                e.conv_step_slots(
                    win,
                    d_qkv,
                    &w.conv.buf,
                    d_conv,
                    d_slots,
                    n,
                    qkv_rows,
                    c.gdn_conv,
                )?;
            } else {
                split_done = true;
            }
        }
    }
    if !split_done {
        if w.tiled_heads {
            if !e.has_q4x_gdn_split_widen_tiled() {
                return Err(GpuModelError::Unsupported(
                    "kernel pack has no q4x_gdn_split_widen_tiled (slot 540) - rebuild packs/cuda"
                        .into(),
                ));
            }
            e.q4x_gdn_split_widen_tiled(
                &sc.d_conv,
                &mut sc.d_dq,
                &mut sc.d_dk,
                &mut sc.d_dv,
                n,
                c.gdn_k_heads,
                hv,
                kd,
                vd,
            )?;
        } else {
            e.q4x_gdn_split_widen(
                &sc.d_conv,
                &mut sc.d_dq,
                &mut sc.d_dk,
                &mut sc.d_dv,
                n,
                c.gdn_k_heads,
                hv,
                kd,
                vd,
            )?;
        }
    }
    pm_lap(e, "gdn-conv");
    // Join before the recurrence: it is the first consumer of both branches.
    if forked {
        e.side_join()?;
        stage.forked = false;
    } else if !inpass {
        // g = ssm_a * softplus(a + dt_bias) with ssm_a = -exp(A_log) folded at
        // load; beta = sigmoid(b). The same expressions as reference::gdn_gates.
        e.delta_gate_ab(
            &sc.d_ab,
            &w.ssm_a.buf,
            &w.dt_bias.buf,
            &mut sc.d_g,
            &mut sc.d_beta,
            n,
            hv,
        )?;
    }
    let mut gn_done = false;
    if let (Phase::PrefillRuns, Some((vr, carry))) = (phase, vrows) {
        spec::verify_gdn_rows(e, c, w, sc, state, vr, carry, runs)?;
        gn_done = true;
    } else if matches!(phase, Phase::PrefillRuns) {
        // A mixed walk's decode rows: one token per slot against its carried
        // state, the decode tick's recurrence entry over rows [0, lead). The
        // gated norm stays unfused (below) - it covers every row of the walk.
        if lead > 0 {
            let Scratch {
                d_dq,
                d_dk,
                d_dv,
                d_g,
                d_beta,
                d_slots,
                d_dattn,
                ..
            } = sc;
            e.gated_delta_recurrent_slots(
                d_dq, d_dk, d_dv, d_g, d_beta, d_slots, state, d_dattn, lead, hv, kd,
            )?;
        }
        if runs_in {
            let sk = sink.as_deref_mut();
            gdn_runs::walk(e, sc, state, runs, hv, kd, cuts, sk, gdn_ord)?;
        } else {
            gdn_runs::recur_legacy(e, sc, state, runs, n, hv, kd)?;
        }
    } else if matches!(phase, Phase::DecodeBatch) {
        // one token per SLOT, each against its own carried state. slot 564
        // folds the gated norm below into this kernel's epilogue: the norm's
        // row is a block's head output, so its reduction is block-local.
        let Scratch {
            d_dq,
            d_dk,
            d_dv,
            d_g,
            d_beta,
            d_slots,
            d_dattn,
            d_zg,
            d_core,
            ..
        } = sc;
        gn_done = e.gated_delta_recurrent_slots_gn(
            d_dq,
            d_dk,
            d_dv,
            d_g,
            d_beta,
            d_slots,
            state,
            d_core,
            d_zg,
            &w.norm.buf,
            None,
            c.eps,
            n,
            hv,
            kd,
        )?;
        if !gn_done {
            e.gated_delta_recurrent_slots(
                d_dq, d_dk, d_dv, d_g, d_beta, d_slots, state, d_dattn, n, hv, kd,
            )?;
        }
    } else {
        // prefill walks `n` tokens of one sequence sequentially; decode is the
        // n == 1 case of that. Same kernel either way, taken at this slot's
        // region of the [slots, heads, D, D] state - at slot 0 that offset is
        // zero, so the single-sequence lane's numerics do not move.
        // The PRE-NORMED, P-split walk (slot 596) where the pack has it: the
        // shipped walk holds a whole state column per thread (255 registers,
        // 2 blocks an SM, 12.57% occupancy on ncu) and runs two shared trees
        // a token. Prefill widths only - the decode tick is n == 1, where the
        // split has nothing to spread and the legacy order is kept.
        // SEGMENT-TILED walk (slot 604) for a 128-wide head: a thread carries
        // 32 state floats instead of slot 596's 8, a head is 4 blocks at 4 an
        // SM, and the gates and norms are one float4 a (token, head) from its
        // pre-pass (bench/gdn_prefill_gb10_bench.cu, 1024 tokens: 2.76 -> 1.11
        // ms a layer). Same class as slot 596 (the dots re-associate), and
        // still a sequential token loop, so the checkpoint spans stay exact.
        // (a batch-invariant prompt walk takes it at one row too: a lone
        // token's prompt then walks as it does packed)
        let seg = (n > 1 || stage.inv)
            && kd == 128
            && vd == kd
            && super::gdn_seg_enabled()
            && e.has_gated_delta_recurrent_seg();
        if seg || (n > 1 && e.has_gated_delta_recurrent_pn() && super::gdn_pn_enabled()) {
            let st_off = slot * hv * kd * kd;
            let ck = sink
                .as_mut()
                .filter(|_| matches!(phase, Phase::Prefill) && !cuts.is_empty());
            match ck {
                None => gdn_walk_rows(e, sc, state, st_off, 0, n, (hv, kd, vd), seg, inpass)?,
                Some(sk) => {
                    // in-walk checkpoints: stop at each cut row, copy the slot's
                    // state into the checkpoint, go on - both walks are
                    // sequential token loops, so the rows land as one call's
                    let mut from = 0;
                    for &(rc, idx) in cuts {
                        gdn_walk_rows(
                            e,
                            sc,
                            state,
                            st_off,
                            from,
                            rc - from,
                            (hv, kd, vd),
                            seg,
                            inpass,
                        )?;
                        let (dst, len) = (sk.state_off(idx, gdn_ord), sk.st_elems);
                        e.copy_region(&*state, st_words(st_off), &mut *sk.pool, dst, len)?;
                        from = rc;
                    }
                    if from < n {
                        gdn_walk_rows(
                            e,
                            sc,
                            state,
                            st_off,
                            from,
                            n - from,
                            (hv, kd, vd),
                            seg,
                            inpass,
                        )?;
                    }
                }
            }
        } else {
            e.gated_delta_recurrent_at(
                &sc.d_dq,
                &sc.d_dk,
                &sc.d_dv,
                &sc.d_g,
                &sc.d_beta,
                state,
                slot * hv * kd * kd,
                &mut sc.d_dattn,
                n,
                hv,
                kd,
            )?;
        }
    }
    if !gn_done {
        pm_lap(e, "gdn-recur");
    }
    // the gated norm lands as the out projection's rows (bi_q.rs)
    gdn_norm_out(
        e,
        sc,
        &w.norm.buf,
        &w.out,
        !gn_done,
        n,
        hv,
        vd,
        c.eps,
        stage,
    )?;
    pm_lap(e, "gdn-out");
    Ok(())
}

/// The routed pair on GGUF expert seats (k-quant / i-quant streams): the
/// qwen35 token-batched MoE class - int8 activations per 32 with f32 block
/// scales, exact int dots - through the `[moe_offload]` slot cache when the
/// layer carries one and this launch's rows fit it (resolve ids -> slots on
/// device, fill the misses from the host mirror, run the unchanged pair
/// over the slot planes with the remapped ids). Otherwise the seats serve
/// directly - VRAM planes, or host-mapped zero-copy over PCIe. Leaves
/// `d_mix` = the top-k-weighted routed output `[n, hidden]`, exactly what
/// the NVFP4 arm leaves.
#[allow(clippy::too_many_arguments)]
/// Column chunk the grouped down (slot 589) walks the output in. The partials
/// plane is [pairs, chunk]: 42 MB at a 4096-row wave against the 419 MB a
/// full-width plane would take, and the chunking costs only a re-stage of
/// activations the block loads anyway.
const MOE_DOWN_CHUNK: usize = 256;

/// Rows from which an UNGROUPED routed down takes the column-tiled kernel
/// (`_cols`) instead of the per-(row, pair) kernel. It used to be 2, and that
/// was never priced at those widths: the GB10 kernel bench
/// (`bench/fnmoe_gb10_bench.cu`, 2026-09-12, UD-IQ3_XXS shape, DRAM-cold) read
/// the production pair at 62.1 us / 148 GB/s at c1 and 496 us / 149 GB/s at c8
/// against `_cols` at 103-162 us and 766-1131 us - slower at both widths - and
/// the verify-walk phase census (2026-09-14) showed the down growing 3.5 ->
/// 9.8 -> 19.3 -> 37.7 ms/walk at 1/2/4/8 rows, where the gate_up pair beside
/// it grew 4.3 -> 7.6 -> 13.6 -> 24.7. The two kernels are bit-exact, so this
/// is a speed election only. Above 16 rows `_cols` keeps its election (the
/// prefill chunks that stay below the grouped rung). `PADDOCK_Q38FN_DOWN_COLS_MIN`
/// pins it for the A/B (2 = the old election).
fn down_cols_min_rows() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_DOWN_COLS_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(17)
    })
}

/// Blocks a `pd_moe_align_bm(bm)` layout needs for `rows` routed pairs over
/// `n_expert` experts: every expert rounds its own count up to a whole block,
/// so the worst case is one partial block per expert on top of the rows.
///
/// Clamped to `rows`, which is the other bound and the binding one whenever a
/// launch touches fewer experts than the pool holds. An expert that takes no
/// row contributes no block (pd_moe_align_kernel scans ceil(count/bm), which
/// is 0 at count 0), and a present expert contributes at most its own count,
/// so the total can never exceed `rows`. Without the clamp a 35-row verify
/// batch over 512 experts asks for a 452-block grid to run 26 blocks of work -
/// the count is only a grid/allocation bound, but an unclamped one makes
/// the grouped arm look absurd at decode widths and is why it was only ever
/// elected for prefill. Prefill is unaffected (at 2050 rows the first term
/// already wins).
/// Widest token wave the W4A4 routed pair runs at once. The partials plane is
/// sized to the walk ([`super::walk_rows`]) up to this, so a prefill
/// walk runs the pair ONCE and every expert's weights stream from DRAM once
/// per walk - the SOTA shape (vLLM runs its fused MoE over up to 32768 tokens
/// a chunk; nobody re-reads the experts inside a batch). A walk wider than the
/// plane runs the pair in token sub-waves of its width (see the Nvf4 arm of
/// the routed MoE), each a full DRAM pass over the experts; it never falls to
/// the W4A16 GEMV, which re-reads every expert per token (a 4096-row walk at
/// 110x a 264-row one).
///
/// The plane's price is n * (k+1) * hidden f32 - 461 MB at 4096 rows, top-10
/// at hidden 2560 - the cost of the fixed-order f32 slot sum (the numerics
/// doctrine; engines that finalize over bf16 pay half, fused-atomic finalizes
/// are not deterministic). Measured on GB10, the MX export, a 16.5K-token
/// prompt: 512-row waves 19.5 s TTFT (57.7 MB), 2048 14.5-14.9 s (231 MB),
/// the whole walk 13.7-14.0 s (461 MB); re-measured when the cap moved from
/// 2048 to the walk (2026-09-30, 32K x 2): 16.6K tokens 11.67 -> 10.99 s,
/// 30.9K 21.57 -> 20.02 s, greedy streams bit-identical. Per 2048-row wave the
/// pair's gate/up alone is one 0.94 GB pass (6.1 ms, flat in the block count -
/// an expert's blocks after its first hit L2), so every extra wave re-pays it.
const NVF4_BS_MAX_ROWS: usize = 32768;

/// The rows a walk of this load carries: the lane's election, or the context
/// where that is shorter - in whole KV pages, so that a walk of them from any
/// row reaches a page boundary (`piece_bound`). A context that ends inside a
/// page is given that page's rows too: at most 15 rows of scratch, and a
/// prompt as long as the context stays one walk.
fn load_walk_rows(max_tokens: usize, elected: usize) -> usize {
    max_tokens.next_multiple_of(BLOCK_TOKENS).min(elected)
}

/// The latest end of the walk that starts at row `a` of a read, in walks of
/// `walk_rows` (whole KV pages: `load_walk_rows`, `cap_walk_rows`): that many
/// rows on, to a KV page boundary, whatever row the read starts on - a piece
/// boundary is where a checkpoint may be filed.
///
/// So a read walks in pieces of a walk from its own first row: a cold prompt at
/// the absolute multiples of it, a resumed one from its resume point, and one
/// that fits a walk is one walk wherever it lies (from a row inside a page the
/// first piece ends on a page, up to 15 rows short of a walk). The pieces used
/// to end at the absolute multiples whatever the read's start, so that a
/// resumed walk met the boundaries the cold walk did. A conversation resumes at
/// a cut inside its last walk, though, where no cold walk has a boundary, and
/// what the split bought there was a second walk: a walk streams every touched
/// expert's planes and the dense planes once however few rows ride it (GB10,
/// the NVFP4 class: a turn of 4,047 new rows went as walks of 3,792 and ~255,
/// and as one walk its first token comes about 50 ms sooner). On a recorded
/// agent session of 21 requests (opencode, 103K new prompt tokens) 15 resumed
/// reads crossed a multiple of 4096 rows - a 16-row walk and then a 1254-row
/// one, 144 rows and then 630 - 46 walks where 38 carry the rows. No read
/// takes more walks than it did, and no walk more rows.
///
/// An exact re-send that is read as its first run was still repeats that run's
/// last walk alone, bit for bit: the walk starts at the resume point or at the
/// checkpoint filed where the piece before it ended (`walk_origin`), which is a
/// piece of the read's own. (Beside decoding requests a read walks in spans,
/// `chunk_rows`, as it always did; what holds between a walk and its spans is
/// `gpu_qwen4exp_batch_inv`'s to say.)
fn piece_bound(walk_rows: usize, a: usize) -> usize {
    debug_assert!(walk_rows >= BLOCK_TOKENS && walk_rows.is_multiple_of(BLOCK_TOKENS));
    (a + walk_rows) / BLOCK_TOKENS * BLOCK_TOKENS
}

fn grp_align_blocks(rows: usize, n_expert: usize, bm: usize) -> usize {
    (rows + n_expert * (bm - 1)).div_ceil(bm).min(rows)
}

/// Entries the moe_align_bm sorted arrays need for `pairs` routed pairs at
/// any group size the election can pick (`kq_moe_group_for`: 8 or 16) - the
/// largest of blocks x bm, which is the LARGEST bm's, not the smallest's.
fn moe_sorted_capacity(pairs: usize, n_expert: usize) -> usize {
    [8usize, 16]
        .iter()
        .map(|&bm| grp_align_blocks(pairs, n_expert, bm) * bm)
        .max()
        .unwrap_or(0)
}

/// Whether the mix `w` reads its normalized state through the rebuild
/// consumers at `n` rows (slots 607 / 608): its inject is a separate f32
/// matvec and its up + mix takes the single-launch rebuild rung. `combine`
/// (which then stores no state) and `hc_mix_pass` (which then has none to
/// read) decide on this one predicate.
fn hc_takes_rn(
    e: &GpuExecutor,
    w: &HcW,
    n: usize,
    hc: usize,
    hidden: usize,
    stage: &DenseStage,
) -> bool {
    w.inject_rows == 0
        && w.inject
            .as_ref()
            .is_some_and(|wi| wi.buf.len() >= hc * hc * hidden)
        && w.up.takes_hcmix_rn(e, n, hc, hidden, stage)
}

/// Whether the combine before the rebuilt mix `w` also folds that mix's inject
/// into its norm pass (slot 609): a [hc][hc * hidden] f32 inject at hc 4, and
/// scratch for its partials. A re-association of the matvec's dot, so it has
/// its own switch.
fn hc_inj_fold_ok(
    e: &GpuExecutor,
    w: &HcW,
    n: usize,
    hc: usize,
    hidden: usize,
    injp_len: usize,
) -> bool {
    hc == 4
        && super::hc_inj_fold_enabled()
        && e.has_q4x_combine_norm_q8mmq_nsi()
        && injp_len >= n * hc * hc
        && w.inject
            .as_ref()
            .is_some_and(|wi| wi.buf.len() == hc * hc * hidden)
}

/// One span of a single-sequence GDN prefill walk, rows `from..from + len`:
/// slot 604's segment-tiled walk when `seg`, slot 596's P-split walk
/// otherwise. Both are sequential token loops, so spans compose exactly.
#[allow(clippy::too_many_arguments)]
fn gdn_walk_rows(
    e: &GpuExecutor,
    sc: &mut Scratch,
    state: &mut CudaSlice<f32>,
    st_off: usize,
    from: usize,
    len: usize,
    (hv, kd, vd): (usize, usize, usize),
    seg: bool,
    // slot 1060 wrote the walk's records into `d_dnrn` (gdn_in.rs)
    gp_ready: bool,
) -> Result<(), GpuModelError> {
    if gp_ready {
        e.gated_delta_recurrent_seg_gp_rows(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_dnrn,
            state,
            st_off,
            &mut sc.d_dattn,
            from,
            len,
            hv,
            kd,
        )?;
    } else if seg {
        e.gated_delta_recurrent_seg_rows(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_g,
            &sc.d_beta,
            state,
            st_off,
            &mut sc.d_dattn,
            &mut sc.d_dnrn,
            from,
            len,
            hv,
            kd,
        )?;
    } else {
        e.gated_delta_recurrent_pn_rows(
            &sc.d_dq,
            &sc.d_dk,
            &sc.d_dv,
            &sc.d_g,
            &sc.d_beta,
            state,
            st_off,
            &mut sc.d_dattn,
            &mut sc.d_dnrn,
            from,
            len,
            hv,
            kd,
            vd,
        )?;
    }
    Ok(())
}

/// YaRN parameters for this family: plain rope, theta 1e7, no scaling.
/// `ext_factor = 0` makes the correction band inert - the pack kernel's way of
/// saying "no YaRN", which is what a `rope_parameters` dict with no scaling
/// means.
fn yarn_params(c: &Qwen4ExpConfig) -> (f32, f32, f32, f32, f32, f32) {
    let theta_scale = c.rope_theta.powf(-2.0 / c.rotary_dim as f32);
    (theta_scale, 1.0, 0.0, 1.0, 0.0, 1.0)
}

fn bf16_plane(
    exec: &Arc<GpuExecutor>,
    st: &ShardedSafetensors,
    name: &str,
    n: usize,
    k: usize,
) -> Result<QuantTensor, GpuModelError> {
    let raw = bf16_bytes(st, name, n * k)?;
    Ok(QuantTensor {
        bytes: exec.to_device_u8(raw).map_err(GpuModelError::from)?,
        ty: GgmlType::Bf16,
        dims: vec![k, n],
    })
}

/// The rebuild planes' norm prefixes in a walk scratch: each mix's (1+w)
/// weight, once per scratch (the main lane's and the decode lane's).
fn hcaux_init(
    exec: &GpuExecutor,
    cfg: &Qwen4ExpConfig,
    layers: &[Qwen4ExpLayer],
    sc: &mut Scratch,
) -> Result<(), GpuModelError> {
    if !sc.d_hcaux.is_empty() {
        let hw = cfg.hc_width();
        for (li, l) in layers.iter().enumerate() {
            exec.copy_region(&l.attn_hc.norm.buf, 0, &mut sc.d_hcaux[2 * li], 0, hw)?;
            exec.copy_region(&l.mlp_hc.norm.buf, 0, &mut sc.d_hcaux[2 * li + 1], 0, hw)?;
        }
    }
    Ok(())
}

/// The staging the dense planes' batch > 1 arms take, for walks of up to
/// `rows` rows. The widest activation any dense plane reads is the 4-stream
/// state.
fn dense_stage(
    exec: &GpuExecutor,
    cfg: &Qwen4ExpConfig,
    rows: usize,
    kq_lanes: bool,
) -> Result<DenseStage, GpuModelError> {
    let mut stage = DenseStage::alloc(exec, rows, cfg.hc_width(), cfg.vocab, kq_lanes)?;
    // Qwen4's bf16-plane lanes under the exact verify (not Flash-Next)
    stage.exact_band = cfg.qwen4 && !kq_lanes && spec::verify_exact_on();
    stage.wide_decode = super::wide_decode_lane(cfg.qwen4);
    if super::dense_class_from_env().images() {
        stage.rooms = exec.stream_rooms()?;
    }
    Ok(stage)
}

impl Scratch {
    fn new(
        e: &Arc<GpuExecutor>,
        c: &Qwen4ExpConfig,
        // rows per walk: every per-row plane
        t: usize,
        // the context: only the identity block table over the KV spans it
        ctx: usize,
        slots: usize,
        // the GGUF lane's k-quant dense planes (the hc rebuild / mmq-combine
        // planes, the low-M arm's absence)
        kq_lanes: bool,
        // a Q8_0 / k-quant expert seat anywhere (trunk or MTP head): its walks
        // read int8 activations - ~15 KB per token of max_ctx (2 GB at 128k),
        // so a stub when no seat reads them
        q8_experts: bool,
        // an NVFP4 expert seat - the only seat the W4A4 pair (slot 631) reads
        nvf4_experts: bool,
    ) -> Result<Self, GpuModelError> {
        let nvf4_lane = nvf4_experts;
        // QSA planes: scores for as many rows as fit QSA_SCORE_BYTES at this
        // context's block count
        let qsa_cap = ctx.div_ceil(QSA_BLOCK).max(1);
        let qsa_k = (c.idx_budget / c.idx_compress.max(1)).max(1);
        let qsa_rb = (qsa::QSA_SCORE_BYTES / (qsa_cap * 4))
            .max(qsa::QSA_SCORE_MIN_ROWS)
            .clamp(1, t.max(1));
        let (h, hw, hc) = (c.hidden, c.hc_width(), c.hc_count);
        let kv_dim = c.n_kv_heads * c.head_dim;
        let q_dim = c.n_heads * c.head_dim;
        let vdim = c.gdn_v_heads * c.gdn_v_dim;
        let kdim = c.gdn_v_heads * c.gdn_k_dim;
        let mut lowm_refused = false;
        let d_lowm_warm: CudaSlice<f32> = {
            // slot 544 stores a full 64-row TILE, not 64 scalars: memcheck
            // flags a 4-byte write 1 past a 64-float y here, which fails
            // the whole load under compute-sanitizer. Slack, not 64.
            let mut yd: CudaSlice<f32> = e.alloc(256)?;
            // Warm up only where the arm can exist at all. Two gates, both
            // structural rather than discovered by launching:
            //   - the pack nulls slots 543/544 on every die but sm_100 (the
            //     kernel is tcgen05/TMEM), so `has_lowm` is the per-device
            //     truth - a 5060 Ti used to see "warm-up refused (801)" on
            //     every Flash-Next load for an arm it could never take;
            //   - the arm consumes `DensePlane::Dual` (the safetensors
            //     lane's bf16+f16 twin); the GGUF lane's dense planes are
            //     k-quant, so there is nothing for it to serve there.
            // A pack that has the entry and still refuses is the case worth
            // a warning: that is a real launch failure on a die the pack
            // claims to serve, and the lane goes off rather than the model.
            if !kq_lanes && e.has_lowm() {
                let w = e.f16_to_device(&vec![half::f16::from_f32(0.0); 64 * 128])?;
                let xd: CudaSlice<f32> = e.alloc(128)?;
                match e.lowm_warmup(&w, &xd, &mut yd) {
                    Ok(_) => e.synchronize()?,
                    Err(err) => {
                        lowm_refused = true;
                        tracing::warn!(
                            "qwen4exp: low-M cluster warm-up refused ({err}) - lane off"
                        );
                        eprintln!("[q4x] low-M cluster warm-up refused ({err}) - lane off");
                    }
                }
            } else {
                lowm_refused = true;
                tracing::debug!(
                    "qwen4exp: low-M cluster arm absent (pack entry {}, k-quant dense planes {}) - arm off",
                    e.has_lowm(),
                    kq_lanes
                );
            }
            yd
        };
        // a prompt walk's hc state in f16, and what its mixes then need to run
        // in one launch each
        let h16 = e.has_hc_h16() && hc::hc_h16_enabled();
        let hc_room = if h16 && !kq_lanes {
            e.f16_hc_room(t, super::hc_shape(c))?
        } else {
            None
        };
        let moe_walk = if nvf4_lane && hc_room.is_some() {
            e.nvf4_moe_walk_room(t, super::moe_shape(c))?
        } else {
            None
        };
        let attn_walk = match &hc_room {
            Some(_) => attn_walk::room(e, c, t, slots)?,
            None => None,
        };
        let halves = match &hc_room {
            Some(_) => Some(Halves::new(e, c, t)?),
            None => None,
        };
        Ok(Self {
            d_tok: e.alloc_u32(t)?,
            d_pos: e.alloc_u32(t)?,
            d_mrope: e.alloc_u32(4 * t)?,
            d_slots: e.alloc_u32(t)?,
            d_idx_qk: e.alloc(t * (c.idx_heads + c.idx_kv_heads) * c.idx_head_dim)?,
            d_idx_q: e.alloc(t * c.idx_heads * c.idx_head_dim)?,
            d_idx_stage: e.alloc(t * c.idx_head_dim)?,
            d_idx_spos: e.alloc_u32(4 * t)?,
            d_idx_bpos: e.alloc_u32(4 * t)?,
            d_qsa_scores: e.alloc(qsa_rb * qsa_cap)?,
            d_qsa_gmax: e.alloc_u32(if e.has_qsa_gmax() {
                qsa_rb * qsa_cap.div_ceil(16)
            } else {
                1
            })?,
            d_qsa_sel: e.alloc_u32(t * qsa_k)?,
            d_qsa_cnt: e.alloc_u32(t)?,
            d_qsa_po: e.alloc(t * q_dim)?,
            d_qsa_pml: e.alloc(t * c.n_heads * 2)?,
            qsa_room: qsa_row::room(e, c)?,
            qsa_rb,
            d_x: e.alloc(t * h)?,
            d_h: e.alloc(t * hw)?,
            d_h16: h16.then(|| e.alloc_f16(t * hw)).transpose()?,
            h16: false,
            d_xn: e.alloc(t * hw)?,
            halves,
            out_h16: false,
            hc_room,
            hc_words: if kq_lanes
                || !super::dense_class_from_env().images()
                || paddock_models::dev_var_os!("PADDOCK_Q38FN_DUMP").is_some()
            {
                None
            } else {
                e.nvf4_hc_chain_words(super::hc_shape(c))?
            },
            // + hc: the folded inject rows land in this plane's tail at batch 1
            d_m: e.alloc(t * c.hc_lowrank + c.hc_count)?,
            d_gate: e.alloc(t * hw)?,
            d_bi: e.alloc(t * h)?,
            d_inj: e.alloc(t * hc)?,
            d_mix: e.alloc(t * h)?,
            d_qkv: e.alloc(t * c.gdn_qkv_rows())?,
            d_zg: e.alloc(t * c.gdn_z_rows())?,
            d_ab: e.alloc(t * 2 * c.gdn_v_heads)?,
            d_g: e.alloc(t * c.gdn_v_heads)?,
            d_beta: e.alloc(t * c.gdn_v_heads)?,
            d_conv: e.alloc(t * c.gdn_qkv_rows())?,
            d_dq: e.alloc(t * kdim)?,
            d_dk: e.alloc(t * kdim)?,
            d_dv: e.alloc(t * vdim)?,
            d_dattn: e.alloc(t * vdim)?,
            d_core: e.alloc(t * vdim)?,
            d_qg: e.alloc(t * c.attn_q_rows())?,
            d_q: e.alloc(t * q_dim)?,
            d_agate: e.alloc(t * q_dim)?,
            d_k: e.alloc(t * kv_dim)?,
            d_v: e.alloc(t * kv_dim)?,
            d_qn: e.alloc(t * q_dim)?,
            d_kn: e.alloc(t * kv_dim)?,
            d_attn: e.alloc(t * q_dim)?,
            d_sinks: e.alloc_no_sinks(c.n_heads)?,
            // + 1 row: the folded shared-expert gate
            // (a row's stride: the stream's whole tiles of 16)
            d_logits: e.alloc(t * (c.n_expert + 1).next_multiple_of(16))?,
            // slot 596's norms take 2 floats a (token, head), slot 604's
            // pre-pass 4 ({exp(g), beta, q norm, k norm})
            d_dnrn: e.alloc(t * c.gdn_v_heads * 4)?,
            // down z-split partials: [rows<=64][ceil(k/2)][embd], or those of
            // a one-launch walk: [rows<=64][k][embd]
            d_moe_part: e.alloc(crate::gpu::MOE_BAND_ROWS * c.n_active * c.hidden)?,
            // decode-only scratch: 64 rows x heads x S<=16 x (256+2) ~ 25 MB
            d_fmha_part: e.alloc(64 * c.n_heads * 16 * (256 + 2))?,
            // slot-544 contract: the low-M kernel's first cluster launch
            // must happen on a quiet context (cluster_fork_probe law) -
            // here, at model build, before any fork or capture exists.
            d_lowm_warm,
            lowm_refused,
            d_zero_bias: e.alloc(c.n_expert)?,
            // widest split-K out_dim this model routes is the router row set
            // sized by the RUNTIME split (env can raise it above the const;
            // the 0-const sized a zero-length scratch and split-8 panicked)
            d_skp: e.alloc((c.n_expert + 1) * (sk_split().max(2) as usize))?,
            d_skc: e.alloc_u32(c.n_expert + 1)?,
            d_idx: e.alloc_u32(t * c.n_active)?,
            d_gu_cols: e.alloc_u32(2 * (1 + t * c.n_active))?,
            d_route_tk: e.alloc_u32(crate::gpu::ROUTE_FRONT_TICKETS)?,
            d_xq: e.alloc_i8(if q8_experts { t * h } else { 1 })?,
            d_xs: e.alloc(if q8_experts { t * h / 32 } else { 1 })?,
            d_ssums: e.alloc(if q8_experts {
                t * h.max(c.n_active * c.moe_ff) / 16
            } else {
                1
            })?,
            d_fq: e.alloc_i8(if q8_experts {
                t * c.n_active * c.moe_ff
            } else {
                1
            })?,
            d_fs: e.alloc(if q8_experts {
                t * c.n_active * c.moe_ff / 32
            } else {
                1
            })?,
            // moe_align CSR: max_blocks = ceil((rows + n_expert*(bm-1))/bm).
            // The block COUNT peaks at the smallest group (bm = 8), but the
            // sorted arrays carry bm entries per block and every expert's
            // padding grows with bm - so their LENGTH peaks at the largest
            // group the election picks (16, `kq_moe_group_for`). Sized at 8 x
            // 8 they were n_expert*8 entries short of a full-height 16-row
            // walk: a 4096-row walk overran them by 4096 entries, silently at
            // 128K context and as an illegal address at 262K (2026-09-24).
            d_msrow: e.alloc_u32(if q8_experts {
                moe_sorted_capacity(t * c.n_active, c.n_expert)
            } else {
                1
            })?,
            d_msslot: e.alloc_u32(if q8_experts {
                moe_sorted_capacity(t * c.n_active, c.n_expert)
            } else {
                1
            })?,
            d_mbexp: e.alloc_u32(if q8_experts {
                grp_align_blocks(t * c.n_active, c.n_expert, 8)
            } else {
                1
            })?,
            d_dpart: e.alloc(if q8_experts {
                t * c.n_active * MOE_DOWN_CHUNK
            } else {
                1
            })?,
            // W4A4 routed arm (slot 631), PREFILL widths only: the activation
            // pair and the pair's nvf4 intermediate. Sized on the nvf4 seat,
            // so a k-quant lane pays one byte each.
            d_xq4: e.alloc_i8(if nvf4_lane { t * c.hidden / 2 } else { 1 })?,
            d_xs4: e.alloc_u8(if nvf4_lane { t * c.hidden / 16 } else { 1 })?,
            xq4_ready: false,
            moe_walk,
            attn_walk,
            d_nfq: e.alloc_u8(if nvf4_lane {
                grp_align_blocks(t * c.n_active, c.n_expert, 32) * 32 * (c.moe_ff / 2)
            } else {
                1
            })?,
            d_nfs: e.alloc_u8(if nvf4_lane {
                grp_align_blocks(t * c.n_active, c.n_expert, 32) * 32 * (c.moe_ff / 16)
            } else {
                1
            })?,
            d_nvf4_part: e.alloc(if nvf4_lane {
                t.min(NVF4_BS_MAX_ROWS) * (c.n_active + 1) * h
            } else {
                1
            })?,
            // (whatever the trunk's seats: a draft head's may be FP8)
            moe_band: if super::moe_band_on() {
                e.moe_band_room((h, c.moe_ff, c.n_expert, c.n_active))?
            } else {
                None
            },
            d_srow32: e.alloc_u32(if q8_experts || nvf4_lane {
                grp_align_blocks(t * c.n_active, c.n_expert, 32) * 32
            } else {
                1
            })?,
            // the W4A4 pair reads the SAME bm=32 CSR, so all THREE planes
            // follow the same condition - changing only `d_srow32` left these
            // two at length 1 on the safetensors lane while moe_align wrote
            // nb*32 and nb entries into them (the second illegal address this
            // arm produced)
            d_sslot32: e.alloc_u32(if q8_experts || nvf4_lane {
                grp_align_blocks(t * c.n_active, c.n_expert, 32) * 32
            } else {
                1
            })?,
            d_bexp32: e.alloc_u32(if q8_experts || nvf4_lane {
                grp_align_blocks(t * c.n_active, c.n_expert, 32)
            } else {
                1
            })?,
            d_sfq: e.alloc_i8(if q8_experts {
                grp_align_blocks(t * c.n_active, c.n_expert, 32) * 32 * c.moe_ff
            } else {
                1
            })?,
            d_sfs: e.alloc(if q8_experts {
                grp_align_blocks(t * c.n_active, c.n_expert, 32) * 32 * (c.moe_ff / 32)
            } else {
                1
            })?,
            d_emap: e.alloc_u32(if q8_experts { 2 * c.n_expert } else { 1 })?,
            d_hcaux: if kq_lanes && e.has_q4x_hc_rebuild() {
                (0..2 * c.n_layer)
                    .map(|_| e.alloc(c.hc_width() + t * c.hc_count))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                Vec::new()
            },
            d_injp: e.alloc(if kq_lanes && e.has_q4x_combine_norm_q8mmq_nsi() {
                t * c.hc_count * c.hc_count
            } else {
                1
            })?,
            d_hcq: e.alloc_u8(if kq_lanes && e.has_q4x_combine_norm_q8mmq() {
                super::hc_preq_bytes(c.hc_width(), t.min(super::HC_PREQ_MAX_ROWS))
            } else {
                1
            })?,
            d_topw: e.alloc(t * c.n_active)?,
            d_act: e.alloc(t * c.n_active * c.moe_ff)?,
            d_par: e.alloc_u32(t.max(1) * 4)?,
            d_tpar: e.alloc_u32(t.max(1) * 4)?,
            d_ids: e.alloc_u32(t.max(1))?,
            d_shg: e.alloc(t * c.shared_ff)?,
            d_shu: e.alloc(t * c.shared_ff)?,
            d_shd: e.alloc(t * h)?,
            d_shgate: e.alloc(t)?,
            d_emb: e.alloc(t * c.ple_embed)?,
            d_ple_ids: e.alloc_u32(t * c.ple_heads())?,
            d_run_off: e.alloc_u32(slots.max(1))?,
            d_run_len: e.alloc_u32(slots.max(1))?,
            d_run_slot: e.alloc_u32(slots.max(1))?,
            d_run_cont: e.alloc_u32(slots.max(1))?,
            d_run_cut_row: e.alloc_u32(3 * slots.max(1))?,
            d_run_cut_blob: e.alloc_u32(3 * slots.max(1))?,
            d_run_offs: e.alloc_u32(slots.max(1) + 1)?,
            d_tile_row0: e.alloc_u32(t / PD_APF_TQ + slots.max(1) + 1)?,
            d_tile_slot: e.alloc_u32(t / PD_APF_TQ + slots.max(1) + 1)?,
            d_pkey: e.alloc(t * hw)?,
            d_pval: e.alloc(t * h)?,
            d_gdn_ext_in: e.alloc(2 * (c.gdn_conv - 1) * c.gdn_qkv_rows())?,
            d_gdn_ext_out: e.alloc(2 * (c.gdn_conv - 1) * c.gdn_qkv_rows())?,
            d_ple_ext_in: e.alloc(2 * (c.ple_conv - 1) * PLE_DILATION * hw)?,
            d_ple_ext_out: e.alloc(2 * (c.ple_conv - 1) * PLE_DILATION * hw)?,
            d_pkn: e.alloc(t * hw)?,
            d_pqn: e.alloc(t * hw)?,
            d_pgv: e.alloc(t * hw)?,
            d_pconv: e.alloc(t * hw)?,
            // one row per SLOT: the batched tick emits a distribution per live
            // sequence. Sized by slots, not max_tokens - a 248320-wide vocab at
            // 4096 rows would be 4 GB.
            d_fin: e.alloc(slots * h)?,
            d_out: e.alloc(slots * c.vocab)?,
            d_band: e.alloc(slots * c.vocab)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Generator: the serving seam.
//
// Until this existed, `qwen4_exp` appeared in `gpu_model/` and nowhere else -
// no reference from paddock-runner or paddock-api. That is why
// this lane had no board cell: every number it could report came from a bare
// forward loop, while every rival number is `aiperf` against an OpenAI-
// compatible server carrying HTTP, scheduling, sampling and detokenisation.
// The two are not the same measurement, so neither the c1 nor the c32 figure
// was ever comparable to the bar.
//
// The pack was already slot-aware (`pd_gated_delta_recurrent_slots` grids
// (n_heads, batch); `kv_append_batch` and the decode attention take slot
// vectors), and `decode_step_batch` is gated by
// `batched_slots_match_single_slot_runs`. So this is a seam, not a rewrite.
mod attn;
mod attn_walk;
mod bi_q;
mod chunked;
mod gdn_band;
mod gdn_in;
mod gdn_runs;
mod gdn_state;
mod gdn_walk;
mod hc;
mod inv;
mod lane;
mod moe_kq;
mod moe_layer;
mod moe_q8;
mod moe_walk;
mod mtp;
mod multimodal;
mod ple;
mod ple_layer;
mod probes;
mod qsa;
mod qsa_row;
mod sample;
mod spec;
mod wave;

fn q4x_gen_err(e: GpuModelError) -> crate::generator::GenError {
    crate::generator::GenError::Backend(e.to_string())
}

mod generator_impl;
use moe_q8::{Q8Wide, f8g_moe_routed, q8_moe_routed};
pub(crate) use probes::pm_lap;
use probes::{Dump, PHASE_MS, PhaseMs, phase_ms_on};
use qsa::{kv_append, qsa_attend, qsa_attend_selected, qsa_index, qsa_takes};

#[cfg(test)]
mod tests;
