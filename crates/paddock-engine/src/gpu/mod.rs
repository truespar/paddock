//! GPU execution building blocks: device weight store, per-op kernel calls,
//! GEMM. The gpu_model module assembles these into model graphs.
//!
//! cuBLAS is the vendor-baseline GEMM permitted by the kernel policy; our own
//! quantized GEMM kernels replace it where it can't go (fused dequant paths).
//!
//! Split into op-domain submodules: one `impl GpuExecutor` block per file.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use paddock_kernels::KernelPack;
use paddock_kernels::abi::KernelTableV1;

mod arch;
/// Public for `ts_flags` - the whisper timestamp grammar's per-row bits are
/// built host-side (see `gpu_model::whisper::ts_state`) and consumed by the
/// kernel, so both halves have to name the same constants.
pub mod asr;
mod attention;
mod attn_gate16;
mod attn_paged;
mod attn_rows;
mod attn_verify;
mod b12;
mod b8;
pub use b12::{B12_MAX_ROWS, B12Plane};
pub use qwen4exp::{GdnBlkPart, GdnRuns, Q4xHcOut, Q4xHcPlanes};
mod basic_ops;
mod batch_ops;
mod bf16;
mod canvas;
mod clef;
mod cohere_asr;
mod cols;
pub use cohere_asr::{CaAttn, CaGvOut, CaIn, CaW8Out};
mod clef_vision;
mod dash;
mod deltanet;
mod dense_pred;
mod dit;
mod doclayout;
mod embedding_gemma2;
pub use embedding_gemma2::{EG2_ATTN_ROWS, EG2_LAYERS, EG2_TILE_SHIFT, EG2_WIDTH, mmq_bytes};
mod embedding_gemma2_audio;
mod gemma4u;
pub use gemma4u::{G4U_FRAME, G4U_PATCH};
mod gemma4v;
pub use embedding_gemma2_audio::{EG2A_HOP, EG2A_MEL, EG2A_WIDTH, Eg2aMelTables, Eg2aSeam};
mod encoder;
pub use encoder::{ENC_ATTN_QTILE, ENC_ATTN_TILE_SHIFT};
mod error;
mod fp4;
mod fp8;
mod fp8_tiled;
mod fused_gemv;
mod graph;
mod hadamard;
mod hc_chain;
pub use hc_chain::{F16HcMix, F16HcRoom, HcChain, MixedRows};
mod head_pick;
mod hyv4draft;
mod hyv4flash;
mod inkling2;
mod inkling2_draft;
mod inkling2_prefix;
mod kolibri11;
mod mistral5;
mod mla;
pub use cols::{Cols, Land};
pub use hyv4draft::{HY4D_CHAIN, HY4D_NEAR, HY4D_PICK, Hy4dChain, Hy4dKept, Hy4dRows, hy4d_token};
pub use hyv4flash::{HY4_TURN_PART, HY4_WIDTH, Hy4Into, Hy4Land, Hy4Read};
pub use kolibri11::{UNION_CAP, UNION_ROWS};
pub use mistral5::{M5_MQA_PART_ROW, M5_TOP2_PART_ROW, M5Gates, M5Runs};
pub use mla::{
    IPOOL_KEY, IPOOL_RING, IndexPool, MLA_BLOCK, MLA_ROW, MlaRows, MlaSees, MlaValue, mla_part,
};
mod inkling2_vision;
mod spec_ops;
mod spec_tree;
pub use attention::PfQ;
pub use b8::{B8Plane, PlaneWords, b8_to_bf16, bf16_to_b8};
pub use canvas::CanvasStatus;
pub use hadamard::HadamardGdnHeads;
pub use head_pick::{HEAD_PICKS, HeadCopy, bf16_to_head_copy, head_copy_bytes};
pub use inkling2::{
    INKLING2_KV_F32, Inkling2Act, Inkling2AttnOut, Inkling2Experts, Inkling2KvLayout,
    Inkling2PrepKv, Inkling2PrepQ, Inkling2Q8Experts, Inkling2Sorted,
};
mod host_plane;
pub use host_plane::{HostMappedKq, HostMirror};
pub use muse_tower::Rope2dTable;
mod moe_cache;
pub use moe_cache::{
    ExpertCache, MOE_CACHE_NONE, MoeOffloadCfg, moe_cache_slots_pin, moe_offload, set_moe_offload,
};
mod kquant;
mod kumo;
mod landing;
pub use kumo::{KumoEpi, KumoFuse, KumoHeads, KumoIn};
pub use landing::Stream;
mod diarization;
mod face;
pub mod video;
pub use clef::{ClefIn, ClefQ8, ClefScoreIn};
pub use clef_vision::{ClefPlanMem, ClefResamplePlan, clef_resample_taps};
pub use diarization::{DiarAct, DiarB16Out, DiarEpi, DiarFrontendPlanes, DiarKeys, DiarWeights};
pub use face::{
    ConvGeom, FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, Nhwc, PdFaceStem,
};
mod ocr;
pub use ocr::LayoutOp;
mod types;
pub use kquant::{bf16_to_nvf4, nvf4_to_bf16, q40_to_q8_blocks};
mod mamba;
mod nemotron_asr;
mod nemotron_embed;
pub use nemotron_embed::{NE_EMB_PIC, NE_PATCH_K, NE_TILE_SHIFT, ne_attn_rows};
mod nemotron_parse;
mod nemotron_vl;
mod phonon;
pub use mamba::mamba2_keep_row;
pub use nemotron_asr::{
    NASR_JOBS, NASR_PART_BYTES, NASR_STATE_BYTES, NasrDecoderWeights, NasrEpi, NasrJob, NasrSeg,
    nasr_bytes,
};
pub use nemotron_vl::ResampleAxis;
pub use phonon::{PhEpi, PhExtra, PhHint, PhPro, PhRope, PhWeight};
pub use transcribe::TrW8Out;
mod moe_bs;
mod moe_f8g;
mod moe_mxfp4;
mod moe_q8;
mod q8_gemm;
pub mod qsa;
mod qsa_row;
mod qsa_walk;
pub use qsa_row::{QsaAt, QsaCaches, QsaShape};
pub use qsa_walk::QsaWalk;
mod qwen4exp;
pub use qwen4exp::{HcPlane, HcPlaneMut, ROUTE_FRONT_TICKETS, RouterPlane};
mod ripple;
mod sam3;
mod sam3_memory;
mod sam3_tracker;
mod sam3_video;
pub use sam3_memory::Sam3MemDownIn;
pub use sam3_tracker::{Mlp3, Sam3MaskDownOut};
pub use sam3_video::{Sam3Resize, pil_ksize};
mod sampling;
mod stop_mask;
pub use stop_mask::StopMaskLane;
mod gdn_band;
pub use gdn_band::{GDN_BAND_RUN, GdnBandRun, GdnShape, GdnWeights};
mod gdn_walk;
pub use gdn_walk::{GdnRows, GdnS8, GdnSpan};
mod moe_walk;
pub use moe_walk::{MoeWalkRoom, MoeWalkRows};
mod pf_tile;
pub use pf_tile::{S8Land, S8Plane, S8Rows, s8_top};
mod moe_band;
pub use moe_band::{BandExperts, MOE_BAND_ROWS, MoeBandRoom};
mod muse_tower;
mod nvf4_dense;
mod nvf4_gs;
mod nvf4_hc_chain;
mod nvf4_moe;
pub use nvf4_hc_chain::{HcBlock, HcShape, Nvf4HcChain, Nvf4HcMix, Nvf4HcWords};
mod nvf4_stream;
pub use nvf4_stream::{StreamPlane, StreamRooms};
mod nvpf;
mod nvpf_r2;
mod ternary;
mod tier_xfer;
mod tp;
pub use tp::{PlanePart, TpDeal, TpLink, TpWire, set_tp_gpus, tp_gpus, tp_link, tp_rows};
mod transcribe;
mod transfer;
mod unified_mem;
mod upload;
mod upload_ring;
mod vae;
mod w16;
mod w16r;
pub use dash::{DASH_BLOCK, DASH_D, DASH_KCAP};
pub use nvpf::{NVPF_MOE_BLOCK, PfNorm, PfQkvOut};
pub use w16r::W16R_BLOCK;

pub use error::GpuError;
pub(crate) use error::from_driver;
use error::{check, drv};
pub(crate) use fp8_tiled::w8_swz_on;
pub use graph::{CapturedGraph, end_capture_no_flags};
pub use moe_f8g::F8gPlane;
pub use types::*;

/// Which lane wins CTA dispatch when the overlap decode lane is forked (`GpuExecutor::new`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum LanePrio {
    Spans,
    Equal,
    Decode,
}

fn lane_prio() -> LanePrio {
    static P: std::sync::OnceLock<LanePrio> = std::sync::OnceLock::new();
    *P.get_or_init(
        || match paddock_models::dev_var!("PADDOCK_LANE_PRIO").as_deref() {
            Ok("decode") => LanePrio::Decode,
            Ok("equal") => LanePrio::Equal,
            _ => LanePrio::Spans,
        },
    )
}

/// Owns the CUDA context, stream, cuBLAS handle, and kernel pack - the
/// execution substrate model graphs build on.
pub struct GpuExecutor {
    /// Set when this executor is one rank of a tensor-parallel group
    /// (`gpu/tp.rs`).
    tp: std::sync::OnceLock<TpLink>,
    /// A fork or sibling of a rank: it has no link of its own, so a walk that
    /// has to sum on it is refused rather than left a part of the answer.
    tp_beside: bool,
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    /// The compute stream; a read to the host lands as `gpu/landing.rs` says.
    pub stream: Stream,
    /// Side stream for event-gated device->host reads: collecting one
    /// batch's pooled output must not queue behind the next batch's kernels
    /// on the compute stream (the encoder pipelines submits).
    copy_stream: Stream,
    /// Second COMPUTE stream for decode-tick sub-DAG overlap (gemma4 A4B:
    /// the shared dense-FFN branch runs beside the routed MoE branch; both
    /// read post-attention x, and meet at the two-branch tail). Same
    /// greatest priority as `stream` - the short branch it carries must
    /// dispatch promptly, not queue behind a full routed wave.
    side_stream: Stream,
    /// Least-priority stream for L2 prefetches (slot 1095): a few warps
    /// staging the next GEMVs' weights while the compute stream runs
    /// latency-bound glue. Forked by `l2_prefetch`, joined by `pf_join`.
    pf_stream: Stream,
    /// The prefetch stream's latest completion event, for `pf_join`.
    pf_pending: std::sync::Mutex<Option<cudarc::driver::CudaEvent>>,
    /// When set, `stream_ptr()` hands out `side_stream` - flipped by the
    /// side_fork/side_end guard around the forked branch's launches.
    /// Atomic (not Cell) because the executor is shared across threads;
    /// in practice only the model walk's thread touches it.
    side_armed: std::sync::atomic::AtomicBool,
    /// muse-glimmer's output gate armed into the paged prefill attention
    /// (attn_gate16.rs): the gate's f32 rows and wo's bf16 input rows
    attn_gate16: std::sync::Mutex<Option<(u64, u64, Option<u64>)>>,
    /// A dense i-quant plane was loaded here. INTERIM seam for the missing
    /// i-quant mma tile lane: prefill over 64 rows then needs the row-major
    /// int8 activations as well as the mmq tiles (qwen35/ops.rs
    /// `prefill_quant`), and only the loader knows a plane's type. Goes
    /// with the tile lane when it lands.
    dense_iq_seen: std::sync::atomic::AtomicBool,
    /// A dense i-quant plane whose rows are not whole super-blocks (IQ4_NL's
    /// flat 32-block rows) was loaded: the tile rung cannot take it, so the
    /// over-64-row producers must keep the row-major int8 pair even on a pack
    /// that carries the i-quant tile marker.
    dense_iq_flat_seen: std::sync::atomic::AtomicBool,
    /// The family loading through this executor applies the activation
    /// rotation a `prism.hadamard.*` file asks for. Every GGUF weight loader
    /// refuses such a file until this is set (`rotated_basis_guard`): the
    /// tensor directory of a rotated-basis file looks ordinary, so a family
    /// that never heard of the contract would load it and compute noise.
    rotated_basis_ok: std::sync::atomic::AtomicBool,
    /// The forked branch's parked events, oldest first: `side_mark` /
    /// `side_end` record them, `side_join` stream-waits the latest (the side
    /// stream runs in order, so everything) and `side_join_first` the oldest
    /// before their consumers launch. Parked here so an event outlives graph
    /// capture until its wait is recorded.
    side_pending: std::sync::Mutex<Vec<cudarc::driver::CudaEvent>>,
    // Keeps the library loaded (the table points into it) when the pack was
    // dlopen'd, and names the source in preflight's refusal either way.
    pack: std::sync::Arc<KernelPack>,
    kernels: KernelTableV1,
    /// Device SM count - launch-shape heuristics (attention split fill) scale
    /// with it instead of baking one card's geometry into a constant.
    sm_count: usize,
    /// Compute capability (major, minor) - kernel-class routing (e.g. the
    /// sm_120a block-scale MoE) keys on it.
    cc: (u32, u32),
    /// Unified-memory (integrated) die - DGX Spark GB10, Jetson: the GPU has
    /// no memory of its own, so "free VRAM" is an OS question, not a driver
    /// one. Read at construction from CU_DEVICE_ATTRIBUTE_INTEGRATED, never
    /// inferred from the compute capability (`device_mem_info` explains).
    integrated: bool,
    /// Hard VRAM budget in bytes (0 = none). Set once by the runner from its
    /// config file (`vram_budget`, the manager writes it at admission) before
    /// the model loads. Every free-VRAM sizer goes through `vram_headroom`,
    /// which clamps device-free to `budget - ledger` - so two runners each
    /// keep to their granted slice instead of both sizing against the same
    /// shared "free" and summing past the card, which froze the machine.
    vram_budget: std::sync::atomic::AtomicU64,
    /// One reusable host->device staging buffer for the whole load, grown to
    /// the largest tensor seen and released by `release_staging` when the load
    /// stamps its weight line.
    ///
    /// It used to be a fresh `clone_htod` per tensor, and that is a
    /// fragmentation engine: every weight plane was allocated while a
    /// same-sized staging buffer sat beside it, and the staging was then freed
    /// - so each hole ended up between two live planes, and `cuMemPoolTrimTo`
    ///   can only return a block when nothing in it is live. Thousands of
    ///   tensors, thousands of holes. Measured retained-not-live across families
    ///   before this: gemma-4-31B 4.85 GB (14.6% of live), qwen3.8-27B 2.12 GB
    ///   (7.6%), against ~0.5-0.8 GB on loads that happen to do less repacking.
    ///   One buffer reused means zero interleaved frees during load.
    ///
    /// Mutex rather than RefCell because `GpuExecutor` is shared across
    /// threads; re-entrancy is not a concern because no `with_staged_raw`
    /// closure calls back into it (all ten call sites are sequential).
    staging: std::sync::Mutex<Option<cudarc::driver::CudaSlice<u8>>>,
    /// Grow-only scratch for the e4m3 intermediate inside `q8_0_to_f8w_lin`.
    ///
    /// The Q8 -> e4m3 -> tile-linear chain used to allocate the e4m3 plane,
    /// allocate the linear output above it, then drop the e4m3 - leaving a hole
    /// under a live plane that `cuMemPoolTrimTo` can never return. Per tensor,
    /// every layer. Measured on gemma-4-31B: the f8a phase strands 4.06 GB, of
    /// which the repack is ~1.6 GB and the fused-qkv build ~1.2 GB
    /// (`PADDOCK_NO_F8LIN=1` -> 3.37 GB, `PADDOCK_G4_NO_QKVFUSE=1` -> 3.74,
    /// both -> 1.16, against a 0.89 floor with the whole phase off).
    ///
    /// Because the intermediate never escapes `q8_0_to_f8w_lin` - the repack
    /// reads it by in_dim/out_dim, not by length - this one can be oversized
    /// and reused for every tensor, unlike a recycled `RepackedMxfp4` handed
    /// back to a caller that reads `data.len()`. One buffer, grown once,
    /// released with the staging at the end of load. An earlier attempt kept a
    /// pool of eight exact-sized planes instead and REGRESSED qwen35 (1.15 ->
    /// 2.52 GB), because releasing eight large planes at the end is the same
    /// batch-free antipattern one level down.
    conv_scratch:
        std::sync::Mutex<Option<(cudarc::driver::CudaSlice<u8>, cudarc::driver::CudaSlice<u8>)>>,
    /// Unified-memory dies only: the driver-retained pool this process
    /// measured as reusable, and our pool usage when it did (`unified_mem`).
    /// Shared with forked lanes - one process, one mempool, one measurement.
    retained: std::sync::Arc<std::sync::Mutex<Option<unified_mem::RetainedCredit>>>,
    /// Pinned staging for large one-shot uploads (`to_device_u8_staged`).
    upload_ring: std::sync::Mutex<Vec<upload_ring::Stage>>,
    /// Pinned bump ring for a pass's small uploads (`htod`), built on first
    /// use.
    small_ring: std::sync::Mutex<Option<upload_ring::SmallRing>>,
}
impl GpuExecutor {
    /// See the `dense_iq_seen` field.
    /// Unified-memory (integrated) die: the GPU has no memory of its own, so
    /// a "device" allocation and a host mapping are the same physical DRAM.
    /// Read from CU_DEVICE_ATTRIBUTE_INTEGRATED at construction.
    ///
    /// Callers use this to decide whether copying a host-resident table into
    /// device memory buys anything. On a discrete card it does - the copy
    /// turns PCIe round trips into local reads. On GB10/Jetson it buys
    /// nothing and costs the table twice.
    pub fn is_integrated(&self) -> bool {
        self.integrated
    }

    pub fn dense_iq_seen(&self) -> bool {
        self.dense_iq_seen
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    pub(crate) fn note_dense_iq(&self) {
        self.dense_iq_seen
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
    /// See the `dense_iq_flat_seen` field.
    pub fn dense_iq_flat_seen(&self) -> bool {
        self.dense_iq_flat_seen
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    pub(crate) fn note_dense_iq_flat(&self) {
        self.dense_iq_flat_seen
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// A family that read and validated the file's `prism.hadamard.*`
    /// contract, and routes every listed weight through a rotating site,
    /// says so before it loads the first tensor. See `rotated_basis_ok`.
    pub(crate) fn acknowledge_rotated_basis(&self) {
        self.rotated_basis_ok
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Refuse to load `name` out of a rotated-basis file the loading family
    /// has not acknowledged. Called by every GGUF weight loader.
    pub(crate) fn rotated_basis_guard(
        &self,
        map: &paddock_models::mapped::MappedGguf,
        name: &str,
    ) -> Result<(), GpuError> {
        if self
            .rotated_basis_ok
            .load(std::sync::atomic::Ordering::Relaxed)
            || !map
                .gguf()
                .metadata
                .keys()
                .any(|k| k.starts_with("prism.hadamard."))
        {
            return Ok(());
        }
        Err(GpuError::Unsupported(format!(
            "{name}: this file stores its weights in a rotated basis (prism.hadamard.*) and \n             this model family does not apply the rotation - refusing rather than compute noise"
        )))
    }

    /// Load a pack from a path. The bring-up/bench/example entry point, and
    /// what a dev build has always used.
    pub fn new(ordinal: usize, pack_path: &std::path::Path) -> Result<Self, GpuError> {
        Self::with_pack(ordinal, Some(pack_path))
    }

    /// `None` means the kernels compiled into this binary - a release build
    /// (`--features static-pack`), where the install is two binaries and there
    /// is no pack file to point at. Without that feature `None` is a
    /// configuration error, said in full rather than as a missing-file
    /// mystery.
    pub fn with_pack(
        ordinal: usize,
        pack_path: Option<&std::path::Path>,
    ) -> Result<Self, GpuError> {
        match tp_gpus() {
            [] => Self::with_pack_rank(ordinal, pack_path),
            several => Err(GpuError::Unsupported(format!(
                "this model serves on one GPU and `gpu` names {}: give it one of them",
                several.len()
            ))),
        }
    }

    /// [`Self::with_pack`] for a loader that splits its model over
    /// [`tp_gpus`].
    pub(crate) fn with_pack_rank(
        ordinal: usize,
        pack_path: Option<&std::path::Path>,
    ) -> Result<Self, GpuError> {
        // A preload used to run here, mapping paddock's own CUDA libraries by
        // absolute path so cudarc's by-name request for `cublas64_13.dll` could
        // not be answered from PATH by whatever Toolkit the box happened to
        // have. There is no such request any more: cudarc is built with the
        // `driver` feature alone, and the binaries do not contain the string
        // "cublas64" at all - they could not ask. The only library the engine
        // opens is the CUDA DRIVER, which belongs to the display driver and has
        // exactly one copy on any machine.
        //
        // And if that one copy is not there, say so: cudarc panics on its
        // first call when the library cannot be opened, and a panic here is
        // the runner dying at startup with a dlopen trace instead of a line
        // naming the driver.
        if !crate::cuda::driver_present() {
            return Err(GpuError::Driver(crate::cuda::NO_DRIVER.into()));
        }
        let ctx = CudaContext::new(ordinal).map_err(drv)?;
        // A real (non-blocking) stream, not ctx.default_stream(): the null/legacy
        // default stream cannot be captured - cuStreamBeginCapture on it returns
        // CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED - and CUDA-graph capture of the
        // per-token decode is the launch-overhead lever. Everything runs on this one
        // stream, so cudarc's cross-stream event tracking is pure overhead; disable it
        // now (before any buffer is allocated) so device_ptr guards are no-ops - which
        // also makes capture legal (its cuStreamWaitEvent calls are what forbid it).
        // glibc's dynamic mmap threshold caps at 32 MiB: any Vec bigger than
        // that (the batched-logits readback is b x vocab f32 = 33.8 MB at
        // B=42 on gpt-oss) is mmap'd fresh and munmap'd on drop every step,
        // and the ~8k soft page faults during the dtoh memcpy ran it at
        // 1.8 GB/s (+17 ms/step, a sharp cliff at B >= 42). Raising the
        // threshold keeps those steady-state buffers on the heap, where they
        // recycle warm pages (~19 GB/s). Pinned staging is not the answer on
        // this class of host: direct DMA measured 1.5 GB/s (virtualized
        // PCIe), and cudarc's alloc_pinned is write-combined (uncached host
        // reads) anyway.
        // glibc-only tuning: Windows has no mallopt (and no such cliff - its
        // allocator recycles large blocks without the mmap round trip).
        // SAFETY: process-wide allocator tuning, no aliasing or lifetime impact
        #[cfg(target_os = "linux")]
        unsafe {
            libc::mallopt(libc::M_MMAP_THRESHOLD, 128 << 20);
            // ...and without this, the freed heap top gets trimmed (madvised
            // away) on every drop and the pages fault right back in
            libc::mallopt(libc::M_TRIM_THRESHOLD, 256 << 20);
        }
        // The MAIN compute stream takes the GREATEST stream priority: with a
        // single stream this changes nothing (priority orders CTA dispatch
        // between streams), and when the overlap decode lane is forked (its
        // streams keep the default = least priority), span/prefill kernels
        // win every free-SM dispatch slot - the decode graph fills tail
        // waves and launch-glue gaps instead of time-slicing whole kernels
        // (route-B v1 measured the time-slice: spans stretched ~2x, c32
        // -4%). Falls back to default priority if the range query fails.
        // PADDOCK_LANE_PRIO=decode inverts it (this stream least, forked lanes greatest),
        // =equal gives the forked lanes the greatest too - A/B knobs for the overlap split.
        // qwen3.8 TIFF recover at d128 (B200, 2026-10-21, ABBA): decode-first 375.4 / 375.4
        // vs spans-first 373.8 / 372.6 pages/min, p50 page latency equal - inside the sweep's
        // noise, so the default stays.
        ctx.bind_to_thread().map_err(drv)?;
        let stream = match cudarc::driver::result::stream::get_priority_range() {
            Ok(_) if lane_prio() == LanePrio::Decode => ctx.new_stream().map_err(drv)?,
            Ok((_least, greatest)) => ctx.new_stream_with_priority(greatest).map_err(drv)?,
            Err(_) => ctx.new_stream().map_err(drv)?,
        };
        let copy_stream = ctx.new_stream().map_err(drv)?;
        let side_stream = match cudarc::driver::result::stream::get_priority_range() {
            Ok((_least, greatest)) => ctx.new_stream_with_priority(greatest).map_err(drv)?,
            Err(_) => ctx.new_stream().map_err(drv)?,
        };
        let pf_stream = ctx.new_stream().map_err(drv)?;
        let stream = Stream::new(stream)?;
        let [copy_stream, side_stream, pf_stream] =
            [copy_stream, side_stream, pf_stream].map(|raw| stream.beside(raw));
        // SAFETY: single compute stream - there is no concurrent cross-stream buffer use
        // for the event bookkeeping to guard, so dropping it is correctness-preserving.
        unsafe { ctx.disable_event_tracking() };
        let pack = std::sync::Arc::new(match pack_path {
            Some(p) => KernelPack::load(p)?,
            #[cfg(feature = "static-pack")]
            None => KernelPack::builtin()?,
            #[cfg(not(feature = "static-pack"))]
            None => {
                return Err(GpuError::Unsupported(
                    "no kernel pack configured, and this build has none compiled in. \
                     Set `kernel_pack` in the runner's config (or --kernel-pack) to a pack \
                     built by packs/cuda/build.ps1 / build.sh. Release builds carry their \
                     kernels internally and need neither."
                        .to_owned(),
                ));
            }
        });
        let kernels = pack.kernels_v1()?;
        // A pack older than this build fills fewer table entries and the rest
        // read as None. Safe by design, and invisible until a request happens
        // to need one - which is how a months-stale pack in a portable install
        // first announced itself as a kernel name in front of a user,
        // mid-transcript. Said once, here, where whoever runs the
        // box can act on it. Applies to a built-in pack too: the archive is a
        // separate nvcc run, so linked-in is not the same as same-vintage.
        if let Ok(fit) = pack.table_fit()
            && fit.is_stale()
        {
            tracing::warn!(
                pack = %pack.origin().display(),
                declared = fit.declared,
                expected = fit.expected,
                "kernel pack is OLDER than this engine build: {} of {} table entries are absent, \
                 and anything that needs one will refuse at the point of use. Rebuild the pack \
                 (packs/cuda/build.ps1 on Windows, build.sh elsewhere) and restart this runner.",
                fit.missing_entries(),
                fit.expected / std::mem::size_of::<usize>(),
            );
        }
        let sm_count = ctx
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
            .map_err(drv)? as usize;
        use cudarc::driver::sys::CUdevice_attribute as Attr;
        let cc = (
            ctx.attribute(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .map_err(drv)? as u32,
            ctx.attribute(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
                .map_err(drv)? as u32,
        );
        let integrated = ctx
            .attribute(Attr::CU_DEVICE_ATTRIBUTE_INTEGRATED)
            .map_err(drv)?
            != 0;
        let exec = Self {
            tp: std::sync::OnceLock::new(),
            tp_beside: false,
            ctx,
            stream,
            copy_stream,
            side_stream,
            pf_stream,
            pf_pending: std::sync::Mutex::new(None),
            side_armed: std::sync::atomic::AtomicBool::new(false),
            attn_gate16: std::sync::Mutex::new(None),
            dense_iq_seen: std::sync::atomic::AtomicBool::new(false),
            dense_iq_flat_seen: std::sync::atomic::AtomicBool::new(false),
            rotated_basis_ok: std::sync::atomic::AtomicBool::new(false),
            side_pending: std::sync::Mutex::new(Vec::new()),
            pack,
            kernels,
            sm_count,
            cc,
            integrated,
            vram_budget: std::sync::atomic::AtomicU64::new(0),
            staging: std::sync::Mutex::new(None),
            conv_scratch: std::sync::Mutex::new(None),
            retained: Default::default(),
            upload_ring: std::sync::Mutex::new(Vec::new()),
            small_ring: std::sync::Mutex::new(None),
        };
        exec.preflight()?;
        Ok(exec)
    }

    /// A second executor on this one's device, context and kernel pack, with
    /// streams of its own - its compute stream at the LEAST priority, so its
    /// CTAs fill whatever the main stream leaves idle. A tower that encodes
    /// while decode ticks keep running uses one: everything it allocates is
    /// allocated and freed in its own stream's order. Nothing is shared but
    /// the device and the pool of pinned buffers its reads land in (a read
    /// has one to itself, `gpu/landing.rs`); crossing between the two takes
    /// events.
    pub fn sibling(&self) -> Result<Self, GpuError> {
        let ctx = self.ctx.clone();
        ctx.bind_to_thread().map_err(drv)?;
        let stream = match cudarc::driver::result::stream::get_priority_range() {
            Ok((least, _greatest)) => ctx.new_stream_with_priority(least).map_err(drv)?,
            Err(_) => ctx.new_stream().map_err(drv)?,
        };
        Ok(Self {
            tp: std::sync::OnceLock::new(),
            tp_beside: self.tp_beside || self.tp.get().is_some(),
            stream: self.stream.beside(stream),
            copy_stream: self.new_side_stream()?,
            side_stream: self.new_side_stream()?,
            pf_stream: self.new_side_stream()?,
            ctx,
            pf_pending: std::sync::Mutex::new(None),
            side_armed: std::sync::atomic::AtomicBool::new(false),
            attn_gate16: std::sync::Mutex::new(None),
            dense_iq_seen: std::sync::atomic::AtomicBool::new(false),
            dense_iq_flat_seen: std::sync::atomic::AtomicBool::new(false),
            rotated_basis_ok: std::sync::atomic::AtomicBool::new(false),
            side_pending: std::sync::Mutex::new(Vec::new()),
            pack: self.pack.clone(),
            kernels: self.kernels,
            sm_count: self.sm_count,
            cc: self.cc,
            integrated: self.integrated,
            vram_budget: std::sync::atomic::AtomicU64::new(
                self.vram_budget.load(std::sync::atomic::Ordering::Relaxed),
            ),
            staging: std::sync::Mutex::new(None),
            conv_scratch: std::sync::Mutex::new(None),
            retained: Default::default(),
            upload_ring: std::sync::Mutex::new(Vec::new()),
            small_ring: std::sync::Mutex::new(None),
        })
    }

    /// Reject unsupported GPU/pack combinations at load with a complete
    /// sentence instead of a raw CUDA error at the first model launch.
    /// Two failure classes:
    /// a pre-Ampere card (below the pack's sm_80 floor), and a pack whose
    /// fatbin lacks this device's arch (surfaces as CUDA 209
    /// no-kernel-image / 222 unsupported-PTX on a trial launch).
    fn preflight(&self) -> Result<(), GpuError> {
        let device = self.ctx.name().unwrap_or_else(|_| "unknown GPU".into());
        let (maj, min) = self.cc;
        if maj < 8 {
            return Err(GpuError::Unsupported(format!(
                "{device} is sm_{maj}{min} - paddock's CUDA packs need Ampere or newer \
                 (sm_80+): the Q8_0 serving path is built on the int8 dp4a/mma ladder \
                 that first ships there. Pre-Ampere cards are not supported."
            )));
        }
        // Validated-arch policy: exact-(major,minor) match against the closed
        // bring-up campaigns serves silently; any other Ampere-or-newer die
        // serves under the UNVALIDATED warning (see gpu/arch.rs). Runs before
        // the trial launch so the stamp precedes any no-image refusal - and
        // so a GB10/Spark, where plain sm_120 SASS forward-loads and the
        // probe below passes, is named before an sm_120a-only family fails.
        match arch::gate(self.cc, &device) {
            arch::Gate::Validated => {}
            arch::Gate::Unvalidated(warn) => tracing::warn!("{warn}"),
        }
        // trial launch of the always-present elementwise add: proves this
        // pack's fatbin carries an image for this device before any model load
        let mut a = self.alloc(4)?;
        let b = self.alloc(4)?;
        let launched = self.add(&mut a, &b, 4).and_then(|()| self.synchronize());
        if let Err(e) = launched {
            // A built-in pack cannot be "rebuilt with this arch" by whoever is
            // running it - the arch list was fixed when the binary was built,
            // so say the thing they can do (point at a pack that has it).
            let fix = if self.pack.is_builtin() {
                format!(
                    "This build's kernels cover only the validated architectures. Build a pack \
                     for it (packs/cuda/build.sh {maj}{min}) and pass --kernel-pack."
                )
            } else {
                format!("Rebuild the pack with this arch included: packs/cuda/build.sh {maj}{min}")
            };
            return Err(GpuError::Unsupported(format!(
                "kernel pack {} has no working image for {device} (sm_{maj}{min}): {e}. {fix}",
                self.pack.origin().display()
            )));
        }
        Ok(())
    }

    /// Hard VRAM admission at model load: refuse when the weights alone plus
    /// a modest working floor exceed free VRAM. Without this, Windows WDDM
    /// lets the allocations "succeed" by paging into system RAM - and the
    /// whole MACHINE freezes (48 GB card, 63 GB committed). The
    /// manager runs the same arithmetic earlier with fleet knowledge; this is
    /// the engine's own last line (direct runner invocations, adopted
    /// setups). PADDOCK_ALLOW_VRAM_OVERCOMMIT bypasses, loudly. Must run on
    /// the engine thread (context current).
    pub fn vram_load_gate(&self, weights_bytes: u64, model: &str) -> Result<(), String> {
        if std::env::var_os("PADDOCK_ALLOW_VRAM_OVERCOMMIT").is_some() {
            tracing::warn!(
                model,
                "VRAM load gate BYPASSED (PADDOCK_ALLOW_VRAM_OVERCOMMIT)"
            );
            return Ok(());
        }
        // KV/scratch land after load and pools size against what remains;
        // the floor stays modest so the gate is honest, never clever
        const FLOOR: u64 = 1 << 30;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        // the configured budget binds first: it was granted with the whole
        // fleet in view, so exceeding it is a config problem even when the
        // card happens to have free bytes right now
        if let Some(budget) = self.vram_budget()
            && weights_bytes + FLOOR > budget
        {
            // the need is named whole: the model's bytes AND the floor. Naming
            // only the first read as "15.5 GiB will not fit in 16.3 GiB".
            return Err(format!(
                "{model} will not fit its configured VRAM budget: it needs {:.1} GiB at load ({:.1} GiB for the model + a {:.1} GiB working floor) but vram_budget grants {:.1} GiB. Raise vram_budget in the server's config file (or remove the line), stop another model to free its budget, or pick a smaller quant.",
                gib(weights_bytes + FLOOR),
                gib(weights_bytes),
                gib(FLOOR),
                gib(budget),
            ));
        }
        let Some((free, total)) = self.device_mem_info() else {
            return Ok(()); // no honest number - the allocations themselves decide
        };
        if weights_bytes + FLOOR > free {
            if self.integrated {
                // MemAvailable is a FLOOR on a unified-memory die, not the
                // truth. The NVIDIA driver (>= 590, system-memory pools)
                // parks the pages an exiting CUDA process frees in its own
                // shrinker-backed pools: /proc/meminfo books them as used,
                // MemAvailable does not count them - and the driver serves
                // the next allocation from them without touching the
                // kernel's free pages. Measured 2026-09-07 on GB10 right
                // after a 27B runner exited: MemAvailable 25 GiB, a 40 GiB
                // cudaMalloc + memset succeeded in 0.27 s, MemAvailable
                // moved by 0.5 GiB. The gate refused every load for the
                // next several minutes on that reading. So before refusing,
                // ask the one party that knows: a trial allocation of the
                // weights' size. Success is the proof (the pages go straight
                // back and the load takes them for real); failure keeps the
                // refusal, which is the honest answer on a box that is
                // truly full.
                let need = weights_bytes + FLOOR;
                match unsafe { cudarc::driver::result::malloc_sync(need as usize) } {
                    Ok(ptr) => {
                        // SAFETY: ptr came from malloc_sync just above and is
                        // freed exactly once, on the same context.
                        if let Err(e) = unsafe { cudarc::driver::result::free_sync(ptr) } {
                            tracing::warn!(error = %e, "trial allocation: free failed");
                        }
                        tracing::warn!(
                            model,
                            need_gib = gib(need),
                            available_gib = gib(free),
                            "unified-memory die: MemAvailable would refuse this load, but a \
                             trial allocation of the weights' size succeeded - the driver's \
                             retained pools cover it. Loading."
                        );
                        return Ok(());
                    }
                    Err(e) => {
                        return Err(format!(
                            "{model} will not fit: weights need {:.1} GiB but only {:.1} GiB of this box's {:.1} GiB unified memory is available (MemAvailable), and a trial allocation of {:.1} GiB was refused by the driver ({e}). Another process likely holds the rest - stop it first, or pick a smaller quant. Refusing to load: on unified memory an oversubscribed load thrashes the whole machine rather than failing cleanly.",
                            gib(weights_bytes),
                            gib(free),
                            gib(total),
                            gib(need),
                        ));
                    }
                }
            }
            return Err(format!(
                "{model} will not fit: it needs {:.1} GiB at load ({:.1} GiB for the model + a {:.1} GiB working floor) but only {:.1} GiB of {:.1} GiB VRAM is free. Another model likely holds the rest - stop it first, or pick a smaller quant. Refusing to load: oversubscribed VRAM pages into system RAM and can freeze the machine.",
                gib(weights_bytes + FLOOR),
                gib(weights_bytes),
                gib(FLOOR),
                gib(free),
                gib(total),
            ));
        }
        Ok(())
    }

    /// `(free, total)` device bytes as every sizer must read them.
    ///
    /// Discrete cards: cuMemGetInfo, unchanged. Integrated (unified-memory)
    /// dies - DGX Spark GB10, Jetson - answer differently: the driver reports
    /// total = the box's RAM and free = the kernel's MemFree, which counts the
    /// page cache as used and ignores the pages the driver itself parks in
    /// its freed-allocation pools (open kernel module >= 590,
    /// NVreg_EnableSystemMemoryPools). Measured 2026-09-07 on a Spark: free
    /// read 0.9 GiB while 112 GiB of cudaMalloc succeeded, and the load gate
    /// refused a 9 GB model on a 121 GB box. Every engine that serves on this
    /// class of box reads the OS instead - NVIDIA's own Spark guidance (the
    /// getAvailableMemory snippet in the DGX Spark known-issues page),
    /// llama.cpp (ggml PR #17368), vLLM (PR #35356), SGLang (PR #11287) -
    /// so that is the reading here: free = MemAvailable (a hugetlb-configured
    /// box: HugePages_Free x Hugepagesize, per the same snippet), total =
    /// the smaller of the driver's total and MemTotal. SwapFree is
    /// deliberately not added: past the limit this class of box thrashes and
    /// wedges rather than failing an allocation.
    ///
    /// Still pessimistic right after a large CUDA process exits: the pooled
    /// pages sit in no /proc/meminfo category, so MemAvailable does not see
    /// them until the kernel's shrinker runs (memory pressure, or
    /// drop_caches=2). This stays the plain OS reading deliberately - the load
    /// gate proves its own case with a trial allocation, and `vram_headroom`
    /// adds the measured pool (`unified_mem`), which is where the sizers read.
    pub fn device_mem_info(&self) -> Option<(u64, u64)> {
        let (free, total) = cudarc::driver::result::mem_get_info().ok()?;
        let (free, total) = (free as u64, total as u64);
        if !self.integrated {
            return Some((free, total));
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        match unified_mem::MemInfo::read().map(|m| (m.usable(), m.total)) {
            Some((avail, mem_total)) => {
                let total = total.min(mem_total);
                SAID.call_once(|| {
                    tracing::info!(
                        box_gib = total as f64 / (1u64 << 30) as f64,
                        available_gib = avail as f64 / (1u64 << 30) as f64,
                        driver_free_gib = free as f64 / (1u64 << 30) as f64,
                        "unified-memory die: free VRAM is read as the OS's MemAvailable \
                         (the driver's own free figure counts the page cache as used)"
                    );
                });
                Some((avail, total))
            }
            None => {
                SAID.call_once(|| {
                    tracing::warn!(
                        "unified-memory die but /proc/meminfo could not be read - \
                         falling back to the driver's free figure, which undercounts"
                    );
                });
                Some((free, total))
            }
        }
    }

    /// Share of the CARD one runner may occupy when its config sets no
    /// explicit `vram_budget`. 0.90 is vLLM's `--gpu-memory-utilization`
    /// default and the same bargain: the serving process gets the card's bulk,
    /// the rest stays for the display server, allocator slack, CUDA context
    /// and a co-resident runner.
    ///
    /// It is a CEILING on this process, not a reservation of the remainder -
    /// families still subtract their own `VRAM_HEADROOM` slack under it, and
    /// the addressable clamp (`slots * bps`) still applies above it. On a
    /// 49.1 GB A6000 that puts a gemma4-family runner (6 GiB own headroom) at
    /// ~38 GB, which is where muse already sat; granite (1 GiB) drops from the
    /// 48.0 GB to ~43 GB. Override per server with `vram_budget`
    /// in the config file - the engine reads no env for this, by design.
    const DEFAULT_VRAM_UTILIZATION: f64 = 0.90;

    /// Configure the hard VRAM budget (bytes) this executor's model must live
    /// inside. Called once by the runner before load, from the config file's
    /// `vram_budget` - the engine itself never reads env or files for it.
    pub fn set_vram_budget(&self, bytes: u64) {
        self.vram_budget
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// The configured VRAM budget, if any.
    pub fn vram_budget(&self) -> Option<u64> {
        match self.vram_budget.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            b => Some(b),
        }
    }

    /// Bytes a sizer may still take: what remains of this runner's budget
    /// (`budget - pool ledger`), clamped to device-free. The seam every
    /// free-VRAM-based sizer (KV pool, checkpoint pool, width clamp, opt-in
    /// fusion planes) must read instead of raw cuMemGetInfo - raw free is the
    /// whole card's, and two co-resident runners each sizing against it is
    /// exactly how a card oversubscribes after both passed admission.
    /// `None` = the driver gave no number (callers keep their old
    /// no-measurement behavior); `Some(0)` = a real, exhausted reading.
    /// Callers that need pool-held frees excluded should trim_mem_pool first,
    /// same as before.
    ///
    /// With no configured budget this used to hand back the whole card's free
    /// bytes, which is: the paged pool then took everything going,
    /// `max_ctx` became a per-slot RESERVATION instead of a per-sequence
    /// ceiling, and granite-4.1-30b drove this A6000 to 48.0 of 49.1 GB with a
    /// desktop session on it. The default is now a utilization fraction of the
    /// CARD, exactly as the explicit-budget branch already worked - the two
    /// are the same expression now, one configured and one derived.
    ///
    /// Deriving from TOTAL rather than free is also what makes pool sizing
    /// REPRODUCIBLE, and that is not a nicety: the same config measured ~17%
    /// apart across server loads purely because the desktop's VRAM use
    /// drifted 1.9-4.9 GB between starts and each load therefore claimed a
    /// different pool. Sizing off a fixed fraction of the card removes that
    /// input; `free` stays only as a safety clamp so we still never
    /// over-commit a card someone else is using.
    pub fn vram_headroom(&self) -> Option<u64> {
        let (free, total) = self.device_mem_info()?;
        let (budget, explicit) = match self.vram_budget() {
            Some(b) => (b, true),
            None => (
                (total as f64 * Self::DEFAULT_VRAM_UTILIZATION) as u64,
                false,
            ),
        };
        let allowance = budget.saturating_sub(self.process_mem_used().unwrap_or(0));
        // A unified-memory die's MemAvailable leaves out the pages the driver
        // kept from the last CUDA process to exit - 76 GiB of grant on a
        // Spark's first start became 37 GiB after one restart. Count the part
        // of that pool this process has proven it can reuse, and only when the
        // OS figure is what would bind.
        let free = if self.integrated && free < allowance {
            free.saturating_add(self.retained_headroom(allowance))
        } else {
            free
        };
        // Say it once when the derived default is what binds - a pool quietly
        // smaller than the card is exactly the kind of thing the no-silent-
        // failures rule exists for, and the number is otherwise invisible.
        if !explicit && allowance < free {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    card_gib = total as f64 / (1u64 << 30) as f64,
                    utilization = Self::DEFAULT_VRAM_UTILIZATION,
                    budget_gib = budget as f64 / (1u64 << 30) as f64,
                    ours_gib = self.process_mem_used().unwrap_or(0) as f64 / (1u64 << 30) as f64,
                    headroom_gib = allowance as f64 / (1u64 << 30) as f64,
                    "VRAM sizing bounded by the default budget, not by free VRAM \
                     (set vram_budget in the server config to override)"
                );
            });
        }
        Some(free.min(allowance))
    }

    /// Device bytes this PROCESS holds live in its stream-ordered mempool -
    /// weights + KV/state pools + resident scratch, measured rather than
    /// estimated. Per-process by construction (the pool is ours alone). The
    /// previous reading - free-at-init minus free-now, device-GLOBAL via
    /// cuMemGetInfo - attributed co-resident processes' allocations to this
    /// model the moment a second runner shared the card: two runners' ledgers
    /// summed past physical VRAM (found on the manager's fleet table).
    /// CUDA context/modules/graphs and cuBLAS workspaces are not
    /// pool allocations and stay excluded, as before. Must be called on a
    /// thread where this context is current (the engine thread).
    pub fn process_mem_used(&self) -> Option<u64> {
        let mut used: u64 = 0;
        // SAFETY: the pool handle belongs to this device; the out-param is the
        // attribute's documented cuuint64_t.
        unsafe {
            let dev = cudarc::driver::result::device::get(self.ctx.ordinal() as i32).ok()?;
            let pool = cudarc::driver::result::device::get_mem_pool(dev).ok()?;
            cudarc::driver::result::mem_pool::get_attribute(
                pool,
                cudarc::driver::sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                std::ptr::from_mut(&mut used).cast(),
            )
            .ok()?;
        }
        (used > 0).then_some(used)
    }

    /// Device bytes this process's mempool holds from the DRIVER - live
    /// allocations plus freed-but-retained blocks. The companion to
    /// `process_mem_used`: reserved-minus-used is the pool's internal
    /// fragmentation, i.e. bytes a `trim_to(0)` could not hand back because
    /// each retained block still has a live allocation somewhere in it.
    ///
    /// Worth having as its own reading because the free-VRAM delta a loader
    /// ledgers conflates three different things - live planes, pool
    /// fragmentation, and the CUDA context/modules/cuBLAS workspaces that are
    /// not pool allocations at all. Only `used`, `reserved` and the driver's
    /// free-VRAM view together separate them.
    /// Hand the load-time staging buffer back. Safe at any point - the next
    /// `with_staged_raw` just allocates a fresh one - but the right moment is
    /// when uploading is done, before any pool-sized allocation sizes itself
    /// against free VRAM.
    pub fn release_staging(&self) {
        if let Ok(mut slot) = self.staging.lock() {
            *slot = None;
        }
        if let Ok(mut slot) = self.conv_scratch.lock() {
            *slot = None;
        }
    }

    /// Device bytes the stream-ordered pool peaks at while `f` runs, above
    /// what it held when `f` began - a PROFILE RUN. Work that allocates on
    /// demand (a vision tower's activations, an audio encoder's scratch) is
    /// priced into a plan by running its widest case once at load and reading
    /// the pool's high-water mark, the way vLLM sizes its KV cache, instead of
    /// by arithmetic that drifts from the code it describes.
    pub fn pool_peak_during<T>(
        &self,
        f: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<(T, u64), GpuError> {
        use cudarc::driver::sys::CUmemPool_attribute as A;
        let pool = unsafe {
            let dev =
                cudarc::driver::result::device::get(self.ctx.ordinal() as i32).map_err(drv)?;
            cudarc::driver::result::device::get_mem_pool(dev).map_err(drv)?
        };
        let read = |a: A| -> Result<u64, GpuError> {
            let mut v: u64 = 0;
            // SAFETY: our device's pool; the out-param is the attribute's
            // documented cuuint64_t.
            unsafe {
                cudarc::driver::result::mem_pool::get_attribute(
                    pool,
                    a,
                    std::ptr::from_mut(&mut v).cast(),
                )
                .map_err(drv)?;
            }
            Ok(v)
        };
        self.stream.synchronize().map_err(drv)?;
        let base = read(A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
        // writing 0 resets the high-water mark to the current use
        let mut zero: u64 = 0;
        // SAFETY: as above; USED_MEM_HIGH accepts only 0, meaning "reset".
        unsafe {
            cudarc::driver::result::mem_pool::set_attribute(
                pool,
                A::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                std::ptr::from_mut(&mut zero).cast(),
            )
            .map_err(drv)?;
        }
        let out = f()?;
        self.stream.synchronize().map_err(drv)?;
        let high = read(A::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?;
        Ok((out, high.saturating_sub(base)))
    }

    pub fn pool_reserved_bytes(&self) -> Option<u64> {
        let mut reserved: u64 = 0;
        // SAFETY: same contract as `process_mem_used` - our device's pool, and
        // the out-param is the attribute's documented cuuint64_t.
        unsafe {
            let dev = cudarc::driver::result::device::get(self.ctx.ordinal() as i32).ok()?;
            let pool = cudarc::driver::result::device::get_mem_pool(dev).ok()?;
            cudarc::driver::result::mem_pool::get_attribute(
                pool,
                cudarc::driver::sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                std::ptr::from_mut(&mut reserved).cast(),
            )
            .ok()?;
        }
        (reserved > 0).then_some(reserved)
    }

    /// `process_mem_used`, sampled at a point where the number is TRUSTWORTHY.
    /// This is the one call a loader should use to stamp its resident-weight
    /// line; `process_mem_used` alone is a live telemetry read.
    ///
    /// The synchronize is load-bearing, not hygiene. `cuMemFreeAsync` is
    /// stream-ORDERED: bytes a repack/reclaim freed are still counted as used
    /// until the stream actually reaches the free. Sampling without it
    /// overstated gemma-4-31b's weights by ~18 GiB (the whole f32 staging
    /// plane) - the load simply hadn't got there yet. The trim then returns
    /// the reclaimed pages to the OS so the driver's free-VRAM number agrees
    /// with ours; without it the two views of the same card disagree by
    /// whatever the pool is sitting on.
    ///
    /// Costs one stream sync plus a `cuMemPoolTrimTo` - fine once at load,
    /// wrong in a serving loop (the next alloc re-acquires from the OS).
    pub fn settled_mem_used(&self) -> Option<u64> {
        // The load is done uploading by the time it stamps its weight line, so
        // the staging buffer goes back before anything pool-sized (KV, prefill
        // scratch) sizes itself against free VRAM. A loader that keeps going
        // after this simply grows a fresh one.
        self.release_staging();
        self.trim_mem_pool(); // syncs, then releases reclaimed pages
        let used = self.process_mem_used();
        // Family-agnostic residency split, emitted here because every loader
        // calls this exactly once to stamp its resident-weight line - so every
        // family gets the instrument without a per-family edit.
        //
        // `live` is what the pool has handed out; `retained` is what it holds
        // from the driver but nothing is using - memory a trim could not give
        // back, because each retained block still has a live allocation in it.
        // A load that only allocates sits near 2-3% retained; a load that
        // allocates a source plane and frees it after its replacement exists
        // strands far more, because every hole ends up between two live
        // planes. Measured on qwen3.8-27B: 21% before the never-upload REPLACE,
        // 7.6% after, against 2.5% on a no-reclaim control
        //
        // Worth a line rather than a probe because the number is invisible in
        // every other view: the driver counts retained bytes as used, so a
        // free-VRAM ledger blames them on the weights, and ~26 GB of duplicate
        // planes once hid under exactly that arithmetic.
        if let (Some(u), Some(r)) = (used, self.pool_reserved_bytes()) {
            let gb = |b: u64| b as f64 / 1e9;
            tracing::info!(
                "VRAM residency split: pool live {:.2} GB · retained-not-live {:.2} GB ({:.1}% \
                 of live) · pool reserved {:.2} GB",
                gb(u),
                gb(r.saturating_sub(u)),
                if u > 0 {
                    r.saturating_sub(u) as f64 / u as f64 * 100.0
                } else {
                    0.0
                },
                gb(r),
            );
        }
        used
    }

    /// The sync half of `settled_mem_used` without the trim. Correct for a
    /// DELTA across a scope that swaps one set of planes for another: the sync
    /// is what makes the counter true, and the trim only matters when the
    /// driver's free-VRAM number has to agree with ours. Skipping it keeps a
    /// repeated caller (the encoder's calibration ladder re-quantizes ~700
    /// planes per rung) off the release-and-re-acquire-from-the-OS path.
    pub fn synced_mem_used(&self) -> Option<u64> {
        let _ = self.synchronize();
        self.process_mem_used()
    }

    /// Compute capability (major, minor), e.g. (12, 0) on Blackwell consumer.
    pub fn compute_capability(&self) -> (u32, u32) {
        self.cc
    }

    /// Whether the kernels came from this binary rather than a pack file.
    /// Worth being able to ask: a runner started with `--kernel-pack` on a
    /// build that also has kernels inside is using the file, and a support
    /// question about "which kernels are you running" has one true answer.
    pub fn pack_is_builtin(&self) -> bool {
        self.pack.is_builtin()
    }

    /// The loaded pack's semantic version, for feature-gating engine-elected
    /// defaults on pack GENERATIONS: an older .so can carry the same exports
    /// with older kernel bodies, which a symbol probe cannot distinguish.
    pub fn pack_version(&self) -> [u32; 3] {
        self.pack.info().pack_version
    }

    /// Device SM count (e.g. 84 on an A6000, 188 on an RTX PRO 6000 Blackwell).
    /// "name sm_XY Nsm" - what a measurement taken on this device is keyed
    /// by when it outlives the process.
    pub fn device_tag(&self) -> String {
        let name = self.ctx.name().unwrap_or_else(|_| "unknown GPU".into());
        format!("{name} sm_{}{} {}sm", self.cc.0, self.cc.1, self.sm_count)
    }

    pub fn sm_count(&self) -> usize {
        self.sm_count
    }

    /// Context-wide drain (cuCtxSynchronize): every stream in the context,
    /// including forked lanes and the copy stream. Debug-probe surface.
    pub fn device_sync(&self) -> Result<(), GpuError> {
        self.ctx.synchronize().map_err(drv)
    }

    /// Fork a second execution lane on the same context and device memory:
    /// its own compute + copy streams and cuBLAS handle, sharing the loaded
    /// pack and kernel table. Work on the two lanes overlaps on the GPU -
    /// the dual-lane encoder uses this so two wave-starved small batches
    /// backfill each other's idle SMs. The parent stream is drained first so
    /// everything already uploaded (weights, quantized planes) is visible to
    /// the new lane; later cross-lane mutations must synchronize explicitly
    /// A fresh independent stream on this context - the whisper admission
    /// graph replays beside the decode tick from one (P38). A read on it lands
    /// as the executor's own do (`gpu/landing.rs`).
    pub(crate) fn new_side_stream(&self) -> Result<Stream, GpuError> {
        Ok(self.stream.beside(self.ctx.new_stream().map_err(drv)?))
    }

    /// Fork: position `side_stream` behind everything enqueued on the
    /// compute stream so far, then route subsequent launches to it. Under
    /// graph capture the record/wait pair becomes plain DAG edges (the
    /// decode tick records the fork into its graph).
    pub fn side_fork(&self) -> Result<(), GpuError> {
        self.side_behind()?;
        self.side_arm();
        Ok(())
    }

    /// The first half of [`Self::side_fork`]: position the side stream here
    /// and stay on the compute stream. What is launched now, before
    /// [`Self::side_arm`], is ahead of the side branch in the die's queue.
    pub fn side_behind(&self) -> Result<(), GpuError> {
        let ev = self.stream.record_event(None).map_err(drv)?;
        self.side_stream.wait(&ev).map_err(drv)
    }

    /// The second half: subsequent launches go to the side stream.
    pub fn side_arm(&self) {
        self.side_armed
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// End the forked section: launches return to the compute stream; the
    /// side branch's completion event parks for `side_join`.
    pub fn side_end(&self) -> Result<(), GpuError> {
        self.side_armed
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.side_mark()
    }

    /// Mid-branch: park an event at the side branch's progress so far (the
    /// branch stays armed) - `side_join_first` lets a consumer of just that
    /// part wait for it while the rest of the branch runs on.
    pub fn side_mark(&self) -> Result<(), GpuError> {
        let ev = self.side_stream.record_event(None).map_err(drv)?;
        self.side_pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(ev);
        Ok(())
    }

    /// Join: the compute stream waits device-side on everything the side
    /// stream has parked (its latest event - the stream runs in order).
    /// No-op when nothing is pending - call unconditionally before any
    /// consumer of both branches.
    pub fn side_join(&self) -> Result<(), GpuError> {
        let mut p = self
            .side_pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ev) = p.pop() {
            p.clear();
            self.stream.wait(&ev).map_err(drv)?;
        }
        Ok(())
    }

    /// Slot 1095 is here.
    pub fn has_l2_prefetch(&self) -> bool {
        self.kernels.l2_prefetch.is_some()
    }

    /// Slot 1095: stage up to 8 device ranges (`(address, bytes)`, each an
    /// allocation's start) into L2 from the prefetch stream, behind
    /// everything enqueued on the current stream so far - a DAG edge under
    /// graph capture, like `side_fork`. `pf_join` must bring the branch
    /// back before the capture (or the tick) ends. Ok(false): not taken.
    pub fn l2_prefetch(&self, ranges: &[(u64, usize)]) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.l2_prefetch else {
            return Ok(false);
        };
        if ranges.is_empty() || ranges.len() > 8 || ranges.iter().any(|r| r.0 % 16 != 0) {
            return Ok(false);
        }
        let cur = if self.side_armed.load(std::sync::atomic::Ordering::Relaxed) {
            &self.side_stream
        } else {
            &self.stream
        };
        let ev = cur.record_event(None).map_err(drv)?;
        self.pf_stream.wait(&ev).map_err(drv)?;
        let ptrs: Vec<*const core::ffi::c_void> = ranges
            .iter()
            .map(|r| r.0 as *const core::ffi::c_void)
            .collect();
        let bytes: Vec<u64> = ranges.iter().map(|r| r.1 as u64).collect();
        // SAFETY: ABI contract (slot 1095); the host arrays are read at the
        // launch (the ranges travel by value), every range is device memory
        // the caller owns
        check(unsafe {
            f(
                ptrs.as_ptr(),
                bytes.as_ptr(),
                ranges.len() as u32,
                self.pf_stream.cu_stream() as *mut _,
            )
        })?;
        let done = self.pf_stream.record_event(None).map_err(drv)?;
        *self
            .pf_pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(done);
        Ok(true)
    }

    /// Join the prefetch stream back into the compute stream (no-op when
    /// nothing is pending).
    pub fn pf_join(&self) -> Result<(), GpuError> {
        if let Some(ev) = self
            .pf_pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            self.stream.wait(&ev).map_err(drv)?;
        }
        Ok(())
    }

    /// Join the OLDEST parked side event only (a `side_mark` before more
    /// side work): the compute stream waits for that part of the branch.
    pub fn side_join_first(&self) -> Result<(), GpuError> {
        let mut p = self
            .side_pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !p.is_empty() {
            let ev = p.remove(0);
            self.stream.wait(&ev).map_err(drv)?;
        }
        Ok(())
    }

    /// Whether the pack can give a stream its own bf16 K-split plane
    /// (`bf16ks_own_planes`).
    pub fn has_bf16ks_lane(&self) -> bool {
        self.kernels.bf16ks_lane.is_some()
    }

    /// Give this executor's compute and side streams bf16 K-split partial
    /// planes of their own (`on`), or free them. A lane forked to run BESIDE
    /// its parent needs them: streams without one share the process plane,
    /// and two K-split launches in flight at once interleave their partials
    /// in it (gemm/bf16_dense.cuh). Taking them allocates, so it comes before
    /// the lane captures anything; freeing them comes after the lane drained
    /// and before its streams go, with no graph captured on it replaying
    /// again. A failed take frees the plane it took before the one that
    /// failed, and no other. Ok(false): the pack has no such slot
    /// (`has_bf16ks_lane`). The pack keeps a plane for eight streams at most:
    /// past them a take is refused as such, not as out of memory.
    pub fn bf16ks_own_planes(&self, on: bool) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.bf16ks_lane else {
            return Ok(false);
        };
        let call = |st: &Arc<CudaStream>, on: bool| {
            // SAFETY: ABI contract; the stream outlives the call
            match unsafe { f(st.cu_stream() as *mut core::ffi::c_void, on as i32) } {
                -1 => Err(GpuError::Unsupported(
                    "bf16ks_own_planes: eight streams have a bf16 K-split plane of their own \
                     already, the most the pack keeps (slot 1209)"
                        .into(),
                )),
                status => error::check(status),
            }
        };
        let streams = [&self.stream, &self.side_stream];
        if !on {
            // (both, whatever the first one's free says)
            let [a, b] = streams.map(|st| call(st, false));
            return a.and(b).map(|()| true);
        }
        for (i, st) in streams.iter().enumerate() {
            if let Err(e) = call(st, true) {
                for st in &streams[..i] {
                    let _ = call(st, false);
                }
                return Err(e);
            }
        }
        Ok(true)
    }

    /// Whether the pack keeps what a stream's launches leave to another
    /// lane's (`lane_share`, slot 1211).
    pub fn has_lane_share(&self) -> bool {
        self.kernels.lane_share.is_some()
    }

    /// What launches on this executor's compute stream, and with `side` on
    /// its side stream, leave to another lane's (slot 1211) where they ask
    /// for it (lanes.cuh): those the memory paces take `sms` of the SMs, and
    /// a prompt walk's long ones give theirs back every `stay` tasks. 0 and 0:
    /// nothing. A pack without the slot is
    /// the same device, shared as it comes. The pack keeps a share for sixteen
    /// streams at most: past them it is refused as such. A refusal on the
    /// side stream leaves the compute stream's share as this call set it: the
    /// caller gives it back (0 and 0).
    pub fn lane_share(&self, sms: usize, stay: usize, side: bool) -> Result<(), GpuError> {
        let Some(f) = self.kernels.lane_share else {
            return Ok(());
        };
        let streams = [Some(&self.stream), side.then_some(&self.side_stream)];
        for s in streams.into_iter().flatten() {
            // SAFETY: ABI contract (slot 1211): a handle and two numbers
            match unsafe { f(s.cu_stream() as *const _, sms as u32, stay as u32) } {
                -1 => {
                    return Err(GpuError::Unsupported(
                        "lane_share: sixteen streams have a share of the SMs already, the most \
                         the pack keeps (slot 1211)"
                            .into(),
                    ));
                }
                status => error::check(status)?,
            }
        }
        Ok(())
    }

    /// (event tracking is disabled by design).
    pub fn fork_stream(&self) -> Result<Self, GpuError> {
        self.fork_stream_at(lane_prio() != LanePrio::Spans)
    }

    /// [`Self::fork_stream`] with the lane's priority chosen by the caller:
    /// `greatest` = the parent compute stream's own (their blocks interleave
    /// at dispatch), else the default least (the lane fills what the parent
    /// leaves idle).
    pub fn fork_stream_at(&self, greatest: bool) -> Result<Self, GpuError> {
        self.stream.synchronize().map_err(drv)?;
        // default (least) priority - the parent's greatest-priority compute
        // stream must win dispatch over forked lanes (see `new`; PADDOCK_LANE_PRIO)
        let lane = || {
            match cudarc::driver::result::stream::get_priority_range() {
                Ok((_least, top)) if greatest => self.ctx.new_stream_with_priority(top),
                _ => self.ctx.new_stream(),
            }
            .map_err(drv)
        };
        let stream = lane()?;
        let copy_stream = self.ctx.new_stream().map_err(drv)?;
        // The side stream carries a walk's forked branches (a GDN layer's z, the
        // shared expert, an attention layer's keys and index), and the stream
        // waits for each: at the priority of the stream, or a branch stands in
        // line behind whatever runs beside the lane.
        let side_stream = lane()?;
        let pf_stream = self.ctx.new_stream().map_err(drv)?;
        let [stream, copy_stream, side_stream, pf_stream] =
            [stream, copy_stream, side_stream, pf_stream].map(|raw| self.stream.beside(raw));
        Ok(Self {
            tp: std::sync::OnceLock::new(),
            tp_beside: self.tp_beside || self.tp.get().is_some(),
            ctx: self.ctx.clone(),
            stream,
            copy_stream,
            side_stream,
            pf_stream,
            pf_pending: std::sync::Mutex::new(None),
            side_armed: std::sync::atomic::AtomicBool::new(false),
            attn_gate16: std::sync::Mutex::new(None),
            dense_iq_seen: std::sync::atomic::AtomicBool::new(false),
            dense_iq_flat_seen: std::sync::atomic::AtomicBool::new(false),
            rotated_basis_ok: std::sync::atomic::AtomicBool::new(false),
            side_pending: std::sync::Mutex::new(Vec::new()),
            pack: self.pack.clone(),
            kernels: self.kernels,
            sm_count: self.sm_count,
            cc: self.cc,
            integrated: self.integrated,
            // same process, same mempool ledger - the lanes share one budget
            vram_budget: std::sync::atomic::AtomicU64::new(
                self.vram_budget.load(std::sync::atomic::Ordering::Relaxed),
            ),
            // the forked lane does its own staging; nothing is shared
            staging: std::sync::Mutex::new(None),
            conv_scratch: std::sync::Mutex::new(None),
            retained: self.retained.clone(),
            upload_ring: std::sync::Mutex::new(Vec::new()),
            small_ring: std::sync::Mutex::new(None),
        })
    }

    /// The pack's kernel table (missing entries are None, never null jumps).
    pub fn kernels(&self) -> Result<KernelTableV1, GpuError> {
        Ok(self.kernels)
    }

    fn stream_ptr(&self) -> *mut core::ffi::c_void {
        if self.side_armed.load(std::sync::atomic::Ordering::Relaxed) {
            return self.side_stream.cu_stream() as *mut core::ffi::c_void;
        }
        self.stream.cu_stream() as *mut core::ffi::c_void
    }

    /// Whether the DeltaNet state's class is f16, not another of its width.
    pub fn dn_state_f16() -> bool {
        static F16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = || std::env::var("PADDOCK_DN_STATE_F16").is_ok_and(|v| v != "0");
        Self::dn_state_esz() == 2 && *F16.get_or_init(on)
    }

    /// DeltaNet recurrent-state element size in BYTES: 4 (f32, exact) or 2
    /// under PADDOCK_DN_STATE_BF16 / PADDOCK_DN_STATE_F16 (the compounding
    /// numeric trade - kernels still compute f32; only the stored
    /// state/snapshot bytes halve; F16 keeps 10 mantissa bits vs bf16's 7).
    /// Element INDICES are dtype-agnostic; every state byte-offset must go
    /// through this. The pack mirrors the same envs (pd_dns_state_class).
    pub fn dn_state_esz() -> u64 {
        static ESZ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *ESZ.get_or_init(|| {
            // F16 is value-aware ("0" pins f32) - it is a model DEFAULT set
            // by qwen35's default_envs; BF16 stays a presence-only probe.
            // F8 (e4m3, 1 byte) is a value-aware probe and wins over both -
            // precedence mirrors the pack's pd_dns_state_class.
            let f8 = paddock_models::dev_var!("PADDOCK_DN_STATE_F8")
                .map(|v| v != "0")
                .unwrap_or(false);
            if f8 {
                return 1;
            }
            let f16 = std::env::var("PADDOCK_DN_STATE_F16")
                .map(|v| v != "0")
                .unwrap_or(false);
            if f16 || paddock_models::dev_var_os!("PADDOCK_DN_STATE_BF16").is_some() {
                2
            } else {
                4
            }
        })
    }
}
