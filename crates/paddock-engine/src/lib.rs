//! The native inference engine.
//!
//! Design contracts:
//! - engine core owns its own loop and all mutable state (vLLM-V1 pattern);
//!   the server talks to it over channels only
//! - KV allocator supports per-layer cache kinds from day one:
//!   paged full-attention / sliding-window ring / recurrent state slots
//! - kernels come from versioned kernel packs (paddock-kernels), all in-house
//!
//! The first cut ships the skeleton: the backend trait and placeholder types,
//! so the server and harness can compile against stable seams while the
//! implementations fill in behind them.
pub mod align;
pub mod audio;
pub mod backend;
pub mod ckpt_pages;
pub mod clef_decision;
/// Cohere Transcribe 2 serving, host side (word timing on the heads).
#[cfg(feature = "cuda")]
pub mod cohere_asr;
/// Word timestamps + speaker labels from Transcribe's CTC head (host side).
#[cfg(feature = "cuda")]
pub mod ctc_align;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod cv_resize;
pub mod decision;
pub mod diarization;
#[cfg(feature = "cuda")]
pub mod doclayout;
pub mod encoder;
pub mod envset;
pub mod generator;
#[cfg(feature = "cuda")]
pub mod gpu;
#[cfg(feature = "cuda")]
pub mod gpu_model;
pub mod granite_layout;
pub mod host_memory;
pub mod image;
pub mod kv_plan;
pub mod kv_pool;
pub mod kv_tier;
#[cfg(feature = "cuda")]
pub mod masks;
pub mod metrics;
#[cfg(feature = "cuda")]
pub mod nemotron_asr;
pub mod pacing;
pub mod paged_radix;
pub mod phonon;
pub mod pillow;
#[cfg(feature = "cuda")]
pub mod reference;
pub mod sampler;
#[cfg(feature = "cuda")]
pub mod segment;
pub mod service;
pub mod spec;
pub mod spec_policy;
pub mod tabular;
pub mod tick_calibration;
pub mod tickseg;
#[cfg(feature = "cuda")]
pub mod tp_group;
pub mod transcriber;
pub mod whisper;

pub use backend::{Backend, BackendInfo};
