//! The opt-in decode attention arms for the muse geometry (fp8 KV, hd 128,
//! GQA 16): the tensor-core Q16xKv128 tile (slot 458) and the fused
//! single-pass GQA-16 walk (slot 380). Gates only - the walk that consults
//! them is `prefill_layers` (batch.rs).

use crate::gpu::GpuExecutor;

use super::batch::kv_split_band;

/// slot 458: Q16xKv128 tensor-core decode attention for the muse
/// hd128/G16 geometry - the trtllm-gen-class arm. FINAL output, sink folded,
/// no combine. Unlike `attn_fused16_arm` this carries no row gate (it wins at
/// every rung including B=1: bench/muse_fmha16_bench.cu, us/layer vs the
/// shipped vec8 splits=2 + combine pair - B=1/ctx128 13.60 -> 7.69, B=8/ctx256
/// 22.59 -> 10.25, B=32/ctx256 64.74 -> 12.11) and no context band gate (the
/// KV walk is KVT-chunked, so smem is constant in ctx).
///
/// OPT-IN (PADDOCK_ATTN_FMHA16=1) until the serve A/B and the acceptance
/// battery land. Two reasons to hold the default: this die has already shown
/// an isolated attention win turn into a live LOSS (see `attn_fused16_arm` -
/// the tick is ~97% die-occupied and vec8's tiny CTAs hide inside PDL
/// bubbles), and the arm is a NUMERICS CLASS CHANGE (relRMS 2.5e-6 vs the
/// production pair; K/V are exact but Q and P ride bf16 big+residual).
pub(super) fn attn_fmha16_arm(
    exec: &GpuExecutor,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    dtype: crate::gpu::KvDtype,
) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PADDOCK_ATTN_FMHA16").is_some())
        && exec.has_attn_decode_fmha16()
        && dtype == crate::gpu::KvDtype::Fp8E4m3
        && hd == 128
        && n_kv * 16 == n_head
}

///  FIN gate: single-split + in-kernel finalize is only sound when a
/// FIN-capable kernel will actually serve the shape - v8<256,2(,F8)> or
/// v8ks<512,8> (f16 only until v8ks grows its fp8 arm). Mirrors the pack
///  election: the fused single-pass GQA-16 decode arm (slot 380) -
/// one CTA per (kv-head, row), whole windowed K/V smem-staged, FINAL output
/// with the sink folded in-kernel; no partials, no combine. Bench
/// (muse_dec_attn_bench.cu, B=32): clearly ahead of vec8 splits=2 + combine
/// at ctx 128..768 (64.89 -> 40.76 us at ctx 256, rel 2.4e-7; note it needs
/// ../build/cutgemm.o on the link line).
/// Loses at B<=16 (few fat CTAs, latency-bound) - rows >= 24 keeps vec8
/// everywhere it wins. The band gate (<= 6, i.e. pos_max <= 768) is both the
/// measured win region AND the smem cap; graphs bake per band so the arm is
/// capture-safe. The muse geometry only (fp8 KV, hd128, G16).
///
/// FALSIFIED as A DEFAULT - the isolated-bench law again: the live decode
/// tick runs it slower, because vec8+combine's thousands of tiny CTAs hide
/// inside the PDL cascade's bubbles while the weight-bound GEMM stream owns
/// the wall, whereas the fused kernel's staged prologue sits on the critical
/// path. OPT-IN via PADDOCK_ATTN_FUSED16=1.
///
/// Attention is this tick's one real lever, though - attributing kernels by
/// DIE-TIME (duration x min(1, CTAs/148)) rather than raw duration, which
/// over-credits part-die kernels, the SWA attention band dominates what is
/// left to win. The shape to beat is a single fused paged-KV
/// sliding-window kernel per layer at ~128 CTAs / 512 threads, the
/// design TensorRT-LLM's generated fmha kernels use; ours is vec8
/// (2048-3072 CTAs, ~55us) plus a separate full-die combine (1024 CTAs,
/// ~27us). This proto does not reach that yet.
pub(super) fn attn_fused16_arm(
    exec: &GpuExecutor,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    dtype: crate::gpu::KvDtype,
    rows: usize,
    pmax: usize,
) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_ATTN_FUSED16").is_some())
        && exec.has_attn_decode_fused_gqa16()
        && dtype == crate::gpu::KvDtype::Fp8E4m3
        && hd == 128
        && n_kv * 16 == n_head
        && rows >= 24
        && kv_split_band(pmax) <= 6
}

/// Width gate for the k1-deep spec attention arm (both layer classes):
/// engage only at this many chunks (slots) or more - below it the KV is
/// L2-resident and the shared walk serializes issue-bound work (c8 258->201
/// when always-on). 32 slots × 4MB window ≈ the 128MB L2; 16 is the
/// measured-safe midpoint, env-tunable for A/Bs.
fn spec_swa_min_chunks() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_G4_SPEC_SWA_MIN_CHUNKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
}

/// Mirrors the pack's spec-FA fp8 kill (PADDOCK_NO_SPEC_FA_F8): the fp8
/// share-floor in the spec width gate is only sound when the pack will take
/// the FA route - with FA killed, sharing lands on the fused fp8 walk
/// (measured 615.5 vs per-row 840.1 at c8).
fn spec_fa_f8_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_NO_SPEC_FA_F8").is_none())
}

/// Width gate for the k1-deep spec attention arm, shared by the pure
/// verify tick and the mixed tick's front verify rows (verify-fold rung
/// A). Sharing the KV walk only pays when the walk is DRAM-bound; below
/// these widths both classes are L2-resident on the 128MB GB202 and the
/// shared walk just serializes issue-bound work, which costs narrow batches
/// badly.
/// - chunk floor: see `spec_swa_min_chunks`.
/// - FA-f8 floor: under fp8 KV the pack's spec-FA route replaces the
///   serializing shared walk, and beats both per-row and shared-walk.
///   Floor 8, not the pack's 4: at live=4 the FA grid (n_kv x 4 x splits)
///   starves the die and per-row still wins.
/// - Context-volume gate: once the live slots' layer KV spills L2, per-row
///   verify re-reads pay k1x DRAM and the calculus inverts, so sharing wins
///   from roughly 1.2k ctx up. Global layers (window 0) use a 2k span
///   bound.
pub(super) fn spec_width_ok(
    live: usize,
    window: usize,
    n_kv: usize,
    hd: usize,
    dtype: crate::gpu::KvDtype,
) -> bool {
    if live >= spec_swa_min_chunks() {
        return true;
    }
    if dtype == crate::gpu::KvDtype::Fp8E4m3 && live >= 8 && spec_fa_f8_on() {
        return true;
    }
    let kvb: usize = if dtype == crate::gpu::KvDtype::Fp8E4m3 {
        1
    } else {
        2
    };
    let span = if window > 0 { window } else { 2048 };
    live * span * n_kv * hd * kvb * 2 >= (96 << 20)
}

/// Verify-fold rung A kill: PADDOCK_G4_NO_MIXED_SPECFA=1
/// restores the per-row decode kernels for the mixed tick's front verify
/// rows - the A/B surface for the spec-arm route in prefill_layers.
pub(super) fn mixed_specfa_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_MIXED_SPECFA").is_none())
}
