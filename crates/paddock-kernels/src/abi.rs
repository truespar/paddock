//! The C ABI every kernel pack exports.
//!
//! Contract v0 is intentionally tiny: one well-known symbol (`paddock_pack_info`)
//! returning a static descriptor. The kernel entry-point tables get added when P1
//! defines the first real kernels - the descriptor's `abi_version` is what lets
//! us evolve that without silent breakage: loader rejects any mismatch, loudly.

/// Bump on any breaking change to the exported structs or symbol contracts.
/// v1: adds the kernel entry-point table (paddock_pack_kernels_v1).
pub const PACK_ABI_VERSION: u32 = 2;

/// Magic value so a random DLL can't masquerade as a pack ("PDKP").
pub const PACK_MAGIC: u32 = 0x504b_4450;

/// Static descriptor a pack exposes via `paddock_pack_info()`.
///
/// repr(C) and primitive-only deliberately: this crosses the FFI boundary and must
/// have an identical layout from any compiler that built the pack.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PackInfo {
    pub magic: u32,
    pub abi_version: u32,
    /// Target architecture tag, e.g. "cuda-sm86\0" - fixed buffer, NUL-terminated ASCII.
    pub arch: [u8; 16],
    /// Pack semantic version (its own release cadence, independent of the engine).
    pub pack_version: [u32; 3],
}

impl PackInfo {
    /// arch tag as &str, trimmed at the first NUL. Returns None on non-UTF8 garbage.
    pub fn arch_str(&self) -> Option<&str> {
        let end = self
            .arch
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.arch.len());
        std::str::from_utf8(&self.arch[..end]).ok()
    }
}

/// Symbol name packs must export: `extern "C" fn() -> *const PackInfo`.
pub const PACK_INFO_SYMBOL: &[u8] = b"paddock_pack_info\0";

/// Symbol for the v1 kernel table: `extern "C" fn() -> *const KernelTableV1`.
pub const PACK_KERNELS_V1_SYMBOL: &[u8] = b"paddock_pack_kernels_v1\0";

/// Return convention for every kernel launcher: 0 = success, otherwise the
/// raw cudaError_t - the engine formats it into a real error message.
pub type KernelStatus = i32;

/// Dequant launcher: `input` = device pointer to packed blocks, `output` =
/// device pointer to f32, `n_blocks` = block count, `stream` = CUstream the
/// engine owns (packs never create streams - scheduling belongs to the engine).
pub type DequantF32Fn = unsafe extern "C" fn(
    input: *const core::ffi::c_void,
    output: *mut core::ffi::c_void,
    n_blocks: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// RMSNorm: out = x * w / sqrt(mean(x²) + eps), one row of n elements.
pub type RmsNormF32Fn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    weight: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// YaRN NEOX rope in-place over [n_heads, head_dim]; parameter order matches
/// reference::ops::YarnRope::kernel_params so both sides consume identical
/// numbers.
#[allow(clippy::too_many_arguments)]
pub type RopeYarnF32Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    n_heads: u32,
    head_dim: u32,
    pos: u32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// In-place softmax over n scores with a sink logit (joins max + denominator,
/// holds no slot).
pub type SoftmaxSinkF32Fn = unsafe extern "C" fn(
    scores: *mut core::ffi::c_void,
    n: u32,
    sink: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// gate = swiglu_oai(gate, up) in-place, n elements.
pub type SwigluOaiF32Fn = unsafe extern "C" fn(
    gate: *mut core::ffi::c_void,
    up: *const core::ffi::c_void,
    n: u32,
    alpha: f32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// x += y, n elements (residual/bias adds).
pub type AddInplaceF32Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    y: *const core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// x += w * y, n elements (weighted expert accumulation).
pub type ScaleAddF32Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    y: *const core::ffi::c_void,
    w: f32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched multi-head attention for one decode query token: GQA + per-head
/// attention sinks + sliding window, online (flash-style) softmax. Replaces the
/// per-head score-gemv / softmax / output-gemv loop with a single launch.
///
/// q/out: [n_heads*head_dim] (query already RoPE'd). k_cache/v_cache:
/// [_ * kv_dim] rows, head kvh at `p*kv_dim + kvh*head_dim`. sinks: [n_heads].
/// Attends positions `first_pos .. first_pos+n_pos`. head_dim must be a power of 2.
#[allow(clippy::too_many_arguments)]
pub type AttnDecodeF32Fn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k_cache: *const core::ffi::c_void,
    v_cache: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    first_pos: u32,
    n_pos: u32,
    kv_dim: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// MoE top-k router: biased `logits` [n_expert] -> top-k expert ids (u32) and
/// softmax-over-selected weights (f32), on device (no host round-trip).
pub type MoeTopkFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    n_expert: u32,
    k: u32,
    out_idx: *mut core::ffi::c_void,
    out_w: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused MXFP4-dequant + GEMV for one expert selected by a device index:
/// y[o] = bias[e][o] + Σ_i dequant(W[e][o][i])·x[i], e = idx[slot]. `bias` may be
/// null. Rows are block-aligned (in_dim % 32 == 0).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4GemvIndexedFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    slot: u32,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// x[..n] += w[slot] * y[..n], with the weight read from a device buffer.
pub type ScaleAddDevFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    y: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    slot: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused Q8_0-dequant + GEMV for a dense weight (attention q/k/v/o, router,
/// lm_head): y[o] = bias[o] + Σ_i dequant(W[o][i])·x[i]. `w` is Q8_0
/// [in_dim, out_dim] in GGUF layout (out_dim rows of in_dim contiguous elems);
/// `bias` may be null. Rows are block-aligned (in_dim % 32 == 0). Keeps the
/// weight Q8_0-resident - ~3.8× less bandwidth than dequant-to-f32 then cuBLAS.
pub type Q8_0GemvFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// FlashDecoding partial: one block per (head, split), online softmax over the
/// split's KV slice -> UNnormalized partial output `out_o` [n_heads*n_splits*head_dim]
/// plus per-partial (max, sum) in `out_ml` [n_heads*n_splits*2]. Sink is applied
/// in the combine, not here. head_dim must be a multiple of 32.
#[allow(clippy::too_many_arguments)]
pub type AttnDecodePartialFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k_cache: *const core::ffi::c_void,
    v_cache: *const core::ffi::c_void,
    out_o: *mut core::ffi::c_void,
    out_ml: *mut core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    first_pos: u32,
    n_pos: u32,
    n_splits: u32,
    kv_dim: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// FlashDecoding combine: merge the n_splits partials per head (flash log-sum-exp
/// rule) into `out` [n_heads*head_dim], folding the per-head sink into the
/// denominator. One block per head; head_dim threads.
pub type AttnDecodeCombineFn = unsafe extern "C" fn(
    in_o: *const core::ffi::c_void,
    in_ml: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused MoE gate+up+swiglu, batched over active experts. grid (ff, n_active):
/// each block drives both projections for expert `idx[slot]` from a single read of
/// `x`, then applies swiglu_oai and writes `out` [n_active*ff]. Replaces the
/// per-expert gate/up GEMV + swiglu chain.
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    alpha: f32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused MoE down projection + weighted expert mix + residual add. grid (embd):
/// each block sums Σ_slot w[slot]·(down_e·fused[slot] + bias) over active experts
/// and adds it straight into `residual` [embd]. Replaces the per-expert down GEMV
/// + scale_add + the zero-init and final residual add.
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeDownFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fused: *const core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched Q8_0 GEMM: y[b][o] = bias[o] + Σ_i dequant(W[o][i])·x[b][i] for
/// b in 0..batch. `x` is row-major [batch, in_dim], `y` is [batch, out_dim].
/// The weight row is dequanted once and applied across the batch - the
/// weight-read amortization that makes concurrent decode scale with the batch.
pub type Q8_0GemmFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Quantize an f32 activation `x` [n] to symmetric int8 `q` [n] + per-32-block
/// f32 `scale` [n/32] - the Q8_1-style activation quantization that enables the
/// integer `__dp4a` dot-product path (llama.cpp/mistral.rs method).
pub type QuantizeQ8Fn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// dp4a Q8_0 GEMV: y[o] = bias[o] + Σ_b wscale[b]·ascale[b]·Σ dp4a(w_int8, a_int8).
/// `xq`/`xs` are the pre-quantized activation (int8 + scale). Integer dot on the
/// hardware dp4a unit - ~10× fewer instructions than f32 dequant, at the cost of
/// activation-quantization error (perplexity-close, not bit-exact to f32).
pub type Q8_0GemvDp4aFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// dp4a MXFP4 GEMV for one device-indexed expert (MoE), against a pre-quantized
/// activation. Nibbles unpack to int8 in-register (`__byte_perm`, no LUT) then
/// integer `__dp4a` - the compute-bound MoE's ~10× lever. Perplexity-close.
#[allow(clippy::too_many_arguments)]
pub type Mxfp4GemvIndexedDp4aFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    slot: u32,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// dp4a fused MoE gate+up+swiglu over active experts, against a pre-quantized
/// activation (`xq`/`xs`). Integer __dp4a versions of both projections.
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpDp4aFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    alpha: f32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// dp4a fused MoE down + weighted mix + residual add. The per-expert swiglu
/// output arrives pre-quantized per slot (`fused_q`/`fused_s`).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeDownDp4aFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fused_q: *const core::ffi::c_void,
    fused_s: *const core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched decode attention: grid (n_heads, batch). Block (h, b) attends
/// sequence b's own KV cache (contiguous [batch][max_ctx][kv_dim]) up to its own
/// `positions[b]`. The per-sequence attention continuous batching needs; at batch
/// B it launches n_heads*B blocks (better GPU fill than the batch-1 path).
#[allow(clippy::too_many_arguments)]
pub type AttnDecodeBatchFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    kc: *const core::ffi::c_void,
    vc: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    // per-row KV slot (null -> row index; prefill maps many rows to one slot)
    slots: *const core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    kv_dim: u32,
    swa_window: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched rmsnorm: one block per row of x [batch, n], shared norm weight.
pub type RmsNormBatchFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched YaRN rope: one thread per (sequence, head), each at its sequence's
/// own `positions[b]`. x is [batch, n_heads*head_dim].
#[allow(clippy::too_many_arguments)]
pub type RopeYarnBatchFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    n_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched KV append: scatter each sequence's kv row into its own cache
/// [batch, max_ctx, kv_dim] at its own `positions[b]`.
pub type KvAppendBatchFn = unsafe extern "C" fn(
    kv: *const core::ffi::c_void,
    cache: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    // per-row KV slot (null -> row index; prefill maps many rows to one slot)
    slots: *const core::ffi::c_void,
    kv_dim: u32,
    max_ctx: u32,
    batch: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Paged batched decode attention: same online-softmax math as
/// `AttnDecodeBatchFn`, but K/V live in a shared block pool `[n_blocks, 16,
/// kv_dim]` and are addressed through each slot's block table
/// (`block_tables + slot*blocks_per_slot`), one internally-contiguous 16-token
/// run per block. No `max_ctx` - capacity is the pool, not a per-slot
/// reservation. Bit-exact vs the dense kernel (only the per-token base differs).
#[allow(clippy::too_many_arguments)]
pub type AttnDecodeBatchPagedFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    // per-row KV slot (null -> row index; prefill maps many rows to one slot)
    slots: *const core::ffi::c_void,
    // flattened per-slot block tables, stride `blocks_per_slot` (u32 block ids)
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    swa_window: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Paged batched KV append: scatter each row's kv into the block pool at
/// `block_tables[slot*blocks_per_slot + pos/16]`, intra-block offset `pos%16`.
#[allow(clippy::too_many_arguments)]
pub type KvAppendBatchPagedFn = unsafe extern "C" fn(
    kv: *const core::ffi::c_void,
    pool: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    // per-row KV slot (null -> row index; prefill maps many rows to one slot)
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    kv_dim: u32,
    batch: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Paged FlashDecoding partial (P3b): the split analog of `AttnDecodeBatchPagedFn`
/// - each block writes an unnormalized `(O, m, l)` partial over its KV chunk,
///   merged by the (unchanged, position-agnostic) `attn_decode_batch_combine`. K/V
///   come from the block pool via block tables. Bit-exact vs the dense partial.
#[allow(clippy::too_many_arguments)]
pub type AttnDecodeBatchPartialPagedFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    out_o: *mut core::ffi::c_void,
    out_ml: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    swa_window: u32,
    n_splits: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Paged tiled prefill (P4b): the tiled flash-prefill (single slot, all rows
/// share it) reading K/V from the block pool via the slot's block table.
/// Bit-exact vs the dense tiled `attn_prefill`; gives paged prefill the tiled
/// perf class instead of the P4 decode-class fallback. WMMA (f16) paging is P4b-2.
#[allow(clippy::too_many_arguments)]
pub type AttnPrefillPagedFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    swa_window: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// `AttnDecodeBatchFn` + `win_pos` right after `positions` (slots 651/652):
/// the row's TRUE position, from which a sliding layer's window floor is
/// derived, where `positions` is the attention BOUND. Null = same as
/// positions (every causal row); a bidirectional span - the diffusion
/// canvas, an image span, the DFlash block - passes its real positions so
/// its first rows keep their oldest keys.
pub type AttnPrefillWpFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    kc: *const core::ffi::c_void,
    vc: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    win_pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    kv_dim: u32,
    swa_window: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// `AttnPrefillPagedFn` + `win_pos` after `positions` (slot 653) - see
/// `AttnPrefillWpFn`.
pub type AttnPrefillPagedWpFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    win_pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    swa_window: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// `attn_prefill_f16_paged2` + `win_pos` after `positions` (slot 654):
/// the a16 election with the floors from the true positions.
pub type AttnPrefillPaged2WpFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    win_pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    swa_window: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    a16: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched fused MoE gate+up+swiglu: grid (ff, n_active, batch); block (o,slot,b)
/// drives expert idx[b][slot] for token b's activation x[b] -> out [batch,n_active,ff].
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpBatchFn = unsafe extern "C" fn(
    gate_w: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_w: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    batch: u32,
    alpha: f32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched fused MoE down + weighted mix + residual add: grid (embd, batch);
/// block (o, b) sums the active experts into `residual` [batch, embd] (pre-zeroed).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeDownBatchFn = unsafe extern "C" fn(
    down_w: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fused: *const core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched MoE top-k router: grid `batch`, token b's biased logits [n_expert]
/// -> top-k `out_idx`/`out_w` [batch, k]. Bias folded in.
pub type MoeTopkBatchFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    n_expert: u32,
    k: u32,
    out_idx: *mut core::ffi::c_void,
    out_w: *mut core::ffi::c_void,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Reverse routing map: slot_of[b][e] = slot at which token b selected expert e,
/// else 255. `idx` [batch, n_active] -> `slot_of` [batch, n_expert] (u8).
pub type MoeSlotMapFn = unsafe extern "C" fn(
    idx: *const core::ffi::c_void,
    slot_of: *mut core::ffi::c_void,
    n_active: u32,
    n_expert: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Grouped MoE gate+up+swiglu: grid (ff, n_expert). Each expert row is dequanted
/// once and reused across every token that selected it (via `slot_of`) - the
/// weight-read+dequant amortization behind concurrent MoE throughput.
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpGroupedFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    slot_of: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_expert: u32,
    n_active: u32,
    batch: u32,
    alpha: f32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Grouped MoE down + weighted mix + residual add: grid (embd, n_expert). Each
/// expert down row dequanted once, reused across its tokens, atomic-added into
/// `residual` [batch, embd] - which must already hold the post-attention hidden
/// state (the expert mix accumulates on top; do not zero it).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeDownGroupedFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    slot_of: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fused: *const core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_expert: u32,
    n_active: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Tiled grouped MoE gate+up+swiglu (SGEMM shape): a BN-wide output tile per
/// expert, K-tiled with staged activations/weights reused across the register
/// micro-tile. Same signature/output layout as the grouped kernel - a drop-in
/// higher-arithmetic-intensity replacement.
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpGemmFn = unsafe extern "C" fn(
    gate_w: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_w: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    slot_of: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_expert: u32,
    n_active: u32,
    batch: u32,
    alpha: f32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// moe_align: group token-expert pairs by expert into contiguous BM-padded blocks
/// (sorted_row / sorted_slot / block_expert) so the sorted GEMM reads each expert's
/// tokens directly. Single block.
pub type MoeAlignFn = unsafe extern "C" fn(
    idx: *const core::ffi::c_void,
    sorted_row: *mut core::ffi::c_void,
    sorted_slot: *mut core::ffi::c_void,
    block_expert: *mut core::ffi::c_void,
    rows: u32,
    n_active: u32,
    n_expert: u32,
    max_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sorted tiled MoE gate+up+swiglu: reads the moe_align layout, writes swiglu output
/// contiguously to fused_sorted. grid (ceil(ff/BN), max_blocks).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpGemmSortedFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    fused_sorted: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    max_blocks: u32,
    alpha: f32,
    limit: f32,
    use_tc: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sorted tiled MoE down + weighted mix + residual add: reads fused_sorted, scatters
/// weighted results into `residual` (which must hold the post-attention hidden
/// state). grid (ceil(embd/BN), max_blocks).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeDownGemmSortedFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fused_sorted: *const core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    use_tc: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Repack MXFP4 from the 17-byte on-disk block into aligned data (16 bytes/block)
/// + a separate contiguous e8m0 scale stream, so the sorted GEMM's weight load is
///   coalesced. Run once per expert-weight tensor at load. `n_blocks` = bytes/17.
pub type Mxfp4RepackFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst_data: *mut core::ffi::c_void,
    dst_scale: *mut core::ffi::c_void,
    n_blocks: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Convert an f32 buffer to f16 element-wise (`dst[i] = f16(src[i])`), n elements.
/// Used to store a post-rope K/V row into the fp16 KV cache on the single-stream path.
pub type ConvertF32F16Fn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    n: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched FlashDecoding partial: grid (n_heads, batch, n_splits). Each block runs
/// a partial online softmax over sequence b's KV slice s (its own position/slot/
/// window) and writes an unnormalized partial. Pair with `attn_decode_batch_combine`.
#[allow(clippy::too_many_arguments)]
pub type AttnDecodeBatchPartialFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    kc: *const core::ffi::c_void,
    vc: *const core::ffi::c_void,
    out_o: *mut core::ffi::c_void,
    out_ml: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    kv_dim: u32,
    swa_window: u32,
    n_splits: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched FlashDecoding combine: grid (n_heads, batch). Merges the `n_splits`
/// partials per (head, sequence) into `out` [batch, n_heads, head_dim], folding the
/// per-head sink into the denominator.
pub type AttnDecodeBatchCombineFn = unsafe extern "C" fn(
    in_o: *const core::ffi::c_void,
    in_ml: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Qwen3.5 Gated DeltaNet recurrence (linear attention). Grid = n_heads,
/// block = head_dim; thread j owns column j of the [head_dim x head_dim] per-head
/// state. Processes the whole `n_tokens` sequence, L2-norming q,k and scaling q
/// by 1/sqrt(head_dim) internally; `state` is [n_heads, head_dim, head_dim] read/
/// written (pass zeros to start). Matches reference::delta_net::gated_delta_recurrent.
#[allow(clippy::too_many_arguments)]
pub type GatedDeltaRecurrentFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Depthwise causal conv1d (kernel `k`) + SiLU - the Qwen3.5 DeltaNet input conv.
/// `x` [n_tokens, conv_dim], `w` [conv_dim, k] (`w[c*k+kk]`), `out` [n_tokens,
/// conv_dim]. Matches reference::delta_net::causal_conv1d_silu (zero left-padding).
pub type CausalConv1dSiluFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_tokens: u32,
    conv_dim: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// DeltaNet gate math: `beta = sigmoid(b)`; `g = ssm_a · softplus(a + dt_bias)`.
/// `a`,`b` [n_tokens, n_heads]; `ssm_a`,`dt_bias` [n_heads]; `g`,`beta` out.
/// Matches reference::delta_net::delta_gate.
#[allow(clippy::too_many_arguments)]
pub type DeltaGateFn = unsafe extern "C" fn(
    a: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    ssm_a: *const core::ffi::c_void,
    dt_bias: *const core::ffi::c_void,
    g: *mut core::ffi::c_void,
    beta: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Gated RMSNorm over `d` per row: `out = (x·rsqrt(mean(x²)+eps))·weight·silu(z)`.
/// `x`,`z`,`out` [n_rows, d]; `weight` [d]. Matches reference::delta_net::gated_rmsnorm.
#[allow(clippy::too_many_arguments)]
pub type GatedRmsNormFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    z: *const core::ffi::c_void,
    weight: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_rows: u32,
    d: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Split the DeltaNet conv output [n_tokens, 2·key_dim+value_dim] into q,k (key
/// heads, GQA-repeated to n_v_heads) and v (value heads); each output is
/// [n_tokens, n_v_heads, s]. `key_dim = s·n_k_heads`, `value_dim = s·n_v_heads`.
pub type DeltanetSplitGqaFn = unsafe extern "C" fn(
    conv: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    k_out: *mut core::ffi::c_void,
    v_out: *mut core::ffi::c_void,
    n_tokens: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    s: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Partial sectioned M-RoPE (Qwen3.5 multimodal rotary), in-place over
/// `x` [n_tokens, n_heads*head_dim]. Rotates NEOX pairs (p, p + n_rot/2) for
/// p in [0, n_rot/2); channels [n_rot, head_dim) pass through untouched. Each
/// pair p picks its position axis from the cumulative `sections` [t,h,w,e]:
/// `positions` is [4, n_tokens] axis-major (positions[axis*n_tokens + t]). For
/// text all four axes carry the token index and this collapses to partial NEOX
/// rope; for vision the axes differ. theta_scale = freq_base^(-2/n_rot). Matches
/// reference::qwen35_attn::mrope (ggml GGML_ROPE_TYPE_MROPE, non-interleaved).
#[allow(clippy::too_many_arguments)]
pub type MropeF32Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    n_rot: u32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    s0: u32,
    s1: u32,
    s2: u32,
    s3: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sigmoid gate, in-place: `x[i] *= sigmoid(gate[i])`, n elements. The Qwen3.5
/// full-attention output gate (`attn * sigmoid(gate)`).
pub type MulSigmoidF32Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    gate: *const core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Plain SwiGLU in-place: `gate[i] = silu(gate[i]) * up[i]`, n elements. The
/// standard Llama/Qwen FFN activation (no OAI clamps). Matches
/// reference::ops::swiglu.
pub type SwigluF32Fn = unsafe extern "C" fn(
    gate: *mut core::ffi::c_void,
    up: *const core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Gather one embedding row selected by a device-resident token id:
/// `out[i] = table[token[0]*embd + i]`. The token id lives on device so the whole
/// decode step is CUDA-graph-capturable (only device-buffer contents change per
/// token, never a captured host address). `table` [vocab*embd] f32, `out` [embd].
pub type EmbedGatherFn = unsafe extern "C" fn(
    table: *const core::ffi::c_void,
    token: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    embd: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Greedy decode epilogue for a graph-resident loop: argmax(`logits`[vocab]) ->
/// next token id (ties broken by lowest index, matching a host first-max scan),
/// then advance all per-token state on-device so the captured graph can replay
/// with no host round-trip: write the id into `token` (next replay's input),
/// append it to `out_ids[step]`, bump `step`, and set `pos`/`mrope` to pos+1.
/// One block; grid-independent (capturable).
pub type ArgmaxAdvanceFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    vocab: u32,
    pmax: *mut core::ffi::c_void,
    pidx: *mut core::ffi::c_void,
    n_parts: u32,
    token: *mut core::ffi::c_void,
    pos: *mut core::ffi::c_void,
    mrope: *mut core::ffi::c_void,
    out_ids: *mut core::ffi::c_void,
    step: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused FFN gate+up+SwiGLU over the repacked Q8_0 layout: `out[o] =
/// silu(sum_i gate[o][i]*gscale[o][i/32]*x[i]) * sum_i up[o][i]*uscale[o][i/32]*x[i]`.
/// Collapses the two projection GEMVs + the elementwise SwiGLU into one launch
/// (reads x once, no intermediate buffers), f32-exact. `ff` = output width.
pub type Q8_0FfnGateUpSwigluFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused DeltaNet alpha+beta projection + gate (decode): `a=alpha·x`, `b=beta·x`,
/// then `beta_out[o]=sigmoid(b)`, `g[o]=ssm_a[o]*softplus(a+dt_bias[o])`. Collapses
/// two skinny (out=n_heads) latency-bound GEMVs + delta_gate into one launch.
/// alpha/beta in the repacked Q8_0 layout; f32-exact.
pub type DeltanetAlphaBetaGateFn = unsafe extern "C" fn(
    a_data: *const core::ffi::c_void,
    a_scale: *const core::ffi::c_void,
    b_data: *const core::ffi::c_void,
    b_scale: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    ssm_a: *const core::ffi::c_void,
    dt_bias: *const core::ffi::c_void,
    g: *mut core::ffi::c_void,
    beta: *mut core::ffi::c_void,
    in_dim: u32,
    n_heads: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched GEMM over the repacked Q8_0 layout - the prefill matmul. `y[b][o] =
/// bias[o] + Σ_i data[o][i]·scale[o][i/32]·x[b][i]` for b in [0, batch). The batch
/// is tiled inside the kernel so the weight is read once per 16 tokens (not per
/// token); at batch=1 the math is bit-identical to `q8_0_gemv_repacked`.
pub type Q8_0GemmRepackedFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched embedding gather: `out[t] = table[tokens[t]]` for t in [0, n_tokens) -
/// the prefill analog of `embed_gather` (token ids read from device).
pub type EmbedGatherBatchFn = unsafe extern "C" fn(
    table: *const core::ffi::c_void,
    tokens: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    embd: u32,
    n_tokens: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Dequant a repacked Q8_0 weight into dense f16 (`out[i] = f16(data[i] *
/// scale[i/32])`) - staging for the cuBLAS tensor-core prefill GEMM.
pub type Q8_0RepackedToF16Fn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// `gated_delta_recurrent` + per-token state snapshots (`snap` [n_tokens, n_heads,
/// D, D] gets each token's post-update state) - the speculative-decode verify
/// pass, so partial acceptance rolls the recurrent state back with one memcpy.
/// Math/order identical to the plain kernel (f32-exact).
pub type GatedDeltaRecurrentSnapFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    snap: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Repack a Q8_0 weight from the interleaved 34-byte block (f16 scale + 32 int8)
/// into two aligned streams: `dst_data` [n_blocks*32] contiguous int8 and
/// `dst_scale` [n_blocks] f16 - so the GEMV can vectorize the weight load. Run
/// once per weight at load. `n_blocks` = total elements / 32. Reorganization only
/// (same byte count as the source), no precision change.
pub type Q8_0RepackFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst_data: *mut core::ffi::c_void,
    dst_scale: *mut core::ffi::c_void,
    n_blocks: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Vectorized fused Q8_0 GEMV over the repacked layout: `y[o] = bias[o] +
/// sum_i (int8 data[o][i]) * scale[o][i/32] * x[i]`, f32 accumulate. Loads the
/// int8 weight stream 16 bytes at a time (int4) instead of byte-wise - the decode
/// bandwidth lever. `data` [out_dim*in_dim] int8, `scale` [out_dim*(in_dim/32)]
/// f16. `in_dim % 32 == 0`.
pub type Q8_0GemvRepackedFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Single-token depthwise causal conv1d + SiLU with a persistent window - the
/// Qwen3.5 DeltaNet conv on the O(1) decode path. `win` [(k-1), conv_dim] holds the
/// previous k-1 tokens' pre-conv input (win[0]=oldest); `x_new` [conv_dim] is this
/// token. `out[c] = silu(sum_{j<k-1} w[c,j]*win[j,c] + w[c,k-1]*x_new[c])`, then the
/// window advances (drop oldest, append x_new). `w` [conv_dim, k] (`w[c*k+kk]`).
pub type ConvStepF32Fn = unsafe extern "C" fn(
    win: *mut core::ffi::c_void,
    x_new: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    conv_dim: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Split the Qwen3.5 full-attn joint QG projection `qg` [n_tokens, n_heads*2*head_dim]
/// (per head: query[head_dim] then gate[head_dim]) into contiguous `q_out` and
/// `gate_out`, each [n_tokens, n_heads*head_dim]. `q_out[t,h,:]=qg[t,h,0:head_dim]`,
/// `gate_out[t,h,:]=qg[t,h,head_dim:2*head_dim]`.
pub type SplitQgFn = unsafe extern "C" fn(
    qg: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    gate_out: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// The v1 entry-point table. Growth rule: new entries append at the end and
/// `size` tells the engine how much of the table the pack actually filled -
/// old packs stay loadable, missing entries read as None (the loader
/// zero-fills past the pack's declared size).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelTableV1 {
    /// size_of the table as the PACK compiled it
    pub size: u32,
    pub _reserved: u32,
    pub mxfp4_dequant_f32: Option<DequantF32Fn>,
    pub q8_0_dequant_f32: Option<DequantF32Fn>,
    pub rmsnorm_f32: Option<RmsNormF32Fn>,
    pub rope_yarn_f32: Option<RopeYarnF32Fn>,
    pub softmax_sink_f32: Option<SoftmaxSinkF32Fn>,
    pub swiglu_oai_f32: Option<SwigluOaiF32Fn>,
    pub add_inplace_f32: Option<AddInplaceF32Fn>,
    pub scale_add_f32: Option<ScaleAddF32Fn>,
    pub attn_decode_f32: Option<AttnDecodeF32Fn>,
    pub moe_topk: Option<MoeTopkFn>,
    pub mxfp4_gemv_indexed: Option<Mxfp4GemvIndexedFn>,
    pub scale_add_dev: Option<ScaleAddDevFn>,
    pub q8_0_gemv: Option<Q8_0GemvFn>,
    pub attn_decode_partial: Option<AttnDecodePartialFn>,
    pub attn_decode_combine: Option<AttnDecodeCombineFn>,
    pub mxfp4_moe_gate_up: Option<Mxfp4MoeGateUpFn>,
    pub mxfp4_moe_down: Option<Mxfp4MoeDownFn>,
    pub q8_0_gemm: Option<Q8_0GemmFn>,
    pub quantize_q8: Option<QuantizeQ8Fn>,
    pub q8_0_gemv_dp4a: Option<Q8_0GemvDp4aFn>,
    pub mxfp4_gemv_indexed_dp4a: Option<Mxfp4GemvIndexedDp4aFn>,
    pub mxfp4_moe_gate_up_dp4a: Option<Mxfp4MoeGateUpDp4aFn>,
    pub mxfp4_moe_down_dp4a: Option<Mxfp4MoeDownDp4aFn>,
    pub attn_decode_batch: Option<AttnDecodeBatchFn>,
    pub rmsnorm_batch: Option<RmsNormBatchFn>,
    pub rope_yarn_batch: Option<RopeYarnBatchFn>,
    pub kv_append_batch: Option<KvAppendBatchFn>,
    pub mxfp4_moe_gate_up_batch: Option<Mxfp4MoeGateUpBatchFn>,
    pub mxfp4_moe_down_batch: Option<Mxfp4MoeDownBatchFn>,
    pub moe_topk_batch: Option<MoeTopkBatchFn>,
    pub moe_slot_map: Option<MoeSlotMapFn>,
    pub mxfp4_moe_gate_up_grouped: Option<Mxfp4MoeGateUpGroupedFn>,
    pub mxfp4_moe_down_grouped: Option<Mxfp4MoeDownGroupedFn>,
    pub mxfp4_moe_gate_up_gemm: Option<Mxfp4MoeGateUpGemmFn>,
    pub moe_align: Option<MoeAlignFn>,
    pub mxfp4_moe_gate_up_gemm_sorted: Option<Mxfp4MoeGateUpGemmSortedFn>,
    pub mxfp4_moe_down_gemm_sorted: Option<Mxfp4MoeDownGemmSortedFn>,
    pub mxfp4_repack: Option<Mxfp4RepackFn>,
    pub convert_f32_f16: Option<ConvertF32F16Fn>,
    pub attn_decode_batch_partial: Option<AttnDecodeBatchPartialFn>,
    pub attn_decode_batch_combine: Option<AttnDecodeBatchCombineFn>,
    pub gated_delta_recurrent: Option<GatedDeltaRecurrentFn>,
    pub causal_conv1d_silu: Option<CausalConv1dSiluFn>,
    pub delta_gate: Option<DeltaGateFn>,
    pub gated_rmsnorm: Option<GatedRmsNormFn>,
    pub deltanet_split_gqa: Option<DeltanetSplitGqaFn>,
    pub mrope: Option<MropeF32Fn>,
    pub mul_sigmoid: Option<MulSigmoidF32Fn>,
    pub swiglu: Option<SwigluF32Fn>,
    pub split_qg: Option<SplitQgFn>,
    pub conv_step: Option<ConvStepF32Fn>,
    pub q8_0_repack: Option<Q8_0RepackFn>,
    pub q8_0_gemv_repacked: Option<Q8_0GemvRepackedFn>,
    pub embed_gather: Option<EmbedGatherFn>,
    pub argmax_advance: Option<ArgmaxAdvanceFn>,
    pub q8_0_ffn_gate_up_swiglu: Option<Q8_0FfnGateUpSwigluFn>,
    pub deltanet_alpha_beta_gate: Option<DeltanetAlphaBetaGateFn>,
    pub q8_0_gemm_repacked: Option<Q8_0GemmRepackedFn>,
    pub embed_gather_batch: Option<EmbedGatherBatchFn>,
    pub q8_0_repacked_to_f16: Option<Q8_0RepackedToF16Fn>,
    pub gated_delta_recurrent_snap: Option<GatedDeltaRecurrentSnapFn>,
    /// Small-batch (≤12 rows) tiled GEMM over the repacked layout - the spec-decode
    /// verify matmul: x staged in shared across 16 output rows/block, so activation
    /// L2 traffic doesn't scale with out_dim. Same signature as Q8_0GemmRepackedFn.
    pub q8_0_gemm_repacked_mt: Option<Q8_0GemmRepackedFn>,
    /// int8 MMQ small-batch GEMM: pre-quantized activations (xq int8 + xs per-32
    /// f32 scales, from `quantize_q8`) × repacked Q8_0 weight via __dp4a, f32
    /// accumulate. `(data, scale, xq, xs, y, in_dim, out_dim, batch, stream)`.
    /// Not f32-bit-exact (activation quantization) - llama.cpp's own numeric class.
    pub q8_0_gemm_mt_dp4a: Option<Q8_0GemmRepackedFn>,
    pub layernorm: Option<LayernormFn>,
    pub gelu: Option<GeluFn>,
    pub bias_add: Option<BiasAddFn>,
    pub mrope_vision: Option<MropeVisionFn>,
    pub vision_attn: Option<VisionAttnFn>,
    pub gated_delta_recurrent_slots: Option<GatedDeltaRecurrentSlotsFn>,
    pub conv_step_slots: Option<ConvStepSlotsFn>,
    /// Multi-column (2..=8) dp4a GEMV - llama's mmvq shape: one block per output
    /// row, weight read once, int8 activation columns from L2. Same signature as
    /// the MT dp4a GEMM (`batch` = ncols).
    pub q8_0_gemv_dp4a_nc: Option<Q8_0GemmRepackedFn>,
    /// Wide-batch dp4a GEMM (32 rows per weight pass, 1 output row/warp) - the
    /// B>=17 serving matmul. Same signature as the MT variant.
    pub q8_0_gemm_mt_dp4a_wide: Option<Q8_0GemmRepackedFn>,
    /// DeltaNet split+GQA with fused q/k L2-normalization (q pre-scaled by
    /// 1/sqrt(s)) - feeds the v2 recurrence, which takes q,k pre-normalized.
    /// Same signature/layouts as `deltanet_split_gqa`; `s` must be a multiple
    /// of 32, at most 128.
    pub deltanet_split_gqa_norm: Option<DeltanetSplitGqaFn>,
    /// Gated delta recurrence v2 - warp-per-state-column (llama shape), one body
    /// for all variants: slots NULL => seq b uses state slot b; snap non-NULL =>
    /// per-token t-major snapshots; n_tokens > 1 => in-register chunk loop.
    /// State/snapshot [D, D] tiles are TRANSPOSED vs v1 (column-contiguous);
    /// q/k/v/out [B, T, n_heads, D] with q,k pre-normalized; g/beta [B, T,
    /// n_heads]. head_dim must be 128.
    pub gated_delta_recurrent_v2: Option<GatedDeltaRecurrentV2Fn>,
    /// Row-wise argmax: out[row] = index of max logit (lowest index on ties,
    /// matching the host argmax). `(logits, out_u32, rows, n, stream)`.
    pub argmax_rows: Option<ArgmaxRowsFn>,
    /// Batched-spec conv-ext staging: ext[b] = window(slots[b]) ++ mixed[b].
    /// `(wins, slots, mixed, ext, batch, km1, r, conv_dim, stream)`.
    pub conv_ext_build_slots: Option<ConvExtBuildSlotsFn>,
    /// Causal conv+SiLU over per-slot extended segments, emitting only the r
    /// real rows. `(ext, w, out, batch, km1, r, conv_dim, k, stream)`; k must
    /// equal km1+1.
    pub conv_chunk_ext: Option<ConvChunkExtFn>,
    /// Ragged spec commit, state half: roll each short slot's state back to
    /// snapshot committed[b]-1. `(states, snap, slots, committed, batch, r,
    /// n_heads, head_dim, stream)`; head_dim must be a multiple of 4.
    pub state_restore_slots: Option<StateRestoreSlotsFn>,
    /// Ragged spec commit, conv half: window(slots[b]) = ext[b] rows
    /// [committed[b], committed[b]+km1). `(ext, wins, slots, committed, batch,
    /// km1, r, conv_dim, stream)`.
    pub conv_commit_slots: Option<ConvCommitSlotsFn>,
    /// Advance staged per-row positions on device: pos[0..r] += 1 and
    /// mrope[0..4r] += 1. `(pos, mrope, r, stream)` - captured between the
    /// unrolled MTP draft steps so the whole draft loop replays as one graph.
    pub bump_rows_u32: Option<BumpRowsU32Fn>,
    /// int8 tensor-core Q8_0 GEMM (mma.sync m16n8k32); same per-block-scale
    /// numeric class as the dp4a MT kernel. `(data, scale, xq, xs, y, in_dim,
    /// out_dim, batch, stream)`; out_dim % 16 == 0, in_dim % 32 == 0.
    pub q8_0_gemm_mma: Option<Q8GemmMmaFn>,
    /// Activation quantize into the flat mmq layout: `[chunk][col][4 f32
    /// scales + 128 int8]` (144 B per block), columns zero-padded to a
    /// multiple of 128. Scale math identical to `quantize_q8` - the values
    /// are bit-identical, only the placement differs. Caller allocates
    /// `ceil(in_dim/128) * pad128(batch) * 144` bytes.
    /// `(x, yq, in_dim, batch, stream)`.
    pub quantize_q8_mmq: Option<QuantizeQ8MmqFn>,
    /// mmq-class int8 tensor-core GEMM (K staged 256 deep, ntx=2 warp shape,
    /// one block/SM, stream-k on low-tile-count grids): activations in
    /// `quantize_q8_mmq` layout. Same numeric class as `q8_0_gemm_mma` (and
    /// bit-exact with it when the launch tiles plainly, i.e. `fixup` NULL or
    /// tile efficiency >= 90%). `fixup` is stream-k scratch of >= 256 * 128 *
    /// 128 f32 (the 256-SM sizing contract), or NULL to force plain tiling.
    /// `(data, scale, yq, fixup, y, in_dim, out_dim, batch, stream)`;
    /// out_dim % 16 == 0, in_dim % 32 == 0.
    pub q8_0_gemm_mmq: Option<Q8GemmMmqFn>,
    /// Tiled prefill attention: one block per (q-head, 16-query tile), K/V
    /// streamed through shared, online softmax. Same signature and value
    /// math as `attn_decode_batch` (sinks/positions/swa/GQA/kv_dtype), same
    /// numeric class (per-32-key-tile update order, not bit-identical).
    /// Requires head_dim == 128 and `slots` non-null with one slot shared by
    /// all rows (true for every prefill pass) - use `attn_decode_batch`
    /// otherwise.
    pub attn_prefill: Option<AttnDecodeBatchFn>,
    /// Tensor-core (f16 WMMA) prefill attention - llama's own prefill
    /// attention class on this hardware: f16 Q/K/V inputs, f32 score
    /// accumulate + softmax, f16 O accumulate, exp flushed to zero below
    /// -20. Same signature/sink/swa semantics as `attn_prefill`. Requires
    /// head_dim == 256, fp16 KV, max_ctx % 64 == 0, uniform `slots`.
    pub attn_prefill_f16: Option<AttnDecodeBatchFn>,
    /// SwiGLU fused into the mmq activation quantize: yq = quantize(silu(gate)
    /// * up) in the `quantize_q8_mmq` layout - the ffn_down input without
    ///   materializing the f32 activation (bit-identical values to pd_swiglu +
    ///   quantize_q8_mmq run separately). `(gate, up, yq, in_dim, batch,
    /// stream)`.
    pub quantize_q8_mmq_swiglu: Option<QuantizeQ8MmqSwigluFn>,
    /// Residual-add + rmsnorm + mmq quantize in one pass: `x += proj` (if
    /// proj non-null; the residual write lands), `v = rmsnorm(x) * w`, `yq =
    /// quantize(v)` in the mmq layout, and `xn = v` if xn non-null. Bit-exact
    /// with the separate kernels. n % 4 == 0 and n <= 24576.
    /// `(x, proj, w, xn, yq, n, batch, eps, stream)`.
    pub add_rmsnorm_quant_mmq: Option<AddRmsnormQuantMmqFn>,
    /// Chunked gated delta rule for prefill (the `gated_delta_recurrent_v2`
    /// recurrence with only n_tokens/64 sequential state hops; matches the CPU
    /// oracle `reference::delta_net::gated_delta_chunked` to f32 tolerance, not
    /// bit-identical to the sequential kernels - prefill spans only). Same
    /// tensor layouts as v2 with batch fixed at 1: q/k/v/out `[T, H, D]`
    /// (q,k pre-normalized), g/beta `[T, H]`, state transposed `[H, D, D]`.
    /// Scratch, all sized for `nc = ceil(T/64)` chunks: dw/du `[nc, H, 64, D]`
    /// f32, aqk `[nc, H, 64, 64]` f32 (holds the pre-folded output
    /// coefficients), cg `[nc, H, 64]` f64. head_dim must be 128.
    pub gated_delta_chunked: Option<GatedDeltaChunkedFn>,
    /// int8 tensor-core MoE gate+up+swiglu over the sorted (moe_align) layout
    /// - the mmq structure on the MXFP4 expert weights (fp4 -> int8 unpack,
    ///   halved e8m0 scales folded per k32 block). Activations pre-quantized in
    ///   the STRIDED `quantize_q8` layout, gathered per sorted_row. The swiglu
    ///   output is quantized in REGISTERS and emitted as strided int8 + scales
    ///   (`fq`/`fs`, the down GEMM's direct input; bit-identical to swiglu +
    ///   `quantize_q8` run separately); PAD rows come out as exact zeros. Same
    ///   numeric class as `q8_0_gemm_mmq`, not the f32/f16 `_gemm_sorted` pair.
    ///   `(gate_data, gate_scale, gate_bias, up_data, up_scale, up_bias,
    /// sorted_row, block_expert, xq, xs, fq, fs, in_dim, ff, max_blocks,
    /// alpha, limit, stream)`; in_dim % 32 == 0, ff % 32 == 0.
    pub mxfp4_moe_gate_up_mmq: Option<Mxfp4MoeGateUpMmqFn>,
    /// int8 tensor-core sorted MoE down + weighted mix + residual add.
    /// Activation rows = fused_sorted quantized in place (strided layout,
    /// indexed blk*32+row directly). Writes topk-weighted per-(token, slot)
    /// PARTIALS (each written by exactly one block - no atomics); pair with
    /// `moe_slot_combine` for the deterministic residual add.
    /// `(down_data, down_scale, down_bias, sorted_row, sorted_slot,
    /// block_expert, topk_w, fq, fs, part, ff, embd, n_active, max_blocks,
    /// stream)`; ff % 32 == 0; part is [rows, n_active, embd] f32.
    pub mxfp4_moe_down_mmq: Option<Mxfp4MoeDownMmqFn>,
    /// One launch for a batch of device-to-device copies: `descs` is n
    /// consecutive `{src_ptr, dst_ptr, bytes}` u64 triples (device-resident);
    /// bytes % 16 == 0. Replaces per-page memcpy storms (the radix
    /// prefix-cache insert paid ~10 ms of host submit per pp512 prompt).
    /// `(descs, n, stream)`.
    pub batched_copy: Option<BatchedCopyFn>,
    /// Fold `mxfp4_moe_down_mmq`'s per-(token, slot) partials into the
    /// residual in FIXED slot order - deterministic (an atomicAdd scatter
    /// flipped near-tie greedy tokens run-to-run).
    /// `(part, residual, embd, n_active, rows, stream)`.
    pub moe_slot_combine: Option<MoeSlotCombineFn>,
    /// Batched (grid.z = token) fused dp4a MoE gate+up+swiglu: the llama
    /// mmvq-with-ids shape for tiny serving batches, where the sorted mmq
    /// tiles run latency-bound on a handful of blocks. Same per-row math as
    /// `mxfp4_moe_gate_up_dp4a` (token 0 is bit-identical to it). Layouts
    /// gain a leading token dim: `idx` [batch, n_active], `xq`/`xs` [batch,
    /// in_dim], `out` [batch, n_active, ff].
    /// `(gate_data, gate_scale, gate_bias, up_data, up_scale, up_bias, idx,
    /// xq, xs, out, in_dim, ff, n_active, batch, alpha, limit, stream)`.
    pub mxfp4_moe_gate_up_dp4a_b: Option<Mxfp4MoeGateUpDp4aBatchFn>,
    /// Batched fused dp4a MoE down + weighted mix + residual add (companion
    /// of `mxfp4_moe_gate_up_dp4a_b`; one writer per (token, element) - plain
    /// stores, deterministic). `residual` is [batch, embd], `fused_q`/
    /// `fused_s` [batch, n_active, ff].
    /// `(down_data, down_scale, down_bias, idx, topk_w, fused_q, fused_s,
    /// residual, ff, embd, n_active, batch, stream)`.
    pub mxfp4_moe_down_dp4a_b: Option<Mxfp4MoeDownDp4aBatchFn>,
    /// f32 batched matvec for tiny GEMMs (the MoE router): out[t][o] =
    /// dot(w[o], x[t]), one launch, grid (out_dim, batch). Replaces the
    /// cuBLAS gemmSN + splitKreduce pair at serving batch (two launches,
    /// ~19 us/layer of latency on a 368 KB weight).
    /// `(w, x, out, in_dim, out_dim, batch, stream)`; w is [out_dim, in_dim]
    /// row-major.
    pub matvec_f32_batch: Option<MatvecF32BatchFn>,
    /// Bias-carrying multi-column repacked dp4a GEMV - same kernel body and
    /// numeric class as `q8_0_gemv_dp4a_nc`, plus a nullable per-output-row
    /// f32 bias. The B=1 decode projections (wq/wk/wv/wo carry biases on
    /// gpt-oss) ride the block-per-row repacked shape this way; the old
    /// warp-per-row 34-byte-block GEMV underfills many-SM parts.
    /// `(data, scale, bias, xq, xs, y, in_dim, out_dim, ncols, stream)`.
    pub q8_0_gemv_dp4a_nc_b: Option<Q8_0GemvDp4aNcBFn>,
    /// f32 -> e4m3 + ue8m0 per-32 activation quantize (the block-scale mma's
    /// B side; power-of-2 scales). `(x, q, scale, n, stream)`; n % 32 == 0.
    pub quantize_e4m3: Option<QuantizeE4m3Fn>,
    /// sm_120a block-scale (kind::mxf8f6f4) sorted-MoE gate+up+swiglu: mxfp4
    /// weights feed the tensor core packed, e4m3 activations, HARDWARE ue8m0
    /// scaling - the s8 mmq pair spent ~4 issue slots of unpack/rescale per
    /// mma. Emits e4m3+ue8m0 swiglu output (sorted-row indexed), the down
    /// kernel's direct input. NUMERIC CLASS: fp8 activations (perplexity
    /// class, not greedy-exact vs mmq). Returns cudaErrorNotSupported unless
    /// the pack was built for sm_120a. `(gate_data, gate_scale, gate_bias,
    /// up_data, up_scale, up_bias, sorted_row, block_expert, yq, ys, fq, fs,
    /// in_dim, ff, max_blocks, alpha, limit, stream)`.
    pub mxfp4_moe_gate_up_bs: Option<Mxfp4MoeGateUpBsFn>,
    /// Block-scale companion of `mxfp4_moe_gate_up_bs`: down over the sorted
    /// layout, emitting the same deterministic per-(token, slot) partials as
    /// `mxfp4_moe_down_mmq` (fold with `moe_slot_combine`). `(down_data,
    /// down_scale, down_bias, sorted_row, sorted_slot, block_expert, topk_w,
    /// fq, fs, part, ff, embd, n_active, max_blocks, stream)`.
    pub mxfp4_moe_down_bs: Option<Mxfp4MoeDownBsFn>,
    /// K-split int8 tensor-core GEMM for the B <= 64 serving rung: the plain
    /// 64x64-tile mma grid is out_dim/64 blocks (8 on wk/wv) and idles
    /// many-SM dies; this launcher z-splits K into partial planes (`part` >=
    /// nz * out_dim * batch f32 - the stream-k fixup scratch fits) and sums
    /// them in fixed z order (deterministic; same f32-regroup numeric class
    /// as `q8_0_gemm_mma`). `(data, scale, xq, xs, part, y, in_dim, out_dim,
    /// batch, stream)`; out_dim % 16 == 0, in_dim % 32 == 0, batch <= 64.
    pub q8_0_gemm_mma_ks: Option<Q8GemmMmaKsFn>,
    /// Q8_0 routed-expert fused gate+up+SwiGLU, token-batched (qwen3.6-A3B
    /// class: 256 small experts, top-8, Q8_0 weights - the mxfp4 MoE family
    /// does not apply). Weight row (e, o) at (e*ff + o) in the repacked
    /// stream; dp4a int8 class. `(gate_data, gate_scale, up_data, up_scale,
    /// idx, xq, xs, out, in_dim, ff, n_active, batch, stream)`;
    /// out [batch, n_active, ff], in_dim % 32 == 0.
    pub q8_0_moe_gate_up_dp4a: Option<Q8MoeGateUpDp4aFn>,
    /// Companion down + weighted combine: out[b][o] = sum_slot topk_w *
    /// dot(down[e][o], fused_q[b][slot]). Plain write; the caller folds the
    /// shared expert and residual. `(down_data, down_scale, idx, topk_w, fq,
    /// fs, out, ff, embd, n_active, batch, stream)`; ff % 32 == 0,
    /// n_active <= 8.
    pub q8_0_moe_down_dp4a: Option<Q8MoeDownDp4aFn>,
    /// Shared-expert scalar sigmoid gate fold: dst[b][i] +=
    /// sigmoid(dot(x[b], w)) * src[b][i] (w = ffn_gate_inp_shexp [n_in]).
    /// `(dst, src, x, w, n_out, n_in, batch, stream)`.
    pub shexp_gate_add: Option<ShexpGateAddFn>,
    /// Sorted Q8_0 MoE gate+up+SwiGLU over the moe_align layout: each
    /// expert's weights stream once per pass regardless of token count (the
    /// token-batched dp4a pair re-reads routed rows per token). Output is
    /// sorted-contiguous, zeros on PAD rows. `(gate_data, gate_scale,
    /// up_data, up_scale, sorted_row, block_expert, xq, xs, fused, in_dim,
    /// ff, max_blocks, stream)`; in_dim % 256 == 0.
    pub q8_0_moe_gate_up_sorted: Option<Q8MoeGateUpSortedFn>,
    /// Sorted companion down: reads the sorted-contiguous quantized SwiGLU
    /// output, writes per-(token, slot) weighted partials for
    /// `moe_slot_combine`. `(down_data, down_scale, sorted_row, sorted_slot,
    /// block_expert, topk_w, fq, fs, part, ff, embd, n_active, max_blocks,
    /// stream)`; ff % 32 == 0 (K tail staged as zeros since  -
    /// previously ff % 256).
    pub q8_0_moe_down_sorted: Option<Q8MoeDownSortedFn>,
    /// int8-MMA (tensor-core) sorted MoE gate+up+SwiGLU with fused
    /// in-register per-32 output quantize - fq/fs are emitted directly, the
    /// f32 activation never lands in memory. Same signature semantics as the
    /// dp4a sorted kernel plus the fused quantize outputs. `(gate_data,
    /// gate_scale, up_data, up_scale, sorted_row, block_expert, xq, xs, fq,
    /// fs, in_dim, ff, max_blocks, stream)`; in_dim % 256 == 0, ff % 32 == 0.
    /// Empty (returns ok, computes nothing) on packs built below sm_80.
    pub q8_0_moe_gate_up_mma: Option<Q8MoeGateUpMmaFn>,
    /// int8-MMA sorted MoE down: deterministic per-(token, slot) weighted
    /// partials for `moe_slot_combine`. `(down_data, down_scale, sorted_row,
    /// sorted_slot, block_expert, topk_w, fq, fs, part, ff, embd, n_active,
    /// max_blocks, stream)`; ff % 256 == 0, embd % 32 == 0.
    pub q8_0_moe_down_mma: Option<Q8MoeDownMmaFn>,
    /// Fused residual-add + RMSNorm: x += proj (written back), out =
    /// rmsnorm(x, w). Bit-identical to add-then-norm; removes one graph-node
    /// drain per layer on the decode paths. `(x, proj, w, out, n, eps,
    /// batch, stream)`.
    pub add_rmsnorm_batch: Option<AddRmsnormBatchFn>,
    /// High-occupancy variant of `q8_0_gemm_mmq` for the very-large-M encoder
    /// prefill: same 128x128 output tile (weight L2 reuse preserved) but K is
    /// staged 128-deep, halving the weight tile's shared so two blocks/SM fit
    /// (33% vs 16.6% occupancy) - a second resident block fills the
    /// `__syncthreads` gaps that are the #1 warp stall at large M. TILED only
    /// (no stream-k fixup). Same Q8_0 int8 numeric class as `q8_0_gemm_mmq`.
    /// `(data, scale, yq, y, in_dim, out_dim, batch, stream)`; out_dim % 16 ==
    /// 0, in_dim % 32 == 0.
    pub q8_0_gemm_mmq_hi: Option<Q8GemmMmqHiFn>,
    /// Software-pipelined (2-stage cp.async, double-buffered) variant of
    /// `q8_0_gemm_mmq` for the very-large-M encoder prefill - the llama
    /// mul_mat_q approach: same 1-block/SM tile but the next K-chunk is
    /// prefetched via cp.async so `__syncthreads` never waits (barrier stall
    /// 0.2 vs 1.2). TILED only; requires in_dim % 128 == 0. Same Q8_0 int8
    /// numeric class. `(data, scale, yq, y, in_dim, out_dim, batch, stream)`;
    /// out_dim % 16 == 0.
    pub q8_0_gemm_mmq_pipe: Option<Q8GemmMmqPipeBFn>,
    /// Multi-slot batched TILED (flash) prefill attention - the encoder runs
    /// many short sequences at once, each query row in a slot. Same value math
    /// / numeric class as `attn_prefill`/`attn_decode_batch` but tiled with
    /// per-32-key online softmax instead of decode-class per-row. Per-text
    /// tiling: `tile_row0`/`tile_slot` (len `n_qtiles`) put each 16-query tile
    /// inside one slot. head_dim must be 128. `(q, kc, vc, sinks, out,
    /// positions, slots, tile_row0, tile_slot, n_qtiles, n_heads, n_kv_heads,
    /// head_dim, max_ctx, kv_dim, swa_window, n_rows, scale, kv_dtype, stream)`.
    pub attn_prefill_batch: Option<AttnPrefillBatchFn>,
    /// Device re-quant of a repacked Q8_0 weight (int8 rows + f16 per-32
    /// scales) into mxfp4 planes (packed e2m1 nibbles in the GGUF split order
    /// + ue8m0 per-32) - the block-scale GEMM's weight format. LOSSY (4-bit
    ///   weights); run once at load, sm_120a packs only (NULL elsewhere).
    ///   `(q8_data, q8_scale, mx_data, mx_scale, n_blocks, stream)`.
    pub q8_0_to_mxfp4: Option<Q8ToMxfp4Fn>,
    /// sm_120a dense block-scale GEMM (kind::mxf8f6f4): mxfp4 weight x e4m3
    /// activation with HARDWARE ue8m0 scaling - the Blackwell encoder-prefill
    /// path (the Q8_0 mmq GEMMs fold scales on CUDA cores and leave the
    /// tensor pipe idle). Activations from `quantize_e4m3`. NUMERIC CLASS:
    /// fp4 weights + fp8 activations (retrieval-quality gated, never
    /// greedy-exact vs mmq). NULL unless built for sm_120a.
    /// `(data, scale, xq, xs, y, in_dim, out_dim, batch, stream)`;
    /// in_dim % 32 == 0.
    pub mxfp4_gemm_bs: Option<Mxfp4GemmBsFn>,
    /// SwiGLU fused into the e4m3 + ue8m0 quantize (the P6j fusion in the
    /// block-scale numeric class): silu(gate)*up quantized in registers, the
    /// f32 product never lands in memory. Same silu math as `swiglu`.
    /// `(gate, up, q, scale, n, stream)`; n % 32 == 0.
    pub quantize_e4m3_swiglu: Option<QuantizeE4m3SwigluFn>,
    /// Q8_0 -> packed-ADJACENT e2m1 planes (low nibble of byte j = element
    /// 2j - the mxf4 m16n8k64 A format, not the GGUF split order the
    /// `q8_0_to_mxfp4` planes keep). Same scale pick and RN-even encode.
    /// NULL off sm_120a packs. `(q8_data, q8_scale, mx_data, mx_scale,
    /// n_blocks, stream)`.
    pub q8_0_to_fp4p: Option<Q8ToMxfp4Fn>,
    /// f32 -> packed-adjacent e2m1 + ue8m0 per-32 (the mxf4 B side; half the
    /// e4m3 activation bytes). `(x, q, scale, n, stream)`; n % 32 == 0.
    pub quantize_e2m1: Option<QuantizeE4m3Fn>,
    /// SwiGLU fused into the e2m1 quantize. `(gate, up, q, scale, n,
    /// stream)`; n % 32 == 0.
    pub quantize_e2m1_swiglu: Option<QuantizeE4m3SwigluFn>,
    /// sm_120a mxf4 dense GEMM (m16n8k64, fp4 x fp4, scale_vec::2X hardware
    /// ue8m0): the full Blackwell fp4 rate - 2x the mxf8f6f4/int8 MMA issue
    /// rate, half the activation bytes. NUMERIC CLASS: fp4 weights AND fp4
    /// activations (the lossiest rung; retrieval-quality gated, `mxfp4_gemm_bs`
    /// is the e4m3-activation fallback). Weights from `q8_0_to_fp4p`,
    /// activations from `quantize_e2m1`. NULL unless built for sm_120a.
    /// `(data, scale, xq, xs, y, in_dim, out_dim, batch, stream)`;
    /// in_dim % 32 == 0.
    pub mxfp4_gemm_f4: Option<Mxfp4GemmBsFn>,
    /// Q8_0 -> nvf4 planes: packed-adjacent e2m1 + E4M3 scales per SIXTEEN
    /// elements (the NVFP4 recipe - finer, non-power-of-2 scales; the scale
    /// plane is numel/16 bytes, twice the mxfp4 plane). NULL off sm_120a.
    /// `(q8_data, q8_scale, mx_data, mx_scale, n_blocks, stream)` where
    /// n_blocks counts 32-element Q8_0 blocks.
    pub q8_0_to_nvf4: Option<Q8ToMxfp4Fn>,
    /// f32 -> nvf4 (packed e2m1 + e4m3 per-16). `(x, q, scale, n, stream)`;
    /// n % 32 == 0, scale plane n/16 bytes.
    pub quantize_nvf4: Option<QuantizeE4m3Fn>,
    /// SwiGLU fused into the nvf4 quantize. `(gate, up, q, scale, n, stream)`.
    pub quantize_nvf4_swiglu: Option<QuantizeE4m3SwigluFn>,
    /// sm_120a nvf4 dense GEMM (m16n8k64, kind::mxf4nvf4, scale_vec::4X):
    /// the mxf4 issue rate with E4M3-per-16 scaling - the outlier-tolerant
    /// fp4 x fp4 rung. Weights from `q8_0_to_nvf4`, activations from
    /// `quantize_nvf4`. `(data, scale, xq, xs, y, in_dim, out_dim, batch,
    /// stream)`; in_dim % 32 == 0.
    pub mxfp4_gemm_nv4: Option<Mxfp4GemmBsFn>,
    /// Q8_0 -> H128-ROTATED nvf4 weight planes (QuaRot class): each row's
    /// 128-chunks multiply through an orthonormal blockwise Hadamard before
    /// the per-16 e4m3 quantize. Pair only with `quantize_nvf4_rot`
    /// activations - the two rotations cancel inside the GEMM; mixing with
    /// unrotated planes computes a rotated (wrong) product. NULL off
    /// sm_120a. `(q8_data, q8_scale, mx_data, mx_scale, n_blocks, stream)`;
    /// n_blocks % 4 == 0 (in_dim % 128 == 0).
    pub q8_0_to_nvf4_rot: Option<Q8ToMxfp4Fn>,
    /// f32 -> H128-rotated nvf4 activations (the fused QuaRot rotation -
    /// the runtime cost of taming the hidden's outlier channels is ~zero).
    /// `(x, q, scale, n, stream)`; n % 128 == 0.
    pub quantize_nvf4_rot: Option<QuantizeE4m3Fn>,
    /// Fused dense FFN front half: gate+up block-scale GEMMs (mxf8f6f4,
    /// e4m3 activations staged once for both matrices) + in-register
    /// silu(g)*u + nvf4 quantize - emits the down GEMM's fq/fs planes
    /// directly; the f32 gate/up planes never exist. BIT-IDENTICAL to the
    /// unfused chain (same per-acc MMA order, same swiglu/quantize math).
    /// `(gate_data, gate_scale, up_data, up_scale, xq, xs, fq, fs, in_dim,
    /// ff, batch, stream)`; in_dim % 32 == 0, ff % 16 == 0. NULL off
    /// sm_120a.
    pub mxfp4_gemm_bs_gu: Option<Mxfp4GemmBsGuFn>,
    /// Per-column running abs-max over a row-major [rows, n] f32 plane,
    /// accumulated across calls (caller zeroes `out` once) - SmoothQuant
    /// activation statistics. `(x, out, rows, n, stream)`; n % 32 == 0.
    pub col_absmax: Option<ColAbsmaxFn>,
    /// Per-column abs-max of a repacked Q8_0 weight - the weight half of
    /// the SmoothQuant balance. `(data, scale, out, in_dim, out_dim,
    /// stream)`; in_dim % 32 == 0.
    pub q8_0_col_absmax: Option<Q8ColAbsmaxFn>,
    /// nvf4 activation quantize with the SmoothQuant fold: v[c] * sinv[c]
    /// before the per-16 quantize. `(x, sinv, q, scale, n, in_dim,
    /// stream)`; n % 32 == 0, in_dim % 8 == 0.
    pub quantize_nvf4_smooth: Option<QuantizeNvf4SmoothFn>,
    /// Q8_0 -> nvf4 weight requant with the SmoothQuant fold: w[r][c] *
    /// svec[c] before the per-16 quantize. Pair only with
    /// `quantize_nvf4_smooth` activations using the inverse vector. NULL
    /// off sm_120a. `(q8_data, q8_scale, svec, mx_data, mx_scale, n_blocks,
    /// in_dim, stream)`.
    pub q8_0_to_nvf4_smooth: Option<Q8ToNvf4SmoothFn>,
    /// SwiGLU + SmoothQuant fold + nvf4 quantize in one pass (the smoothed
    /// down site's input). `(gate, up, sinv, q, scale, n, in_dim, stream)`;
    /// n % 32 == 0, in_dim % 8 == 0.
    pub quantize_nvf4_swiglu_smooth: Option<QuantizeNvf4SwigluSmoothFn>,
    /// e4m3 + ue8m0 quantize with the SmoothQuant fold - the mxf8f6f4
    /// class's activation side (migration usually runs weight-ward here:
    /// low alpha normalizes the coarse fp4 weight columns and the finer
    /// e4m3 activations absorb the range). `(x, sinv, q, scale, n, in_dim,
    /// stream)`; n % 32 == 0, in_dim % 4 == 0.
    pub quantize_e4m3_smooth: Option<QuantizeNvf4SmoothFn>,
    /// SwiGLU + fold + e4m3 quantize in one pass (the smoothed-F8 down
    /// input). `(gate, up, sinv, q, scale, n, in_dim, stream)`.
    pub quantize_e4m3_swiglu_smooth: Option<QuantizeNvf4SwigluSmoothFn>,
    /// Q8_0 -> split-order mxfp4 with the SmoothQuant weight fold. Pair
    /// only with `quantize_e4m3_smooth` activations using the inverse
    /// vector. NULL off sm_120a. `(q8_data, q8_scale, svec, mx_data,
    /// mx_scale, n_blocks, in_dim, stream)`.
    pub q8_0_to_mxfp4_smooth: Option<Q8ToNvf4SmoothFn>,
    /// Multi-slot tensor-core prefill attention (WMMA f16, head_dim 128,
    /// fp16 KV, max_ctx % 64 == 0). Same contract as `attn_prefill_batch`
    /// but the host tiles queries every 32 rows per text instead of 16.
    /// Numeric class: f16 QKV in, f32 softmax, f16 O accumulate - Not the
    /// scalar batch kernel's class; encoder calibration re-gates quality.
    pub attn_prefill_batch_f16: Option<AttnPrefillBatchFn>,
    /// Fused per-head RMSNorm + YaRN rope for the q projection (bit-exact
    /// with the rmsnorm_batch -> rope_yarn_batch sequence; head_dim 128
    /// only). `(x, w, out, positions, n_heads, head_dim, eps, theta_scale,
    /// freq_scale, corr_low, corr_high, ext_factor, mscale, batch, stream)`.
    pub q_norm_rope: Option<QNormRopeFn>,
    /// Fused per-head RMSNorm + YaRN rope + KV-cache scatter for the k
    /// projection (replaces norm + rope + kv_append_batch, bit-exact modulo
    /// the cache dtype store; head_dim 128 only). `(x, w, cache, positions,
    /// slots, n_kv_heads, head_dim, max_ctx, eps, theta_scale, freq_scale,
    /// corr_low, corr_high, ext_factor, mscale, batch, kv_dtype, stream)`.
    pub k_norm_rope_append: Option<KNormRopeAppendFn>,
    /// Q8_0 -> e4m3 weight planes (8-bit data + ue8m0/32 scales) for the
    /// W8A8-FP8 GEMM. NULL off sm_120a. `(q8_data, q8_scale, f8_data,
    /// f8_scale, n_blocks, stream)`.
    pub q8_0_to_f8w: Option<Q8ToMxfp4Fn>,
    /// Dense W8A8-FP8 GEMM: e4m3 weights x e4m3 activations on the
    /// block-scale MMA. Same call shape as `mxfp4_gemm_bs` but the weight
    /// data plane is full bytes (out_dim x in_dim). NULL off sm_120a.
    pub f8_gemm_w8: Option<Mxfp4GemmBsFn>,
    /// Fused-QKV consumer: from one combined [batch, q_dim+2*kv_dim] GEMM
    /// output, norm+rope q into the packed attention input, norm+rope+
    /// scatter k into the K cache, convert+scatter v into the V cache -
    /// bit-exact with the three separate kernels it replaces. head_dim 128.
    /// `(x, wq_norm, wk_norm, qn_out, kcache, vcache, positions, slots,
    /// n_heads, n_kv_heads, head_dim, max_ctx, eps, theta_scale, freq_scale,
    /// corr_low, corr_high, ext_factor, mscale, batch, kv_dtype, stream)`.
    pub qkv_norm_rope_append: Option<QkvNormRopeAppendFn>,
    /// mmq_pipe with 64-deep K stages at 2 blocks/SM - the small-grid
    /// wave-quantization variant (same Q8_0 numeric class, same tile; the
    /// engine picks it when the grid is under ~2 waves). Same call shape
    /// as `q8_0_gemm_mmq_pipe`.
    pub q8_0_gemm_mmq_pipe64: Option<Q8GemmMmqHiFn>,
    /// mmq_pipe with tail split-K (Stream-K lite): full waves run the
    /// unchanged pipe kernel; the last-wave tail tiles split over K with a
    /// deterministic reduce. Same per-k32 fold; the tail tiles' outer f32
    /// sum regroups (mmq class, not bit-identical). `partials` holds
    /// tail x splits x 128x128 f32; NULL falls back to the plain kernel.
    /// `(data, scale, yq, y, partials, in_dim, out_dim, batch, sm_count,
    /// stream)`.
    pub q8_0_gemm_mmq_pipe_sk: Option<Q8GemmMmqPipeSkFn>,
    /// Fused per-row token sampling on decode logits: `params[row]` = 4 u32
    /// words `{inv_t f32-bits, u f32-bits, mode, pad}`; mode 0 = skip, 1 =
    /// greedy argmax (lowest index on ties, matching the host scan), 2 =
    /// temperature-only categorical draw at the u-quantile (host `sample_all`
    /// semantics incl. degenerate-mass argmax fallbacks). `out[row]` = token
    /// id for modes 1/2, untouched otherwise. `(logits, params, out_u32,
    /// rows, n, stream)`.
    pub sample_rows: Option<SampleRowsFn>,
    /// Bias-folding variant of `q8_0_gemm_mt_dp4a` (the serving 5..=8 dense
    /// rung; gpt-oss projections are biased). Bit-exact vs GEMM + `bias_add`:
    /// the single f32 bias add lands on the completed per-element sum.
    /// `(data, scale, xq, xs, bias, y, in_dim, out_dim, batch, stream)`.
    pub q8_0_gemm_mt_dp4a_b: Option<Q8GemmMtDp4aBFn>,
    /// Bias-folding variant of `q8_0_gemm_mma_ks` (the 9..=64 rung): bias adds
    /// in the fixed-order K-split combine (or the GEMM epilogue when the split
    /// collapses to nz == 1). Bit-exact vs GEMM + `bias_add`.
    /// `(data, scale, xq, xs, bias, part, y, in_dim, out_dim, batch, stream)`.
    pub q8_0_gemm_mma_ks_b: Option<Q8GemmMmaKsBFn>,
    /// Bias-folding variant of `q8_0_gemm_mmq` (the b>64 rung): unsplit tiles
    /// fold bias in the GEMM store, stream-k split tiles in the fixup pass -
    /// bit-exact vs GEMM -> fixup -> `bias_add` either way.
    /// `(data, scale, yq, bias, fixup, y, in_dim, out_dim, batch, stream)`.
    pub q8_0_gemm_mmq_b: Option<Q8GemmMmqBFn>,
    /// `mxfp4_moe_down_bs` with the slot_combine fold fused into the epilogue
    /// (last-arrival winner per (token, 128-col y-tile) via `cnt`, one u32
    /// per key, zeroed once at alloc and never reset - each launch adds
    /// exactly n_active per key, so power-of-two n_active only). Bit-exact vs
    /// down_bs + `moe_slot_combine` (fixed slot order, residual added once).
    /// `(data, scale, bias, sorted_row, sorted_slot, block_expert, topk_w,
    /// fq, fs, part, residual, cnt, ff, embd, n_active, max_blocks, stream)`.
    pub mxfp4_moe_down_bs_res: Option<Mxfp4MoeDownBsResFn>,
    /// `moe_align` with a caller-chosen power-of-two block tile `bm` (the
    /// bs64 prefill path sorts into 64-row blocks). `(idx, sorted_row,
    /// sorted_slot, block_expert, rows, n_active, n_expert, bm, max_blocks,
    /// stream)`.
    pub moe_align_bm: Option<MoeAlignBmFn>,
    /// Prefill-config gate_up_bs: 64-token sorted blocks on 64-row weight
    /// tiles - half the block count at fat experts for the same per-launch
    /// weight traffic; same KC/read granularity as the decode config. Call
    /// shape identical to `mxfp4_moe_gate_up_bs`; sorted arrays must come
    /// from `moe_align_bm` with bm=64 and the down half must be
    /// `mxfp4_moe_down_bs64`.
    pub mxfp4_moe_gate_up_bs64: Option<Mxfp4MoeGateUpBsFn>,
    /// Prefill-config down_bs (64-row sorted blocks, 64-row weight tiles).
    /// Call shape identical to `mxfp4_moe_down_bs`.
    pub mxfp4_moe_down_bs64: Option<Mxfp4MoeDownBsFn>,
    /// Fused-QKV consumer for the yarn/no-norm family (gpt-oss): one launch
    /// replaces rope(q) + rope(k) + kv_append(k) + kv_append(v) on the fused
    /// GEMM output [batch, qdim + 2*kvdim]. Rope math is bit-identical to
    /// `rope_yarn_batch`. `(qkv, q_out, k_cache, v_cache, positions, slots,
    /// n_heads, n_kv_heads, head_dim, max_ctx, theta_scale, freq_scale,
    /// corr_low, corr_high, ext_factor, mscale, batch, kv_dtype, stream)`.
    pub qkv_rope_append_batch: Option<QkvRopeAppendBatchFn>,
    /// Pipelined-decode tick advance: feed the previous tick's sampled tokens
    /// straight into the next tick's fixed input buffers on device -
    /// `tokens[i] = out[i]; positions[i] += 1` for i < rows. Lets the serving
    /// loop enqueue tick N+1 (graph replay) before tick N's ids ever reach the
    /// host. `(out_u32, tokens_u32, positions_u32, rows, stream)`.
    pub pipe_advance: Option<PipeAdvanceFn>,
    /// Fused rmsnorm + Q8_0 quantize: `out = rmsnorm(x, w)` (f32 kept - the
    /// fallback GEMM paths read it) plus the int8/scale planes in one pass.
    /// Values identical to rmsnorm_batch(1024-wide) -> quantize_q8 (the warp
    /// amax is commutative). n % 32 == 0. `(x, w, out, q, qs, n, eps, batch,
    /// stream)`.
    pub rmsnorm_quant_q8_batch: Option<RmsnormQuantQ8BatchFn>,
    /// Fused residual-add + rmsnorm + e4m3/ue8m0 quantize (the block-scale
    /// MoE input): x += proj (written back), out = rmsnorm(x, w), q/s8 =
    /// e4m3 planes (pd_e4m3_quant4 math). n % 32 == 0. `(x, proj, w, out,
    /// q, s8, n, eps, batch, stream)`.
    pub add_rmsnorm_quant_e4m3_batch: Option<AddRmsnormQuantE4m3BatchFn>,
    /// wqkv all-in-one: ks GEMM into partial planes + fused combine/rope/
    /// append (no y materialization, no combine or rope launches). Bit-
    /// identical to `q8_0_gemm_mma_ks_b` -> `qkv_rope_append_batch`.
    /// `(data, scale, xq, xs, bias, part, q_out, k_cache, v_cache,
    /// positions, slots, in_dim, n_heads, n_kv_heads, head_dim, max_ctx,
    /// theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
    /// batch, kv_dtype, stream)`.
    pub q8_0_gemm_mma_ks_qkv_rope: Option<Q8GemmMmaKsQkvRopeFn>,
    /// Cross-layer glue fold: layer N's MoE slot-combine (fixed ascending
    /// slot order - pd_moe_slot_combine's exact math) rides layer N+1's
    /// norm+quantize pass. `(x, part, w, out, q, qs, n, n_active, eps,
    /// batch, stream)`.
    pub moe_combine_rmsnorm_quant_q8: Option<MoeCombineRmsnormQuantQ8Fn>,
    /// Load-time g||u interleave: fuse repacked gate/up planes into one
    /// plane of 128 B pairs (row pitch ceil(n_kb/4)*128, zero-padded tail).
    /// `(gate, up, dst, n_kb, rows, stream)`.
    pub mxfp4_gu_interleave: Option<Mxfp4GuInterleaveFn>,
    /// Paged decode attention: K/V from a shared block pool via per-slot block
    /// tables (page = 16). Bit-exact vs `attn_decode_batch`. See
    /// `AttnDecodeBatchPagedFn`.
    pub attn_decode_batch_paged: Option<AttnDecodeBatchPagedFn>,
    /// Paged KV append: scatter into the block pool via block tables. See
    /// `KvAppendBatchPagedFn`.
    pub kv_append_batch_paged: Option<KvAppendBatchPagedFn>,
    /// Paged FlashDecoding partial (split decode over the pool, ≥128-SM dies).
    /// Pairs with `attn_decode_batch_combine`. See `AttnDecodeBatchPartialPagedFn`.
    pub attn_decode_batch_partial_paged: Option<AttnDecodeBatchPartialPagedFn>,
    /// Paged tiled prefill (perf class for paged prefill). Bit-exact vs the dense
    /// tiled `attn_prefill`. See `AttnPrefillPagedFn`.
    pub attn_prefill_paged: Option<AttnPrefillPagedFn>,
    /// Paged f16 WMMA prefill (P4b-2): full prefill perf parity (qwen35's dense
    /// default class). Same ABI as `AttnPrefillPagedFn`. Bit-exact vs the dense
    /// `attn_prefill_f16`; page=16 aligns with the 16-key WMMA tile.
    pub attn_prefill_f16_paged: Option<AttnPrefillPagedFn>,
    /// gpt-oss paged fused-append (G1): block-table twin of
    /// `qkv_rope_append_batch` (b>64 mixed/prefill K/V append). Bit-exact vs
    /// dense under an identity block table. See `QkvRopeAppendBatchPagedFn`.
    pub qkv_rope_append_batch_paged: Option<QkvRopeAppendBatchPagedFn>,
    /// gpt-oss paged fused-append (G1): block-table twin of
    /// `q8_0_gemm_mma_ks_qkv_rope` (b<=64 fused GEMM-combine+rope+append). Same
    /// GEMM, paged K/V store. See `Q8GemmMmaKsQkvRopePagedFn`.
    pub q8_0_gemm_mma_ks_qkv_rope_paged: Option<Q8GemmMmaKsQkvRopePagedFn>,
    /// Two-weight fused repacked GEMM for the alpha/beta pair (exact-f32
    /// activations, P6b): stages the x batch-tile once and computes both
    /// weights' outputs over it - bit-exact per output vs two
    /// `q8_0_gemm_repacked` calls, ~13x less activation L2 traffic.
    /// (dataA, scaleA, dataB, scaleB, x, yA, yB, in_dim, outA, outB, batch, stream)
    pub q8_0_gemm_repacked_x2: Option<Q8GemmRepackedX2Fn>,
    /// DeltaNet decay gate over the FUSED alpha||beta activation layout
    /// (x2-v3): `ab` is [n_tokens] rows of 2*n_heads floats (alpha cols
    /// 0..h, beta h..2h) from the one-call f32-plane decay GEMM. Same
    /// per-element math as `delta_gate`.
    /// (ab, ssm_a, dt_bias, g, beta, n_tokens, n_heads, stream)
    pub delta_gate_ab: Option<DeltaGateAbFn>,
    /// slot_combine over bf16 partials (the PADDOCK_MOE_PART_BF16 prefill
    /// trade): same fixed-slot-order f32 fold, partials read as bf16.
    /// (part, residual, embd, n_active, rows, stream)
    pub moe_slot_combine_bf16: Option<MoeSlotCombineFn>,
    /// GEGLU in place on gate: gate = gelu_tanh(gate) * up, GELU constant
    /// exactly ggml_gelu_f32 (gemma4 FFN). (gate, up, n, stream)
    pub geglu: Option<GegluFn>,
    /// `rope_yarn_batch` with ggml `freq_factors`: pair k's theta is divided
    /// by factors[k] (null = all 1.0). gemma4 global layers pass rope_freqs
    /// whose 1e30 entries freeze those pairs (partial rotary).
    /// (x, positions, factors, n_heads, head_dim, theta_scale, freq_scale,
    ///  corr_low, corr_high, ext_factor, mscale, batch, stream)
    pub rope_factors_batch: Option<RopeFactorsBatchFn>,
    /// gemma4 vision 2D rope: two independent NEOX blocks per head - dims
    /// [0,hd/2) by pos_x, [hd/2,hd) by pos_y, pairs (i, i+hd/4).
    /// (x, pos_x, pos_y, n_tokens, n_heads, head_dim, theta_scale, stream)
    pub rope2d_neox: Option<Rope2dNeoxFn>,
    /// in-place final-logit softcap: x = cap·tanh(x/cap) (gemma4 head).
    /// (x, n, cap, stream)
    pub softcap: Option<SoftcapFn>,
    /// Q8_0 embedding gather with fused scale - decode's graph-capturable
    /// token input. (q8_table, tokens_dev, out, embd, n_tokens, scale, stream)
    pub embed_gather_q8: Option<EmbedGatherQ8Fn>,
    /// x = (x + y)·s - gemma4 layer tail. (x, y, s, n, stream)
    pub add_scale: Option<AddScaleFn>,
    /// GEGLU over concatenated gate|up rows. (x, ff, rows, stream)
    pub geglu_pair: Option<GegluPairFn>,
    /// gemma4 fused decode QKV epilogue (see pack comment).
    /// (qkv, wq_norm, wk_norm, q_out, kc, vc, positions, slots, factors,
    ///  block_tables, bps, n_head, n_kv, head_dim, max_ctx, batch, eps,
    ///  theta_scale, stream)
    pub gemma_qkv_nra: Option<GemmaQkvNraFn>,
    /// x = (x + rmsnorm(proj)·w)·s per row - gemma4 layer-half tail.
    /// (x, proj, w, n, eps, s, rows, stream)
    pub rmsnorm_add_scale: Option<RmsnormAddScaleFn>,
    /// GEGLU fused into the mmq quantize (gemma4 FFN-down feed): yq =
    /// mmq-quantize(gelu_tanh(gate)·up) - gate/up read once, no f32 landing.
    /// (gate, up, yq, in_dim, batch, stream)
    pub quantize_q8_mmq_geglu: Option<QuantizeQ8MmqGegluFn>,
    /// Wide-batch spec-verify attention: k1-deep GQA-fused FlashDecoding
    /// partial over PADDED slot-major verify chunks - one KV walk covers a
    /// chunk's k1 consecutive rows, per-row causal/window masks. Partials
    /// feed the unchanged `attn_decode_batch_combine`.
    /// (q, pool_k, pool_v, out_o, out_ml, positions, slots, block_tables,
    ///  bps, n_heads, n_kv_heads, head_dim, kv_dim, swa_window, n_splits,
    ///  rows, k1, scale, kv_dtype, stream)
    pub attn_spec_batch_paged: Option<AttnSpecBatchPagedFn>,
    /// kv_dtype-aware gemma qkv epilogue: fp8 KV appends (per-element e4m3
    /// rn-sat casts); f16 delegates to the original `gemma_qkv_nra`.
    /// (q, k, v, wq_norm, wk_norm, q_out, kc, vc, positions, slots, factors,
    ///  block_tables, bps, n_head, n_kv, head_dim, max_ctx, batch, eps,
    ///  theta_scale, kv_dtype, stream)
    pub gemma_qkv_nra2: Option<GemmaQkvNra2Fn>,
    /// e4m3 decode-lane GEMV over f8w planes.
    /// (data, scale, bias, x, y, in_dim, out_dim, stream)
    pub f8_gemv: Option<F8GemvFn>,
    /// batched twin (2..16 rows, weights read once).
    /// (data, scale, x, y, in_dim, out_dim, batch, stream)
    pub f8_gemv_batch: Option<F8GemvBatchFn>,
    /// f8 mma_ks twin: K-split block-scale MMA GEMM over the f8w planes for
    /// the 4..64-row serving band (the ue8m0 scales apply in the tensor core).
    /// (data, scale, xq, xs, part, y, in_dim, out_dim, batch, stream)
    pub f8_gemm_mma_ks: Option<F8GemmMmaKsFn>,
    /// fused GEGLU (gelu_tanh) + e4m3 quantize - bit-identical to
    /// geglu -> quantize_e4m3. Same signature as the swiglu twin.
    /// (gate, up, q, scale, n, stream)
    pub quantize_e4m3_geglu: Option<QuantizeE4m3SwigluFn>,
    /// Q8_0 -> per-ROW e4m3 requant (one power-of-2 scale per output row,
    /// f32 plane) - the sm_100 prefill class where the per-32 block-scale
    /// GEMM has no hardware fold. (q8_data, q8_scale, f8_data, row_scale,
    /// in_dim, out_dim, stream)
    pub q8_0_to_f8row: Option<Q8ToF8RowFn>,
    /// f32 -> per-ROW e4m3 activation quant. (x, q, row_scale, n_dim, batch,
    /// stream)
    pub quantize_e4m3_row: Option<QuantizeE4m3RowFn>,
    /// fold-free e4m3 GEMM over per-row planes: scales touch the epilogue
    /// only. (data, w_rowscale, xq, x_rowscale, y, in_dim, out_dim, batch,
    /// stream)
    pub f8row_gemm: Option<F8RowGemmFn>,
    /// v4 decode class: bake the SW128 smem image of a rowwise e4m3
    /// plane into contiguous 16 KB tiles laid (row_tile, k_slab)-major, so
    /// the decode GEMM streams W as one linear 1D-bulk sequence.
    /// (rowmajor, tiles, in_dim, out_dim, stream); dims must be 128-multiples.
    pub f8_repack_tiles: Option<F8RepackTilesFn>,
    /// Rowwise tcgen05 GEMM over the tile-image plane for the r<=64 decode
    /// band (cc 10 only). (wtiles, wrs, xq, xrs, part, y, in, out, batch,
    /// stream) - xq must be a >=64-row buffer (64-row TMA boxes); part is the
    /// K-split partial-plane scratch (out*batch*8 floats worst case).
    pub f8t_gemm: Option<F8TGemmFn>,
    /// fused-plane GEGLU quantize: (gu [rows][2*n_ff], q, scale, n_ff, rows)
    pub quantize_e4m3_geglu2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// qkv-concat nra epilogue: nra2 args + a shared row stride (f16 caches)
    #[allow(clippy::type_complexity)]
    pub gemma_qkv_nra2s: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused-plane GEGLU + per-ROW e4m3 quant with COMPACT [rows][n_ff]
    /// output (the f8t gu decode epilogue): (gu, q, rscale, n_ff, rows).
    pub quantize_e4m3_geglu2_row: Option<QuantizeE4m3Geglu2RowFn>,
    /// fused batched rmsnorm -> e4m3 quantize: (x, w, q, scale, n, batch, eps)
    pub rmsnorm_e4m3_batch: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// fp4 GEMV: (data, scale, bias, x, y, in_dim, out_dim) - e2m1 weights
    pub fp4_gemv: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// fp4 mma_ks twin: (data, scale, xq, xs, part, y, in, out, batch)
    pub fp4_gemm_mma_ks: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused rmsnorm -> per-32 e4m3 quantize (the prefill norm band):
    /// (x, norm_w, q, scale, n, eps, rows). Bit-identical to
    /// rmsnorm_batch (256-wide) + quantize_e4m3.
    #[allow(clippy::type_complexity)]
    pub rmsnorm_e4m3: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused rmsnorm -> ROW-scale e4m3 (the f8t decode band's format):
    /// (x, norm_w, q, row_scale_f32, n, eps, rows). Bit-identical to
    /// rmsnorm_batch + quantize_e4m3_row at the same width.
    #[allow(clippy::type_complexity)]
    pub rmsnorm_e4m3_row: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Band-boundary fusion: residual-add + post-norm + next pre-norm +
    /// row-scale e4m3 in one kernel: (x_inout, proj, post_w, pre_w, q,
    /// row_scale, n, eps, stream_scale, rows). Bit-identical to the chain
    /// rmsnorm_add_scale -> rmsnorm_batch -> quantize_e4m3_row.
    #[allow(clippy::type_complexity)]
    pub addnorm_e4m3_row: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused FlashDecoding combine + per-ROW e4m3 quant (the wo input never
    /// lands in f32): (in_o, in_ml, sinks, q, row_scale, n_heads, head_dim,
    /// n_splits, batch). Bit-identical to combine + quantize_e4m3_row.
    #[allow(clippy::type_complexity)]
    pub attn_combine_e4m3_row: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused prefill QKV epilogue norms + rope (five launches -> one; the
    /// SWA ring keeps its separate sub-span appends): (q, k, v, q_norm,
    /// k_norm, qn, kn, vn, positions, factors, n_head, n_kv, head_dim, eps,
    /// theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
    /// rows). Bit-identical to the rmsnorm_batch x3 + rope_factors x2 chain.
    #[allow(clippy::type_complexity)]
    pub qkv_norm_rope_batch: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// element-wise += k on a device u32 buffer: (buf, n, k, stream). Used
    /// to advance MTP chain rope positions inside the captured draft graph
    /// (replaces a per-step host memcpy).
    pub u32_addk: Option<
        unsafe extern "C" fn(*mut core::ffi::c_void, u32, u32, *mut core::ffi::c_void) -> i32,
    >,
    /// f8t GEMM leaving nz partial planes (no_combine, out_nz).
    pub f8t_gemm2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// nz-aware addnorm (proj = nz partial planes).
    pub addnorm_e4m3_nz: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// nz-aware fused geglu2 quant (gu = nz partial planes).
    pub quantize_e4m3_geglu2_nz: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// GGUF k-quant family (Q4_K/Q5_K/Q6_K; dtype = GGUF raw id 12/13/14) -
    /// append-only tail, see 18_kquant.cuh. Full-tensor dequant to f32:
    /// (src, dst, n_super, dtype, stream).
    pub kquant_dequant: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// load-time repack -> aligned data stream + 24B/super-block scale records:
    /// (src, dst_data, dst_scales, n_super, dtype, stream).
    pub kquant_repack: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// exact fused decode GEMV over the repacked streams:
    /// (data, scales, x, y, in_dim, out_dim, dtype, stream).
    pub kquant_gemv: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// embedding row-gather from the repacked streams:
    /// (data, scales, tokens, out, embd, n_tokens, dtype, stream).
    pub kquant_gather: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// dequant a whole repacked k-quant weight to f32 (batch-GEMM interim):
    /// (data, scales, dst, n_super, dtype, stream).
    pub kquant_dequant_rp: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// unconditionally-tiled f32 GEMM (k-quant interim compute stage):
    /// (w [out,in], x [batch,in], out [batch,out], in_dim, out_dim, batch, stream).
    pub gemm_f32: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// per-32-block activation sums off the mmq layout (W4A8 min-term operand):
    /// (yq, sums [chunk][col_pad][4] f32, in_dim, batch, stream).
    pub mmq_sums: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// stage-2 W4A8 GEMM off the k-quant repacked streams (int8 tensor cores):
    /// (data, scales, yq mmq-layout, xsums (Q4K/Q5K, else null), y [batch,out],
    /// in_dim, out_dim, batch, dtype, stream).
    pub kquant_gemm_w4a8: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// per-16 activation sums off the STRIDED int8 layout (dp4a decode ladder):
    /// (xq, sums [batch][in/16] f32, in_dim, batch, stream).
    pub q8_sums_strided: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// W4A8 dp4a batch GEMM (decode-batch shape, strided int8 activations):
    /// (data, scales, xq, xs, xsums (Q4K/Q5K, else null), y [batch,out],
    /// in_dim, out_dim, batch, dtype, stream).
    pub kquant_gemm_dp4a: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// K-split W4A8 mma GEMM (17..64 decode-batch rung; strided int8 activations,
    /// partial planes + fixed-order combine): (data, scales, xq, xs, xsums
    /// (Q4K/Q5K, else null), part (>= 8*out*batch f32), y [batch,out], in_dim,
    /// out_dim, batch, dtype, stream).
    pub kquant_gemm_mma_ks: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// k-quant routed-expert MoE gate+up+SwiGLU, token-batched (decode class):
    /// (gate_data, gate_scales, up_data, up_scales, idx, xq, xs, xsums (mu
    /// types, else null), out [B,n_active,ff], in_dim, ff, n_active, batch,
    /// gate_dtype, up_dtype, stream).
    pub kquant_moe_gate_up: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// k-quant routed-expert down + weighted combine: (down_data, down_scales,
    /// idx, topk_w, fq, fs, fsums (mu, else null), out [B,embd], ff, embd,
    /// n_active, batch, down_dtype, stream).
    pub kquant_moe_down: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// sorted k-quant MoE mma gate+up+SwiGLU (prefill/serving class; BM=32
    /// moe_align layout, one dtype for the pair): (gate_data, gate_scales,
    /// up_data, up_scales, sorted_row, block_expert, xq, xs, xsums (mu types,
    /// else null), fq, fs [sorted-contiguous rows], in_dim, ff, max_blocks,
    /// dtype, stream); in_dim % 256 == 0, ff % 32 == 0.
    pub kquant_moe_gate_up_mma: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// sorted k-quant MoE mma down: deterministic (token, slot) weighted
    /// partials for `moe_slot_combine`: (down_data, down_scales, sorted_row,
    /// sorted_slot, block_expert, topk_w, fq, fs, fsums (mu, else null),
    /// part, ff, embd, n_active, max_blocks, dtype, stream); ff % 256 == 0,
    /// embd % 32 == 0.
    pub kquant_moe_down_mma: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// W4A8 b=1 decode GEMV - the mmvq-class serving default for k-quant
    /// weights (int8 activations, dp4a dots; exact int8 dots + f32 scale
    /// application, the batch ladder's numeric class). The exact-f32
    /// `kquant_gemv` stays the oracle path. (data, scales, xq, xs, xsums (mu
    /// formats, else null), y, in_dim, out_dim, dtype, stream); in_dim % 256
    /// == 0.
    pub kquant_gemv_w4a8: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused activation quantize + per-16 int8 sums - one graph node where the
    /// b=1 kq tick launched `quantize_q8` then `q8_sums_strided` (~143 extra
    /// ~1.3 us launches per token). Outputs bit-identical to
    /// that pair: (x, q, scale, sums, n, stream).
    pub quantize_q8_sums: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// GEGLU twin of `q8_0_moe_gate_up_dp4a` (gemma4-A4B hybrid MoE): same
    /// signature/layout, epilogue is gelu_tanh(gate)*up with pd_geglu's
    /// constants - the routed branch stays in the dense gemma4 FFN's
    /// numeric class.
    pub q8_0_moe_gate_up_geglu: Option<Q8MoeGateUpDp4aFn>,
    /// Fold per-expert scalars into routed top-k weights: w[i] *= scale[idx[i]]
    /// (gemma4-A4B `ffn_down_exps.scale`, folded before the down combine).
    pub moe_scale_w: Option<MoeScaleWFn>,
    /// GEGLU twin of `q8_0_moe_gate_up_mma` (same signature/sorted layout,
    /// gelu_tanh in the in-register quantize epilogue) - the gemma4-A4B
    /// sorted expert class.
    pub q8_0_moe_gate_up_mma_geglu: Option<Q8MoeGateUpMmaFn>,
    /// Q8_0 -> per-32 e4m3 planes with K-tail padding (zero blocks) - the
    /// A4B down-expert conversion (704 -> 768 K).
    pub q8_0_to_f8w_pad: Option<Q8ToF8wPadFn>,
    /// Sorted gather of e4m3 activations + ue8m0 scales (PAD rows -> zeros)
    /// feeding the grouped tc5 GEMMs' dense Y tensor map.
    pub moe_gather_e4m3: Option<MoeGatherE4m3Fn>,
    /// Fused-plane GEGLU quantize with a PADDED output row stride (the
    /// caller owns the standing zero K-tail).
    pub quantize_e4m3_geglu2_pad: Option<QuantizeE4m3Geglu2PadFn>,
    /// tcgen05 e4m3 grouped MoE gate_up (fused per-expert [gate|up] planes,
    /// sorted-dense f32 out). NotSupported off cc-10 - callers fall back to
    /// the s8-mma sorted pair.
    pub f8bs_moe_gemm_gu: Option<F8bsMoeGemmGuFn>,
    /// tcgen05 e4m3 grouped MoE down (scattered topk_w epilogue into the
    /// slot-partials layout).
    pub f8bs_moe_gemm_dn: Option<F8bsMoeGemmDnFn>,
    /// Decode-band expert pair, intensity rebuild (4 rows/block; REORDER
    /// class vs the dp4a originals, shipped as separate entries so qwen's
    /// launchers keep exact numerics). Same signatures as the originals.
    pub q8_0_moe_gu_dec2_geglu: Option<Q8MoeGateUpDp4aFn>,
    pub q8_0_moe_dn_dec2: Option<Q8MoeDownDp4aFn>,
    /// MoE tail fusions (gemma4-A4B serial-chain depth cuts): dual-weight
    /// head norm+quant (3 nodes -> 1), topk+per-expert-scale fold (2 -> 1),
    /// combine trailer (4 -> 1).
    pub moe_head: Option<MoeHeadFn>,
    pub moe_topk_scaled: Option<MoeTopkScaledFn>,
    pub moe_tail: Option<MoeTailFn>,
    /// W4A8 multi-column decode GEMV (spec-verify r-class, ncols 2..5): the
    /// b=1 GEMV's weight walk with each window unpacked once and dotted
    /// against ncols STRIDED activation rows (`quantize_q8` layout - the
    /// same buffers the dp4a/mma_ks ladder eats). Per column the math is the
    /// b=1 GEMV's exact expressions in its exact chunk order. (data, scales,
    /// xq, xs, xsums (mu formats, else null), y [ncols × out_dim], in_dim,
    /// out_dim, ncols, dtype, stream); in_dim % 256 == 0 (windowed staging,
    /// smem bounded by the window).
    pub kquant_gemv_w4a8_nc: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused alpha/beta matvec + delta gate: one launch replacing the
    /// `matvec_f32_batch` + `delta_gate_ab` pair, bit-identical outputs
    /// (per-element summation schedule preserved; epilogue expressions
    /// verbatim). (ab_w [2·n_heads, in_dim] f32, x, ssm_a, dt_bias, g, beta,
    /// in_dim, n_heads, batch, stream).
    pub matvec_ab_gate: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// dec3 bulk-streamed decode-band expert pair: each touched
    /// expert's slab rows stream once through a cp.async.bulk ring and apply
    /// to the moe_align BM=8 block's routed rows (bexp/srow/sslot CSR).
    /// gate_up is bitwise dec2; the down leg is a reorder class (per-pair
    /// partials + `moe_combine_dec3` in dec2's slot-half order). sm_90+ only
    /// - the pack NULLs these per-device below cc 9.
    ///   (gate_data, gate_scale, up_data, up_scale, bexp, srow, sslot, xq, xs,
    ///   out, in_dim, ff, n_active, max_blocks, stream)
    pub q8_0_moe_gu_dec3_geglu: Option<Q8MoeGuDec3Fn>,
    /// (down_data, down_scale, bexp, srow, sslot, topk_w, fq, fs, part, ff,
    /// embd, n_active, max_blocks, stream)
    pub q8_0_moe_dn_dec3: Option<Q8MoeDnDec3Fn>,
    /// Fixed-order slot combine for the dec3 partials: dec2's slot-half sum
    /// tree, plain write. (part, out, n, n_active, batch, stream)
    pub moe_combine_dec3: Option<MoeCombineDec3Fn>,
    ///  decode-band f8 expert shapes. The BM=32 grouped tc5 gate_up
    /// (BN=32 mma tiles over 32-row sorted blocks - same args as the BM=128
    /// `f8bs_moe_gemm_gu`, but bexp/srow/srp come from a `moe_align_bm` at
    /// bm=32). sm_100a only - the pack NULLs these per-device off cc 10.
    pub f8bs_moe_gemm_gu_d32: Option<F8bsMoeGemmGuFn>,
    /// Y-resident BM=32 down: the block's whole fq tile stays in smem while
    /// one CTA walks OTL out-tiles streaming only W (prelude amortized;
    /// PADDOCK_MOE_F8D_OTL retunes). Live outputs bitwise-match the BM=128
    /// dn. Same args as `f8bs_moe_gemm_dn`.
    pub f8bs_moe_gemm_dn_d32: Option<F8bsMoeGemmDnFn>,
    /// PAD-block-aware fused GEGLU quantize: like `quantize_e4m3_geglu2_pad`
    /// plus (bexp, bm) - rows in PAD blocks retire after one load, so the
    /// worst-case-srp grid stops paying garbage traffic at decode.
    pub quantize_e4m3_geglu2_pad_b: Option<QuantizeE4m3Geglu2PadBFn>,
    ///  uniq-routing diagnostic: one tiny block ORs the routed pair
    /// ids into a 128-bit presence bitmap and bumps a persistent device
    /// accumulator (hist[uniq]++, pairs_sum[uniq] += pairs, plus totals;
    /// four 260-u32 regions banded device-side by the pair count:
    /// <=64 / <=256 / <=1024 / >1024). Launch-only work, so captured
    /// decode graphs bake it in and accumulation stays live on replays.
    /// The engine arms it only under PADDOCK_MOE_UNIQ, into a NON-POOL
    /// allocation (see the gemma4 Scratch notes /).
    /// (idx, pairs, n_expert (<= 128), out_accum, stream)
    pub moe_uniq_hist: Option<MoeUniqHistFn>,
    /// SwiGLU over a FUSED gate|up GEMM output ([tok][gate(ff)|up(ff)] rows,
    /// the merged gate_up plane's layout): out[t*ff+j] = silu(f[t*2ff+j]) *
    /// f[t*2ff+ff+j], packed for the down GEMM. Same silu expression as
    /// `swiglu` - bit-identical values. (fused, out, ff, n_rows, stream)
    pub swiglu_fused: Option<SwigluFusedFn>,
    /// Packed row-slice from a fused GEMM landing: dst[r*width + c] =
    /// src[r*src_stride + col_off + c] - the split epilogue for merged
    /// projection planes (DN in_qkv|gate_w etc.).
    /// (src, dst, src_stride, col_off, width, rows, stream)
    pub row_slice: Option<RowSliceFn>,
    /// e4m3 decode-band K-split GEMM (the fp8 twin of `q8_0_gemm_mma_ks`):
    /// f8w weights (e4m3 + per-32 e8m0 scale bytes) x e4m3 activations,
    /// b <= 64. PRECISION CLASS: e4m3 operands, gate before defaulting.
    /// (data, scale, xq, xs, part, y, in_dim, out_dim, batch, stream)
    pub f8d_gemm_mma_ks: Option<F8dGemmMmaKsFn>,
    /// bf16-out f8 prefill GEMM (tma route only - NotSupported elsewhere; the
    /// engine probes once). Same contract as `f8_gemm_w8`, y written bf16.
    pub f8_gemm_w8_o16: Option<Mxfp4GemmBsFn>,
    /// bf16-input swiglu + e4m3 quant - the o16 epilogue's consumer.
    /// (gate_bf16, up_bf16, q, scale, n, stream)
    pub quantize_e4m3_swiglu_b16: Option<QuantE4m3SwigluB16Fn>,
    /// bf16-residual add+rmsnorm+quant - consumes the o16 down-GEMM output.
    pub add_rmsnorm_quant_mmq_b16: Option<AddRmsnormQuantMmqFn>,
    /// x (f32) += y (bf16) - the loop-tail residual consumer for the o16
    /// down-GEMM. (x, y_bf16, n, stream)
    pub add_inplace_b16: Option<AddInplaceF32Fn>,
    /// Native-bf16 -> f8w conversion (the fp8 ingestion lane; same per-32
    /// e8m0 + e4m3 encode as q8_0_to_f8w, no Q8 double quantization).
    /// (bf16_src, f8_data, f8_scale, n_blocks, stream)
    pub bf16_to_f8w: Option<Bf16ToF8wFn>,
    /// bf16 -> f8r (per-ROW e8m0 scale - the scale-free 1.0 B/param stream).
    /// (bf16_src, f8_data, f8_scale, in_dim, out_dim, stream)
    pub bf16_to_f8r: Option<Bf16ToF8rFn>,
    /// Per-row-scale e4m3 decode ks GEMM (f8r planes; same contract as f8d).
    pub f8r_gemm_mma_ks: Option<F8dGemmMmaKsFn>,
    /// Fused-landing swiglu + e4m3 quant - one kernel replacing swiglu_fused
    /// + quantize_e4m3 at decode. (fused, q, scale, ff, n_rows, stream)
    pub swiglu_fused_e4m3: Option<SwigluFusedE4m3Fn>,
    /// add+rmsnorm writing both xn (f32) and the e4m3+scale staging - the
    /// decode norm+quant fuse. (x, proj|null, w, xn, q, scale, n, batch, eps, stream)
    pub add_rmsnorm_e4m3_xn: Option<AddRmsnormE4m3XnFn>,
    /// f8w row-major -> tile-linear box repack (load-time, one pass).
    /// (data, scale, dst, in_dim, out_dim, stream)
    pub f8w_repack_lin: Option<F8wRepackLinFn>,
    /// Tile-linear e4m3 decode GEMM (b <= 64; per-CTA contiguous stream).
    /// (wlin, xq, xs, part, y, in_dim, out_dim, batch, stream)
    pub f8_gemm_lin: Option<F8GemmLinFn>,
    /// Tile-linear prefill GEMM (tma_kt twin; o16 flag -> bf16 out).
    /// (wlin, xq, xs, y, in_dim, out_dim, batch, o16, stream)
    pub f8_gemm_lin_kt: Option<F8GemmLinKtFn>,
    /// add+rmsnorm+e4m3 with a BF16 residual (o16 prefill post-norm sites).
    /// Same contract as `add_rmsnorm_e4m3_xn`, proj read as bf16.
    pub add_rmsnorm_e4m3_xn_b16: Option<AddRmsnormE4m3XnFn>,
    /// gated rmsnorm + e4m3 quant (DN out_proj prefill glue).
    /// (x, z, w, out, q, scale, n_rows, d, eps, stream)
    pub gated_rmsnorm_e4m3: Option<GatedRmsnormE4m3Fn>,
    /// raw e4m3 -> data-only lin box repack (official-FP8 byte passthrough).
    /// (data, dst, in_dim, out_dim, stream)
    pub f8w_repack_lin_bs: Option<F8wRepackLinBsFn>,
    /// block-scale tile-linear decode GEMM: data-only boxes + f32
    /// [out/128][in/128] scale plane. (wlin, wsc, xq, xs, part, y, in_dim,
    /// out_dim, batch, stream)
    pub f8_gemm_lin_bs: Option<F8GemmLinBsFn>,
    /// fused gate|up-layout bf16 swiglu + e4m3 quant (single-GEMM prefill
    /// FFN epilogue): one [rows][2*ff] bf16 buffer, gate cols [0,ff), up
    /// [ff,2ff). (gu, q, scale, n, ff, stream)
    pub quantize_e4m3_swiglu_b16_gu: Option<QuantSwigluB16GuFn>,
    /// fused conv1d+SiLU+split+GQA+q/k-norm (DN prefill glue; the caller
    /// offsets pointers for the _at span convention). (x, w, q, k, v,
    /// n_rows, n_k_heads, n_v_heads, s, conv_k, stream)
    pub causal_conv1d_silu_qkv: Option<ConvSiluQkvFn>,
    /// bf16-out twin of `causal_conv1d_silu_qkv` (DN bf16-operand chain).
    pub causal_conv1d_silu_qkv_b16: Option<ConvSiluQkvFn>,
    /// chunked DN with bf16 v operand (per-call route; q/k/dw/du stay f32).
    /// Same signature as `gated_delta_chunked`.
    pub gated_delta_chunked_vb16: Option<GatedDeltaChunkedFn>,
    /// Per-32 twin of `addnorm_e4m3_row` (the f8a/f8r wide-decode band):
    /// (x_inout, proj, post_w, pre_w, q, scale32, n, eps, stream_scale,
    /// rows). Bit-identical to rmsnorm_add_scale -> rmsnorm_e4m3_batch.
    #[allow(clippy::type_complexity)]
    pub addnorm_e4m3_b32: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Spec-verify FIN: the FA route at n_splits==1 with in-kernel finalize
    /// (bit-identical to the walk + -inf-sink combine; batch-major rows land
    /// in `out`, ml is dead scratch). Same params as `attn_spec_batch_paged`
    /// minus n_splits. Returns -2 when the FA geometry can't engage - the
    /// caller keeps the partial+combine chain for that layer.
    #[allow(clippy::type_complexity)]
    pub attn_spec_batch_fin: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// gu-interleave lin repack (fused-epilogue layout: gate/up pair p at
    /// tile rows (p>>3)*16+(p&7) / +8). Same contract as `f8w_repack_lin`,
    /// additionally requires out_dim % 16 == 0.
    pub f8w_repack_lin_gui: Option<F8wRepackLinFn>,
    /// Interleaved-plane geglu2 twin (same formula/scale/cvt bytes, pair
    /// addressing) - the interleaved gu plane's non-fused consumers.
    pub quantize_e4m3_geglu2i: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused gu GEMM + geglu + per-32 e4m3 quant on the interleaved lin
    /// plane: q gets [batch][out_dim/2] e4m3 bytes, qs the ue8m0 scales -
    /// bit-identical to lin_kt -> geglu2i. Returns -2 when the route can't
    /// engage (caller keeps the 2-launch chain).
    /// (wlin, xq, xs, q, qs, in_dim, out_dim, batch, stream)
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_gu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Spec-verify LCO: krs spec-FA with in-kernel last-CTA-out
    /// combine - `out_f` receives the combined batch-major rows (pf_attn
    /// layout), bit-identical to partial + -inf-sink combine; out_o/out_ml
    /// stay partial scratch, `tickets` is the per-(kvh, chunk) arrival
    /// counter (wraps in-kernel; zero once at alloc). Returns -2 when the
    /// geometry isn't covered - caller keeps the partial+combine chain.
    /// (q, pool_k, pool_v, out_o, out_ml, sinks, out_f, tickets, positions,
    /// slots, block_tables, bps, n_heads, n_kv, head_dim, kv_dim,
    /// swa_window, n_splits, rows, k1, scale, kv_dtype, stream)
    #[allow(clippy::type_complexity)]
    pub attn_spec_lco_paged: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Per-channel gu GEMM (kt4a scale-free mainloop): as_row =
    /// f32 per-token scales (row quantizer), ws = f32 per-channel scales
    /// [out_dim] (gate half at 0, up half at out_dim/2). Serves the pc plane
    /// whose per-row pow2 exponents also fill the per-32 strip (all bands
    /// dequantize identically). -2 = route not covered.
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_gu_pc: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// pc lin GEMM for the qkv/wo classes (kt4 scale-free twin):
    /// (wlin, row_off, xq, as_row, ws segment-sliced, y, in_dim, out_dim,
    /// batch, o16, stream); -2 = route not covered.
    #[allow(clippy::type_complexity)]
    pub f8_gemm_w8_pc: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// down twin (kt4d): weights per-channel in the epilogue,
    /// activations per-32 in-loop (xs = the fused gu epilogue's scales).
    /// (wlin, row_off, xq, xs, ws, y, in, out, batch, o16, stream); -2 = not
    /// covered.
    #[allow(clippy::type_complexity)]
    pub f8_gemm_w8_pcd: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Async spec round token assembly: build the verify tick's
    /// slot-major token rows on device from the drafter chain's step-major
    /// output plane. meta = [pend | srcrow | ndr | clen | base], 5n u32.
    /// (meta, drafts, dst, n, cmax, rr, stream)
    #[allow(clippy::type_complexity)]
    pub spec_toks: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Device-side spec accept (rung B1): the accept-while-match
    /// walk on device, one compact per-slot strip out.
    /// (sampled, drafts, meta, pos, strip, n, rr, stride, stream)
    #[allow(clippy::type_complexity)]
    pub spec_accept: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Accept + next-round device prep (rung B2): the strip walk
    /// plus the chain tok/rope/bound writes, the meta pend lane, and the
    /// next verify's position rows.
    /// (sampled, drafts, meta, pos, strip, m_tok, m_pos, m_attn, n, rr,
    ///  stride, hold2, stream)
    #[allow(clippy::type_complexity)]
    pub spec_prep: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Accepted-final hidden gather into the chain's h input (rung B2).
    /// (normed, strip, meta, h, n, n_main, stride, stream)
    #[allow(clippy::type_complexity)]
    pub spec_hgather: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused K/V norm+rope+append (kv-epilogue fold): reads the
    /// RAW k/v GEMM planes, norms (k learned / v weightless) + ropes k, and
    /// appends straight into the paged cache - the kn/vn intermediates the
    /// chunk band round-tripped never land. V-less layers pass vp == kp.
    /// (kp, vp, kw, k_pool, v_pool, positions, slots, factors, block_tables,
    ///  bps, n_kv, head_dim, eps, theta_scale, freq_scale, corr_low,
    ///  corr_high, ext_factor, mscale, rows, kv_dtype, stream)
    #[allow(clippy::type_complexity)]
    pub kv_nra_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Canonical spec rejection sampling, chain half: sampled
    /// draft draw from the drafter softmax at the request temperature.
    /// Writes the fp16 q row (unnormalized exp mass) + its exact f32 sum to
    /// the q-store at [step*rmax + row] (qsum 0 marks a greedy row), and the
    /// drawn token to `tok[row]`. `invt[row] <= 0` = greedy argmax (classic
    /// chain). `step` is a device u32 counter so captured chain graphs
    /// replay k times unpatched.
    /// `(logits, invt, uplane, step, qstore, qsum, tok, rows, n, rmax,
    /// stream)`.
    pub draft_rs: Option<DraftRsFn>,
    /// Canonical spec rejection sampling, verify half: per
    /// drafted verify row, accept the draft with probability min(1, p/q)
    /// against the tick's softcapped logits, else emit a residual
    /// max(p-q, 0) draw - `out[vrow]` then feeds the unchanged
    /// accept-while-match walk (accepted rows match, rejects provably
    /// differ). par = 8 u32 words per row
    /// `{vrow, jstep, srow, invt, u1, u2, pad, pad}` (f32 as bits).
    /// `(logits, drafts, qstore, qsum, par, out, nrs, rr, n, rmax, stream)`.
    pub spec_rs_resolve: Option<SpecRsResolveFn>,
    /// Drafter xh stitch - `xh[i] = [emb[i] | h[i]]` for
    /// r contiguous f32 rows, one launch replacing the 2-copies-per-row
    /// DtoD loop (bit-identical movement).
    /// `(emb, h, xh, r, n_main, stream)`.
    pub spec_xh_stitch: Option<SpecXhStitchFn>,
    /// Host-indexed f32 row gather: `dst[i] = src[idx[i]]` for i in 0..n
    /// (idx a device u32 plane). `(src, idx, dst, n, n_main, stream)`.
    pub hrow_gather: Option<HrowGatherFn>,
    /// Rowwise (strip-free) pc plane lane: pc planes quantize
    /// per-row pow2, so the in-box per-32 strip repeated one exponent -
    /// 3.03% dead weight bytes. This lane serves the same logical plane
    /// from data-only 16,384 B boxes plus a per-row ue8m0 byte vector
    /// (`wse`, padded to the 128-row tail). Bit-exact vs the strip lane.
    /// cc12-only (nulled by the pack's per-device resolution).
    /// gu-interleaved data-only repack: `(data, dst, in_dim, out_dim,
    /// stream)`.
    pub f8w_repack_lin_bs_gui: Option<F8wRepackLinBsFn>,
    /// Decode-band rowwise GEMM (b <= 64): `(wlin, wse, xq, xs, part, y,
    /// in_dim, out_dim, batch, stream)`.
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_r: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// kt3-band rowwise GEMM: `(wlin, wse, xq, xs, y, in_dim, out_dim,
    /// batch, o16, stream)`.
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_kt_r: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused gu rowwise (`wse` in BOX ROW / interleaved order): `(wlin,
    /// wse, xq, xs, q, qs, in_dim, out_dim, batch, stream)`; -2 = route
    /// not covered.
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_gu_r: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// pc chunk twins on rowwise planes - same signatures as the strip pc
    /// entries (their mainloops never read the strip, no `wse` needed).
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_gu_pc_r: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    #[allow(clippy::type_complexity)]
    pub f8_gemm_w8_pc_r: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    #[allow(clippy::type_complexity)]
    pub f8_gemm_w8_pcd_r: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused qkv single-launch on the rowwise plane: `(wlin, xq,
    /// as_row, ws, yq, yk, yv, in_dim, q_dim, kv_dim, batch, stream)`.
    #[allow(clippy::type_complexity)]
    pub f8_gemm_w8_pc_qkv_r: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Chunk-band 16-bit streams (291..295). o16 fused-qkv twin:
    /// `f8_gemm_w8_pc_qkv_r`'s signature + `o16: u32` before stream (o16=1
    /// writes bf16 into yq/yk/yv - same mainloop, final store converts).
    #[allow(clippy::type_complexity)]
    pub f8_gemm_w8_pc_qkv_r2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `qkv_norm_rope_batch` + `i16: u32` before stream (i16=1 reads bf16
    /// q/k/v; outputs stay f32).
    #[allow(clippy::type_complexity)]
    pub qkv_norm_rope_batch2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `kv_nra_rows` + `i16: u32` before stream (i16=1 reads bf16 raw k/v).
    #[allow(clippy::type_complexity)]
    pub kv_nra_rows2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `addnorm_e4m3_row` + `p16: u32` before stream (p16=1 reads bf16 proj).
    #[allow(clippy::type_complexity)]
    pub addnorm_e4m3_row2: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `rmsnorm_add_scale` + `p16: u32` before stream (p16=1 reads bf16 proj).
    #[allow(clippy::type_complexity)]
    pub rmsnorm_add_scale2: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            f32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Attention streams (296..303): f16 pf_qn/pf_attn planes on
    /// the mixed-tick route. `qkv_norm_rope_batch` + `i16, o16: u32` before
    /// stream (o16=1 writes the f16 q plane; v3 register form only).
    #[allow(clippy::type_complexity)]
    pub qkv_norm_rope_batch3: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `attn_prefill_f16_paged` + `a16: u32` before stream (a16=1: f16 q/out
    /// planes; v3c/v3s/v3w arms only, other geometries error).
    #[allow(clippy::type_complexity)]
    pub attn_prefill_f16_paged2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `attn_spec_batch_paged` + `a16: u32` before stream (a16=1: f16 q
    /// plane on the krs serve elections; partials stay f32).
    #[allow(clippy::type_complexity)]
    pub attn_spec_batch_paged2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `attn_decode_batch_paged` + `a16: u32` before stream (a16=1: f16
    /// q/out planes on the splits==1 direct-write walk).
    #[allow(clippy::type_complexity)]
    pub attn_decode_batch_paged2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `attn_decode_batch_partial_paged` + `a16: u32` before stream (a16=1:
    /// f16 q plane on the plain partial walk; partials stay f32).
    #[allow(clippy::type_complexity)]
    pub attn_decode_batch_partial_paged2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `attn_decode_batch_combine` + `o16: u32` before stream (o16=1 writes
    /// the f16 final plane; (o, m, l) partials stay f32).
    #[allow(clippy::type_complexity)]
    pub attn_decode_batch_combine2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `quantize_e4m3` + `i16: u32` before stream (i16=1 reads the f16 plane).
    #[allow(clippy::type_complexity)]
    pub quantize_e4m3_i16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `quantize_e4m3_row` + `i16: u32` before stream (i16=1 reads the f16
    /// plane).
    #[allow(clippy::type_complexity)]
    pub quantize_e4m3_row_i16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Laguna per-head softplus attention output gate:
    /// `x[r,h,d] *= softplus(gate[r,h])` in f32 (overflow-safe form),
    /// broadcast over head_dim. `(x, gate, n_heads, head_dim, rows, stream)`.
    pub mul_softplus_head: Option<MulSoftplusHeadFn>,
    /// Laguna sigmoid MoE router: selection = top-k over sigmoid(logits) +
    /// bias (selection-only correction); out weights = the UNBIASED sigmoid
    /// scores of the selected experts, sum-normalized, × routed_scale.
    /// `(logits, bias, routed_scale, n_expert, k, out_idx, out_w, batch,
    /// stream)`; logits/out per-token rows like `moe_topk_batch`.
    pub moe_topk_sigmoid_batch: Option<MoeTopkSigmoidBatchFn>,
    /// Laguna decode-tick epilogue fold: q/k per-head RMS norm + rope (plain
    /// yarn, or sectioned partial mrope when `mpos` is non-null) + paged k/v
    /// append in one launch - bit-identical to the six-kernel chain it
    /// replaces. q/k may share a fused GEMV plane via q_off/k_off.
    /// `(q_src, q_off, q_stride, k_src, k_off, k_stride, v_src, v_stride,
    /// qw, kw, q_out, k_pool, v_pool, positions, slots, mpos, block_tables,
    /// bps, n_head, n_kv, head_dim, n_rot, eps, theta_scale, freq_scale,
    /// corr_low, corr_high, ext_factor, mscale, s0..s3, rows, kv_dtype,
    /// stream)`.
    pub lag_qk_nra_rows: Option<LagQkNraRowsFn>,
    /// Standalone scalar multiply `x[..n] *= s` - ggml_scale's shape.
    /// Granite's embedding_multiplier and logits_scaling are exactly this
    /// (its residual_multiplier uses `scale_add_f32`, x += w·y, instead);
    /// minicpm and grok carry the same multiplier family. `(x, s, n, stream)`.
    pub scale_f32: Option<ScaleF32Fn>,
    /// NORM-convention twin of `rope_yarn_batch` (llama.cpp ROPE_TYPE_NORM):
    /// rotates interleaved `(2k, 2k+1)` pairs instead of half-split
    /// `(k, k+half)`. Identical signature and theta chain. Granite and the
    /// llama-arch lineage rope this way; everything else here is NEOX. Split
    /// into its own entry point (not a mode flag) so the NEOX instantiation
    /// keeps its exact SASS - the same shape llama.cpp ships as rope_norm /
    /// rope_neox and vLLM as an IS_NEOX template arg.
    pub rope_yarn_batch_norm: Option<RopeYarnBatchFn>,
    /// Qwen3.5-family fused-plane prefill consumer: reads the one-GEMM
    /// `[q|gate (per-head interleaved) | k | v]` plane; q per-head RMS norm +
    /// sectioned partial mrope -> `q_out`, raw gate halves -> `gate_out`,
    /// k norm+mrope and raw v paged-append through the kv store - the
    /// split_qg + 2×rmsnorm + 2×mrope + 2×append chain in one launch,
    /// bit-identical. hd 256 / n_rot 64 only (the qwen3.6-27b shape).
    /// `(qkg, q_off, row_stride, k_off, v_off, qw, kw, q_out, gate_out,
    /// k_pool, v_pool, positions, slots, mpos, block_tables, bps, n_head,
    /// n_kv, head_dim, n_rot, eps, theta_scale, freq_scale, corr_low,
    /// corr_high, ext_factor, mscale, s0..s3, rows, kv_dtype, stream)`.
    pub q36_qkg_nra_rows: Option<Q36QkgNraRowsFn>,
    /// q36 DN: one kt3 GEMM over a fused lin plane with a two-buffer
    /// epilogue - output rows `[0, ncut)` land in `y` and `[ncut, out_dim)`
    /// in `y2`, each at its own row stride, so the two consumers keep their
    /// layouts while the grid pays one wave tail instead of two. Returns -2
    /// when the route can't engage (no TMA / kt3 not the incumbent / odd
    /// dims) - the caller keeps its two-launch pair.
    /// `(wlin, xq, xs, y, y2, ncut, in_dim, out_dim, batch, stream)`.
    pub f8_gemm_lin_kt_split: Option<F8GemmLinKtSplitFn>,
    pub vision_attn_x: Option<VisionAttnXFn>,
    pub gather_rows_avg: Option<GatherRowsAvgFn>,
    pub gelu_erf: Option<GeluErfFn>,
    pub add_rows_bcast: Option<AddRowsBcastFn>,
    /// pipelined sibling of kquant_gemm_w4a8 - same signature/numerics, the
    /// >64-batch rung's raw weight+scale bytes ride cp.async into a shared
    /// > buffer instead of a synchronous global load, with the next
    /// > super-block's fetch overlapping this one's MMA compute.
    pub kquant_gemm_w4a8_pipe: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// kquant_gemm_w4a8_pipe's genuinely-double-buffered sibling - same
    /// signature/numerics, a real 2-deep raw byte ring (half-width tile_x)
    /// so the next super-block's load overlaps this one's entire
    /// build+compute phase, not just compute. Stays __launch_bounds__(256,1)
    /// - a 2-blocks/SM attempt hit its register target but sm_120's SM
    ///   shared-memory budget blocked occupancy from actually rising.
    pub kquant_gemm_w4a8_pipe2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Multi-segment `q8_0_gemv_repacked`: one launch over up to three
    /// same-in_dim planes sharing one activation vector (decode QKV merge,
    /// FFN gate|up merge). Bit-identical per row to the split launches -
    /// small grids waste launch ramp/drain (a 1024-row launch streams at
    /// 47% of the die's practical read ceiling, the merged 6144-row grid at
    /// 85%). `(d0,s0,b0,y0,rows0, d1,s1,b1,y1,rows1, d2,s2,b2,y2,rows2,
    /// x, in_dim, n_segs, stream)`; unused trailing segments pass nulls/0.
    pub q8_0_gemv_repacked_multi: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Fused NORM-rope(q in place) + NORM-rope(k)->paged append + v paged
    /// append - granite's 4-launch rope/append decode band as one kernel,
    /// cache and q bytes bit-identical (same theta chain, same pd_kv_store).
    /// `(q, k, v, pool_k, pool_v, positions, slots, block_tables, bps,
    /// n_heads, n_kv, head_dim, theta_scale, freq_scale, corr_low,
    /// corr_high, ext_factor, mscale, batch, kv_dtype, stream)`.
    pub rope_norm_qk_append_paged: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Multi-segment W4A8 k-quant decode GEMV - up to 3 same-in_dim planes
    /// (mixed k-quant dtypes) sharing one staged int8 activation, one launch
    /// (granite-30b QKV / gate|up merge; `q8_0_gemv_repacked_multi`'s launch
    /// economics on the k-quant family). `xsums` may be null when no segment
    /// is Q4_K/Q5_K. `(d0,s0,y0,out0,dt0, d1,s1,y1,out1,dt1,
    /// d2,s2,y2,out2,dt2, xq,xs,xsums, in_dim, n_segs, stream)`; unused
    /// trailing segments pass nulls/0.
    pub kquant_gemv_w4a8_multi: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Multi-segment nc GEMV - up to four same-in_dim Q8_0 planes sharing one
    /// staged int8 activation at ncols = 1..8 columns each, one launch (the
    /// r=2..4 batched-decode q|k|v|g and shexp gate|up merges;
    /// `q8_0_gemv_repacked_multi`'s launch economics on the multi-column
    /// class). Per-segment nullable bias. `(d0,s0,b0,y0,out0, d1,s1,b1,y1,out1,
    /// d2,s2,b2,y2,out2, d3,s3,b3,y3,out3, xq, xs, in_dim, n_segs, ncols,
    /// stream)`; unused trailing segments pass nulls/0.
    // The C signature, spelled out where the table entry is rather than
    // behind an alias: 26 parameters is what the kernel takes.
    #[allow(clippy::type_complexity)]
    pub q8_0_gemv_dp4a_nc_multi: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Packed multi-span gated delta recurrence: decode rows (len-1 items),
    /// independent short span walks, and same-slot fused-ckpt tail CHAINS
    /// (one item per chain - the shares' rows are contiguous) in one launch,
    /// driven by u32 descriptors of STRIDE 8 `(row0, len, slot, snapA_t,
    /// snapA_sel, snapB_t, snapB_sel, pad)`. Internal chain seams write
    /// in-kernel state snapshots to `snap0`/`snap1` (the per-layer
    /// pre-offset stage-blob state regions; `sel` picks the blob, `t == 0`
    /// means none) - bit-exact replacements for the between-share
    /// `copy_region` staging. Rows are addressed absolutely in q/k/v/out;
    /// items must touch distinct slots; launch after the chunked span loop
    /// so chain leaders have advanced the state. `(q, k, v, g, beta, items,
    /// states, out, snap0, snap1, n_items, n_heads, head_dim, stream)`.
    pub gated_delta_recurrent_v2_packed: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// pf7 varlen packed prefill attention (AF3): one launch per
    /// layer covering every eligible prefill span of the tick. `vl_items`
    /// is stride-4 u32 per 64-head-row tile `(q_row0, span_rows,
    /// tile_flat_row0, slot)`; tiles never cross spans so each packed CTA
    /// is bit-identical to its per-span pf7 twin. fp8 pools, hd256,
    /// G 4/6/8 only - the engine pre-checks and keeps per-span launches as
    /// the fallback. `(q, pool_k, pool_v, sinks, out, positions, vl_items,
    /// n_tiles, block_tables, blocks_per_slot, n_heads, n_kv_heads,
    /// head_dim, kv_dim, swa_window, scale, kv_dtype, stream)`.
    pub attn_prefill_f16_paged_vl: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 323: varlen chunked-GDN (GDN formulation band) - One
    /// stage1 + register-state-walk launch pair covers every eligible span
    /// of the tick. `chunk_items`: stride-2 u32 `(global row0, chunk len)`
    /// per launch chunk; `span_items`: stride-4 u32 `(first launch chunk,
    /// span rows, state f32 offset, out row0)` per span. Per-span math is
    /// identical to the per-span RS calls; the RS-route env gates are
    /// mirrored inside and any other elected arm returns
    /// cudaErrorNotSupported (the engine keeps per-span dispatch as the
    /// fallback). `(q, k, v, g, beta, states, out, dw, du, aqk, cg,
    /// chunk_items, n_chunks, span_items, n_spans, n_tokens, n_heads,
    /// head_dim, stream)`.
    pub gated_delta_chunked_rs_vl: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 324: fused-GLU W4A8 decode GEMV  - gate+up+SwiGLU as one
    /// launch: each block walks the gate row and the matching up row over
    /// one staged activation and writes `silu(g)*u` directly. Bit-exact vs
    /// the `multi<4,128>` + `swiglu` split path (identical row walks,
    /// identical epilogue expression). `(gate_data, gate_scales, up_data,
    /// up_scales, xq, xs, xsums, y, in_dim, out_dim, gate_dtype, up_dtype,
    /// stream)`.
    pub kquant_gemv_w4a8_glu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// qwen twin of `addnorm_e4m3_row`: PLAIN residual add (no post-norm, no
    /// stream scale) + pre-norm + row-scale e4m3, one launch.
    /// `(x_inout, proj, pre_w, q, row_scale, n, eps, rows, stream)`.
    /// Bit-identical to add_rmsnorm_batch + quantize_e4m3_row.
    #[allow(clippy::type_complexity)]
    pub add_rmsnorm_e4m3_row: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Up-to-4 slices of one fused landing in a single launch. Unused slots
    /// take a null dst and width 0. Bit-identical to N x `row_slice`.
    /// `(src, src_stride, rows, d0,o0,w0, d1,o1,w1, d2,o2,w2, d3,o3,w3, stream)`
    #[allow(clippy::type_complexity)]
    pub row_slice4: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// swiglu of a fused `[rows, 2*ff]` gate|up landing -> per-ROW e4m3, one
    /// launch. `(fused, q, row_scale, ff, rows, stream)`. Bit-identical to
    /// `swiglu_fused` + `quantize_e4m3_row`.
    #[allow(clippy::type_complexity)]
    pub swiglu_e4m3_row: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Batched single-query flash-decoding attention over f16 K/V slot
    /// planes - whisper's cross- and self-attention in one kernel. q/out are
    /// compact `[batch, n_heads, hd]` in ACTIVE order; K/V are
    /// `[cap, kv_stride, n_heads*hd]` indexed through `slots[b]`; the live
    /// key count for slot b is `lens[b] + len_bias` (self-attention passes
    /// the position cursor with bias 1), or `kv_len_def` when `lens` is null.
    /// `part` is `[batch, n_heads, splits, hd+2]` scratch - pass null to
    /// force the single-chunk form. `hd` must be 64 or 128.
    /// `(q, qbias, k, v, slots, lens, out, part, kv_stride, kv_len_def,
    ///   len_bias, n_heads, hd, batch, scale, kv_dtype, stream)`
    #[allow(clippy::type_complexity)]
    pub whisper_dec_attn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `x[b] = tok[tokens[b]] + postab[pos[b]]` - whisper's decoder embedding
    /// (row copy + LEARNED position row) for every active slot in one launch.
    /// `(tok, postab, tokens, pos, x, d, batch, stream)`
    #[allow(clippy::type_complexity)]
    pub whisper_embed_pos: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Split a merged `[batch, 3*d]` q|k|v landing: q gets its bias, K and V
    /// land in the slot caches at `pos[b]` at `kv_dtype`. `bq`/`bv` may be
    /// null; whisper's k_proj genuinely has no bias.
    /// `(qkv, bq, bv, q, kc, vc, slots, pos, d, ctx, batch, kv_dtype, stream)`
    #[allow(clippy::type_complexity)]
    pub whisper_qkv_split: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Store a window's cross-attention K or V into its slot plane at
    /// `kv_dtype`, bias folded in.
    /// `(src, bias, dst, slots, rows, d, stride, batch, kv_dtype, stream)`
    #[allow(clippy::type_complexity)]
    pub whisper_kv_store: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// LayerNorm with an f16 landing - same reduction structure as
    /// `layernorm`, cast folded in. `(x, w, b, out, rows, n, eps, stream)`
    #[allow(clippy::type_complexity)]
    pub whisper_ln_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `x += proj + bias`, then the next block's pre-norm out of the updated
    /// residual, at f16 - whisper's whole residual seam in one launch.
    /// `(x, proj, bias, w, b, out, rows, n, eps, stream)`
    #[allow(clippy::type_complexity)]
    pub whisper_res_ln_f16: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// bias + exact-erf GELU + f16 cast on the fc1 landing, one pass.
    /// `(x, bias, out, rows, n, stream)`
    #[allow(clippy::type_complexity)]
    pub whisper_bias_gelu_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// bias + SiLU + f16 cast on a granite-speech macaron FFN landing.
    /// `(x, bias, out, rows, n, stream)`
    #[allow(clippy::type_complexity)]
    pub gs_bias_silu_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// bias + sigmoid-GLU over a `[rows, 2*d]` channel split, landing
    /// `[rows, d]` f32. `(x, bias, out, rows, d, stream)`
    #[allow(clippy::type_complexity)]
    pub gs_bias_glu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Centered depthwise conv over time + folded BatchNorm + SiLU, f16 out.
    /// The weight plane is tap-major (`w[j*d + c]`) - transposed at load from
    /// the file's channel-major order so every tap read is coalesced.
    /// `(x, w, bnw, bnb, out, rows, d, k, stream)`
    #[allow(clippy::type_complexity)]
    pub gs_dwconv_bn_silu_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Conformer blockwise attention with Shaw relative position embeddings,
    /// over a merged `[rows, 3*n_heads*hd]` q|k|v landing, f16 out.
    /// `(qkv, out, rel, rows, ctx, n_heads, hd, max_pos, scale, stream)`
    #[allow(clippy::type_complexity)]
    pub gs_conf_attn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// bias + row softmax + f16 cast - the CTC branch head.
    /// `(x, bias, out, rows, n, stream)`
    #[allow(clippy::type_complexity)]
    pub gs_bias_softmax_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `x += s*(proj + bias)`, then the next block's pre-norm out of the
    /// updated residual, at f16. `w`/`b`/`out` may be null (residual only).
    /// `(x, proj, bias, w, b, out, rows, n, s, eps, stream)`
    #[allow(clippy::type_complexity)]
    pub gs_res_ln_f16: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `x = LN(x + s*(proj + bias))` in place (the post-LN contract: the
    /// residual stream is the normalized value), plus an optional f16
    /// landing. `(x, proj, bias, w, b, out, rows, n, s, eps, stream)`
    #[allow(clippy::type_complexity)]
    pub gs_post_ln_f16: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// ROW-scale twin of `gated_rmsnorm_e4m3` (decode band): gated
    /// rmsnorm + per-ROW e4m3 for the f8t out_proj arm, one launch. d must be
    /// 128 and n_heads a multiple of 16. Bit-identical to `gated_rmsnorm` +
    /// `quantize_e4m3_row`. f32 out nullable.
    /// `(x, z, w, out, q, row_scale, batch, n_heads, d, eps, stream)`
    #[allow(clippy::type_complexity)]
    pub gated_rmsnorm_e4m3_row: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// `argmax_rows` plus everything that falls out of the same log-sum-exp:
    /// the RUNNER-UP's id in `alt`, and
    /// `stats[row] = {log p(top1), p(probe), log p(top2), H2}` where H2 is the
    /// Renyi-2 (collision) entropy in nats. `alt[row] = n` means the row had
    /// no runner-up.
    ///
    /// The pick is bit-identical to `argmax_rows` (same tie rule, applied at
    /// both ranks), so asking for confidence can never move a transcript -
    /// unless `mask` names ids: those are suppressed before the softmax (never
    /// picked, out of the normaliser), the reference's `SuppressTokens`; the
    /// probe alone still reads the unsuppressed distribution. At most 8 ids.
    /// `(logits, out_u32, alt_u32 or null, stats_f32 or null, probe, mask_u32 or null,
    /// n_mask, rows, n, stream)`.
    pub argmax_top2_rows: Option<ArgmaxTop2RowsFn>,
    /// Whisper's `ApplyTimestampRules` over a `[rows, vocab]` logits block, in
    /// place. Without it a fine-tune greedily picks `<|notimestamps|>` and
    /// emits no times at all.
    /// `(logits, state_u32, rows, vocab, eot, no_ts, ts_begin, max_init, stream)`.
    pub whisper_ts_rules: Option<WhisperTsRulesFn>,
    /// row_slice4's DN split with the delta gate folded into the ab parts
    /// slots 0/1 copy (mixed, z); the `2*n_heads` ab columns at
    /// `ab_off` become g/beta directly. Bit-identical to `row_slice4` +
    /// `delta_gate`, minus one launch and the d_a/d_b intermediates.
    /// `(src, stride, rows, d0, o0, w0, d1, o1, w1, ab_off, n_heads,
    ///  ssm_a, dt_bias, g, beta, stream)`
    #[allow(clippy::type_complexity)]
    pub row_slice2_gate: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// f32 -> e4m3 with one f32 scale per 32 elements - the same plane shape
    /// `quantize_q8` writes, so the sorted MoE activation stager consumes it
    /// unchanged. Feeds `f8row_moe_gate_up_mma_geglu`.
    /// `(x, q, scale, n, stream)`
    pub quantize_e4m3_b32f: Option<QuantizeE4m3B32fFn>,
    /// Flat-scale twin of `q8_0_moe_gate_up_mma_geglu`: e4m3
    /// expert weights carrying one scale per output row (`q8_0_to_f8row`
    /// planes) against per-32-scaled e4m3 activations. The weight scale is
    /// loop-invariant, so the k walk carries no scale traffic at all - that
    /// is the whole point. Same sorted layout, same grid, and the same int8
    /// fq/fs handshake into `q8_0_moe_down_mma`. PRECISION CLASS: lossy vs
    /// Q8_0, gated like every other one.
    /// `(gate_data, gate_rs, up_data, up_rs, sorted_row, block_expert, xq,
    ///   xs, fq, fs, in_dim, ff, max_blocks, bm, stream)`
    pub f8row_moe_gate_up_mma_geglu: Option<F8RowMoeGateUpFn>,
    /// Same GEMM as `f8row_moe_gate_up_mma_geglu`, but the epilogue quantizes
    /// the geglu output to e4m3 per-32 instead of int8 per-32 (same `fs` f32
    /// scale plane, same buffer sizes) - the B operand `f8row_moe_down_mma`
    /// needs. Pair them: int8-out with the Q8_0 down, e4m3-out with this one.
    pub f8row_moe_gate_up_mma_geglu_f8: Option<F8RowMoeGateUpFn>,
    /// Flat-scale twin of `q8_0_moe_down_mma`: e4m3 expert weights with one
    /// scale per output row against the e4m3 per-32 `fq`/`fs` the f8-out
    /// gate_up wrote. Same deterministic partials epilogue.
    /// `(down_data, down_rs, sorted_row, sorted_slot, block_expert, topk_w,
    ///   fq, fs, part, ff, embd, n_active, max_blocks, bm, stream)`
    pub f8row_moe_down_mma: Option<F8RowMoeDownFn>,
    /// 350: conv-window VL store - each fresh span's last (k-1) pre-conv rows
    /// into its slot's conv window, span `(row0, take, slot, _)` quads read
    /// from device contents (chunk-tick graph capture).
    /// `(src, spans, win, n_spans, km1, conv_dim, stream)`
    pub conv_win_store_vl: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 351: BF16 dense weight-plane GEMV - per-TENSOR quant dispatch for
    /// mixed UD files. Weights stay bf16 in DRAM, activations
    /// f32, accumulation f32: the same arithmetic class the Q8_0 lane runs
    /// and strictly more precise than it. Layout matches the repacked Q8_0
    /// planes (out rows of in_dim contiguous), so this is a drop-in twin of
    /// `q8_0_gemv_repacked` at the call site.
    /// `(w, bias, x, y, in_dim, out_dim, stream)`
    pub bf16_gemv_f32: Option<Bf16GemvF32Fn>,
    /// 352: r>1 twin of `bf16_gemv_f32`.
    /// `(w, bias, x, y, in_dim, out_dim, batch, stream)`
    pub bf16_gemm_f32: Option<Bf16GemmF32Fn>,
    /// 353: bf16 -> f32 widen in the `DequantF32Fn` shape (32 elems per
    /// "block") so a bf16 tensor slots into `dequant_for` next to the real
    /// quant types - that is what makes single-row embedding gathers off a
    /// bf16 `token_embd` work unchanged.
    pub bf16_dequant_f32: Option<DequantF32Fn>,
    /// 354: bf16 twin of `embed_gather_q8` (fused output scale, device token
    /// ids, graph-capturable).
    /// `(table, tokens, out, embd, n_tokens, scale, stream)`
    pub embed_gather_bf16: Option<EmbedGatherBf16Fn>,
    /// 355-363: SiLU twins of the whole gated-FFN carrier set -
    /// muse-glimmer's FFN is SwiGLU where gemma4's is GeGLU. Each is the
    /// same kernel instantiated on the other branch of the pack's
    /// `pd_glu_act` template, so the two activations share every tile,
    /// election and quant rule and can only diverge in the nonlinearity.
    /// They are separate slots rather than an `act` argument because the
    /// table grows append-only - an existing signature may never move.
    ///
    /// 355: in-place fold over a `[rows, 2*ff]` concat row.
    pub swiglu_pair: Option<GegluPairFn>,
    /// 356: per-32 e4m3 quant of `silu(gate)*up` off the concat plane.
    #[allow(clippy::type_complexity)]
    pub quantize_e4m3_swiglu2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 357: same, on the gu-INTERLEAVED plane (`f8w_repack_lin_gui` layout).
    #[allow(clippy::type_complexity)]
    pub quantize_e4m3_swiglu2i: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 358: per-ROW e4m3 into a compact `[rows][n_ff]` plane (the down GEMM's
    /// 64-row TMA boxes need contiguous rows).
    pub quantize_e4m3_swiglu2_row: Option<QuantizeE4m3Geglu2RowFn>,
    /// 359: nz-aware twin - `gu` is the fused GEMM's nz partial planes.
    #[allow(clippy::type_complexity)]
    pub quantize_e4m3_swiglu2_nz: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 360-363: the four fused gu-GEMM + glu + quant epilogues (strip and
    /// rowwise planes x per-32 and per-channel scales). Same -2 = route not
    /// covered convention as the GELU entries.
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_gu_silu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_gu_r_silu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_gu_pc_silu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    #[allow(clippy::type_complexity)]
    pub f8_gemm_lin_gu_pc_r_silu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 364: `ROPE_TYPE_NORM` twin of `rope_factors_batch` - interleaved
    /// `(2k, 2k+1)` pairs instead of NEOX's half-split `(k, k+half)`. Same
    /// signature, same theta chain; only the pairing differs. muse-glimmer
    /// ropes NORM where gemma4, whose graph it shares in this engine, ropes
    /// NEOX, and the wrong pairing scrambles position on every
    /// roped layer while still producing fluent-looking text.
    pub rope_factors_batch_norm: Option<RopeFactorsBatchFn>,
    /// 365: fused QK-norm + rope, superset of `qkv_norm_rope_batch3` - `neox`
    /// joins `i16`/`o16` as a shape bit (1 = the half-split layout every
    /// earlier caller of this family assumes).
    /// `(q, k, v, qw, kw, qn, kn, vn, positions, factors, n_head, n_kv,
    ///  head_dim, eps, theta_scale, freq_scale, corr_low, corr_high,
    ///  ext_factor, mscale, rows, i16, o16, neox, stream)`
    #[allow(clippy::type_complexity)]
    pub qkv_norm_rope_batch4: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 366: fused QK-norm + rope, superset of `qkv_norm_rope_batch4` -
    /// `vnorm` says whether the V slots get the weightless per-head RMS norm.
    /// gemma4 does (`gemma4.cpp`: `Vcur = ggml_rms_norm(ctx0, Vcur,
    /// f_norm_rms_eps)`); muse-glimmer hands the RAW `Vcur` to `build_attn`
    /// and must not. Like `neox`, an architecture constant that
    /// appears in no metadata key - normalizing V anyway reads fluent for a
    /// few tokens and then degenerates, because it flattens the per-head
    /// magnitude differences attention is supposed to weight.
    /// `(q, k, v, qw, kw, qn, kn, vn, positions, factors, n_head, n_kv,
    ///  head_dim, eps, theta_scale, freq_scale, corr_low, corr_high,
    ///  ext_factor, mscale, rows, i16, o16, neox, vnorm, stream)`
    #[allow(clippy::type_complexity)]
    pub qkv_norm_rope_batch5: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 367: `kv_nra_rows2` plus the same two architecture constants. This
    /// kernel is `qkv_norm_rope_batch5`'s K/V half folded into the paged
    /// append, so it carries both: without `neox` the fold would rope K on
    /// the half-split layout while Q rode the interleaved one (a defect the
    /// q-side twin alone cannot expose, because the two sides only disagree
    /// inside the score), and without `vnorm` it would normalize V.
    /// `(kp, vp, kw, k_pool, v_pool, positions, slots, factors, block_tables,
    ///  blocks_per_slot, n_kv, head_dim, eps, theta_scale, freq_scale,
    ///  corr_low, corr_high, ext_factor, mscale, rows, kv_dtype, i16, neox,
    ///  vnorm, stream)`
    #[allow(clippy::type_complexity)]
    pub kv_nra_rows3: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 368: `gemma_qkv_nra2s` plus the three architecture constants its
    /// epilogue baked in - `freq_scale`, `neox`, `vnorm`.
    ///
    /// This is the BATCHED DECODE epilogue; prefill rides
    /// `qkv_norm_rope_batch5` + `kv_nra_rows3`. A model whose graph disagrees
    /// with the old constants therefore came out right on the prompt and wrong
    /// on every generated token - muse-glimmer's full-attention layers are
    /// NoPE (`freq_scale` 0), and with no `freq_scale` argument at all this
    /// kernel re-roped them once per decode step.
    /// `(qp, kp, vp, wq_norm, wk_norm, q_out, kc, vc, positions, slots,
    ///   factors, block_tables, bps, n_head, n_kv, head_dim, max_ctx, batch,
    ///   eps, theta_scale, kv_dtype, qkv_stride, freq_scale, neox, vnorm,
    ///   stream)`
    #[allow(clippy::type_complexity)]
    pub gemma_qkv_nra3: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            f32,
            u32,
            u32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 369: `softmax(QK^T)` over the encoder frames for NOMINATED
    /// cross-attention heads - the read-out word-level timing is derived from
    /// `out` is `[batch, n_sel, n_enc]` and each row sums to 1.
    ///
    /// Separate from `whisper_dec_attn` deliberately: that one is flash-style and
    /// consumes the probabilities inside its online loop without ever
    /// materialising them, which is right for the hot path. Word timing is
    /// opt-in and runs off it.
    /// `(q, qbias, k, slots, heads, out, kv_stride, n_enc, n_heads, hd, n_sel,
    ///   batch, scale, kv_dtype, stream)`
    pub whisper_xattn_probs: Option<WhisperXattnProbsFn>,
    /// 370: `rope2d_neox` plus the pair layout it hardcoded. The vision
    /// towers disagree on it and no GGUF key states it - gemma4v's ropes NEOX
    /// (partner `i + hd/4`), muse-glimmer's ropes NORM (partner `2i+1`), which
    /// is the `mode` argument in each one's reference clip graph.
    /// `(x, pos_x, pos_y, n_tokens, n_heads, head_dim, theta_scale, neox,
    ///   stream)`
    pub rope2d: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 371: pixel-shuffle merge, `out[o][c*k + s] = src[idx[o*k + s]][c]`.
    /// Neither `gather_rows_avg` (which pools) nor a plain k-row concat (which
    /// is spatial-outer) - muse-glimmer's downsampler is channel-outer.
    /// `(src, idx, out, rows, k, width, stream)`
    pub pixel_shuffle_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    ///  (slot 374) dim-major twin V pool sync:
    /// `(pool, vdim, positions, slots, block_tables, blocks_per_slot,
    ///   kv_dim, rows, stream)`
    pub vdim_sync: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 375: registers the vdim twin pool base for the VD launcher
    pub vdim_register: Option<unsafe extern "C" fn(*mut core::ffi::c_void) -> i32>,
    /// slot 376: arms the batched-runs prefill attention for one pass
    /// (device u32 prefix array [n_runs+1], n_runs, max run rows); null
    /// disarms
    pub pf_runs_register: Option<unsafe extern "C" fn(*const core::ffi::c_void, u32, u32) -> i32>,
    /// slot 378: bf16-in whole-row glu2 quantize (gu_bf16, q, rscale, n_ff,
    /// rows, act 0=gelu 1=silu, stream)
    pub quantize_e4m3_glu2_row_b16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 379: bf16 -> e4m3 + F32 per-row scale (bf16, f8_data, row_scale,
    /// in_dim, out_dim, stream). Same absmax/exponent pick and the same
    /// `rscale[row] = 2^e` convention as `q8_0_to_f8row`, so it emits the
    /// identical `F8RowPlane` shape from a bf16 source instead of a Q8 one -
    /// which is what lets a bf16 lm_head reach the f8t tile route.
    pub bf16_to_f8row: Option<Bf16ToF8rFn>,
    /// slot 380: SAM ViTDet attention with the decomposed relative-position
    /// bias - `softmax(q·kᵀ·scale + rel_h + rel_w)·v`, where the bias is the
    /// query contracted against per-axis [side, side, hd] tables the host
    /// prepared per geometry (DeepSeek-OCR's first tower).
    /// q/k/v/out are `[n_batch, side², heads, hd]` f32; the tables are shared
    /// by every batch element. -3 = shape not covered (hd or side over 64).
    pub sam_attn: Option<SamAttnFn>,
    /// slot 381: DeepSeek-greedy MoE router epilogue  - the same
    /// top-k selection as `moe_topk_batch`, but the weights are the full
    /// softmax probabilities (denominator over all `n_expert` logits, no
    /// renormalization among the selected k). The two classes pick the same
    /// experts and differ by the top-k's captured probability mass - silently
    /// wrong if conflated. `(logits [batch, n_expert], n_expert, k, out_idx,
    /// out_w, batch, stream)`; -3 when n_expert > 256 or k > 16.
    pub moe_topk_softmax_all: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> KernelStatus,
    >,
    /// slot 382: fused single-pass GQA-16 decode attention (the
    /// trtllm-gen chase): one CTA per (kv-head, row), the whole windowed K/V
    /// run staged to shared once, 16 warps = 16 q-heads, online softmax in
    /// 32-token score tiles, FINAL output written in-kernel with the sink
    /// folded - no partial planes, no combine launch, 1/G the pool traffic.
    /// fp8-e4m3 paged KV, head_dim 128, group 16 only (rc -2 otherwise; rc
    /// -3 when the windowed context exceeds the shared-memory opt-in).
    /// Params = `AttnDecodeBatchPagedFn` + `pos_max: u32` after `batch` (max
    /// position over the rows - a host-side hint that sizes shared memory;
    /// callers pass the kv_split_band ceiling so captured graphs stay valid
    /// across the band).
    pub attn_decode_fused_gqa16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 383: in-house f16xf16->f32 tensor-core dense GEMM (
    /// PADDOCK_INHOUSE_F16 cuBLAS removal). (w, x, y, beta, in, out, batch, stream)
    pub f16_gemm: Option<F16GemmFn>,
    /// slot 384: ring twin of `rope_norm_qk_append_paged` (
    /// deepseek-ocr) - rope turns by the true position stream while the K/V
    /// appends land at the R-SWA ring's WRITE stream, and `neox` picks the
    /// rope pair layout. (q, k, v, pool_k, pool_v, positions, wpos, slots,
    /// block_tables, bps, n_heads, n_kv, head_dim, rope×6, batch, neox,
    /// kv_dtype, stream)
    pub rope_qk_append_paged_ring: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 385: residual-add + rmsnorm + Q8_0 quantize  - the
    /// dp4a-class sibling of `add_rmsnorm_quant_e4m3_batch`. x += proj is
    /// written back; out keeps the f32 plane (router), q/qs get the int8 +
    /// per-32 scales. (x, proj, w, out, q, qs, n, eps, batch, stream)
    pub add_rmsnorm_quant_q8_batch: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 386: SwiGLU + Q8_0 quantize in one pass  - the
    /// activation is computed in registers (gate stays unmodified) and
    /// quantized with `quantize_q8`'s exact warp-per-32-block math.
    /// (gate, up, q, scale, n, stream)
    pub swiglu_quant_q8: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 387: OCR tower patch stem  - u8 interleaved-RGB views
    /// to normalized f16 patch rows in the SAM conv stem's im2row order, one
    /// gather. Bit-identical to host normalize_rgb8 + im2row + the f32->f16
    /// convert (IEEE f32 divisions, RNE f16), at a quarter of the PCIe bytes.
    /// (pixels, out, mean0, mean1, mean2, std0, std1, std2, views, px, patch,
    /// stream)
    pub ocr_patches_u8: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 388: split the whisper encoder's FUSED q|k|v GEMM landing into
    /// the three planes attention consumes, q/v biases folded (k has none -
    /// architecture). Exists so the encoder's three per-layer projections
    /// run as one M=3d tc5p GEMM (3x12.60us -> 19.09 at 1500x1280)
    /// and the two full-width bias_add launches disappear into this one.
    /// (qkv, bq|null, bv|null, q, k, v, d, rows, stream)
    pub whisper_enc_qkv_split: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 389: cross-K/V store off a LAYER-BATCHED [rows, n_layer*d]
    /// landing: every decoder layer's cross K (or V) projection
    /// reads the same encoder states, so the runner concatenates the weight
    /// planes into one M=n_layer*d GEMM and this stores every layer's slot
    /// plane in one launch. `dsts` is a device array of n_layer plane base
    /// pointers (uploaded once at pool alloc - capture-safe); `bias` the
    /// concatenated [n_layer*d] plane (V) or null (K).
    /// (src, bias|null, dsts, slots, rows, d, n_layer, stride, kv_dtype, stream)
    pub whisper_kv_store_batch: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 390: decode-band multi-row bf16 GEMV (2 <= batch <= 8).
    /// The bf16 tile GEMM collapses to out_dim/64 blocks at decode widths -
    /// this is its GEMV-shaped twin, same params as `bf16_gemm_f32`.
    pub bf16_gemv_mr_f32: Option<Bf16GemmF32Fn>,
    /// slot 391: bf16 tensor-core prefill GEMM (batch > 8),
    /// f32 activations cast to bf16 in the smem stage - the parity
    /// reference's own batched-BF16 class. Same params as `bf16_gemm_f32`;
    /// rc -2 outside the band (caller keeps the f32-FMA tile).
    pub bf16_gemm_mma: Option<Bf16GemmF32Fn>,
    /// slot 392: LayerNorm writing f16 directly (the GEMM staging
    /// dtype) - kills the LN->convert round-trip. Params = `layernorm`, out
    /// is a f16 plane. Bit-identical to LN followed by convert_f32_f16.
    pub layernorm_f16: Option<LayernormFn>,
    /// slot 393: bias + tanh-GELU + f16 store in one pass -
    /// replaces bias_add -> gelu -> convert_f32_f16 on the tower FFN plane.
    pub gelu_bias_f16: Option<GeluBiasF16Fn>,
    /// slot 394: erf twin of 393 (the projector FFN - the two
    /// GELUs must never be swapped, see `gelu_erf`).
    pub gelu_erf_bias_f16: Option<GeluBiasF16Fn>,
    /// slot 395: residual + projection bias,
    /// `x[r][i] += src[r][i] + bias[i]` - replaces bias_add -> add. src stays
    /// unbiased in memory.
    pub add_bias_res: Option<AddBiasResFn>,
    /// slot 396: `mrope_vision` with the q/k projection bias
    /// folded into the load - the pair walk touches every head element once,
    /// so `x = rope(x + b)` lands in one pass.
    pub mrope_vision_bias: Option<MropeVisionBiasFn>,
    /// slot 397: modelopt NVFP4 checkpoint dequant - the
    /// tensor-level oracle over the shipped triple (adjacent e2m1 nibbles,
    /// e4m3 per-16 scales, per-tensor f32 scale2). Debug/oracle only;
    /// serving consumers read the packed plane directly.
    pub nvf4_dequant: Option<Nvf4DequantFn>,
    /// slot 398: W4A16-class GEMV over a checkpoint NVFP4 plane
    /// (f32 activations, scale2 folded once after the reduction).
    pub nvf4_gemv: Option<Nvf4GemvFn>,
    /// slot 399: GEMV over a checkpoint FP8 plane held as e4m3
    /// bytes + one f32 scale per output row (nemotron mamba in/out_proj -
    /// the per-tensor weight_scale broadcast into the row array, byte-exact).
    pub f8r_gemv: Option<F8rGemvFn>,
    /// slot 400: mamba-2 decode conv step - conv_step + bias
    /// before the SiLU (nemotron's conv1d carries bias).
    pub mamba_conv_step: Option<MambaConvStepFn>,
    /// slot 401: sequential mamba-2 SSD scan over a token span,
    /// state `[H, head_dim, d_state]` f32 register-resident, repeat_interleave
    /// group broadcast, softplus dt, D-skip fused.
    pub mamba2_scan_seq: Option<Mamba2ScanSeqFn>,
    /// slot 402: grouped gated RMSNorm (Mixer2RMSNormGated) -
    /// gate first in f32, per-group variance, per-channel weight.
    pub mamba_rmsnorm_gated_g: Option<MambaRmsnormGatedGFn>,
    /// slot 403: token-batched NVFP4 MoE expert up GEMV + fused
    /// squared-relu; per-expert scale2 array. cc-gated with 397-398.
    pub nvf4_moe_up_relu2: Option<Nvf4MoeUpRelu2Fn>,
    /// slot 404: token-batched NVFP4 MoE expert down GEMV with
    /// deterministic k-slot combine and accumulate flag. cc-gated with 397-398.
    pub nvf4_moe_down_acc: Option<Nvf4MoeDownAccFn>,
    /// slot 405: slot-389's store off an AUDIO-MAJOR batched
    /// landing - row r lands in `slots[r / rows_per_slot]` at row
    /// `r % rows_per_slot`. (src, bias|null, dsts, slots, rows, d, n_layer,
    /// stride, kv_dtype, rows_per_slot, stream)
    pub whisper_kv_store_slots: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 406: bulk mamba-2 conv over a token span - the step
    /// kernel's math with the window carried across T tokens in one launch;
    /// bit-exact vs T serial steps.
    pub mamba_conv_seq: Option<MambaConvSeqFn>,
    /// slot 407: sorted-tile NVFP4 expert up +
    /// squared-relu over the moe_align BM=32 layout, re-quantized to nvf4
    /// in registers (fq/fs sorted-position indexed - slot 408's direct B
    /// input). The mxf4nvf4 MMA class: W4A4 at prefill; decode stays on
    /// slot 403's W4A16 GEMV.
    pub nvf4_moe_up_relu2_bs: Option<Nvf4MoeUpRelu2BsFn>,
    /// slot 408: sorted-tile NVFP4 expert down ->
    /// weighted per-(token, slot) f32 partials at
    /// `part[(tok*np + slt + slot_off) * embd]`; fold with
    /// `moe_slot_combine` (fixed slot order). `topk_w` NULL means 1.0 (the
    /// shared-expert pass); `kw` is topk_w's row stride.
    pub nvf4_moe_down_bs: Option<Nvf4MoeDownBsFn>,
    /// slot 409 (decode rung): decode multi-task NVFP4 expert up
    /// + squared-relu - one wave-dense launch over all k routed slots AND
    ///   the shared expert (`act` layout `[k*ff_r | ff_s]`); per-row math and
    ///   layout verbatim from slot 403 (rows bit-identical, fused grid).
    pub nvf4_moe_up_relu2_mt: Option<Nvf4MoeUpRelu2MtFn>,
    /// slot 410 (decode rung): decode slot-split NVFP4 expert
    /// down -> pre-weighted f32 partials at `part[slot*embd + r]` (shared
    /// expert = slot k), each slot plane bit-identical to a k=1 slot-404
    /// launch; fold with `moe_slot_combine` (fixed ascending slot order).
    pub nvf4_moe_down_part: Option<Nvf4MoeDownPartFn>,
    /// slot 411: capture-time f16 mmaf election gate - `0`
    /// declines the mmaf fine-tile arm at `pd_f16_gemm` dispatch (election
    /// falls through to GEMV/tc5g), `1` restores it. Read at launch/capture
    /// time, so it bakes into any graph captured while set - whisper's
    /// overlap routing captures its mmaf-off decode variant behind this
    /// (mmaf × tc5p is the one overlap-poison pairing). Returns 0.
    pub f16_mmaf_set: Option<F16MmafSetFn>,
    /// slot 412 (stage A): batched single-token conv step
    /// over a slot arena of windows (`[n_slots, k-1, conv_dim]`) - row r of
    /// x (stride/offset like conv_seq) advances slot `slots[r]`. Bit-exact
    /// per row vs `mamba_conv_step`.
    pub mamba_conv_step_batch: Option<MambaConvStepBatchFn>,
    /// slot 413 (stage A): batched single-token SSD scan
    /// step over a slot arena of states (`[n_slots, H, hd, S]`). Bit-exact
    /// per row vs `mamba2_scan_seq` at `n_tokens = 1`.
    pub mamba2_scan_step_batch: Option<Mamba2ScanStepBatchFn>,
    /// slot 414 (stage A): row-batched nvf4 GEMV twin
    /// (x `[B, in]`, y `[B, out]`, grid.y = B). Bit-exact per row vs
    /// `nvf4_gemv`.
    pub nvf4_gemv_batch: Option<Nvf4GemvBatchFn>,
    /// slot 415: token-batched Q8_0 single-plane expert up +
    /// squared-relu (nemotron_h_moe - no gate matrix). Same dp4a class and
    /// grid as `q8_0_moe_gate_up` with half the weight streams; serves the
    /// shared expert as a 1-expert plane with a zero idx. `(up_data,
    /// up_scale, idx, xq, xs, out, in_dim, ff, n_active, batch, stream)`.
    pub q8_0_moe_up_relu2: Option<Q8MoeUpRelu2Fn>,
    /// slot 416: sorted twin over the moe_align layout,
    /// K-tail-guarded - in_dim % 32 (nemotron's 2688/1856/3712 dims are not
    /// 256-aligned; out-of-range words/scales stage as zeros). `(up_data,
    /// up_scale, sorted_row, block_expert, xq, xs, fused, in_dim, ff,
    /// max_blocks, stream)`.
    pub q8_0_moe_up_relu2_sorted: Option<Q8MoeUpRelu2SortedFn>,
    /// slot 417 (spec core): `mamba2_scan_seq` twin writing a
    /// per-row state snapshot (`snap[t] = state after row t`) - the spec
    /// verify's rollback source; the walk itself is bit-identical to the
    /// plain kernel. `(state, xbc, dt_raw, dt_stride, A, D, dt_bias, y,
    /// snap, n_tokens, n_heads, head_dim, d_state, n_groups, stream)`.
    pub mamba2_scan_seq_snap: Option<Mamba2ScanSeqSnapFn>,
    /// slot 418: strided-rows copy `dst[r] = src[src_off + r*src_stride..]`
    /// (f32 elements) - conv-input snapshots for the verify commit.
    pub copy_rows_strided: Option<CopyRowsStridedFn>,
    /// slot 419: multi-row W4A16 nvf4 GEMM - `nvf4_gemv_batch`'s
    /// signature and per-row math verbatim, but each weight fragment is
    /// decoded once per 16-row group (the plane streams ceil(batch/16)
    /// times, not `batch` times). Bit-exact per row vs `nvf4_gemv_batch`.
    pub nvf4_gemm_mr: Option<Nvf4GemvBatchFn>,
    /// slot 420: `moe_topk_sigmoid_batch` writing k+ns-wide
    /// rows - lanes k.. append the shared pseudo-expert ids `sh0..sh0+ns`
    /// with weight 1.0, so one moe_align covers routed + shared (the
    /// shared-expert fold-in).
    pub moe_topk_sigmoid_batch_sh: Option<MoeTopkSigmoidBatchShFn>,
    /// slot 421: `gemma_qkv_nra3` twin whose q/k/v GEMM planes are
    /// PACKED bf16 (the b16-D election's p16 convention: same element
    /// indexing, half the bytes). `q_out` stays f32 and the KV appends are
    /// unchanged - only the read side differs. Same argument list as
    /// `gemma_qkv_nra3`; byte offsets into the planes are the CALLER's to
    /// halve.
    #[allow(clippy::type_complexity)]
    pub gemma_qkv_nra3_b16: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            f32,
            u32,
            u32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 422: tensor-core NVFP4 GEMM -
    /// `nvf4_gemv_batch`'s signature, exact-dequant bf16 weights fed to
    /// m16n8k16 mma. The batched lm_head class: the scalar mr kernel is
    /// issue-bound at ~1.15 ms at the vocab shape, this one is
    /// stream/tensor-bound. Not bit-comparable to 414/419 (bf16 activation
    /// cast + mma reassociation) - callers elect it explicitly.
    pub nvf4_gemm_tc: Option<Nvf4GemvBatchFn>,
    /// 423: `attn_spec_batch_fin` twin that quantizes the
    /// finalized rows in-kernel - arg 4 receives the e4m3 plane
    /// `[rows x n_heads*head_dim]`, arg 5 the f32 per-row scales (fin's
    /// dead ml slot). Bit-identical to fin + `quantize_e4m3_row` on the
    /// same rows. Returns -2 when the geometry isn't the whole-row-CTA
    /// SWA verify shape - the caller keeps the f32 fin + row quantize.
    #[allow(clippy::type_complexity)]
    pub attn_spec_batch_fin_e4: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 424 (thin-k/v rung): fused q|k|v decode-band bf16
    /// GEMM - one launch over the load-time-concatenated `[q;k;v]` plane
    /// against the shared x, segmented store into the three separate y
    /// planes. The thin k/v planes (256 rows) are latency-starved on their
    /// own grids (~40 us floor at 1-3% of roof, any kernel shape); riding
    /// the fused grid is the fix. Per out-row bit-identical to the plain
    /// mma on that segment (the k-walk is config-independent). Args:
    /// (w, x, yq, yk, yv, in_dim, oq, okv, batch, stream); no bias (the
    /// nemotron attn planes carry none).
    pub bf16_qkv_gemm_mma: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 425: fin twin storing the finalized rows as
    /// e4m3 at static scale 1.0 into the wo-in quantized plane (arg 4 =
    /// pf_e4q); the GEMM's xrs is a ones vector. Same accept envelope as
    /// `attn_spec_batch_fin`; -2 = caller keeps the fin + quantize chain.
    pub attn_spec_batch_fin_e4s: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,

    /// Slot 426: checkpoint-plane W4A4 GEMM - `mxfp4_gemm_nv4`'s
    /// fp4 x fp4 block-scale mma with the `Nvf4Plane` epilogue (acc*scale2,
    /// +bias when present). `(data, scale, bias, xq, xs, y, scale2, in_dim,
    /// out_dim, batch, stream)`; xq/xs from `quantize_nvf4[_swiglu]`.
    /// cc-gated with the block-scale family.
    pub nvf4_gemm_f4: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,

    /// Slot 427: v2 of 426 - both scale planes on
    /// cp.async, one barrier per K-step, ring depth `st` (probe elected 3).
    /// Same signature plus `st` before stream. Requires in_dim % 128 == 0.
    pub nvf4_gemm_f4b: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,

    /// Slot 428: split-K twin for machine-starved tile
    /// grids. `(data, scale, bias, xq, xs, part, y, scale2, in_dim,
    /// out_dim, batch, sk, stream)`; `part` holds sk*batch*out_dim f32 raw
    /// partials; a deterministic two-pass reduce owns the epilogue.
    pub nvf4_gemm_f4s: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,

    /// Slot 429: the KC=256 arm - half the barriers, 2x
    /// per-stage flight, one 16 B scale cp.async per row. Same signature as
    /// 428; sk=1 runs unsplit (part unused). Requires in_dim % 256 == 0;
    /// bit-exact vs 426/427.
    pub nvf4_gemm_f4c: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,

    /// Slot 430: TMA + mbarrier ring (8 consumer + 4
    /// producer warps, 4 tensor maps over the plain layouts) - the prefill
    /// band. (data, scale, bias, xq, xs, y, scale2, in, out, batch, stream);
    /// in_dim % 256 == 0; bit-exact vs 426/427/429.
    pub nvf4_gemm_f4t: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,

    /// Slot 431: tcgen05/TMEM decode attention - FINAL
    /// output (batch-major rows in `out`, no partials/out_ml; the caller
    /// skips the combine when rc == 0). Params = `AttnDecodeBatchPagedFn`
    /// (`sinks` accepted and ignored - gemma's -inf sinks are a no-op).
    /// fp8-e4m3 paged KV, head_dim 256, group 2, swa_window > 0 only:
    /// rc -2 = shape/arch not covered, rc -3 = smem over the opt-in - the
    /// caller keeps the partial+combine route on any nonzero rc.
    pub attn_decode_tc5_paged: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 434: device top-K prefilter for HOST-HEAD sampling rows.
    /// `(logits, params [rows × PdSampleRow - mode 4 rows are selected],
    /// out [rows × k × 2 u32 = (token id, raw-logit f32 bits)], rows, n,
    /// k, stream)`. The host runs its existing nucleus pipeline over the
    /// K-head instead of reading the full vocab row back (qwen3.x's
    /// top-k/top-p defaults made every c32 round pay 21.3 ms of host
    /// sampling on a B200). k ≤ 64; rc -2 = k range.
    pub topk_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 435: full-device truncation sampling -
    /// `(logits, params [PdSampleRow - mode 5 rows are sampled], trunc
    /// params [rows × {k u32, top_p f32, min_p f32, pad}], out [rows token
    /// ids], rows, n, stream)`. The host `sample_trunc_head` pipeline runs
    /// on device (same distribution class as mode 2: expf ulps may flip a
    /// cum-boundary pick; the seed->token mapping is not a contract). Rows
    /// carrying mode 5 are zero-host - pipe/overlap admissible.
    pub sample_rows_t: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 436: GENERAL truncation sampling - mode-6 rows,
    /// same signature and planes as slot 435 but no top-k bound: top-p
    /// only (nemotron's published profile is temperature 1.0 / top_p 0.95
    /// with no top_k), min-p only, and combinations sample exactly on
    /// device via a histogram quantile walk (`build_nucleus` top_k==0
    /// semantics; expf-ulp cum boundaries are the mode-2 class).
    pub sample_rows_p: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 437: DECODE gated-delta recurrence with the split +
    /// qk-L2-norm fused in - `(conv [B, conv_dim], g [B,HV], beta [B,HV],
    /// slots, states, out [B,HV,D], batch, n_k_heads, n_v_heads,
    /// head_dim(=128), stream)`. Byte-identical STATE evolution vs
    /// split_gqa_norm + recurrent_v2 at n_tokens=1/no-snap (readout is the
    /// documented 1-ulp reassociation class); kills one kernel + the
    /// dq/dk/dv plane round trip per GDN layer per decode round.
    pub gated_delta_recurrent_v2f: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 438: `pd_conv_step_slots` with x_new read STRIDED out
    /// of the DN in-proj fused plane - `(wins, x_new, w, out, slots, batch,
    /// conv_dim, k, x_stride, stream)`; bit-identical to slice-then-conv.
    pub conv_step_slots_s: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 439: `pd_gated_rmsnorm` with z read STRIDED out of the
    /// fused plane - `(x, z, weight, out, n_rows, d, eps, z_stride,
    /// z_rows_per_b, stream)`; z element (r, j) lives at
    /// `(r / rpb) * z_stride + (r % rpb) * d + j`. Bit-identical.
    pub gated_rmsnorm_s: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 440: the v2f recurrence with g/beta computed IN-KERNEL
    /// from the fused plane's alpha/beta columns (row_slice2_gate's
    /// expressions verbatim) - `(conv, fused, ab_off, fused_stride, ssm_a,
    /// dt_bias, slots, states, out, batch, n_k_heads, n_v_heads,
    /// head_dim(=128), stream)`. With 438/439 the slice launch and the
    /// g/beta/mixed/z planes all disappear at decode.
    pub gated_delta_recurrent_v2f_g: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 441: VL conv+silu+qkv over the wave pass's packed fresh
    /// spans - `(x, w, row0s, q, k, v, n_rows, n_k_heads, n_v_heads, s, k,
    /// stream)`; `row0s` is a per-row u32 span-start plane. Each row's adds
    /// are identical in value and order to its per-span offset launch
    /// (bit-exact by construction); resumed spans keep the copy path.
    pub causal_conv1d_silu_qkv_vl: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 442 (glue rung): residual-add + rmsnorm + nvf4
    /// quantize in one row-per-CTA launch - `(x, proj, w, out, q, scale, n,
    /// eps, batch, stream)`. Replaces `add_inplace + rmsnorm_batch +
    /// quantize_nvf4`, which nemotron runs 23x per decode tick (every MoE
    /// layer's prologue). Still writes the f32 normed row: the router reads
    /// it. Bit-exact to that chain - same f64 reduction at the same nth,
    /// same `v * inv * w`, same `pd_nvf4_quant8`.
    pub add_rmsnorm_quant_nvf4_batch: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 443 (scan rung): seq SSD walk over an f16 state arena
    /// - `(state, xbc, dt_raw, dt_stride, A, D, dt_bias, y, n_tokens,
    /// n_heads, head_dim, d_state, n_groups, stream)`. State is STORED f16
    ///   and computed f32 (the numeric class of vLLM's
    ///   `--mamba-ssm-cache-dtype float16`). The walk keeps state register-resident for the
    ///   whole span, so its per-token arithmetic is bit-identical to the f32
    ///   twin; only the hand-off between launches rounds.
    pub mamba2_scan_seq_f16: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 444 (scan rung): seq walk + per-row snapshots, f16
    /// state AND f16 snap blob - a partial spec accept rolls back by flat-
    /// copying a snap row over the live state, so both must share a
    /// representation or the rollback re-rounds.
    pub mamba2_scan_seq_snap_f16: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 445 (scan rung): batched decode step over an f16 state
    /// arena, `__half2`-paired along `i`. The pairing is load-bearing, not an
    /// optimization: a warp's lanes cover consecutive `i`, so a naive
    /// `__half` port halves the transaction to 64 B and measures below the
    /// f32 kernel's bandwidth (1337 vs 1473 GB/s); paired it reads 1457 and
    /// the f16 class comes out ahead. head_dim is pinned to 64.
    pub mamba2_scan_step_batch_f16: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 446: widen an f16 SSM state region to f32 - `(src, dst, n, stream)`.
    /// The prefix-cache checkpoint pool, its staging blobs and the radix
    /// accounting all key off an f32 `[state | win]` layout, which is the
    /// correctness-critical restore path; the f16 class converts at the arena
    /// boundary rather than re-laying it out. Exact.
    pub ssm_state_widen: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 447: narrow an f32 checkpoint region back to f16. Lossless in
    /// practice because it only ever sees values that originated as f16, so
    /// widen->narrow round-trips bit-for-bit.
    pub ssm_state_narrow: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 448 (QKC pair): `causal_conv1d_silu_qkv_vl` twin
    /// whose q/k outputs are COMPACT bf16 `[rows, n_k_heads, s]` planes
    /// (one bf16 round of the same f32 - the consumer used to round them
    /// itself, so the pipeline stays bit-identical). v stays f32 expanded.
    /// Must be paired with `gated_delta_chunked_rs_vl_qkc` by the caller.
    pub causal_conv1d_silu_qkv_vl_qkc: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 449 (QKC pair): `gated_delta_chunked_rs_vl` reading the compact
    /// bf16 q/k planes; extra `n_k_heads` u32 before `head_dim`. Fails
    /// NotSupported when mispaired (the stage1-rs route must be live).
    pub gated_delta_chunked_rs_vl_qkc: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 450: single-plane relu^2 expert up in the dec2 class (warp per
    /// output row, `rows_pb` rows per CTA). The decode-band shape for
    /// nemotron_h_moe - the sorted tile below it pads 32-row blocks that hold
    /// one real row at batch widths, and the token-batched dp4a original
    /// spends a whole CTA per output element. Down reuses `q8_0_moe_dn_dec2`.
    /// REORDER class vs `q8_0_moe_up_relu2` (per-lane partials, not
    /// per-thread), which is why it is its own slot.
    pub q8_0_moe_up_relu2_dec2: Option<Q8MoeUpRelu2Dec2Fn>,
    /// slot 451: `quantize_q8` with relu(x)^2 folded in front of the per-32
    /// amax. Lets a squared-relu dense FFN (nemotron's shared expert) put its
    /// up plane on the plain q8 GEMM ladder instead of an expert kernel, and
    /// still hand the down plane a correctly quantized activation.
    /// Bit-identical to relu^2-into-f32 followed by `quantize_q8`.
    pub quantize_q8_relu2: Option<QuantizeQ8Fn>,
    /// slot 452 (lm_head repack rung): `nvf4_gemv_batch` reading
    /// the TILE-MAJOR plane layout - `[row_tile 128][k_stage 128][row]`,
    /// weights and scale records each contiguous per (tile, stage) block,
    /// out padded to 128 rows and zero-filled, `in_dim % 128 == 0`.
    /// Bit-exact vs slot 414 on the same logical plane.
    pub nvf4_gemv_batch_tm: Option<Nvf4GemvBatchFn>,
    /// slot 453: `nvf4_gemm_mr`'s tile-major twin - bit-exact vs slot 419.
    pub nvf4_gemm_mr_tm: Option<Nvf4GemvBatchFn>,
    /// slot 454: the tensor-core head class over a tile-major plane (the
    /// persistent tcp arm's REPK instantiation; each stage cp.asyncs one
    /// sequential 10.25 KB block instead of 128 rows at 1344 B stride -
    /// measured 225 -> 205 us b32 / 180 us b8). Bit-exact vs slot 422's tcp
    /// arm on the same logical plane; same numeric class.
    pub nvf4_gemm_tc_tm: Option<Nvf4GemvBatchFn>,
    /// slot 455 (fragment rung): `nvf4_gemv_batch` over the
    /// FRAGMENT layout - the tile-major blocks additionally permuted to
    /// `[w][k16][g][u32 of a0..a3 mma-fragment bytes per lane]` (scales
    /// stay tile-major). One CTA per 16-row group, each warp a (g, g+8)
    /// row pair sharing every weight u64 and x float4. Bit-exact per row
    /// vs slot 414.
    pub nvf4_gemv_batch_tf: Option<Nvf4GemvBatchFn>,
    /// slot 456: `nvf4_gemm_mr`'s fragment-layout twin - bit-exact vs 419.
    pub nvf4_gemm_mr_tf: Option<Nvf4GemvBatchFn>,
    /// slot 457: the tensor-core head over a fragment plane - the tcv arm
    /// (bf16-table decode + B-once ldmatrix tile, 2 CTA/SM) reading one
    /// conflict-free LDS.32 per fragment group with flat 8 KB stages.
    /// Probe: 167.0 -> 159.2 us b32 / 144.2 b8 (marlin parity on the
    /// kernel). Bit-exact vs slot 422's class on the same logical plane.
    pub nvf4_gemm_tc_tf: Option<Nvf4GemvBatchFn>,
    /// slot 458: Q16xKv128 tensor-core decode attention for the muse
    /// hd128/G16 geometry. At G=16 the sixteen q-heads sharing a kv-head are
    /// an M=16 MMA dimension, so decode attention is two m16n8k16 GEMMs
    /// instead of a gemv with 16-fold redundant KV traffic plus a separate
    /// full-die combine. FINAL output with the sink folded in - the caller
    /// must not run a combine. 5.35x the shipped vec8 splits=2 + combine at
    /// B=32/ctx256 and ahead at every rung including B=1, so no row gate.
    /// Params = `attn_decode_fused_gqa16` minus `pos_max`: this arm chunks
    /// the KV walk (KVT=128), so shared memory is constant in context and it
    /// carries no pos_max ceiling. rc -2 on a non-muse shape or cc < 8.
    pub attn_decode_fmha16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 459: DFlash2's grouped dynamic convolution - the depthwise
    /// token-axis conv that wraps each drafter sublayer. Coefficients are a
    /// per-channel static `base` plus a per-token, per-GROUP `delta` that a
    /// projection GEMM predicts from the sublayer input; `side` selects the
    /// before/after half of both, since one projection feeds both wraps.
    ///
    /// `(h, out, base, delta, side, embd, taps, num_groups, group_size,
    /// rows, r, stream)`. `rows` is the RUNTIME block length (k+1), not the
    /// trained `block_size`: the tap mask is `row % rows`, which is what
    /// stops a tap reaching from one slot's block into another's. `out` must
    /// not alias `h` (it reads row-1 while writing row). rc -2 when embd or
    /// group_size is not a multiple of 4, or the groups do not tile embd.
    pub dflash_conv: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 460: unpack `topk_rows`' interleaved (id, logit-bits) pairs into
    /// the flat u32 id plane `kquant_gather` consumes, appending each block's
    /// anchor token at the tail so one gather serves candidates and anchors.
    /// `(topk, toks, ids, k, rows, r, vocab, stream)`.
    pub dflash_cand_ids: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 461: DFlash2's candidate-selector walk. Greedy forward pass (not
    /// Viterbi) over `edge[p][c] = unary[c] + sum_r pred[p][r]*hidden[r]*succ[c][r]`,
    /// one CTA per block, carrying the chosen index forward - so only one row
    /// of the KxK matrix is ever materialised.
    ///
    /// `(topk, pred, succ, hs, out, scale, cap, rank, k, rows, r, stream)`.
    /// `scale`/`cap` are the DRAFTER's own logit epilogue and are applied to
    /// the unary term here: it is added to a bilinear score, so the monotone
    /// argument that lets greedy per-row drafting skip the epilogue does not
    /// hold. rc -2 when k > 64 or rank is not a multiple of 32.
    pub dflash_select: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            f32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 462: spec-verify twin of `gated_delta_recurrent_v2` - same math
    /// and identical `out[]` values, but no per-token snapshots and no final
    /// state writeback: the live state stays at ROUND-START so the commit
    /// can recompute forward over just the accepted prefix (slot 463).
    ///
    /// `(q, k, v, g, beta, slots, states, out, batch, n_tokens, n_heads,
    /// head_dim, stream)` - `states` is read-only here.
    pub gated_delta_verify_hold: Option<GatedDeltaVerifyHoldFn>,
    /// slot 463: commit-time recompute - re-runs the recurrence from the
    /// round-start state over each row's accepted prefix (`committed[b]`,
    /// device-staged, capture-safe) on the stashed split/gate planes, then
    /// writes the state back once. Bit-exact vs the per-token snapshot the
    /// old `state_restore_slots` path picked (same fixed f32 op order on
    /// the same inputs). `committed[b] == 0` leaves the state untouched.
    ///
    /// `(k, v, g, beta, slots, committed, states, batch, n_tokens, n_heads,
    /// head_dim, stream)`.
    pub gated_delta_commit_walk: Option<GatedDeltaCommitWalkFn>,
    /// slot 464: dflash async round - copy the block-draft picks from the
    /// draft graph's row-major `d_out` (`[n, rows]`, pick j of block b at
    /// `b*rows + 1 + j`) into the MTP chain's i-major `d_draft` layout
    /// (`d_draft[i*n + b]`), device-side. Kills the per-round dtoh sync on
    /// the dflash draft->verify boundary (the armed-chain verify assembles
    /// tokens from `d_draft`; the host readback happens post-verify).
    ///
    /// `(out, draft, n, rows, k_use, stream)`.
    pub dflash_chain_picks: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 469: dflash conditioning fold (rung C) - the append
    /// that norms for the drafter ring. Per written row (`rows_w`, the
    /// flattened cut windows): k-norm (rmsnorm math verbatim, thread width
    /// elected from `norm_batch` exactly like the rmsnorm launcher, so the
    /// reduction grouping matches) + NEOX yarn rope + paged f16 K/V store.
    /// Pool bytes bit-identical to the norm -> rope -> 2×cuts kv_append
    /// chain it replaces (one launch per drafter layer instead of
    /// `2 + 2·cuts`).
    ///
    /// `(fk, fv, kw, pool_k, pool_v, rows_w, positions, slots,
    /// block_tables, blocks_per_slot, n_kv, head_dim, eps, theta_scale,
    /// freq_scale, corr_low, corr_high, ext_factor, mscale, nw,
    /// norm_batch, stream)`.
    pub dflash_cond_append: Option<DflashCondAppendFn>,
    /// slot 470: DFlash2 SAMPLED selector walk (rung G) - the
    /// greedy walk's twin with per-block `invt` (1/T, 0 = argmax) and a u32
    /// seed; writes the chosen token per row AND the row's K-way draft
    /// distribution `q16[row*k + c]` (one-hot on greedy blocks). The K
    /// candidates are the `dflash_cand_ids` plane, so q lives on K floats
    /// per row - the rejection-sampling resolve below reads both.
    ///
    /// `(topk, pred, succ, hs, invt, seeds, out, q16, scale, cap, rank, k,
    /// rows, r, stream)`.
    pub dflash_select_rs: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            f32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 471: canonical rejection-sampling verify resolve over the K
    /// draft candidates, TRUNCATION-aware (rung G). Rows planned mode 7
    /// (`PdSampleRow {inv_t, u1, 7, u2 bits}` + the mode-5 trunc plane):
    /// head + nucleus exactly as mode 5, accept the draft at row j+1 with
    /// probability min(1, p/q), residual max(p-q, 0) on reject; writes the
    /// resolved token into the sampled-ids plane so the accept-while-match
    /// walk consumes the round unchanged. Other modes untouched.
    ///
    /// `(logits, params, trunc, meta, toks, cand, q16, out, rows, n_blocks,
    /// k1, drows, k, n, stream)`.
    pub dflash_rs_resolve: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 472: BM=8 skinny up over the TILED expert-plane layout.
    /// Same argument contract as `nvf4_moe_up_relu2_bs` with
    /// BM=8 strides (`sorted_row` is `[nb*8]`, fq/fs rows `nb*8`); blocks
    /// come from `moe_align_bm(bm=8)`. Bit-exact vs the bs pair on identical
    /// routing (same kt/k64 accumulate order).
    pub nvf4_moe_up_relu2_st: Option<Nvf4MoeUpRelu2BsFn>,
    /// Slot 473: BM=8 skinny down over the tiled layout (bs down contract at
    /// BM=8 strides).
    pub nvf4_moe_down_st: Option<Nvf4MoeDownBsFn>,
    /// Slot 474: BM=32 wide up over the tiled layout - the prefill twin of
    /// `nvf4_moe_up_relu2_bs`, same contract verbatim.
    pub nvf4_moe_up_relu2_stw: Option<Nvf4MoeUpRelu2BsFn>,
    /// Slot 475: BM=32 wide down over the tiled layout.
    pub nvf4_moe_down_stw: Option<Nvf4MoeDownBsFn>,
    /// Slot 476: r=1 mt-class up over the tiled layout (16-row-group CTAs;
    /// same numeric class and argument contract as `nvf4_moe_up_relu2_mt`,
    /// different grouping - gates are rel-to-rms + determinism, the mt rule).
    pub nvf4_moe_up_relu2_mtt: Option<Nvf4MoeUpRelu2MtFn>,
    /// Slot 477: r=1 mt-class down over the tiled layout.
    pub nvf4_moe_down_part_tt: Option<Nvf4MoeDownPartFn>,
    /// Capability marker: present iff the kquant family serves Q4_0 (GGUF raw
    /// id 2) - the QAT lineage's native format. The dtype rides the EXISTING
    /// kquant entry points, so their slot presence cannot answer; this one
    /// can. Pure append at the tail (slot 478).
    pub kquant_q40: Option<unsafe extern "C" fn() -> i32>,
    /// Slot 479: KV tier extent GATHER (kv-offload) - rearranges
    /// scattered paged-pool blocks into one page-first contiguous extent in
    /// device staging, so the PCIe leg is a single >=2 MiB DMA instead of
    /// per-page fragments (R1: 8 KiB fragments run at 5% of the bus). Slot
    /// presence is the engine's tier-transfer capability probe.
    pub kv_gather_blocks: Option<KvXferBlocksFn>,
    /// Slot 480: the restore-direction SCATTER twin (staging extent back
    /// into pool blocks).
    pub kv_scatter_blocks: Option<KvXferBlocksFn>,
    /// Slot 481: b=1 GEMV over the tile-linear (lin) boxes - the kernel that
    /// lets a plane class serve every width from one resident format, so the
    /// Q8_0 originals beside it can be reclaimed (non-KV-overhead R2.2).
    /// `part` needs nz*out_dim floats and may alias `y` when `ticket` is
    /// null (which pins nz=1); `ticket` is 2*ceil(out_dim/128) u32 zeroed
    /// once at allocation and owned by launches of one shape (its wrap value
    /// is that shape's elected nz).
    /// (wlin, x, part, y, ticket, in_dim, out_dim, stream)
    pub f8lin_gemv: Option<F8LinGemvFn>,
    /// Slot 482: granite's f32/Q8 residual fusion - `scale_add` +
    /// `rmsnorm_batch` + `quantize_q8_sums` in one launch, carrying the
    /// `residual_multiplier` that kept granite off both existing fused norms
    /// (neither has room for a scale). `proj` may be null for an entry norm
    /// that has no residual to fold. `n % 32 == 0`. Bit-exact against the
    /// three it replaces: the double-float sumsq is width-invariant, so the
    /// norm matches at any thread count, and the quantize half is a max
    /// reduce plus integer sums. Slot presence is the capability probe.
    pub add_rmsnorm_q8_xn: Option<AddRmsnormQ8XnFn>,
    /// Slot 492: v2 ring twin of `q8_0_moe_gate_up_mma_geglu` (S-stage
    /// cp.async ring + live-quarter skip).
    /// Bitwise on live outputs; `bm` must be 32 (NotSupported otherwise).
    pub q8_0_moe_gate_up_mma2_geglu: Option<Q8MoeGateUpMmaFn>,
    /// Slot 493: v2 ring twin of `q8_0_moe_down_mma`. `bm` must be 32 and
    /// ff % 64 == 0 (even n_blocks for the 4B async scale copies).
    pub q8_0_moe_down_mma2: Option<Q8MoeDownMmaFn>,
    /// Slot 485: write-out slot combine (`residual = sum(part)`, no read) -
    /// bitwise the memset_zeros + `moe_slot_combine` chain it replaces.
    pub moe_slot_combine_init: Option<MoeSlotCombineFn>,
    /// Slot 486: K-split decode router matvec. `scratch` holds 8 * batch *
    /// out_dim f32 partials (caller-owned; never allocated in the call -
    /// the decode graph bakes the launch). Deterministic ascending-split
    /// fold; new summation order vs `matvec_f32_batch` (token gates
    /// arbitrate). `(w, x, scratch, out, in_dim, out_dim, batch, stream)`
    pub matvec_f32_ks: Option<MatvecF32KsFn>,
    /// Slot 487: head+router+topk single-launch fusion - the head,
    /// the router GEMV (tile-matvec walk, bit-identical logits) and the
    /// scaled top-k in one kernel; rn never touches gmem.
    pub moe_head_router: Option<MoeHeadRouterFn>,
    /// Slot 488: v5 gate_up - the small-CTA geometry port (BM=16 token view
    /// over the bm32 CSR, 64-row both-mat slices, 128 threads). Bitwise
    /// the v2 pair on live outputs; bm must be 32.
    pub q8_0_moe_gate_up_mma3_geglu: Option<Q8MoeGateUpMmaFn>,
    /// Slot 489: bm128->bm32 pair map for the prefill dn hybrid.
    pub moe_pair_map: Option<MoePairMapFn>,
    /// Slot 490: q8 GEGLU remap quantize - f8s-gu f32 output into the bm32
    /// fq/fs rows the v2 down reads.
    pub quantize_q8_geglu_remap: Option<QuantQ8GegluRemapFn>,
    /// Slot 491: tail+combine fold - the slot-combine's ascending-k sum at
    /// the tail's dn reads; bitwise the combine_init -> moe_tail chain.
    pub moe_tail_combine: Option<MoeTailCombineFn>,
    /// slot 492: merged q|k|v NVFP4 GEMV. One grid over up to three checkpoint
    /// planes that share the same activation vector - the fix for small
    /// `out_dim` planes (granite k/v at 1024) that cannot fill the die on
    /// their own. `(segs, x, in_dim, n_segs, stream)`.
    pub nvf4_gemv_multi: Option<Nvf4GemvMultiFn>,
    /// Fused residual-add + RMSNorm with a residual MULTIPLIER folded into
    /// the add - granite's `residual_multiplier`. Bit-identical to
    /// `scale_add` + `rmsnorm_batch`; saves one launch per norm.
    pub add_rmsnorm_scaled_batch: Option<AddRmsnormScaledFn>,
    /// hibatch lane M1: hb head+router+topk -
    /// 8-token blocks, bf16 smem normed rows, router plane read once per 8
    /// tokens. Precision-class vs the chain (lane gates arbitrate). Same
    /// signature as `moe_head_router`.
    pub moe_head_router_hb: Option<MoeHeadRouterFn>,
    /// P1-2 (hibatch path 1): head twin emitting per-128 activation scale
    /// groups (qs at n/128 stride). Same signature as `moe_head`.
    pub moe_head_xg: Option<MoeHeadFn>,
    /// P1-2: mma2 ILV gate_up consumer for per-128 activation scales
    /// (reassociated group fold). Same signature as the mma2 GEGLU.
    pub q8_0_moe_gate_up_mma2g_geglu: Option<Q8MoeGateUpMmaFn>,
    /// P1-1: down twin storing bf16 partials (same signature as down_mma2).
    pub q8_0_moe_down_mma2_pbf16: Option<Q8MoeDownMmaFn>,
    /// P1-1: tail+combine over bf16 partials (f32 sums, same fold order).
    pub moe_tail_combine_bf16: Option<MoeTailCombineFn>,
    /// B3-1: cooperative router stage - tile-matvec dots + topk in one
    /// die-filling kernel (grid.sync); per-logit math verbatim.
    pub moe_router_stage: Option<MoeRouterStageFn>,
    /// dn64: gu GEGLU quantize with per-64 Y-scale groups (fs at ff/64
    /// stride). Same signature as the mma2g GEGLU.
    pub q8_0_moe_gate_up_mma2g_y64_geglu: Option<Q8MoeGateUpMmaFn>,
    /// dn64: down consuming per-64 fs (pair-grouped fold) + pbf16 flag.
    pub q8_0_moe_down_mma2_fs64: Option<Q8MoeDownMmaFs64Fn>,
    /// v3t: TMA-staged v2 ring gate_up - bitwise to v2,
    /// sm_90+ only (NULL below). `Q8MoeGateUpMmaFn` + n_expert before
    /// max_blocks.
    pub q8_0_moe_gate_up_mma2t_geglu: Option<Q8MoeGateUpMma2tFn>,
    /// v3t down twin: `Q8MoeDownMmaFn` + n_expert before max_blocks.
    pub q8_0_moe_down_mma2t: Option<Q8MoeDownMma2tFn>,
    /// g2 (slot 504): token-major gate_up at bm=16, fq/fs at bm32 rows via
    /// the pair map - bitwise to v2, decode widths only.
    pub q8_0_moe_gate_up_g2_geglu: Option<Q8MoeGateUpG2Fn>,
    /// dual-output align (slot 505): bm32 CSR + bm16 CSR + pair map, one
    /// launch (g2 lane).
    pub moe_align_dual: Option<MoeAlignDualFn>,
    /// qwen4_exp (Qwen3.8-Flash-Next) grouped RMSNorm, Gemma (1+w) FMA affine
    /// (slot 506) - 4 hyper-connection streams normalized independently under
    /// one full-width weight; no existing rmsnorm shape fits it.
    pub q4x_group_norm_1p: Option<Q4xGroupNorm1pFn>,
    /// hyper-connection mix reduce (slot 507).
    pub q4x_hc_mix: Option<Q4xHcMixFn>,
    /// hyper-connection combine (slot 508).
    pub q4x_hc_combine: Option<Q4xHcCombineFn>,
    /// in-place silu after a scalar scale (slot 509).
    pub q4x_scale_silu: Option<Q4xScaleSiluFn>,
    /// PLE n-gram per-stream gate (slot 510).
    pub q4x_ple_gate: Option<Q4xPleGateFn>,
    /// dilated causal conv1d + silu over a sequence (slot 511).
    pub q4x_conv_dil: Option<Q4xConvDilFn>,
    /// one-token dilated conv off a carried window (slot 512).
    pub q4x_conv_dil_step: Option<Q4xConvDilStepFn>,
    /// GDN gated norm, plain w + SIGMOID gate (slot 513) - the pack's
    /// `gated_rmsnorm` is the qwen3.5 shape and gates with silu.
    pub q4x_gdn_gated_norm: Option<Q4xGdnGatedNormFn>,
    /// GDN conv split with repeat-interleave key-head widening (slot 514).
    pub q4x_gdn_split_widen: Option<Q4xGdnSplitWidenFn>,
    /// shared-expert scalar-gate fold (slot 515).
    pub q4x_add_gated_row: Option<Q4xAddGatedRowFn>,
    /// NVFP4 MoE gate+up GEMV with a fused swiglu (slot 516) - this family's
    /// experts carry both planes; the nemotron consumers are relu2-only.
    pub q4x_moe_gu_swiglu: Option<Q4xMoeGuSwigluFn>,
    /// hyper-connection combine fused with the following grouped (1+w) norm
    /// (slot 517) - one launch and one pass over the 4-stream state.
    pub q4x_combine_norm: Option<Q4xCombineNormFn>,
    /// granite fused wqkv (f8row class): one mma over the q|k|v-concat plane
    /// into K-split partials, then combine + NORM-rope + paged K/V append in
    /// one kernel. (data, w_rowscale, xq, x_rowscale, part, q_out, k_pool,
    /// v_pool, positions, slots, block_tables, blocks_per_slot, in_dim,
    /// n_heads, n_kv, head_dim, 6x yarn, batch, kv_dtype, stream)
    pub f8row_gemm_mma_qkv_norm_paged: Option<F8RowQkvRopeNormPagedFn>,
    /// pf-side rope-only twin: combine+NORM-rope+paged-append over an
    /// already-computed fused-qkv plane (nz=1 partials layout, batch uncapped).
    pub f8row_qkv_rope_norm_from_y_paged: Option<F8RowQkvRopeFromYFn>,
    /// two-segment decode GEMM (gate|up as one grid over two f8row planes of
    /// the same shape): (d0, w0, d1, w1, xq, xrs, y0, y1, in_dim,
    /// out_dim, batch, stream). Returns 100 when it declines the shape.
    pub f8row_gemm2: Option<F8RowGemm2Fn>,
    /// prefill-width swiglu + e4m3-row quant (gate, up, q, rscale, n_ff,
    /// batch, stream) -- gate is left unmodified; bit-identical to
    /// `swiglu` then `quantize_e4m3_row`.
    pub swiglu_quant_e4m3_row: Option<SwigluQuantE4m3RowFn>,
    /// norm -> e4m3-row quant fusion: (x, w, xn, q, rscale, n, eps, batch, stream); 100 = declined
    pub rmsnorm_quant_e4m3_row: Option<RmsnormQuantE4m3RowFn>,
    /// (x, proj, w, xn, q, rscale, n, eps, pscale, batch, stream); 100 = declined
    pub add_rmsnorm_scaled_quant_e4m3_row: Option<AddRmsnormScaledQuantE4m3RowFn>,
    /// Slot 523 (granite NVFP4 fused qkv): the f4c split GEMM
    /// leaving RAW K-split partials in `part` ([sk][batch][out] f32) -- no
    /// fold, no epilogue; the consumer folds. (data, scale, xq, xs, part,
    /// in_dim, out_dim, batch, sk >= 2, stream). in_dim % 256 == 0.
    pub nvf4_gemm_f4c_raw: Option<Nvf4GemmF4cRawFn>,
    /// Slot 524: fold `nz` raw partial planes (fixed ascending order, then
    /// `part_scale`) + NORM-rope + paged K/V append -- the partials twin of
    /// `f8row_qkv_rope_norm_from_y_paged` (nz=1, scale 1.0 is that kernel).
    /// (part, nz, part_scale, q_out, k_pool, v_pool, positions, slots,
    /// block_tables, bps, n_heads, n_kv, head_dim, 6x yarn, batch, kv_dtype,
    /// stream)
    pub qkv_rope_norm_from_parts_paged: Option<QkvRopeFromPartsFn>,
    /// Slot 525: swiglu over a merged [rows, 2*ff] gate|up plane
    /// straight into the nvf4 down-input staging. (fused, q, scale, ff,
    /// n_rows, stream). ff % 32 == 0.
    pub swiglu_fused_nvf4: Option<SwigluFusedNvf4Fn>,
    /// Slot 526: decode narrow-tile W4A4 GEMM (BN=32, 2 CTA/SM),
    /// batch<=32. Bit-exact to `nvf4_gemm_f4c` at the same shape. (data, scale,
    /// bias, xq, xs, part, y, scale2, in, out, batch, sk, stream).
    pub nvf4_gemm_f4cn: Option<Nvf4GemmF4cnFn>,
    /// Slot 527: f4cn writing RAW split-K partials, no reduce --
    /// the reduce-fold twin of `nvf4_gemm_f4cn`. (data, scale, bias, xq, xs,
    /// part, scale2, in, out, batch, sk >= 2, stream).
    pub nvf4_gemm_f4cn_raw: Option<Nvf4GemmF4cnRawFn>,
    /// Slot 528: add_rmsnorm_scaled consuming `nz` raw partial
    /// planes (folded with scale2) as the residual, bit-identical to
    /// reduce-then-scaled. (x, part, w, out, bias, n, eps, batch, pscale,
    /// scale2, nz, stream).
    pub add_rmsnorm_scaled_from_parts: Option<AddRmsnormScaledFromPartsFn>,
    /// Slot 529 (nvf4 decode fold-2): residual fold of `nz` raw
    /// split-K partials + rmsnorm + nvf4 quant in one launch. `acc_sel` 0 =
    /// the add_rmsnorm family (f32 accumulate, f32 divide), 1 = the
    /// rmsnorm_batch family (pd_norm_acc_mode(), double divide); `out` may be
    /// null. (x, part, w, out, bias, q, scale, n, eps, batch, pscale, scale2,
    /// nz, acc_sel, stream).
    pub add_rmsnorm_quant_nvf4_from_parts: Option<AddRmsnormQuantNvf4FromPartsFn>,
    /// Slot 530: gate|up raw partials fold + swiglu + nvf4 quant
    /// of the down input. (part, bias, q, scale, ff, n_rows, scale2, nz, stream).
    pub swiglu_quant_nvf4_from_parts: Option<SwigluQuantNvf4FromPartsFn>,
    /// Slot 531: the f4cn decode tile with a DEEP cp.async ring
    /// (`st` = 3 or 4 chunks in flight, 1 CTA/SM) for the small-out, short-K
    /// decode shapes where the 2-stage ring is latency-serialized (qkv 48
    /// tiles: 17.9 -> 12.3 us). (data, scale, bias, xq, xs, part, y, scale2,
    /// in, out, batch, sk, st, rt, stream); sk == 1 writes y unsplit; rt 64|128.
    pub nvf4_gemm_f4cd: Option<Nvf4GemmF4cdFn>,
    /// Slot 532: raw-partials twin (sk >= 1 slices, no reduce, no scale2).
    pub nvf4_gemm_f4cd_raw: Option<Nvf4GemmF4cdRawFn>,
    /// Slot 533: f4t with the swiglu + nvf4-quant epilogue over an
    /// INTERLEAVED gate|up plane (`Nvf4Plane::gu_pairs`): (data, scale, xq, xs,
    /// q, qs, scale2, in, out = 2*ff, batch, stream). No f32 landing.
    pub nvf4_gemm_f4t_swq: Option<Nvf4GemmF4tSwqFn>,
    /// Slot 534: pd_swiglu_fused over an interleaved [rows, 2ff] landing.
    pub swiglu_fused_il: Option<SwigluFusedFn>,
    /// Slot 535: pd_swiglu_fused_nvf4 over an interleaved landing.
    pub swiglu_fused_nvf4_il: Option<SwigluFusedNvf4Fn>,
    /// Slot 536: pd_swiglu_quant_nvf4_from_parts over interleaved partials.
    pub swiglu_quant_nvf4_from_parts_il: Option<SwigluQuantNvf4FromPartsFn>,
    /// 518: narrow-K bf16 GEMV - one warp per output row, 8 rows per block.
    /// Elected by SHAPE for planes far below the stock kernel's 2048-wide
    /// per-block walk; its own slot so no other lane's reduction order moves.
    pub bf16_gemv_nk_f32: Option<Bf16GemvNkF32Fn>,
    /// 519: batch-1 split-K f32 matvec with a deterministic combine and
    /// caller-owned scratch. For skinny-out decode planes.
    pub matvec_f32_sk: Option<MatvecF32SkFn>,
    /// 520: bf16 GEMV with a fused `silu(v * inv)` epilogue over the first
    /// `silu_rows` output rows.
    pub bf16_gemv_silu_f32: Option<Bf16GemvSiluF32Fn>,
    /// 522: multi-row narrow-K GEMV - the batch > 1 arm of slot 518.
    pub bf16_gemv_nk_mr_f32: Option<Bf16GemvNkMrF32Fn>,
    /// 521: per-slot dilated conv1d+silu window step (PLE), batched over rows.
    /// The GDN causal twin already existed as `conv_step_slots` above.
    pub q4x_conv_dil_step_slots: Option<Q4xConvDilStepSlotsFn>,
    /// 529: one launch over a plane folding two projections, segmented store.
    pub bf16_seg2_gemm_mma: Option<Bf16Seg2GemmMmaFn>,
    /// 530: load-time row permute of the hc up plane so the hc mean lands in
    /// one thread's registers in the fused epilogue.
    pub bf16_hcmix_permute: Option<Bf16HcmixPermuteFn>,
    /// 531: up-GEMM with the hyper-connection mix tail in its epilogue.
    pub bf16_hcmix_gemm: Option<Bf16HcmixGemmFn>,
    /// 532: PLE n-gram row gather off the device-resident 51.2 GB fp8 table.
    pub q4x_ple_gather: Option<Q4xPleGatherFn>,
    /// 533: per-slot dilated conv step over a position-indexed ring window,
    /// window advance fused in.
    pub q4x_conv_dil_step_ring: Option<Q4xConvDilStepRingFn>,
    /// 534: `n_runs` independent sequences through the gated-delta recurrence
    /// in one launch, each against its own slot's carried state.
    pub gated_delta_recurrent_runs: Option<GatedDeltaRecurrentRunsFn>,
    /// 535: co-residency gate for the f16 tensor-core lane - 0 forbids the
    /// cross-CTA K-split so the lane is safe beside a forked side stream.
    pub f16_ksplit_set: Option<F16KsplitSetFn>,
    /// 536: `attn_decode_batch` with the parallel-score walk (every thread
    /// works the dot product instead of `n_t` of them).
    pub attn_decode_batch_ps: Option<AttnDecodeBatchFn>,
    /// 537: FMHA-style decode attention. Every warp walks its own key stream
    /// with (m, l, acc) in registers, so there is no per-tile barrier and
    /// shared holds only the final cross-warp merge. head_dim 128/256 only.
    /// Its own numeric class - not bit-exact against the tile walk.
    pub attn_decode_fmha: Option<AttnDecodeBatchFn>,
    /// slot 539: strided-logits twin of moe_topk_batch - same kernels, same
    /// selection, the row stride is a parameter so a [n, n_expert+1] fused
    /// router plane can feed it without a repack.
    pub moe_topk_batch_s: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 540: strided-gate twin of q4x_add_gated_row (gate at s[r*rs]).
    pub q4x_add_gated_row_s: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 541: pre-normed runs walk - the per-token q/k L2 trees hoisted to
    /// a parallel companion kernel (bit-identical scalars), `rn` caller-owned.
    pub gated_delta_recurrent_runs_pn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 542: EXPERIMENT cuBLASLt gemm (datapath-ceiling probe; stub =
    /// NotSupported in shipped packs).
    pub exp_lt_gemm: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 543: low-M cluster GEMM (pr4266-class decode kernel; f16 W twin
    /// x f16 X -> f32 Y, batch <= 8, cluster split-K, deterministic reduce).
    pub lowm_gemm: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 544: its load-time cluster warmup (the first cluster launch must
    /// run on a quiet context - bench/cluster_fork_probe law).
    pub lowm_warmup: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 545: SPLIT-KV fmha decode attention (grid.z KV slices + a
    /// fixed-order sink-seeded merge pass; `part` is caller-owned scratch of
    /// batch*n_heads*split*(head_dim+2) f32). Own numeric class, env-gated.
    pub attn_decode_fmha_sp: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 546: dual-plane swiglu GEMV - the n=1 shared-expert gate|up pair
    /// + swiglu in one launch (x reads amortised across both planes).
    pub bf16_gemv2_swiglu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 548: f32 -> bf16 convert (TGV activation staging).
    pub convert_f32_bf16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 562: HC up plane with the hyper-connection mix fused into the
    /// epilogue (w, x, xn, out, out16, in_dim, hidden, hc, stream).
    pub bf16_gemv_up_hcmix: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 563: GDN conv step with the q/k/v split+widen fused in.
    pub conv_step_slots_split: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 564: GDN recurrence with the gated norm fused into its epilogue.
    pub gated_delta_recurrent_slots_gn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 565: batched block-per-row bf16 gemv for narrow-out decode planes.
    pub bf16_gemv_mrow_f32: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 568: bf16 -> f32 cast.
    pub convert_bf16_f32: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 569: strided bf16 -> f32 (unpads a padded-N plane).
    pub convert_bf16_f32_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 570: swiglu with a bf16 mirror of the result.
    pub swiglu_mir: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 573: pad a bf16 plane's row count with zero rows.
    pub bf16_pad_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// slot 574: up plane in the gate epilogue's row order (d*hc+s), padded.
    pub bf16_hc_perm_pad: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 575: MoE expert-offload cache resolve - routed expert ids to
    /// VRAM slot ids with device-side LRU bookkeeping; writes the miss jobs.
    /// (idx, rows, n_slots, slot_of[n_expert], expert_in[S], last_use[S],
    /// tick, idx_slot[rows], jobs[2*rows], n_jobs, stats[2] (rows, misses
    /// accumulators), stream); rows <= n_slots.
    pub moe_cache_resolve: Option<MoeCacheResolveFn>,
    /// Slot 576: MoE expert-offload cache fill - copies the resolve's miss
    /// jobs from the host-mapped mirror into their slots over six streams
    /// (gate/up/down x data/scales). (jobs, n_jobs (device), max_jobs,
    /// src[6], dst[6], bytes[6] (host u64 arrays), stream).
    pub moe_cache_fill: Option<MoeCacheFillFn>,
    /// Slot 577: capability marker - present iff the k-quant repack, dequant
    /// and token-batched MoE pair serve the ggml i-quant family (IQ1_S/M,
    /// IQ2_XXS/XS/S, IQ3_XXS/S) and IQ4_NL (quant/iquant.cuh). The dtypes
    /// ride the existing entry points, so only this slot can say.
    pub kquant_iq: Option<unsafe extern "C" fn() -> i32>,
    /// 578: capability marker - the dense k-quant entry points (gemv, gather,
    /// the W4A8 gemv / nc / multi / glu, the dp4a and mma_ks GEMMs) serve
    /// the i-quant family + IQ4_NL (quant/iquant_dense.cuh). Without it a
    /// dense i-quant tensor is refused at load.
    pub kquant_iq_dense: Option<unsafe extern "C" fn() -> i32>,
    /// 579: the GDN conv split with the GGUF lane's TILED value-head order
    /// (key head `vh % hk` serves value head `vh` - what llama.cpp's
    /// converter writes); `q4x_gdn_split_widen` keeps the raw-safetensors
    /// interleave map. Same signature.
    pub q4x_gdn_split_widen_tiled: Option<Q4xGdnSplitWidenFn>,
    /// 580: expert-major prefill plan over the offload cache - marks the
    /// experts a launch routes and enumerates them into waves of `n_slots`.
    /// (idx, rows, n_expert, n_slots, n_waves, wave_of[n_expert],
    /// wave_ids[n_waves*n_slots], wave_cnt[n_waves], stream).
    pub moe_wave_plan: Option<MoeWavePlanFn>,
    /// 581: cache resolve over a device id list with a device count (one
    /// wave): (ids, n_ids, n_slots, slot_of, expert_in, last_use, tick, jobs,
    /// n_jobs, stats, stream). Same LRU as slot 575, writes no idx_slot.
    pub moe_cache_resolve_dev: Option<MoeCacheResolveDevFn>,
    /// 582: the wave's remapped routing + compaction: (idx, rows, n_active,
    /// wave_of, slot_of, wave, absent, idx_slot[rows], pairs[rows], n_pairs,
    /// rows_list, n_rows, stream) - out-of-wave pairs take `absent`; the two
    /// lists are the in-wave pair indices and the tokens holding one,
    /// device-counted, for the LIST pair kernels.
    pub moe_wave_mask: Option<MoeWaveMaskFn>,
    /// 583: `kquant_moe_gate_up` striding a device-counted pair list:
    /// the plain arguments + (pairs, n_pairs) before the stream.
    pub kquant_moe_gate_up_list: Option<KquantMoeGateUpListFn>,
    /// 584: `kquant_moe_down` striding a device-counted token list and
    /// ACCUMULATING into out: the plain arguments + (rows, n_rows).
    pub kquant_moe_down_list: Option<KquantMoeDownListFn>,
    /// 585: capability marker - `kquant_gemm_w4a8_pipe2` (and the v1 / pipe
    /// launchers, which forward to it) serve the i-quant family + Q2_K /
    /// Q3_K / IQ4_NL: the >64-row prefill tile for dense i-quant planes.
    /// Without it such a plane stays on the per-token dp4a walk.
    pub kquant_iq_tile: Option<unsafe extern "C" fn() -> i32>,
    /// 586: expert-GROUPED `kquant_moe_gate_up` over a
    /// `moe_align_bm(bm = group)` layout: (gate_data, gate_scales, up_data,
    /// up_scales, sorted_row, sorted_slot, block_expert, xq, xs, xsums, out,
    /// in_dim, ff, n_active, max_blocks, group, gdt, udt). One block per
    /// (expert group, out row), so the i-quant window unpack is paid once per
    /// group instead of once per routed row - the prefill class. Same output
    /// layout and the same numerics as slot 494.
    pub kquant_moe_gate_up_grp: Option<KquantMoeGateUpGrpFn>,
    /// 587: COLUMN-TILED routed down - slot 495's arguments plus `cols`
    /// (4, 8, 16) before the dtype. One block owns `cols` output columns and
    /// reuses each activation window across them; at prefill widths the grid
    /// is still full with `cols` times fewer blocks, and the dependent weight
    /// loads finally have something to overlap. Numerics are slot 495's.
    pub kquant_moe_down_cols: Option<KquantMoeDownColsFn>,
    /// 588: K-SPLIT Q8_0 GEMV/GEMM for NARROW-OUT planes - (data, scale,
    /// bias, x, y, partials, counters, in_dim, out_dim, batch, split), grid
    /// (out_dim, split, batch). A row-per-block GEMV stops filling the die
    /// long before the plane stops being big (the hyper-connection down plane
    /// is [10240, 320]: 320 blocks on 148 SMs, and the batched mt tile makes
    /// twenty). Deterministic ascending fold; counters self-reset so a
    /// captured graph replays identically.
    pub q8_0_gemv_sk: Option<Q80GemvSkFn>,
    /// Slot 589: `pd_nvf4_gemm_f4t4` - the f4t TMA ring at four 128-K stages in
    /// the same smem (GB10 2026-09-07). Same contract as slot 430; NULL wherever
    /// 430 is NULL.
    pub nvf4_gemm_f4t4: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// 590: expert-GROUPED routed down over one COLUMN CHUNK - (down_data,
    /// down_scales, sorted_row, sorted_slot, block_expert, topk_w, fq, fs,
    /// fsums, part, ff, embd, o0, ocols, n_active, max_blocks, group). The
    /// group's activation rows are staged once and each column's weight row
    /// unpacked once, so the unpack falls by the rows per group; a grouped
    /// block holds different tokens, so it writes one partial per (pair,
    /// column) and slot 591 does the fold.
    pub kquant_moe_down_grp: Option<KquantMoeDownGrpFn>,
    /// 591: fold a chunk of slot 590's partials into `out` in ASCENDING slot
    /// order - (part, out, embd, o0, ocols, n_active, rows).
    pub moe_part_fold_at: Option<MoePartFoldAtFn>,
    /// 592: REGISTER-TILED grouped gate+up - a BM x BN tile off a
    /// `moe_align_bm(16)` CSR with both operands staged per BK slice, so a
    /// thread owns whole dots and the activations are read once per column
    /// TILE instead of once per column. Pair-major output like slot 586's;
    /// `in_dim` must be a multiple of the kernel's BK (128). Its f32
    /// association is the tile's, not the pair kernel's.
    pub kquant_moe_gate_up_tile: Option<KquantMoeGateUpTileFn>,
    /// 593: the register-tiled down twin of 592, over one column chunk -
    /// (down_data, down_scales, sorted_row, sorted_slot, block_expert, topk_w,
    /// fq, fs, fsums, part, ff, embd, o0, ocols, n_active, max_blocks). Writes
    /// the partials slot 591 folds; `ff` must be a multiple of the tile's BK.
    pub kquant_moe_down_tile: Option<KquantMoeDownTileFn>,
    /// Slots 594/595: `pd_add_rmsnorm_quant_{e4m3,nvf4}_pf` - the prefill
    /// prenorm (the mmq kernel's exact norm phase) with the e4m3 / nvf4 quant
    /// epilogue in place of the mmq tiles (GB10 2026-09-08). xn nullable.
    pub add_rmsnorm_quant_e4m3_pf: Option<AddRmsnormQuantPfFn>,
    pub add_rmsnorm_quant_nvf4_pf: Option<AddRmsnormQuantPfFn>,
    /// 596: the single-sequence GDN walk, P-SPLIT and PRE-NORMED - slot 533's
    /// arguments plus caller-owned `rn` (n_tokens * n_heads * 2 floats, the
    /// buffer the runs_pn entry already sizes). P threads share a state
    /// column, so the walk stops being register-bound; the norms come from the
    /// companion pass, so its token loop carries no barrier.
    pub gated_delta_recurrent_pn: Option<GatedDeltaRecurrentPnFn>,
    /// Slot 597: `pd_nvf4_gemm_f4tn` - the f4t TMA tile at DECODE width: a
    /// 32-column batch tile with f4t's loader and fragment plan, 2 CTA/SM
    /// (GB10 2026-09-10). Slot 430's contract with batch <= 32; NULL wherever
    /// 430 is NULL.
    pub nvf4_gemm_f4tn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 598: `pd_q8_0_gemv_repacked_rows` - the batch-1 Q8_0 GEMV
    /// (`q8_0_gemv_repacked`) with a token axis, grid (out_dim, batch); each
    /// (row, token) block is the batch-1 block verbatim, so every token's
    /// output is the batch-1 call's bit for bit at one launch (row-exact spec
    /// verify). (data, scale, bias|NULL, x [batch, in], y [batch, out],
    /// in_dim, out_dim, batch, stream).
    pub q8_0_gemv_repacked_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 599: `pd_gated_delta_recurrent_runs_slots` - slot 564's decode GDN
    /// body (per-token state load/store, fused gated norm) walked over each
    /// run's rows, grid (n_heads, n_runs): every row lands where the decode
    /// tick lands on that token. `gn_w` NULL writes the plain recurrence output
    /// (the rollback replay's form). -1 = declined (non-f32 state, runtime-D
    /// geometry, generic pin, slot 564's kill switch) - keep the per-row calls.
    /// (q, k, v, g, beta, states, out, run_off, run_len, run_slot, gn_z|NULL,
    /// gn_w|NULL, gn_eps, n_runs, n_heads, head_dim, stream).
    pub gated_delta_recurrent_runs_slots: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 600: capability marker - the i-quant lanes (repack, dequant, the
    /// MoE pair/cols/grouped/tile/list kernels, dense) serve Q5_1 (GGUF raw id
    /// 7) and Q8_0 (id 8) as flat 32-weight blocks, the routed expert types
    /// UD-Q4_K_XL exports mix in. The dtypes ride existing entry points, so
    /// their slot presence cannot answer; this one can.
    pub kquant_flat32: Option<unsafe extern "C" fn() -> i32>,
    /// Slot 601: `pd_moe_q8_rows_unsort` - moe_align SORTED int8 activation
    /// rows (`[max_blocks][32][ff]` + per-32 scales, what the tensor-core
    /// gate/up's fused quantize writes) to the PAIR-major layout
    /// (`token * n_active + slot`) the expert-grouped down reads; PAD blocks
    /// (`block_expert`) and PAD rows skipped. (sq, ss, sorted_row,
    /// sorted_slot, block_expert, fq, fs, ff, n_active, max_blocks, stream).
    pub moe_q8_rows_unsort: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 602: `pd_q4x_combine_norm_q8mmq` - `q4x_combine_norm` that also
    /// emits the next hyper-connection down's mmq activations
    /// (`pd_quantize_q8_mmq`'s layout and math, laid in `group_rows`-row
    /// groups) from its norm pass. (h, block_out, inj, norm_w, xn, xn16|NULL,
    /// yq, rows, hc, hidden, eps, group_rows, stream).
    pub q4x_combine_norm_q8mmq: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 603: `pd_kquant_moe_down_mma_e` - the routed down on the tensor
    /// cores, expert-major, straight off the tensor-core gate/up's moe_align
    /// SORTED rows (bm = 32, no unsort); flat 32-weight downs. Writes the tiled
    /// down's per-(pair, column) partials for chunk [o0, o0 + ocols); emap is
    /// u32 [2 * n_expert] scratch. (down_data, down_scales, sorted_row,
    /// sorted_slot, block_expert, topk_w, sfq, sfs, emap, part, ff, embd, o0,
    /// ocols, n_active, n_expert, max_blocks, dtype, stream).
    pub kquant_moe_down_mma_e: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 604: `pd_gated_delta_recurrent_seg` - slot 596's single-sequence
    /// walk segment-tiled for head_dim 128 (8-lane segments of 2 state
    /// columns, 32 state floats a lane, 4 blocks an SM) behind a pre-pass of
    /// {exp(g), beta, q norm, k norm} a (token, head); `gp` is caller scratch
    /// of n_tokens * n_heads * 4 f32. (q, k, v, g, beta, state, out, n_tokens,
    /// n_heads, head_dim, gp, stream).
    pub gated_delta_recurrent_seg: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 605: `pd_q8_0_gemm_mmq_pipe_hcmix` - the Q8_0 pipe tile over a
    /// [in -> 4 * hidden] hyper-connection up plane with the gated mix folded
    /// into its epilogue: out[rows][hidden] = (1/4) sum_s sigmoid(gate[s,d]) *
    /// xn[s,d], byte-identical to pipe + q4x_hc_mix. (data, scale, yq, xn, out,
    /// in_dim, hidden, batch, stream).
    pub q8_0_gemm_mmq_pipe_hcmix: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 606: `pd_q4x_combine_norm_q8mmq_ns` - slot 602 without the stored
    /// normalized state: h, the next hc down's mmq rows and the per-(row,
    /// stream) 1/rms ([rows][hc]). (h, block_out, inj, norm_w, nscale, yq,
    /// rows, hc, hidden, eps, group_rows, stream).
    pub q4x_combine_norm_q8mmq_ns: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 607: `pd_q4x_hc_inject_rn` - the hc inject matvec over the
    /// normalized state rebuilt from h and aux = [norm_w | 1/rms],
    /// byte-identical to matvec_f32_batch over the stored state. (w, h, aux,
    /// out, hidden, hc, out_dim, batch, stream).
    pub q4x_hc_inject_rn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 608: `pd_q8_0_gemm_mmq_pipe_hcmix_rn` - slot 605 over the
    /// normalized state rebuilt from h and aux = [norm_w | 1/rms],
    /// byte-identical to slot 605 over the stored state. (data, scale, yq, h,
    /// aux, out, in_dim, hidden, batch, stream).
    pub q8_0_gemm_mmq_pipe_hcmix_rn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 609: `pd_q4x_combine_norm_q8mmq_nsi` - slot 606 that also folds
    /// the next mix's inject ([4][hc * hidden] f32) from its norm pass:
    /// (row, stream) partials into ip [rows][hc][hc], summed over streams into
    /// inj_out [rows][hc] (inj may alias inj_out). hc 4; a class change
    /// against the matvec. (h, block_out, inj, norm_w, nscale, yq, w_inj, ip,
    /// inj_out, rows, hc, hidden, eps, group_rows, stream).
    pub q4x_combine_norm_q8mmq_nsi: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 610: `pd_dp_u8_patch_rows` - the dense-prediction patch stem: u8
    /// HWC chips of `ch` (<= 4) bands to normalized f16 patch rows in im2row
    /// order, each chip owning `chip_rows` rows with the tail past the patch
    /// grid zeroed (the class and register token rows). (pixels, out, m0..m3,
    /// s0..s3, chips, px, patch, ch, chip_rows, stream).
    pub dp_u8_patch_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 611: `pd_dp_qkv_split_rope` - fused q|k|v landing to q, k, v with
    /// the q/v biases folded and a cos/sin TABLE rope ([n_rope][hd/2],
    /// rotate_half pairs) on the first `n_rope` rows of every `chip_rows`-row
    /// chip. (qkv, bq, bv, cos, sin, q, k, v, d, hd, rows, chip_rows, n_rope,
    /// stream).
    pub dp_qkv_split_rope: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 612: `pd_dp_res_ls_ln_f16` - the LayerScale residual seam:
    /// `x += ls * (proj + bias)`, then `out = f16(LayerNorm(x))`. (x, proj,
    /// bias, ls, w, b, out, rows, n, eps, stream).
    pub dp_res_ls_ln_f16: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 613: `pd_dp_group_norm_gelu_f16` - torch GroupNorm over an NHWC
    /// plane (the producing conv's bias `xb` folded at the load), then exact
    /// GELU, then the f16 store. `part` is chips*ceil(P/64)*C f32 scratch and
    /// `stat` 2*chips*G. (x, xb, w, b, out, part, stat, chips, P, C, G, eps,
    /// stream).
    pub dp_group_norm_gelu_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 614: `pd_dp_im2row3_f32` - 3x3 stride-1 zero-pad-1 im2row over an
    /// f32 NHWC plane into f16 staging, TAP-outer columns; source chips strided
    /// by `src_chip_rows` rows. (src, out, chips, H, W, C, src_chip_rows,
    /// stream).
    pub dp_im2row3_f32: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 615: `pd_dp_im2row3_f16` - slot 614 over an f16 source (a pure
    /// gather). Same arguments.
    pub dp_im2row3_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 616: `pd_dp_convt2_skip` - depth-to-space of a 2x2/stride-2
    /// transposed conv's GEMM landing [chips][h*w][4*C], + bias, + the hs x hs
    /// skip grid sampled bilinearly (align_corners=False) at the 2h x 2w
    /// output. (g, bias, skip, out, chips, h, w, C, hs, skip_chip_rows, stream).
    pub dp_convt2_skip: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 617: `pd_dp_seg_heads` - the stacked class + height 1x1 landing
    /// [rows][ncls+1] to a u8 argmax raster, an f32 regression raster and
    /// optional biased f16 logits. (o, bias, cls, height, logits|NULL, rows,
    /// ncls, stream).
    pub dp_seg_heads: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 618: `pd_f16_gemm_h` - the f16 x f16 GEMM with the landing narrowed
    /// to f16: y is [batch][out_dim] halves, beta 0, in_dim a multiple of 8.
    /// Same ring and K order as `f16_gemm`, so the result is that landing
    /// rounded to nearest. (w, x, y, in_dim, out_dim, batch, stream).
    pub f16_gemm_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 619: `pd_f16_gemm_h_elected` - 1 when the half landing is this
    /// device's elected wide-batch route; 0 where the f32 entry owns an arm the
    /// landing has no twin of (tcgen05, cc 10.0). Asked once, at load.
    pub f16_gemm_h_elected: Option<unsafe extern "C" fn() -> i32>,
    /// Slot 620: `pd_vision_attn_h` - `vision_attn_x` on halves: q (pre-scaled
    /// by the caller), k, v and out are all f16. (q, k, v, out, nq, nkv,
    /// n_heads, head_dim, n_batch, stream).
    pub vision_attn_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 621: `pd_dp_qkv_split_rope_h` - slot 611 off a half qkv landing
    /// into half q/k/v, with 1/sqrt(hd) folded into q before its round.
    /// (qkv, bq, bv, cos, sin, q, k, v, d, hd, rows, chip_rows, n_rope,
    /// qscale, stream).
    pub dp_qkv_split_rope_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 622: `pd_dp_res_ls_ln_h` - slot 612 off a half projection landing.
    /// (x, proj, bias, ls, w, b, out, rows, n, eps, stream).
    pub dp_res_ls_ln_h: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 623: `pd_dp_gelu_bias_h` - bias + exact GELU on halves, in place.
    /// (x, bias, rows, n, stream).
    pub dp_gelu_bias_h: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 624: `pd_f16_gemm_h_gelu` - slot 618 with a per-output-row bias
    /// and the exact GELU folded into the landing before its one round:
    /// y = f16(gelu(acc + bias[m])). Retires slot 623's pass over the plane.
    /// (w, x, y, bias, in_dim, out_dim, batch, stream).
    pub f16_gemm_h_gelu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 625: capability marker - the i-quant lanes (repack, dequant,
    /// dense decode, the dp4a lane, the prefill tile, gather) serve PrismML's
    /// ternary packings PTQ1_0 (GGUF raw id 143) and PQ2_0 (142), the tensor
    /// types of the Bonsai files. The dtypes ride existing entry points, so
    /// their slot presence cannot answer; this one can.
    pub kquant_ternary: Option<unsafe extern "C" fn() -> i32>,
    /// Slot 626: `pd_hadamard_rows` - the blockwise Walsh-Hadamard rotation a
    /// rotated-basis checkpoint (`prism.hadamard.*`) asks of its runtime:
    /// `y = H(s * x)` over each `block`-wide strip of every `width`-wide row,
    /// or with mode bit 0 set `y = s * H(x)`, a looked-up row of a rotated
    /// table back in the model's basis. `hd != 0` permutes gated-delta-net
    /// value heads tiled -> grouped on the way in (forward only, never in
    /// place). Bit-identical to `reference::hadamard`. (x, y, signs, rows,
    /// width, block, mode, hd, nk, rep, stream).
    pub hadamard_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 627: `pd_quantize_q8_b128` - int8 activations with one scale per
    /// 128, the class slot 628 eats. Coarser than the per-32 lanes, and sound
    /// only on Hadamard-rotated rows (outlier-poor by construction). (x f32
    /// [n], q int8 [n], scale f32 [n / 128], n, stream).
    pub quantize_q8_b128: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 628: `pd_ternary_gemv_b128` - the batch-1 decode lane of PrismML's
    /// dense ternary packing PTQ1_0: a 256-entry byte -> five-trit table in
    /// shared memory, activations staged in the weights' own byte order, a
    /// lane owning whole super-blocks so each weight byte is read once. The
    /// plane stays 1.75 bpw resident. (data, scales, xq, xs, y, in_dim,
    /// out_dim, dtype, stream); in_dim a multiple of 256.
    pub ternary_gemv_b128: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 629: `pd_hadamard_rows_q8_b128` - slot 626's forward rotation and
    /// slot 627's quantize in one launch (the decode step of a rotated model
    /// runs ~257 such pairs a token). `y` is nullable: the f32 rotated rows,
    /// for consumers that are not int8 lanes. Bit-identical to the pair. (x,
    /// y, signs, xq, xs, rows, width, block, hd, nk, rep, stream).
    pub hadamard_rows_q8_b128: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 630: `pd_ternary_gemv_b128_multi` - slot 628's walk over up to
    /// three planes that read the same staged row (q | k | v, in_qkv | gate)
    /// in one launch, or with `glu` a gate | up pair folded with SwiGLU into
    /// `y0`. Bit-identical per row to the single-plane launches. (d0, r0, d1,
    /// r1, d2, r2, xq, xs, y0, y1, y2, in_dim, o0, o1, o2, n_planes, glu,
    /// stream).
    #[allow(clippy::type_complexity)]
    pub ternary_gemv_b128_multi: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 631: `pd_nvf4_moe_gu_swiglu_bs` - slot 407's twin with a SECOND
    /// weight plane and `silu(g)*u` where it squares a relu. The qwen4exp
    /// routed pair's W4A4 arm: that family served its NVFP4 experts on the
    /// W4A16 dot4 GEMV (slot 619) although modelopt declares the routed
    /// experts' `input_activations` 4-bit, so the GEMV was paying GEMV cost
    /// for precision the export was never quantized at. The MTP head's
    /// experts ARE W4A16 and keep the GEMV. `fq`/`fs` are sorted-position
    /// indexed - slot 408's direct B input.
    /// (gdata, gscale, gscale2, udata, uscale, uscale2, sorted_row,
    ///  block_expert, xq, xs, fq, fs, in_dim, ff, nb, stream).
    pub nvf4_moe_gu_swiglu_bs: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 632: `pd_dit_rope` - 3-axis rotary embedding in the complex
    /// (adjacent-pair) form over `[rows][n_heads][hd]` f32, in place, with
    /// per-token int32 (frame, h, w) positions and the axis split
    /// (d0, d1, d2), theta as given. The image DiT's rope; text tokens carry
    /// the same position on all three axes.
    /// (x, pos, rows, n_heads, hd, d0, d1, d2, theta, stream)
    pub dit_rope: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 633: `pd_dit_philox_randn` - the initial latent noise in
    /// torch's CUDA `randn` layout (Philox4x32-10, one element per counter,
    /// first Box-Muller output), written packed `[token][channel]` from the
    /// `[channel][y][x]` draw. Seed parity with diffusers on a CUDA
    /// generator and with stable-diffusion.cpp `--rng cuda`.
    /// (out, seed_lo, seed_hi, offset, n_tokens, channels, stream)
    pub dit_philox_randn: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 634: `pd_dit_gated_add` - `x[r][c] += g[c] * y[r][c]`, the
    /// DiT block's tanh-gated residual with a per-channel gate. f32.
    /// (x, y, g, rows, n, stream)
    pub dit_gated_add: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 635: `pd_dit_silu` - bare SiLU in place, f32. (x, n, stream)
    pub dit_silu:
        Option<unsafe extern "C" fn(*mut core::ffi::c_void, u32, *mut core::ffi::c_void) -> i32>,
    /// Slot 636: `pd_dit_softmax_rows` - row softmax in place over an f32
    /// `[rows][n]` plane, `scale` applied before the max, fixed-order sums.
    /// (x, rows, n, scale, stream)
    pub dit_softmax_rows: Option<
        unsafe extern "C" fn(*mut core::ffi::c_void, u32, u32, f32, *mut core::ffi::c_void) -> i32,
    >,
    /// Slot 637: `pd_dit_transpose_f16` - `[rows][cols]` -> `[cols][rows]`
    /// f16. (src, dst, rows, cols, stream)
    pub dit_transpose_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 638: `pd_dit_split3_f16` - an f32 `[rows][3C]` qkv landing into
    /// three f16 `[rows][C]` planes, q scaled by `qscale` before its round.
    /// (src, q, k, v, rows, C, qscale, stream)
    pub dit_split3_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 639: `pd_dit_affine_cols` - `x[r][c] = x[r][c] * a[c] + b[c]`,
    /// f32 (the latent de-normalisation). (x, a, b, rows, n, stream)
    pub dit_affine_cols: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 640: `pd_dit_to_u8` - decoded f32 samples (clamped to [-1, 1])
    /// to 8-bit: round((x / 2 + 0.5) * 255), interleaved channels kept.
    /// (x, out, n, stream)
    pub dit_to_u8: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 641: `pd_vae_norm_f16` - per-pixel channel RMSNorm of an NHWC
    /// f32 `[rows][C]` plane (`normalize(x, dim=C) * sqrt(C) * gamma`),
    /// SiLU when `act` is 1, written f16 for the next conv's im2row.
    /// (x, gamma, out, rows, C, act, stream)
    pub vae_norm_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 642: `pd_vae_im2row3` - 3x3 / stride 1 / pad 1 im2row of one
    /// STRIPE of output rows (`y0`, `ny`) from an f16 NHWC `[H][W][C]`
    /// source into `[ny * W_out][9C]` f16 tap-outer staging; `up2` reads the
    /// source through a nearest-exact 2x upsample (output grid 2H x 2W).
    /// (src, out, H, W, C, y0, ny, up2, stream)
    pub vae_im2row3: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 643: `pd_vae_dupup_add` - the Wan residual VAE's DupUp
    /// shortcut (channel repeat + 2x spatial duplication, last temporal
    /// copy) added into an f32 NHWC `[2H][2W][C_out]` plane from
    /// `[H][W][C_in]`. Refuses a (C_in, C_out, ft, repeats) that does not
    /// tile. (out, in, H, W, C_in, C_out, ft, repeats, stream)
    pub vae_dupup_add: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 644: `pd_vae_im2row3_down` - the VAE encoder's downsampler:
    /// 3x3 / stride 2 im2row with diffusers' ZeroPad2d((0, 1, 0, 1)) (one
    /// zero column right, one zero row below, none top/left) of output rows
    /// `y0 .. y0 + ny` of the H/2 x W/2 grid from an f16 NHWC `[H][W][C]`
    /// source into `[ny * W/2][9C]` tap-outer staging. Even H and W only.
    /// (src, out, H, W, C, y0, ny, stream)
    pub vae_im2row3_down: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 645: `pd_vae_avgdown_add` - diffusers' `AvgDown3D` shortcut of
    /// the encoder's residual down blocks (front-padded zero frame, (c, t,
    /// hy, wx) channel order, group mean) added into an f32 NHWC
    /// `[H/fs][W/fs][C_out]` plane from `[H][W][C_in]`. Refuses a shape
    /// that does not tile. (out, in, H, W, C_in, C_out, ft, fs, stream)
    pub vae_avgdown_add: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 646: `pd_imrope` - `pd_mrope` with INTERLEAVED sections (ggml
    /// ROPE_TYPE_IMROPE, HF `mrope_interleaved`): rotation pair p reads h
    /// when p % 3 == 1, w when p % 3 == 2, t otherwise, each within its
    /// section's 3x reach. What Qwen3-VL's text stack applies to image
    /// tokens; indistinguishable from `mrope` on a text-only prompt.
    pub imrope: Option<MropeF32Fn>,
    /// Slot 647: `pd_q8_embed_transpose_bf16` - the raw Q8_0 embedding
    /// `[vocab][embd]` dequantized straight into a TRANSPOSED bf16 plane
    /// `[embd][vocab]`: the NT weight the self-conditioning matmul
    /// (`softmax(logits) @ E`) runs through `bf16_gemm`. embd % 32 == 0.
    /// (q8, dst, vocab, embd, stream)
    pub q8_embed_transpose_bf16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 648: `pd_canvas_sample` - the block-diffusion row sampler over
    /// softcapped `[rows][vocab]` logits: per row a Gumbel-max categorical
    /// draw at `inv_t[row]` (0 = the one-hot limit; NEGATIVE = the greedy
    /// draw: sample = argmax, entropy and probs at |inv_t|), the raw argmax,
    /// the entropy of the temperature-scaled distribution, and the
    /// normalized probs written back IN PLACE (the next step's
    /// self-conditioning input). Philox4x32-10 draws keyed (seed, offset,
    /// row * vocab + i); rows * vocab must fit a u32.
    /// (logits, inv_t, seed_lo, seed_hi, offset, out_sample, out_argmax,
    ///  out_entropy, rows, vocab, stream)
    pub canvas_sample: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 649: `pd_canvas_accept` - one canvas's entropy-bounded step:
    /// sort the `w` entropies, accept the prefix where `cumsum - e <=
    /// bound` (recomputed every step), write the sampled token at accepted
    /// positions and a fresh uniform id elsewhere into `canvas`, compare the
    /// argmax canvas with the `stab`-deep history then replace its oldest
    /// entry, and report `status[4] = {converged, n_accepted, mean_entropy
    /// bits, stable}` with converged = stable && mean < conf. w <= 1024.
    /// (entropy, sampled, argmax, canvas, hist, status, w, vocab, stab,
    ///  step, bound, conf, seed_lo, seed_hi, offset, stream)
    pub canvas_accept: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            f32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 650: `pd_gather_cols` - `out[r][j] = src[r][ids[j]]` over `k`
    /// column ids of an `[rows][n]` f32 plane (the structured read's label
    /// probabilities; an id past `n` reads 0). (src, ids, out, rows, n, k,
    /// stream)
    pub gather_cols: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 651: `pd_attn_prefill_wp` - `attn_prefill` with the sliding
    /// window's floor derived from `win_pos` (the row's TRUE position)
    /// instead of `positions` (its attention bound). Null win_pos =
    /// `attn_prefill` exactly. The four `_wp` entries landed together
    /// (2026-09-23, the DiffusionGemma canvas): a pack with some of them is
    /// a mismatched build.
    pub attn_prefill_wp: Option<AttnPrefillWpFn>,
    /// Slot 652: `pd_attn_prefill_f16_wp` - `attn_prefill_f16` + `win_pos`.
    pub attn_prefill_f16_wp: Option<AttnPrefillWpFn>,
    /// Slot 653: `pd_attn_prefill_f16_paged_wp` - `attn_prefill_f16_paged`
    /// with `win_pos`; every arm of the election stages both arrays, and
    /// the fa tile (arithmetic masks, no per-row floor) is skipped when a
    /// window is in force and win_pos is set.
    pub attn_prefill_f16_paged_wp: Option<AttnPrefillPagedWpFn>,
    /// Slot 654: `pd_attn_prefill_f16_paged2_wp` - the a16 election with
    /// `win_pos`.
    pub attn_prefill_f16_paged2_wp: Option<AttnPrefillPaged2WpFn>,
    /// Slot 655: capability marker - the flat 32-weight lanes of slot 600
    /// also serve Q5_0 (GGUF raw id 6), the third flat type: what a Q4_K_M
    /// recipe puts on rows the 256-block types cannot encode (the gemma-4
    /// A4B's 704-wide expert down and 2112-wide shared down). Rides the
    /// existing entry points, so slot 600 alone cannot vouch for it.
    pub kquant_q50: Option<unsafe extern "C" fn() -> i32>,
    /// Slot 656: `pd_kq_embed_transpose_bf16` - E^T as a bf16 `[embd][vocab]`
    /// plane off a REPACKED k-quant embedding: (data, scales, dst, vocab,
    /// embd, dtype, stream); embd % 256 == 0. The Q8_0 twin is slot 647.
    pub kq_embed_transpose_bf16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 657: `pd_kquant_moe_gate_up_geglu` - `kquant_moe_gate_up` with
    /// the GEGLU epilogue (`gelu_tanh(gate) * up`, pd_geglu's constants):
    /// the gemma-4 A4B's routed experts on k-quant seats. Same parameters.
    pub kquant_moe_gate_up_geglu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 658: `pd_kquant_moe_gate_up_grp_geglu` - the grouped pair
    /// (slot 586) with the GEGLU epilogue. Same parameters.
    pub kquant_moe_gate_up_grp_geglu: Option<KquantMoeGateUpGrpFn>,
    /// Slot 659: `pd_kquant_moe_gate_up_tile_geglu` - the register-tiled
    /// pair (slot 592) with the GEGLU epilogue. Same parameters.
    pub kquant_moe_gate_up_tile_geglu: Option<KquantMoeGateUpTileFn>,
    /// Slot 660: `pd_kquant_moe_gate_up_mma_geglu` - the sorted tensor-core
    /// pair (`kquant_moe_gate_up_mma`) with the GEGLU epilogue. Same
    /// parameters.
    pub kquant_moe_gate_up_mma_geglu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 661: `pd_q4x_idx_q` - Flash-Next QSA indexer query: per-head
    /// (1+w) RMSNorm off the fused q|k projection rows, bf16-rounded, into a
    /// contiguous [rows, heads, hd] plane for the rotary (attn/qsa.cuh).
    pub q4x_idx_q: Option<Q4xIdxQFn>,
    /// Slot 662: `pd_q4x_idx_pool` - rows closing a 4-token block pool its raw
    /// keys (this launch's rows, else the slot's ring), (1+w)-normalize and
    /// stage them with the block's first position for the rotary.
    pub q4x_idx_pool: Option<Q4xIdxPoolFn>,
    /// Slot 663: `pd_q4x_idx_store` - rotated staged keys to the compressed
    /// cache (bf16), every row's raw key to the slot's ring.
    pub q4x_idx_store: Option<Q4xIdxStoreFn>,
    /// Slot 664: `pd_q4x_qsa_logits` - every visible block's score for each
    /// row of a batch (relu-sum over the indexer heads), into a [rows, cap]
    /// scratch; rows that select everything are skipped.
    pub q4x_qsa_logits: Option<Q4xQsaLogitsFn>,
    /// Slot 665: `pd_q4x_qsa_topk` - per row, the top-k block ids (radix
    /// select, lowest ids win ties) in ascending order, and the count.
    pub q4x_qsa_topk: Option<Q4xQsaTopkFn>,
    /// Slot 666: `pd_q4x_qsa_attn` - each row's attention over its selected
    /// blocks + tail, split-K partials (acc, m, l) per kv group's heads.
    pub q4x_qsa_attn: Option<Q4xQsaAttnFn>,
    /// Slot 667: `pd_q4x_qsa_combine` - merge the split partials into the
    /// [rows, heads, hd] attention output.
    pub q4x_qsa_combine: Option<Q4xQsaCombineFn>,
    /// Slot 668: capability marker - the expert-major tensor-core down (slot
    /// 603) takes a flat down at any 32-multiple width, staging a partial
    /// last 128-weight slice (the gemma-4 A4B's 704-wide expert down: 22
    /// blocks, 5.5 stages). Rides the existing entry point, which on an
    /// older pack refuses that width with cudaErrorInvalidValue.
    pub kquant_moe_down_mma_e_tail: Option<unsafe extern "C" fn() -> i32>,
    /// Slot 669: `pd_q4x_qsa_attn_mma` - slot 666's contract on f16 tensor
    /// cores (a kv group's heads as one 16-row MMA tile, gathered K/V tiles
    /// double-buffered). Returns -1 for shapes it does not take (block size
    /// 4, group <= 16, head dim 128/256), which keep slot 666.
    pub q4x_qsa_attn_mma: Option<Q4xQsaAttnFn>,
    /// Slot 670: `pd_q4x_qsa_logits_mma` - slot 664's contract on bf16 tensor
    /// cores (16 query rows x 4 heads against 64-block key tiles, relu-sum
    /// across lanes). Returns -1 unless 4 heads x 128 and 4-token blocks.
    pub q4x_qsa_logits_mma: Option<Q4xQsaLogitsFn>,
    /// Slot 671: `pd_f16_gemm_h_relu` - slot 618's f16 landing with an
    /// optional per-output bias and ReLU in the epilogue (a post-norm
    /// transformer FFN's up projection). Same K order as 618.
    pub f16_gemm_h_relu: Option<F16GemmHBiasFn>,
    /// Slot 672: `pd_f16_gemm_h_geglu` - `gelu(input) * gate` in the
    /// epilogue, landing half the GEMM width, off a weight re-laid in 16-row
    /// blocks (8 input rows, then their 8 gate rows). `out_dim` % 16 == 0.
    pub f16_gemm_h_geglu: Option<F16GemmHFn>,
    /// Slot 673: `pd_enc_attn_h` - bidirectional attention over packed
    /// variable-length sequences, read straight off a fused qkv landing,
    /// with rope / a symmetric window / the q-k-v bias riding the staging.
    pub enc_attn_h: Option<EncAttnHFn>,
    /// Slot 674: `pd_enc_embed_ln` - token gather + embedding LayerNorm into
    /// the f32 residual and its f16 twin.
    pub enc_embed_ln: Option<EncEmbedLnFn>,
    /// Slot 675: `pd_laya_head_entry` - final norm + question-type embedding
    /// (in place) + the head's first pre-norm at f16.
    pub laya_head_entry: Option<LayaHeadEntryFn>,
    /// Slot 676: `pd_gather_rows` - `dst[i] = src[idx[i]]` over 16-byte rows.
    pub gather_rows: Option<GatherRowsFn>,
    /// Slot 677: `pd_laya_rowdot` - one output per row: `g[i] . w + b`.
    pub laya_rowdot: Option<LayaRowdotFn>,
    /// Slot 678: `pd_laya_act_head` - the Laya act/escalate head, one block a
    /// question, off its [CLS] row and its option distribution.
    pub laya_act_head: Option<LayaActHeadFn>,
    /// Slot 679: `pd_attn_rows_partial` - split-K decode attention over groups
    /// of one slot's consecutive query rows (a spec verify chunk, each row
    /// bounded at its own position; a block drafter's rows at the block end),
    /// reading each K/V tile once per group, optionally sliding-windowed.
    /// Partials in the decode partial's layout for the batch combine.
    pub attn_rows_partial: Option<AttnRowsPartialFn>,
    /// Slot 680: `pd_nvf4_moe_up_relu2_w16` - the W16 decode class's expert
    /// up + relu^2: the checkpoint's W4A16 (bf16 activations) on tensor cores
    /// over the tiled plane, batch-invariant - a token's bits are the same
    /// alone or in a verify block. Routed picks as moe_align's 32-row sorting,
    /// the shared expert over every row; bf16 activations out.
    pub nvf4_moe_up_relu2_w16: Option<Nvf4MoeUpRelu2W16Fn>,
    /// Slot 681: `pd_nvf4_moe_down_part_w16` - the matching down into
    /// [rows][k + 1][embd] pre-weighted partials for `moe_slot_combine`.
    pub nvf4_moe_down_part_w16: Option<Nvf4MoeDownPartW16Fn>,
    /// Slot 682: `pd_dense_w16` - the class's dense half: bf16 (dtype 0),
    /// e4m3-with-row-scale (dtype 1) or f16 (dtype 2) weights against 16-bit
    /// activations over rows, batch-invariant; `x16` = activations already
    /// 16-bit. A pack from before dtype 2 refuses it (invalid value).
    pub dense_w16: Option<DenseW16Fn>,
    /// Slot 683: `pd_attn_rows_partial_fixed` - [`Self::attn_rows_partial`]
    /// on fixed key splits (`split_keys`, trailing): a row's partials depend
    /// on its own keys alone, so decode ticks and verify rounds attend bit
    /// for bit alike.
    pub attn_rows_partial_fixed: Option<AttnRowsPartialFixedFn>,
    /// Slot 684: `pd_dense_w16_seg` - [`Self::dense_w16`] over a plane whose
    /// rows split into up to three outputs (`n0`, `n1`, the rest), one
    /// launch for a fused q|k|v plane; the same class as slot 682.
    pub dense_w16_seg: Option<DenseW16SegFn>,
    /// Slot 685: `pd_moe_route_w16` - the W16 class's routing front in one
    /// launch: the router matvec (the unfused router's bits), sigmoid top-k,
    /// the rows' bf16 activations and moe_align's 32-row sorting; `tickets`
    /// (1 + ceil(rows / 2) u32, zeroed once) hand the work to the last CTAs.
    pub moe_route_w16: Option<MoeRouteW16Fn>,
    /// Slot 686: `pd_ternary_gemm_nb` - slot 630 over `cols` activation rows
    /// (decode rows sharing a tick, a verify round, a short prefill) on the
    /// int8 tensor cores: one weight read, and per column the same bits as
    /// slots 628 / 630 (the ternary class's fixed fold). `xq` int8
    /// [cols][in_dim], `xs` f32 [cols][in_dim / 128], `y_p` [cols][o_p];
    /// every `o_p` a multiple of 16.
    pub ternary_gemm_nb: Option<TernaryGemmNbFn>,
    /// Slot 687: `pd_matvec_f32_winv` - [`Self::matvec_f32_batch`]'s batch
    /// body at every row count (that launcher reorders K from 16 rows on):
    /// per row the bits of a 1-row call. `(w, x, out, in_dim, out_dim,
    /// batch, stream)`.
    #[allow(clippy::type_complexity)]
    pub matvec_f32_winv: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> KernelStatus,
    >,
    /// Slots 688-696: the paged address mode of the kernels Flash-Next still
    /// reads off a dense slot-major strip. Each is its dense twin with the
    /// strip replaced by a block pool and table (`block_tables`,
    /// `blocks_per_slot` after `slots`; no `max_ctx`): key `p` of slot `s` is
    /// pool row `table[s*bps + p/16]*16 + p%16`, a QSA index row
    /// `table[s*bps + b/4]*4 + b%4`. Bit-identical to the dense twin over the
    /// same keys. Slot 688: `pd_attn_prefill_batch_paged` - see
    /// [`AttnPrefillBatchPagedFn`].
    pub attn_prefill_batch_paged: Option<AttnPrefillBatchPagedFn>,
    /// Slot 689: `pd_attn_decode_fmha_paged` - [`Self::attn_decode_fmha`]
    /// over the pool, [`Self::attn_decode_batch_paged`]'s arguments.
    pub attn_decode_fmha_paged: Option<AttnDecodeBatchPagedFn>,
    /// Slot 690: `pd_attn_decode_fmha_sp_paged` - [`Self::attn_decode_fmha_sp`]
    /// over the pool.
    pub attn_decode_fmha_sp_paged: Option<AttnDecodeFmhaSpPagedFn>,
    /// Slot 691: `pd_attn_decode_batch_ps_paged` - [`Self::attn_decode_batch_ps`]
    /// over the pool, [`Self::attn_decode_batch_paged`]'s arguments.
    pub attn_decode_batch_ps_paged: Option<AttnDecodeBatchPagedFn>,
    /// Slot 692: `pd_q4x_idx_store_paged` - [`Self::q4x_idx_store`] into a
    /// compressed cache on the pool's block ids (`16/cr` rows a page).
    pub q4x_idx_store_paged: Option<Q4xIdxStorePagedFn>,
    /// Slot 693: `pd_q4x_qsa_logits_paged` - [`Self::q4x_qsa_logits`] over
    /// the paged compressed cache (`cap` stays the scores' stride).
    pub q4x_qsa_logits_paged: Option<Q4xQsaLogitsPagedFn>,
    /// Slot 694: `pd_q4x_qsa_logits_mma_paged` - [`Self::q4x_qsa_logits_mma`]
    /// over the paged compressed cache.
    pub q4x_qsa_logits_mma_paged: Option<Q4xQsaLogitsPagedFn>,
    /// Slot 695: `pd_q4x_qsa_attn_paged` - [`Self::q4x_qsa_attn`] over the pool.
    pub q4x_qsa_attn_paged: Option<Q4xQsaAttnPagedFn>,
    /// Slot 696: `pd_q4x_qsa_attn_mma_paged` - [`Self::q4x_qsa_attn_mma`]
    /// over the pool.
    pub q4x_qsa_attn_mma_paged: Option<Q4xQsaAttnPagedFn>,
    /// Slot 697: `pd_q4x_ple_rows` - decode n-gram rows the host staged raw
    /// off the table's mapping, `[rows, row_bytes]` -> `[rows, width]` f32.
    pub q4x_ple_rows: Option<Q4xPleRowsFn>,
    /// Slots 698-708: Kumo-Tabular at F32 (`kumo.cuh`). 698 `pd_kumo_gemm`:
    /// `y = epi(x w^T + bias)` over batched problems, 3xTF32 with a
    /// round-nearest accumulator per 32-deep k tile; epilogue 0 store,
    /// 1 GELU, 2 accumulate into y, 3 split n at N/2 into y | y2.
    pub kumo_gemm: Option<KumoGemmFn>,
    /// Slot 699: `pd_kumo_norm` - RMSNorm (F32 epsilon) of gathered rows, or
    /// of `a[row % period] + b[row]` with the sum kept in `res`.
    pub kumo_norm: Option<KumoNormFn>,
    /// Slot 700: `pd_kumo_heads` - per-head split-half rope (optional) and
    /// weightless RMSNorm, eps 1e-6.
    pub kumo_heads: Option<KumoHeadsFn>,
    /// Slot 701: `pd_kumo_scale` - `q * log(max(klen, 1)) * head_scale`,
    /// times `1 + tanh(gate)` when a gate plane is given.
    pub kumo_scale: Option<KumoScaleFn>,
    /// Slot 702: `pd_kumo_attention` - online softmax attention over fixed
    /// 64-key chunks, Test-GQA head map per launch.
    pub kumo_attention: Option<KumoAttentionFn>,
    /// Slot 703: `pd_kumo_fourier` - the cell Fourier features `[C][R][192]`.
    pub kumo_fourier: Option<KumoFourierFn>,
    /// Slot 704: `pd_kumo_cell_weights` - each column's `[D][192]` projection.
    pub kumo_cell_weights: Option<KumoCellWeightsFn>,
    /// Slot 705: `pd_kumo_cell_bias` - group biases, missing-cell and context
    /// label terms onto the projected cells.
    pub kumo_cell_bias: Option<KumoCellBiasFn>,
    /// Slot 706: `pd_kumo_rows` - pack (0) / unpack (1) the row axis.
    pub kumo_rows: Option<KumoRowsFn>,
    /// Slot 707: `pd_kumo_labels` - the ICL label embedding onto context rows.
    pub kumo_labels: Option<KumoLabelsFn>,
    /// Slot 708: `pd_kumo_copy` - strided / broadcast row copy.
    pub kumo_copy: Option<KumoCopyFn>,
    /// Slot 709: `pd_kumo_stats` - the RMSNorm statistic alone, `inv[row]`,
    /// optionally after the residual add (kept in `res`).
    pub kumo_stats: Option<KumoStatsFn>,
    /// Slot 710: `pd_kumo_gemm_fused` - [`Self::kumo_gemm`] (batch 1) with the
    /// RMSNorm applied to the staged A rows (optionally gathered) and the
    /// per-head rope (from a [`Self::kumo_rope_table`] table) / norm / log
    /// scaling on the output, bit-identical to the separate passes.
    pub kumo_gemm_fused: Option<KumoGemmFusedFn>,
    /// Slot 711: `pd_kumo_qgate` - the gated log query scaling in one pass,
    /// in place, the gate MLP on the GEMM's exact sequence.
    pub kumo_qgate: Option<KumoQgateFn>,
    /// Slot 712: `pd_kumo_rows_stats` - [`Self::kumo_rows`] emitting the
    /// statistic of every row it lands.
    pub kumo_rows_stats: Option<KumoRowsStatsFn>,
    /// Slot 713: `pd_kumo_rope_table` - the rope's (cos, sin) pairs for
    /// positions `0..seq` of one inv_freq vector, the heads kernel's own
    /// evaluation.
    pub kumo_rope_table: Option<KumoRopeTableFn>,
    /// Slot 714: `pd_kumo_fourier_m` - [`Self::kumo_fourier`] over an
    /// ensemble's members in one pass (rows stacked member-major, `rpm` rows
    /// a member; means and categorical flags per member).
    pub kumo_fourier_m: Option<KumoFourierMFn>,
    /// Slot 715: `pd_kumo_cell_weights_m` - [`Self::kumo_cell_weights`] per
    /// (column, member).
    pub kumo_cell_weights_m: Option<KumoCellWeightsMFn>,
    /// Slot 716: `pd_kumo_cell_bias_m` - [`Self::kumo_cell_bias`] over stacked
    /// members, labels per member.
    pub kumo_cell_bias_m: Option<KumoCellBiasMFn>,
    /// Slot 717: `pd_kumo_labels_m` - [`Self::kumo_labels`] per member block.
    pub kumo_labels_m: Option<KumoLabelsMFn>,
    /// Slot 718: `pd_diar_frontend` - Nemotron 3 Diarization's log-mel
    /// frames of a PCM window at absolute coordinates (preemphasis, centered
    /// 512-point FFT, sparse filterbank spans, log with the 2^-24 guard).
    pub diar_frontend: Option<DiarFrontendFn>,
    /// Slot 719: `pd_diar_norm` - torch.nn.LayerNorm (eps 1e-5) over 512
    /// channels.
    pub diar_norm: Option<DiarNormFn>,
    /// Slot 720: `pd_diar_conv_rows` - the kernel-3 sub-pixel convolution's
    /// rows as a GEMM operand.
    pub diar_conv_rows: Option<DiarConvRowsFn>,
    /// Slot 721: `pd_diar_act` - ReLU (op 0) or sigmoid (op 1) in place.
    pub diar_act: Option<DiarActFn>,
    /// Slot 722: `pd_diar_gemm` - an F32-class GEMM on the stored weights
    /// (BF16 rows, or Q8_0 repacked to int8 rows + [K/32][N] F32 scales): the
    /// activation split three ways in bf16 against the exact bf16 weight;
    /// mode 3 is the qkv projection with the rope in its epilogue.
    pub diar_gemm: Option<DiarGemmFn>,
    /// Slot 723: `pd_diar_attention` - 3xTF32 flash attention at 8 heads of
    /// 64 with k/v read in place from wider rows.
    pub diar_attention: Option<DiarAttentionFn>,
    /// Slot 724: `pd_clef_norm` - torch.nn.LayerNorm at any width, eps given
    /// (Clef's joint schema head; its projections are slot 722).
    pub clef_norm: Option<ClefNormFn>,
    /// Slot 725: `pd_clef_span_mean` - the mean of rows over token spans.
    pub clef_span_mean: Option<ClefSpanMeanFn>,
    /// Slot 726: `pd_clef_lex_mean` - the mean of BF16 table rows (the output
    /// embedding) over each span's token ids.
    pub clef_lex_mean: Option<ClefLexMeanFn>,
    /// Slot 727: `pd_clef_attention` - F32 multi-head attention, heads of 64,
    /// every query over its own key rows.
    pub clef_attention: Option<ClefAttentionFn>,
    /// Slot 728: `pd_clef_route` - per question, the softmax-routed summary
    /// of its options against its field.
    pub clef_route: Option<ClefRouteFn>,
    /// Slot 729: `pd_clef_gather_add` - `y[r] += src[idx[r]]`.
    pub clef_gather_add: Option<ClefGatherAddFn>,
    /// Slot 730: `pd_clef_features` - the scorer's `[f, o, f*o, |f-o|]` rows.
    pub clef_features: Option<ClefFeaturesFn>,
    /// Slot 731: `pd_clef_score` - an option's logit: lexical prior + gated
    /// (scaled cosine + residual scorer).
    pub clef_score: Option<ClefScoreFn>,
    /// Slot 732: `pd_clef_attn_tc` - causal 3xTF32 flash attention at
    /// head_dim 256 (grouped kv heads) over one request's F32 rows.
    pub clef_attn_tc: Option<ClefAttnTcFn>,
    /// Slot 733: `pd_clef_gemm` - the backbone's projections on the stored
    /// BF16 rows with the activation split two ways in bf16 (two mma a k16);
    /// modes as slot 722's (store / gelu / resid / swiglu pairs).
    pub clef_gemm: Option<ClefGemmFn>,
    /// Slot 734: `pd_clef_rope` - the backbone's rotary embedding from a
    /// `(cos, sin)` table `[positions][32]`, interleaved mrope axes.
    pub clef_rope: Option<ClefRopeFn>,
    /// Slot 735: `pd_clef_resample_plan` - one axis of torch's uint8
    /// antialiased bicubic resize: per output index its first input, tap
    /// count and int16 weights, and the axis's weight precision.
    pub clef_resample_plan: Option<ClefResamplePlanFn>,
    /// Slot 736: `pd_clef_resample` - one separable pass of that resize over
    /// interleaved RGB8 rows (integer sums, as the reference's CPU kernel).
    pub clef_resample: Option<ClefResampleFn>,
    /// Slot 737: `pd_clef_patchify` - the processor's normalized pixel rows
    /// `[patches][1536]` in 2 x 2 merge-window order.
    pub clef_patchify: Option<ClefPatchifyFn>,
    /// Slot 738: `pd_clef_vpos` - the vision tower's learned position grid
    /// read bilinearly at each patch, added to its row.
    pub clef_vpos: Option<ClefVposFn>,
    /// Slot 739: `pd_clef_vrope` - the 2D vision rope (row / column pairs of
    /// a 72-wide head) on q and k of the fused qkv rows.
    pub clef_vrope: Option<ClefVropeFn>,
    /// Slot 740: `pd_clef_vattn` - bidirectional 3xTF32 attention at
    /// head_dim 72 within each image of a pass.
    pub clef_vattn: Option<ClefVattnFn>,
    /// Slot 741: `pd_clef_gemm_q8` - the GGUF backbone's projections: slot
    /// 733's two-part split against Q8_0 repacked as int8 rows `[N][K]` and
    /// the file's f16 block scales `[K/32][N]`.
    pub clef_gemm_q8: Option<ClefGemmQ8Fn>,
    /// Slot 742: `pd_clef_lex_mean_q8` - slot 726's lexical mean over Q8_0
    /// table rows as stored (the GGUF's output embedding).
    pub clef_lex_mean_q8: Option<ClefLexMeanFn>,
    /// Slot 743: `pd_q8_0_moe_up_relu2_mma` - `q8_0_moe_gate_up_mma`'s
    /// single-plane relu(up)^2 twin (nemotron_h_moe's routed experts, and its
    /// shared expert as a one-expert sorted MoE): same sorted layout and
    /// fq/fs handshake, bitwise vs the dp4a `q8_0_moe_up_relu2_sorted` +
    /// `quantize_q8` pair it replaces. in_dim % 32 == 0, ff % 32 == 0.
    pub q8_0_moe_up_relu2_mma: Option<Q8MoeUpRelu2MmaFn>,
    /// Slot 744: `pd_attn_rows_partial_pow2` - slot 683's per-row fixed-split
    /// law with the split SIZE a pure function of the row's key count n:
    /// max(256, next_pow2(ceil(n / n_splits))), so a shallow context fills
    /// the die while a decode row and the verify row at its position still
    /// attend bit for bit alike. n_splits is the budget and the launched
    /// count; callers keep each group inside one size bucket.
    pub attn_rows_partial_pow2: Option<AttnRowsPartialFn>,
    /// Slot 745: `pd_attn_rows_partial_kh` - the rows partial with every
    /// row's keys split across two warps (each its own online softmax over
    /// half of every 32-key tile, folded in f32 at the split's end): the
    /// one-warp kernel's split-f16 class and split laws (683's fixed or
    /// 744's pow2 via `split_keys`), a different fixed fold, still a row's
    /// own law. e4m3 paged pools only, <= 6 rows a group; `max_rows` sizes
    /// the block (64 threads a row).
    pub attn_rows_partial_kh: Option<AttnRowsPartialKhFn>,
    /// Slot 746: `pd_mamba2_scan_seq_keep_f16` - slot 444's verify walk
    /// without per-row snapshots: `state` is read and left as it was (the
    /// pre-round state until the commit), y as 444's, and each row's x | B |
    /// raw dt lands in `keep` [n_tokens, H*hd + G*S + H] f32 for the replay.
    pub mamba2_scan_seq_keep_f16: Option<Mamba2ScanSeqKeepF16Fn>,
    /// Slot 747: `pd_mamba2_rescan_f16` - replays kept rows (746) from a
    /// state in one launch, one descriptor of six u64 words {src, dst, keep,
    /// A, dt_bias, rows} a replay: dst ends where 444's snap row `rows - 1`
    /// would, bit for bit; src == dst replays in place.
    pub mamba2_rescan_f16: Option<Mamba2RescanF16Fn>,
    /// Slot 748: `pd_moe_topk_logit_sigmoid_batch` - Kolibri 1's router:
    /// top-k SELECTED on the raw logits + `exp_probs_b`, weighted by
    /// sigmoid(selected raw logit) * routed_scale, never renormalized (the
    /// Laguna router `moe_topk_sigmoid_batch` selects on sigmoid + bias). Up
    /// to 512 experts, k <= 16; same arguments as `moe_topk_sigmoid_batch`.
    pub moe_topk_logit_sigmoid_batch: Option<MoeTopkSigmoidBatchFn>,
    /// Slot 749: `pd_kquant_moe_down_mma_b16` - `kquant_moe_down_mma` with
    /// each weighted (token, slot) partial rounded to bf16 at the store, so
    /// `part` holds rows * n_active * embd bf16 (half the f32 plane's bytes);
    /// `moe_slot_combine_bf16` folds it in f32, fixed slot order.
    pub kquant_moe_down_mma_b16: Option<KquantMoeDownMmaFn>,
    /// Slot 750: `pd_kquant_gemm_w4a8_pipe3` - the Q4_K prefill tile with its
    /// activation tile double-buffered on the cp.async ring (pipe2 loads it
    /// synchronously in front of every half's barrier); byte-identical to
    /// `kquant_gemm_w4a8_pipe2`, which it hands every other type to. Same
    /// arguments as pipe2.
    pub kquant_gemm_w4a8_pipe3: Option<KquantGemmW4a8Fn>,
    /// Slot 751: `pd_sam3_patch_rows` - u8 RGB pictures at side x side ->
    /// SAM 3's patch GEMM rows, f16, in WINDOW-MAJOR row order (window r / 576,
    /// cell r % 576), normalized as torchvision does it - (u8 * f32(1/255) -
    /// 0.5) / 0.5, each step rounded - and K zero-padded to kp.
    /// (pixels, out, pics, side, patch, win, ch, kp, stream).
    pub sam3_patch_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 752: `pd_sam3_qkv_split_rope_h` - slot 621 with k's bias and the
    /// rope on every row, row t of a chip_rows-row cos/sin table [.][hd/2];
    /// q scaled by qscale before its round. (qkv, bq, bk, bv, cos, sin, q, k,
    /// v, d, hd, rows, chip_rows, qscale, stream).
    pub sam3_qkv_split_rope_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 753: `pd_sam3_rows_to_raster_h` - window-major f32 rows -> raster
    /// f16 rows (row = y * g + x), SAM 3's trunk exit to its necks.
    /// (x, out, pics, g, win, d, stream).
    pub sam3_rows_to_raster_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 754: `pd_sam3_convt2_bias_h` - a 2x2 / stride-2 transposed conv's
    /// depth-to-space off its GEMM's f32 landing [pics][h*w][4*C] (tap-major
    /// rows) + bias, erf GELU when `gelu` != 0, f16 raster out [pics][2h][2w][C].
    /// (g, bias, out, pics, h, w, C, gelu, stream).
    pub sam3_convt2_bias_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 755: `pd_f16_gemm_h_gelu_tanh` - slot 624 with the tanh-approximate
    /// GELU (SAM 3's ViT fc1, cuBLASLt's GELU epilogue in Meta's inference).
    /// (w, x, y, bias, in_dim, out_dim, batch, stream).
    pub f16_gemm_h_gelu_tanh: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 756: `pd_bf16_gemm_pf` - the bf16 GEMM at prefill widths, with
    /// `bf16_gemm_mma`'s arguments except that `x` is the rows already
    /// narrowed to bf16 (`convert_f32_bf16`): both operands ride the cp.async
    /// ring and the grid walks batch tiles fastest in ~8 MB groups, so a
    /// plane past L2 streams once a group. Bit-identical to the unsplit
    /// plain tile; -2 on a ragged in_dim.
    pub bf16_gemm_pf: Option<Bf16GemmF32Fn>,
    /// Slot 757: `pd_bf16_qkv_gemm_pf` - the fused q|k|v twin of slot 756,
    /// `bf16_qkv_gemm_mma`'s arguments with `x` as bf16 rows.
    pub bf16_qkv_gemm_pf: Option<Bf16QkvGemmFn>,
    /// Slot 758: `pd_nvf4_moe_down_bs_b16` - `nvf4_moe_down_bs` with each
    /// weighted (token, slot) partial rounded to bf16 at the store, so `part`
    /// holds rows * np * embd bf16 (half the f32 plane);
    /// `moe_slot_combine_bf16` folds it in f32, fixed slot order, onto the
    /// residual it is handed. Packed-fp4 tensor-core dies only (rc 801
    /// elsewhere - the caller keeps the f32 entry).
    pub nvf4_moe_down_bs_b16: Option<Nvf4MoeDownBsFn>,
    /// Slot 759: `pd_sam3_text_attn_h` - causal self-attention over SAM 3's
    /// 32-token CLIP prompts: f16 planes [prompts][T][H][hd] (q pre-scaled),
    /// one block a (prompt, head), f32 softmax in key order. T <= 64, hd <= 64.
    /// (q, k, v, out, prompts, T, H, hd, stream).
    pub sam3_text_attn_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 760: `pd_sam3_seam_h` - every detector residual seam: x (+ proj + bias), pre/post LayerNorm or none, f16 out and f16 out + pos[row % period] (none past npos).
    /// (x, proj, bias, w, b, pos, out, outq, rows, n, period, npos, eps, flags, stream).
    pub sam3_seam_h: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 761: `pd_sam3_box_attn_h` - the decoder's image cross-attention with the factorized box bias by[q][y][h] + bx[q][x][h] on its scores; rows past nbias unbiased.
    /// (q, k, v, bx, by, out, nq, nk, H, hd, gh, gw, nbias, stream).
    pub sam3_box_attn_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 762: `pd_sam3_rpb_tables` - the two box-bias tables (log mode) for the reference boxes, f32.
    /// (ref, w1x, b1x, w2x, b2x, w1y, b1y, w2y, b2y, tx, ty, nq, gh, gw, hid, H, stream).
    pub sam3_rpb_tables: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 763: `pd_sam3_box_sine` - sine embeddings of boxes, f16: mode 0 the decoder query position [y|x|w|h], mode 1 the geometry box encoding [y|x|h|w raw].
    /// (boxes, out, n, npf, mode, ld, temperature, stream).
    pub sam3_box_sine: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 764: `pd_sam3_box_refine` - ref = sigmoid(delta + bias + inverse_sigmoid(ref)) in place, Meta's inverse sigmoid (eps 1e-3).
    /// (ref, delta, bias, n, ld, stream).
    pub sam3_box_refine: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 765: `pd_sam3_roi_align` - torchvision roi_align, aligned=False, adaptive sampling, NHWC f32 in, [n][C][p][p] f16 out.
    /// (feat, boxes, out, n, H, W, C, pooled, stream).
    pub sam3_roi_align: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 766: `pd_sam3_gn_relu_f16` - slot 613 with ReLU in place of GELU.
    /// (x, xb, w, b, out, part, stat, chips, P, C, G, eps, stream).
    pub sam3_gn_relu_f16: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 767: `pd_sam3_up2_add_h` - the pixel decoder seam: f16(skip + nearest x2 (prev)).
    /// (prev, skip, out, pics, h, w, C, stream).
    pub sam3_up2_add_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 768: `pd_sam3_score` - the dot-product scorer's clamp(scale * hp . pp) and sigmoid(logit) * sigmoid(presence).
    /// (hp, pp, presence, logit, prob, nq, d, scale, clamp, stream).
    pub sam3_score: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 769: `pd_f16_gemm_h_bias` - the f16 landing with an optional bias added before its round.
    /// (w, x, y, bias, in_dim, out_dim, batch, stream).
    pub f16_gemm_h_bias: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 770: `pd_sam3_resize_aa_u8` - torchvision's antialiased bilinear resize of a u8 HWC
    /// picture, to the bit (f32, torch's weights and walk, round half to even). (src, dst, H, W,
    /// OH, OW, C, stream).
    pub sam3_resize_aa_u8: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 771: `pd_sam3_mask_up` - query q's 288^2 mask logits bilinear to the picture, sigmoid >
    /// 0.5, u8 0/1 column-major [W][H]. (logits, out, side, nq, q, H, W, stream).
    pub sam3_mask_up: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 772: `pd_sam3_rle` - COCO RLE of a column-major 0/1 mask: zeros first, alternating run
    /// lengths; nruns 0xffffffff past cap. (mask, starts, counts, nruns, n, cap, stream).
    pub sam3_rle: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 773: `pd_bf16_qkv_gemv_mr` - q|k|v off the load-time-fused plane
    /// in one decode-band (2..=8 rows) multi-row GEMV launch, each output row
    /// routed to its segment plane; per row the plain `bf16_gemv_mr_f32`
    /// arithmetic. `bf16_qkv_gemm_mma`'s arguments; -2 outside the band.
    pub bf16_qkv_gemv_mr: Option<Bf16QkvGemmFn>,
    /// Slot 774: `pd_sam3_box_attn_mma` - slot 761 on the tensor cores: the keys split across
    /// `nsplit` runs of grid-row pairs and folded in order; `part` is `[nsplit][nq][H][hd + 2]`
    /// f32 scratch, unread at nsplit 1. hd 32 and gw 72 only (SAM 3's detector).
    /// (q, k, v, bx, by, part, out, nq, H, hd, gh, gw, nbias, nsplit, stream).
    pub sam3_box_attn_mma: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 775: `pd_f16_conv3_gemm` - a 3x3 / stride 1 / pad 1 convolution as one GEMM with the
    /// im2row gathered in the stage: bit-identical to `pd_dp_im2row3` + `pd_f16_gemm` on cc 8.6.
    /// `src` f16 `[chips][src_chip_rows][C]`, `w` `[out_dim][9 C]` tap-major, `y` f32
    /// `[chips * H * W][out_dim]`, `bias` f32 `[out_dim]` or null. C % 8 == 0.
    /// (w, src, y, bias, chips, H, W, C, out_dim, src_chip_rows, stream).
    pub f16_conv3_gemm: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 776: `pd_f16_gemm_qkv_rope` - the q|k|v projection landed as the three half planes
    /// the attention eats: the three biases, the rotate-half rope on q and k from
    /// `[chip_rows][hd / 2]` tables (null = none) and q's scale - the split kernel's (slot 752)
    /// arithmetic on the f32 accumulator. hd 64, d % 128 == 0.
    /// (w, x, q, k, v, bias, cs, sn, in_dim, d, hd, batch, chip_rows, qscale, stream).
    pub f16_gemm_qkv_rope: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 777: `pd_rmsnorm_add_scale_norm` - a sandwich block's post-norm
    /// (`x += rmsnorm(proj) * w_post * s`) fused with the next norm
    /// (`xn = rmsnorm(x) * w_pre`), with an optional bf16 copy of xn (the
    /// prefill pair's input) and an optional f32 xn: (x, proj, w_post,
    /// w_pre, xn, x16, n, eps, s, rows, stream). Bit-identical to
    /// `rmsnorm_add_scale` + `rmsnorm_batch` (+ `convert_f32_bf16`); -2
    /// outside rows >= 256 with n % 4 and aligned planes.
    pub rmsnorm_add_scale_norm: Option<RmsnormAddScaleNormFn>,
    /// Slot 778: `pd_sam3_point_pe` - random-Fourier point features (`[sin, cos]` of `2pi((2xy-1) G)`) plus the label's embedding:
    /// -1 padding (replaced by not_a_point), 0..3 point_embed added, `labels` null the plain pe.
    /// (xy, labels, g, emb, nap, out, n, nf, stream).
    pub sam3_point_pe: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 779: `pd_sam3_mask_down` - one stage of the mask prompt's downscaling: Conv2d k2 s2 -> LayerNorm2d -> GELU(erf), the
    /// input a column of a channel-last plane (clamped when clamp > 0).
    /// (in, w, b, lw, lb, out, H, W, cin, cout, in_stride, in_off, clamp, eps, out16, stream).
    pub sam3_mask_down: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 780: `pd_sam3_up_skip` - the mask decoder's upscaling seam: convT 2x2/s2 depth-to-space (754's layout) + bias + skip,
    /// then LayerNorm2d when `lw` is given, then GELU(erf); f16 or f32 out.
    /// (g, bias, skip, lw, lb, out, h, w, C, eps, out16, stream).
    pub sam3_up_skip: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 781: `pd_sam3_mlp3_rows` - a 3-layer MLP (Linear, ReLU, Linear, ReLU, Linear, optional sigmoid) a row, row r reading its
    /// weights at r * stride; f32 out and optionally f16.
    /// (x, w1, b1, w2, b2, w3, b3, out, out16, rows, in, hid, od, ws1, ws2, ws3, wsb, wsb3, sig, stream).
    pub sam3_mlp3_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 782: `pd_sam3_mask_stats` - the single-mask stability count: `counts[0]` = #(v > delta), `counts[1]` = #(v > -delta) over
    /// column k of a `[px][nm]` logits plane. (m, counts, px, nm, k, delta, stream).
    pub sam3_mask_stats: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 783: `pd_sam3_fill_holes` - Meta's hole fill: 8-connected background components (logit <= 0) of at most `max_area` pixels
    /// in column k of a side^2 `[px][nm]` plane become logit 10, in place; `lab` / `area` u32
    /// scratch of side^2. (m, lab, area, side, nm, k, max_area, stream).
    pub sam3_fill_holes: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 784: `pd_sam3_mem_down3` - one small stage of SAM 3's memory-encoder mask downsampler,
    /// Conv2d(k3, s2, p1) -> LayerNorm2d -> GELU(erf), for `nb` objects. mode 0 reads a channel-last
    /// f32 `[nb][H][W][cin]` plane; modes 1 / 2 read the objects' `[nb][sh][sw]` logits (sigmoid /
    /// binarized, then * 20 - 10, bilinear to H x W). Out `[nb][H/2][W/2][cout]` f32 or f16; cout 4
    /// or 16. (in, w, b, lw, lb, out, nb, H, W, cin, cout, mode, sh, sw, eps, out16, stream).
    pub sam3_mem_down3: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 785: `pd_f16_conv3s2_gemm` - slot 775's implicit 3x3 conv at stride 2: H x W is the
    /// OUTPUT grid of a 2H x 2W source (`src_chip_rows >= 4 H W`). Same arguments as 775.
    pub f16_conv3s2_gemm: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 786: `pd_sam3_dwconv7_ln_h` - depthwise Conv2d(k7, p3) + bias -> LayerNorm2d over
    /// `[nb][H][W][C]` f32, f16 out; `w` tap-major `[49][C]`. C a multiple of 32, <= 1024.
    /// (in, w, b, lw, lb, out, nb, H, W, C, eps, stream).
    pub sam3_dwconv7_ln_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 787: `pd_sam3_ln_gelu_h` - LayerNorm2d -> GELU(erf) over `[rows][n]` f32, f16 out; n a
    /// multiple of 32, <= 1024. (in, lw, lb, out, rows, n, eps, stream).
    pub sam3_ln_gelu_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 788: `pd_sam3_rope_rows_h` - f32 rows `[rows][in_stride]` from column `in_off`, `d`
    /// wide, to f16 `[rows][d]`: rotate-half rope (pairs j, j + d/2) on the first `nrope` rows of
    /// each `group`, table row `(r % group) % period` of `[period][d/2]` cs / sn, then `* scale`.
    /// cs null = a plain convert. (in, out, cs, sn, rows, in_stride, in_off, d, group, nrope,
    /// period, scale, stream).
    pub sam3_rope_rows_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 789: `pd_sam3_mem_attn_h` - one-head attention for `ngroups` groups: q
    /// `[g][nq][256]` f16 pre-scaled, k `[g][nk][256]`, v rows of `dv` (64 or 128) at stride
    /// `ldv`, out rows of `dv` at stride `ldo`. (q, k, v, out, nq, nk, ngroups, dv, ldv, ldo,
    /// stream).
    pub sam3_mem_attn_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 790: `pd_sam3_bank_mem_rows` - one memory frame's bf16 rows `[rows][64]` to the
    /// memory attention's f16 key input `m + (pos + tpos)` (`pos` f32 `[rows][64]`, `tpos` f32
    /// `[64]`) and value `m`. (mem, pos, tpos, kin, v, rows, stream).
    pub sam3_bank_mem_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 791: `pd_sam3_bank_ptr_rows` - `np` object pointers (f32 `[*][256]` pool rows
    /// `meta[0..np]`, distances `meta[np..2np]`) to 4 f16 tokens of 64 each: the value, and the
    /// key input with `Linear(256 -> 64)` (`w` `[64][256]`, `b`) over the 1-D sine of
    /// `distance / tmax` added. (pool, meta, w, b, kin, v, np, tmax, stream).
    pub sam3_bank_ptr_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 792: `pd_sam3_mask_bits` - n f32 planes (`stride` apart) as bitplanes `[n][ceil(px/32)]` (> 0) and their areas. (planes, bits, area, stride, n, px, stream).
    pub sam3_mask_bits: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 793: `pd_sam3_mask_pairs` - the pairwise intersections `[na][nb]` of two bitplane sets. (a, b, inter, words, na, nb, stream).
    pub sam3_mask_pairs: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 794: `pd_sam3_mask_clean` - Meta's `fill_holes_in_mask_scores` on n planes: 8-connected background components of at most `max_area` take `hole_val`, then foreground ones of at most `min(fg / 2, max_area)` take `sprinkle_val`. (planes, lab, area, tot, stride, side, n, max_area, hole_val, sprinkle_val, stream).
    pub sam3_mask_clean: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            u32,
            u32,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 795: `pd_sam3_mask_set` - a plane of `n` floats set to `val` (mode 0) or clamped to at most `val` (mode 1). (plane, n, val, mode, stream).
    pub sam3_mask_set: Option<
        unsafe extern "C" fn(*mut core::ffi::c_void, u64, f32, u32, *mut core::ffi::c_void) -> i32,
    >,
    /// Slot 796: `pd_sam3_mask_up2` - slot 771's bilinear mask upsample with a threshold mode: 0 sigmoid > 0.5, 1 logit > 0 (Meta's video outputs). (logits, out, side, nq, q, H, W, mode, stream).
    pub sam3_mask_up2: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 797: `pd_sam3_mask_owner` - one owner a pixel over n u8 masks: the highest-scoring covering mask (the first on a tie) keeps it, when its score is positive. (masks, scores, n, px, stream).
    pub sam3_mask_owner: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 798: `pd_sam3_mask_boxes` - each column-major u8 mask's `{x0, y0, x1, y1, area}` (extremes inclusive). (masks, out, n, H, W, stream).
    pub sam3_mask_boxes: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 799: `pd_sam3_pil_coeffs` - Pillow's bilinear taps for one axis: bounds `[out][2]`, fixed-point weights `[out][ksize]`. (bounds, kk, in_size, out_size, ksize, stream).
    pub sam3_pil_coeffs: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 800: `pd_sam3_pil_pass` - one Pillow resample pass over a u8 HWC picture, axis 0 horizontal, 1 vertical. (src, dst, bounds, kk, rows, in_size, out_size, ch, ksize, axis, stream).
    pub sam3_pil_pass: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 801: `pd_sam3_patch_rows_norm` - slot 751's patch stem with a normalization: 0 the picture processor's, 1 Meta's video frames' (fp16 storage, fp16 normalize). (pixels, out, pics, side, patch, win, ch, kp, norm, stream).
    pub sam3_patch_rows_norm: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 802: `pd_sam3_mask_pick` - column `q` of a pixel-major `[px][nq]` plane as a plane of its own. (src, dst, px, nq, q, stream).
    pub sam3_mask_pick: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 803: `pd_sam3_resize_f32` - f32 planes resized as torch's bilinear (aa 0) or antialiased bilinear (aa 1), then as is (mode 0) or `v > thr ? hi : lo` (mode 1). (src, dst, n, ih, iw, oh, ow, istride, ostride, aa, mode, thr, lo, hi, stream).
    pub sam3_resize_f32: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u64,
            u64,
            u32,
            u32,
            f32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 804: `pd_sam3_mask_down4` - the tracker's mask_downsample, Conv2d(1, 1, k4, s4) + bias, `4s x 4s` planes to `s x s`. (src, dst, w, b, n, s, istride, ostride, stream).
    pub sam3_mask_down4: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u64,
            u64,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 805: `pd_sam3_nonoverlap` - Meta's pixel-wise non-overlap across n planes: areas before / after into `counts` (`[n][2]`, or null), the losers clamped to at most -10 when `write`. (planes, counts, stride, n, px, write, stream).
    pub sam3_nonoverlap: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 806: `pd_eg2_rms` - EmbeddingGemma 2's batch-invariant row norm,
    /// `rmsnorm(x * scale) * w` over `[n_rows][512]` f32, one fixed-shape
    /// block a row, into f32 `out` and/or the mmq-quantized `yq` (either
    /// nullable, not both); `ple_tokens` > 0 writes the PLE planes
    /// layer-major (`n_rows = 24 * ple_tokens`, f32 only). (x, w, out, yq,
    /// n_rows, ple_tokens, scale, eps, stream)
    pub eg2_rms: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 807: `pd_eg2_sandwich` - `x = (x + rmsnorm(proj) * wpost) * s`
    /// over `[rows][512]`, then `xn = rmsnorm(x) * wnext` when `wnext` is
    /// set; `xn` (f32, needs wnext) and `yq` (mmq layout of xn, or of x
    /// without wnext) are each nullable. (x, proj, wpost, wnext, xn, yq,
    /// rows, s, eps, stream)
    pub eg2_sandwich: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 808: `pd_eg2_heads` - q/k/v RMS norm (q and k weighted) and
    /// split-half rope off the fused `[rows][stride]` f32 landing (q at 0, k
    /// at 4 hd, v at 4 hd + 512) into f16 q `[rows][4][hd]` and k / v
    /// `[rows][512 / hd][hd]`; angle `pos * theta_scale^i`. hd 256 or 512.
    /// (qkv, pos, qw, kw, q16, k16, v16, rows, stride, head_dim,
    /// theta_scale, eps, stream)
    pub eg2_heads: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 809: `pd_eg2_attn` - bidirectional attention over packed
    /// sequences (`cu` row offsets), f16 q/k/v from slot 808, f32 out
    /// `[rows][4][hd]`; `tiles` = `(seq << 12) | tile` per 64 query rows at
    /// hd 256, per 16 at hd 512; window 0 = full, else |i - j| <= window.
    /// (q16, k16, v16, cu, tiles, n_tiles, out, head_dim, window, stream)
    pub eg2_attn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 810: `pd_eg2_pool` - mean pool `[rows][768]` token outputs per
    /// sequence, L2-normalize the first `dims` (128 / 256 / 512 / 768) into
    /// `[n_seq][dims]`. (tok, cu, n_seq, dims, out, stream)
    pub eg2_pool: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 811: `pd_eg2_gemm_rows` - the small-pass Q8_0 GEMM over the
    /// repacked rows and mmq-quantized activations, `y [batch][out]`, GEMV
    /// shaped (a 32-token group's activations staged once a block, warps
    /// streaming whole weight rows, a lane a token), in a multiple of 512
    /// up to 2048; bit-identical per output to the mmq tile (same
    /// block-order f32 accumulate of exact int dots).
    /// (data, scale, yq, y, in_dim, out_dim, batch, stream)
    pub eg2_gemm_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 812: `pd_eg2_geglu_q` - `gelu_tanh(gate) * up` of `in_dim`-wide
    /// rows at row stride `ld` straight into the mmq layout (the fused
    /// gate|up landing, the PLE gate). (gate, up, ld, yq, in_dim, batch,
    /// stream)
    pub eg2_geglu_q: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 813: `pd_eg2a_mel` - the audio frontend: one log-mel frame a CTA
    /// (320-sample periodic-Hann frames every 160 samples, the clip left-padded
    /// by 160, 512-point FFT magnitudes, 128 HTK triangles, `ln(mel + 1e-3)` or
    /// with `llama_floor` `ln(max(mel, 1e-3))`). (pcm, n, window, fb, spans,
    /// twiddle, out, frames, llama_floor, stream)
    pub eg2a_mel: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 814: `pd_eg2a_sscp` - one subsampling layer: conv 3x3 stride 2 pad
    /// 1 over `[t][f][c_in]`, LayerNorm over the channels (weight, no bias),
    /// ReLU, into `[t'][f'][c_out]` (c_out 128 or 32). (in, w, nw, out, t_in,
    /// f_in, c_in, c_out, eps, stream)
    pub eg2a_sscp: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 815: `pd_eg2a_rows` - the audio tower's residual seam over
    /// 1024-wide rows: fold a clamped (optionally RMS-normed, scaled) sublayer
    /// output into `x`, optionally the block's closing norm, optionally the
    /// next GEMM's clamped f16 input. (x, y, y_lo, y_hi, post_w, y_scale,
    /// out_w, next_norm, next_w, n_lo, n_hi, x16, rows, eps, stream)
    pub eg2a_rows: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            f32,
            f32,
            *const core::ffi::c_void,
            f32,
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            f32,
            f32,
            *mut core::ffi::c_void,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 816: `pd_eg2a_act` - clamp, optional SiLU, clamp, f16 - one clipped
    /// linear's output into the next one's input. (y, out, total, lo, hi, silu,
    /// lo2, hi2, stream)
    pub eg2a_act: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            f32,
            f32,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 817: `pd_eg2a_attn` - the audio tower's chunked local attention: a
    /// causal window of 12 keys per row, Transformer-XL relative positions,
    /// tanh softcap, over the fused q|k|v landing, into the output projection's
    /// clamped f16 input. `lims` (host) = q, k, v, out clamp pairs. (qkv, rel,
    /// pds, out, rows, lims, q_scale, k_scale, cap, stream)
    pub eg2a_attn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *const f32,
            f32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 818: `pd_eg2a_conv` - the conv module's middle: GLU of the clamped
    /// pointwise landing, causal depthwise conv (kernel 5), RMS norm, SiLU,
    /// into the next pointwise linear's clamped f16 input. (g, dw, nw, out,
    /// rows, g_lo, g_hi, n_lo, n_hi, eps, stream)
    pub eg2a_conv: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 819: `pd_eg2a_out` - the audio tower's output seam: `y + bias`,
    /// weightless RMS norm, f16. (y, bias, out, rows, n, eps, stream)
    pub eg2a_out: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 820: `pd_g4v_patchify` - the gemma4v tower's patchify on the
    /// device: a resized u8 RGB picture into f16 im2row patches (`2 * (u8 /
    /// 255) - 1`, the host's arithmetic). (rgb, out, tw, th, patch, stream)
    pub g4v_patchify: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 821: `pd_g4v_pos_norm` - `x += pos_x[cx] + pos_y[cy]` (the
    /// picture's own table rows), then ln1(x) as f16 - bit-identical to the
    /// unfused add + rmsnorm_batch + convert. -2 outside the double-float norm
    /// mode. (x, pos, w, out16, gw, rows, n, eps, stream)
    pub g4v_pos_norm: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 822: `pd_g4v_heads` - per (row, head): q / k / v RMS norms (q, k
    /// weighted), the 2-D NEOX rope on q and k (angles from slot 827's table),
    /// f16 for the half attention entry - bit-identical to the unfused chain.
    /// (q, k, v, ld, qw, kw, tab, q16, k16, v16, rows, heads, hd, eps, stream)
    pub g4v_heads: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 823: `pd_g4v_post` - `x += rmsnorm(proj) * w_post`, then (with
    /// `wnext`) the next norm of x as f16 - bit-identical to the unfused
    /// rmsnorm + add + rmsnorm + convert. (x, proj, wpost, wnext, out16, rows,
    /// n, eps, stream)
    pub g4v_post: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 824: `pd_g4v_geglu` - `gelu_tanh(gate) * up` as f16 over row-
    /// strided gate / up (two planes or one landing's halves), or with
    /// `relaid` over one landing of slot 826's re-laid weight (the reference
    /// its epilogue is held to). (gate, up, ld, out, ffn, rows, relaid,
    /// stream)
    pub g4v_geglu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 825: `pd_g4v_pool` - the tower's tail on the device: 3x3 average
    /// pool times `inv`, optional standardize, weightless RMS norm, f16 - the
    /// host tail's order and rounding. (x, bias, scale, out, gw, gh, embd, inv,
    /// eps, stream)
    pub g4v_pool: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 826: `pd_f16_gemm_h_geglu_g4` - the f16 landing with Gemma 4's
    /// vision GEGLU in the epilogue: y is `[batch][out_dim / 2]` halves of
    /// `gelu_tanh(gate) * up` (pd_geglu_kernel's form) off a weight re-laid
    /// in 16-row blocks, gate rows first. Same election and K order as 618.
    /// (w, x, y, in_dim, out_dim, batch, stream)
    pub f16_gemm_h_geglu_g4: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 827: `pd_g4v_rope_table` - the 2-D NEOX rope's `(cos, sin)` per
    /// (row, pair) as `[rows][hd / 2]` float pairs, pd_rope2d_kernel's angle
    /// expression verbatim; built once a picture for slot 822. (pos_x, pos_y,
    /// tab, rows, hd, theta_scale, stream)
    pub g4v_rope_table: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 828: `pd_q8_0_gemm_mmq_s` - `q8_0_gemm_mmq`'s Q8_0 tile at a
    /// smaller output footprint, elected by grid fill for medium row counts;
    /// every output bit-identical to the 128 x 128 tile's plain tiling. No K
    /// split, no bias. (data, scale, yq, y, in_dim, out_dim, batch, stream)
    pub q8_0_gemm_mmq_s: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 829: `pd_eg2_attn_s` - slot 809's attention with each tile's
    /// warps spread over `split` blocks (1, 2 or 4), bit-identical to 809 per
    /// row; for short passes whose tile grid leaves the die idle. (q16, k16,
    /// v16, cu, tiles, n_tiles, out, head_dim, window, split, stream)
    pub eg2_attn_s: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 830: `pd_nvf4_moe_gu_swiglu_ms` - slot 631 over `moe_align_bm(64)`
    /// blocks (`nb` counts 64-row blocks): the sorted NVFP4 gate|up on a
    /// 3-deep ring whose weight lines and scale rows are prefetched to L2,
    /// every fq/fs byte equal to slot 631's for the same (token, slot).
    /// in_dim % 128 == 0, ff % 16 == 0. Arguments as slot 631.
    pub nvf4_moe_gu_swiglu_ms: Option<Nvf4MoeGuSwigluFn>,
    /// Slot 831: `pd_nvf4_moe_down_ms_b16` - slot 758 over `moe_align_bm(64)`
    /// blocks: each block's columns stay resident over the whole K while the
    /// expert's row tiles stream through one ring; every bf16 partial equal
    /// to slot 758's. ff % 256 == 0, ff <= 1024. Arguments as slot 758.
    pub nvf4_moe_down_ms_b16: Option<Nvf4MoeDownBsFn>,
    /// Slot 832: `pd_embed_gather_q8r` - `embed_gather_q8` over the REPACKED
    /// Q8_0 streams (int8 plane + f16 scale plane, block order unchanged), so
    /// a tied embedding gathers from the LM head's own plane instead of a
    /// second raw copy. Bit-identical to `embed_gather_q8` on the same table.
    /// embd % 32 == 0.
    pub embed_gather_q8r: Option<EmbedGatherQ8rFn>,
    /// Slot 833: `pd_mrope_vision_qkv_h` - the qwen-family tower's three f32
    /// q/k/v projection planes landed as `vision_attn_h`'s (slot 620) halves
    /// in one pass: `q16 = f16(rope(q + bq) * q_mul)`, `k16 = f16(rope(k +
    /// bk))`, `v16 = f16(v + bv)`. The rotation is `mrope_vision_bias`'s, so
    /// slot 620 on these halves is bit-for-bit the f32 attention's output
    /// rounded to f16. head_dim even.
    pub mrope_vision_qkv_h: Option<MropeVisionQkvHFn>,
    /// Slot 834: `pd_f16_gemm_h_gelu_tanhf` - a tower FFN up landing
    /// `y16 = f16(gelu(W x + bias))` in `gelu_bias_f16`'s tanh form: the f32
    /// up plane never lands. Bit-identical to `f16_gemm` + `gelu_bias_f16`,
    /// which it runs through the f32 `scratch` plane at shapes the fused
    /// landing cannot reproduce. bias [out_dim]; in_dim, out_dim, batch as
    /// `f16_gemm`.
    pub f16_gemm_h_gelu_tanhf: Option<F16GemmEpiScratchFn>,
    /// Slot 835: `pd_f16_gemm_bias_res` - a projection onto an f32 residual
    /// stream, `y += W x + bias` in `add_bias_res`'s order. Bit-identical to
    /// `f16_gemm` + `add_bias_res`; `scratch` as slot 834's.
    pub f16_gemm_bias_res: Option<F16GemmEpiScratchFn>,
    /// Slot 836: `pd_f16_gemm_h_silu` - the f16 landing with bias (optional) +
    /// SiLU in the epilogue, `y = f16(silu(acc + bias[m]))` - PP-DocLayoutV3's
    /// conv-BN-SiLU seams. Arguments as slot 671.
    pub f16_gemm_h_silu: Option<F16GemmHBiasFn>,
    /// Slot 837: `pd_dl_u8_to_h` - u8 -> f16 / 255, PP-DocLayoutV3's input
    /// rescale: `(src, dst, n, stream)`.
    pub dl_u8_to_h: Option<DlU8ToHFn>,
    /// Slot 838: `pd_dl_im2row_h` - k x k im2row of an NHWC half plane into
    /// `[oh * ow][kpad]` halves, tap order (ky, kx, c), zeros for the conv's
    /// padding and the K pad.
    pub dl_im2row_h: Option<DlIm2rowHFn>,
    /// Slot 839: `pd_dl_dwconv_h` - depthwise k x k conv over NHWC halves,
    /// f32 `[c][k * k]` weights + bias (BatchNorm folded), act 0 none / 1 ReLU.
    pub dl_dwconv_h: Option<DlDwconvHFn>,
    /// Slot 840: `pd_dl_maxpool2_h` - 2 x 2 / stride 1 max pool of an NHWC
    /// plane padded by one zero row and column (HGNetV2's stem pool).
    pub dl_maxpool2_h: Option<DlMaxpool2HFn>,
    /// Slot 841: `pd_dl_concat_h` - copy `[rows][c]` halves into a
    /// `[rows][ctot]` plane at channel `off`.
    pub dl_concat_h: Option<DlConcatHFn>,
    /// Slot 842: `pd_dl_up2_h` - 2x upsample of NHWC halves, mode 0 nearest /
    /// 1 bilinear (align_corners=False), plus an `add` plane when not null.
    pub dl_up2_h: Option<DlUp2HFn>,
    /// Slot 843: `pd_dl_add_h` - `dst = act(a + b)` over halves, act 0 none /
    /// 1 ReLU / 2 SiLU.
    pub dl_add_h: Option<DlAddHFn>,
    /// Slot 844: `pd_dl_rowscale_h` - `x[r][:] *= scale[r]` over halves (the
    /// encoder memory times the anchors' valid mask).
    pub dl_rowscale_h: Option<DlRowscaleHFn>,
    /// Slot 845: `pd_dl_gather_rows` - `dst[i] = src[idx[i]]` for rows of `words`
    /// 32-bit words.
    pub dl_gather_rows: Option<DlGatherRowsFn>,
    /// Slot 846: `pd_dl_mask_ref` - each query's mask box (pixels with logit
    /// > 0) as the decoder's initial reference point, f32 `[q][4]`.
    pub dl_mask_ref: Option<DlMaskRefFn>,
    /// Slot 847: `pd_dl_msda` - multi-scale deformable attention (8 heads x 32,
    /// 3 levels, 4 points, four-coordinate references), out `[q][256]` halves.
    pub dl_msda: Option<DlMsdaFn>,
    /// Slot 848: `pd_dl_ref_step` - `ref = sigmoid(delta + inverse_sigmoid(ref))`
    /// (delta optional), and `ref16 [q][8]` halves zero-padded for the query-pos head.
    pub dl_ref_step: Option<DlRefStepFn>,
    /// Slot 849: `pd_dl_order_votes` - `votes[j] = sum_{i != j} sigmoid(s[i][j]
    /// - s[j][i])` over the global pointer's `[q][q]` scores.
    pub dl_order_votes: Option<DlOrderVotesFn>,
    /// Slot 850: `pd_stop_mask_rows` - the reasoning stop mask: rows whose
    /// `par` (8 u32: active, inv_t bits, n_stops, 4 stop ids, pad) is active
    /// get `flags[row]` = stop pressure (a stop within ln 2 of the max after
    /// temperature, at the max when greedy) and their stop logits set to
    /// -inf, in place, before the sampling kernels run.
    pub stop_mask_rows: Option<StopMaskRowsFn>,
    /// Slot 851: `pd_kquant_gemm_w4a8_pipe4` - the k-quant prefill tile with
    /// no unpacked weight tile: A fragments come off the raw 4-6.6 bpw strips
    /// through ldmatrix and unpack in registers, the per-row scales expand in
    /// registers, and the activation tile rides the cp.async ring for every
    /// type (pipe3 could only afford that for Q4_K). Byte-identical to
    /// `kquant_gemm_w4a8_pipe2`, which it hands the i-quant family to. Same
    /// arguments as pipe2.
    pub kquant_gemm_w4a8_pipe4: Option<KquantGemmW4a8Fn>,
    /// Slot 852: `pd_kquant_gemm_w4a8_sb` - the k-quant small-batch (b <= 8)
    /// decode GEMM: 16-row tiles whose 8 warps each stream a round-robin K
    /// slice straight from global into mma fragments (no shared staging, no
    /// per-step barrier), partials summed once in fixed warp order; nz > 1
    /// writes `kquant_gemm_mma_ks`'s partial planes and reuses its combine.
    /// Same arguments and `part` contract as `kquant_gemm_mma_ks`, which it
    /// hands b > 8 and the i-quant family to. Reorder-equal to ks / dp4a.
    pub kquant_gemm_w4a8_sb: Option<KquantGemmMmaKsFn>,
    /// Slot 853: `pd_nasr_gemm` - Nemotron 3.5 ASR's projections: slot 722's
    /// F32-class GEMM (the activation split three ways in bf16 against the
    /// exact int8 weight) on Q8_0 kept as stored - int8 rows `[N][K]` and the
    /// file's f16 block scales `[K/32][N]` - with the conformer's epilogues:
    /// 0 store, 2 accumulate, 6 SiLU, 7 accumulate half (the macaron FFN), 8
    /// GLU over interleaved rows (`N / 2` wide), 9 ReLU.
    pub nasr_gemm: Option<NasrGemmFn>,
    /// Slot 854: `pd_nasr_sub_stem` - the x8 subsampler's causal 3x3 stride-2
    /// stem conv (1 -> 256 channels, frequency padded (2, 1)) + ReLU over a
    /// window's rows at absolute mel-frame coordinates, `[t][65][256]`.
    pub nasr_sub_stem: Option<NasrSubStemFn>,
    /// Slot 855: `pd_nasr_sub_dw` - a separable stage's causal depthwise 3x3
    /// stride-2 conv over `[t][f][256]`, ReLU on read optional (the previous
    /// pointwise GEMM's activation).
    pub nasr_sub_dw: Option<NasrSubDwFn>,
    /// Slot 856: `pd_nasr_sub_flatten` - ReLU and `[t][17][256]` ->
    /// `[t][256 * 17]`, channel-major (the reference's flatten).
    pub nasr_sub_flatten: Option<NasrSubFlattenFn>,
    /// Slot 857: `pd_nasr_attention` - Transformer-XL relative-position
    /// attention (8 heads of 128, content and position biases, the layer's
    /// relative-key table over distances -13..69) under the chunked_limited
    /// mask over every segment of a pass (`PdNasrSeg`: each stream's rows,
    /// frames, chunk and rings), keys from the stream's 56-slot K/V rings and
    /// its window's qkv rows; one CTA a (chunk, head).
    pub nasr_attention: Option<NasrAttentionFn>,
    /// Slot 858: `pd_nasr_ring_put` - each segment's last rows into its
    /// layer's rings (0 the K ring, 1 the V ring, 2 the convolution's) at
    /// slot `frame % slots`.
    pub nasr_ring_put: Option<NasrRingPutFn>,
    /// Slot 859: `pd_nasr_dwconv` - the convolution module's causal kernel-9
    /// depthwise conv (each stream's 8-slot ring of previous rows) +
    /// LayerNorm + SiLU over a pass's rows.
    pub nasr_dwconv: Option<NasrDwconvFn>,
    /// Slot 860: `pd_nasr_greedy` - the RNN-T greedy walk of up to 32 streams
    /// on one cooperative grid, products on the tensor cores at F32 class: a
    /// step scores up to 32 (stream, frame) rows against each stream's
    /// decoder state (frame-speculative - the state only changes on a token),
    /// the 10-symbol frame cap, the LSTM and projection for the streams that
    /// emitted.
    pub nasr_greedy: Option<NasrGreedyFn>,
    /// Slot 861: `pd_nasr_prompt_relu` - `y = ReLU(y + table[prompt])` per
    /// pass row, the prompt its segment's (the prompt projector's first
    /// layer, each one-hot column folded into a bias row at load).
    pub nasr_prompt_relu: Option<NasrPromptReluFn>,
    /// Slot 862: `pd_g4u_patches` - Gemma 4 12B's picture input: a resized
    /// u8 picture's 48 px patches (raster order) as 6912-wide f32 rows in
    /// the mmproj's CHW order (`c * 2304 + y * 48 + x`), scaled by the
    /// processor's 1/255 factor, through `patch_ln1` (LayerNorm with bias).
    pub g4u_patches: Option<G4uPatchesFn>,
    /// Slot 863: `pd_g4u_post` - in place over the patch projection's rows
    /// (bias already added): `patch_ln2`, the factorized position
    /// `pos_x[col] + pos_y[row]` from the `[2][pos_size][dim]` table,
    /// `pos_norm`, then the multimodal embedder's weightless RMS norm.
    pub g4u_post: Option<G4uPostFn>,
    /// Slot 864: `pd_g4u_audio` - raw 16 kHz samples as 640-sample frames
    /// (the last one zero-padded), each through the weightless RMS norm.
    pub g4u_audio: Option<G4uAudioFn>,
    /// Slot 865: `pd_q8_0_gemm_mmq_gu` - the FFN's gate and up Q8_0 mmq
    /// GEMMs in one launch, landing `glu(gate) * up` quantized in the mmq
    /// activation layout (the down GEMM's input) - bytes identical to the
    /// two `mmq_pipe` GEMMs + `quantize_q8_mmq_geglu` / `_swiglu`. `act` 0
    /// (tanh GELU) or 1 (SiLU); anything else is refused.
    pub q8_0_gemm_mmq_gu: Option<Q8GemmMmqGuFn>,
    /// Slot 866: `pd_rmsnorm_add_scale_norm_q8` - slot 777's sandwich
    /// post-norm + next norm with the next norm landed mmq-quantized in `yq`
    /// (the Q8_0 prefill GEMMs' activation layout; `xn` optional) - bytes
    /// identical to `rmsnorm_add_scale` + `rmsnorm_batch` + `quantize_q8_mmq`.
    /// Rows >= 256 and n % 128; -2 elsewhere.
    pub rmsnorm_add_scale_norm_q8: Option<RmsnormAddScaleNormQ8Fn>,
    /// Slot 867: `pd_nvf4_gemm_tc5w` - the checkpoint-plane W4A4 GEMM on
    /// tcgen05 `kind::mxf4nvf4` (sm_100a, gemm/dense_nvf4_tc5.cuh): slot 426's
    /// contract (`y = scale2 * W4.X4^T + bias`, xq/xs from the nvf4
    /// quantizers) with the weight scales pre-tiled by slot 868. `part`
    /// (`part_floats` f32) holds K-split partials; null = unsplit. NULL off
    /// cc 10.0 and without the TMA encode.
    pub nvf4_gemm_tc5w: Option<Nvf4GemmTc5wFn>,
    /// Slot 868: `pd_nvf4_tc5_tile_scales` - load-time repack of a weight
    /// plane's e4m3 scale cells into slot 867's canonical tile order
    /// (`ceil(out/128) * in/256 * 2048` bytes).
    pub nvf4_tc5_tile_scales: Option<Nvf4Tc5TileScalesFn>,
    /// Slot 869: `pd_f8_gemm_tc5x` - the W8 plane GEMM (e4m3 + ue8m0 per 32,
    /// both operands) on tcgen05 `kind::mxf8f6f4` with hardware block
    /// scaling: `f8d_gemm_mma_ks`'s contract (xq/xs from `quantize_e4m3`),
    /// `part` (`part_floats` f32) for K-split partials. NULL off cc 10.0.
    pub f8_gemm_tc5x: Option<F8GemmTc5xFn>,
    /// Slot 870: `pd_f8row_gemm_tc5x` - the per-row-scale e4m3 GEMM on the same
    /// tcgen05 pipeline: `f8row_gemm`'s contract (f32 scale per weight row and
    /// per activation row, applied in the epilogue). NULL off cc 10.0.
    pub f8row_gemm_tc5x: Option<F8rowGemmTc5xFn>,
    /// Slot 871: `pd_qwv_patchify` - the qwen-family tower's input on the
    /// device: `batch` resized `[th][tw][3]` u8 pictures (back to back) into
    /// the patch GEMM's f16 rows `[batch * n][3 * patch^2]` in the merged 2x2
    /// order, `f16((u8 / 255 - mean[c]) / std[c])` with the host chain's
    /// rounding (normalize + im2col + convert_f32_f16, bit for bit).
    pub qwv_patchify: Option<QwvPatchifyFn>,
    /// Slot 872: `pd_attn_prefill_tc5_vl` - slot 322's varlen packed prefill
    /// (same arguments) at 128-row tiles with both attention GEMMs on tcgen05
    /// in the e4m3 class (Q, K, V, P e4m3, f32 accumulate). hd 256, fp8
    /// pools, G 6. NULL off cc 10.0.
    pub attn_prefill_tc5_vl: Option<AttnPrefillTc5VlFn>,
    /// Slot 873: `pd_causal_conv1d_silu_qkv_win_qkc` - slot 446 for one
    /// RESUMED span: `x` at the span's first row, the k-1 taps before it read
    /// from the slot's conv window (`[k-1][conv_dim]`, oldest first); q/k
    /// land compact bf16, v f32 expanded. The caller updates the window.
    pub causal_conv1d_silu_qkv_win_qkc: Option<ConvSiluQkvWinQkcFn>,
    /// Slot 874: `pd_nvf4_gemm_tc5_swq` - slot 533's interleaved gate|up
    /// GEMM with the swiglu + nvf4-quant epilogue (the down GEMM's `q`
    /// `[batch, ff/2]` / `qs` `[batch, ff/16]`, no f32 landing) on tcgen05,
    /// reading the tc5w-tiled weight scales. NULL off cc 10.0.
    pub nvf4_gemm_tc5_swq: Option<Nvf4GemmTc5SwqFn>,
    /// Slot 875: `pd_conv_step_slots_qkvn` - the decode DeltaNet front in one
    /// launch: conv step over each slot's window (shifted in place) + silu +
    /// q/k/v split + q, k l2 norms + GQA widening, `x_new` rows `x_stride`
    /// floats apart. Bit-identical to `conv_step_slots_s` +
    /// `deltanet_split_gqa_norm`. k = 4 only (NotSupported otherwise).
    pub conv_step_slots_qkvn: Option<ConvStepSlotsQkvnFn>,
    /// Slot 876: `pd_add_rmsnorm_nvf4_batch` - `add_rmsnorm_batch` +
    /// `quantize_nvf4` in one launch: `x += proj`, `out` = the f32 normed
    /// row, (`q`, `qs`) its nvf4 bytes. Bit-identical to the pair;
    /// NotSupported where `add_rmsnorm_batch` would not take its register-row
    /// kernel.
    pub add_rmsnorm_nvf4_batch: Option<AddRmsnormNvf4BatchFn>,
    /// Slot 877: `pd_add_rmsnorm_e4m3_batch` - slot 876 with
    /// `quantize_e4m3`'s per-32 linear e4m3 planes (`q` `[batch, n]`, `qs`
    /// `[batch, n / 32]`). Same contract and decline rule.
    pub add_rmsnorm_e4m3_batch: Option<AddRmsnormNvf4BatchFn>,
    /// Slot 878: `pd_gated_rmsnorm_e4m3_zs` - `gated_rmsnorm_e4m3` with z
    /// read strided: row r's z at `(r / heads) * z_bstride + (r % heads) * d`
    /// floats (the decode tick's fused in-proj plane, z half). d == 128 only.
    pub gated_rmsnorm_e4m3_zs: Option<GatedRmsnormE4m3ZsFn>,
    /// Slot 879: `pd_add_rmsnorm_nvf4_batch_sw` - `add_rmsnorm_nvf4_batch` with
    /// the scales in the tcgen05 GEMM's swizzled atom layout (`qs` holds
    /// ceil(batch / 128) * 128 rows' worth); n % 64 == 0. For slot 881.
    pub add_rmsnorm_nvf4_batch_sw: Option<AddRmsnormNvf4BatchFn>,
    /// Slot 880: `pd_swiglu_fused_nvf4_il_sw` - `swiglu_fused_nvf4_il` with the
    /// scales swizzled likewise; ff % 64 == 0.
    pub swiglu_fused_nvf4_il_sw: Option<SwigluFusedNvf4Fn>,
    /// Slot 881: `pd_nvf4_gemm_tc5w_sw` - `nvf4_gemm_tc5w` reading pre-swizzled
    /// activation scales (slots 879 / 880), no swizzle launch. NotSupported at
    /// batch <= 64.
    pub nvf4_gemm_tc5w_sw: Option<Nvf4GemmTc5wFn>,
    /// Slot 882: `pd_f8_gemm_tc5x_t` - `f8_gemm_tc5x` with the weight scales
    /// pre-tiled by slot 883: both operands' scale tiles by bulk copy, the same
    /// bits. NotSupported at batch <= 64.
    pub f8_gemm_tc5x_t: Option<F8GemmTc5xFn>,
    /// Slot 883: `pd_f8_tc5_tile_scales` (scale, tiled, in, out, stream) - a W8
    /// plane's ue8m0 cells into slot 882's tile order; `tiled` holds
    /// ceil(out / 128) * (in / 128) * 512 bytes.
    pub f8_tc5_tile_scales: Option<Nvf4Tc5TileScalesFn>,
    /// Slot 884: `pd_add_rmsnorm_e4m3_batch_sw` - slot 877 with the scales in
    /// the tcgen05 GEMM's swizzled atom layout (`qs` holds ceil(batch / 128) *
    /// 128 rows' worth) for slot 887. n % 128 == 0.
    pub add_rmsnorm_e4m3_batch_sw: Option<AddRmsnormNvf4BatchFn>,
    /// Slot 885: `pd_gated_rmsnorm_e4m3_zs_sw` - slot 878 with the scales
    /// swizzled for the out-proj GEMM (`n_w` = its in_dim / 128).
    pub gated_rmsnorm_e4m3_zs_sw: Option<GatedRmsnormE4m3ZsSwFn>,
    /// Slot 886: `pd_quantize_e4m3_sw` (x, q, scale, n_row, rows, stream) -
    /// `quantize_e4m3` with the scales swizzled; n_row % 128 == 0.
    pub quantize_e4m3_sw: Option<QuantizeE4m3SwFn>,
    /// Slot 887: `pd_f8_gemm_tc5x_tsw` - slot 882 with the activation scales
    /// already swizzled (884-886): no swizzle launch, the same bits.
    /// NotSupported at batch <= 64.
    pub f8_gemm_tc5x_tsw: Option<F8GemmTc5xFn>,
    /// Slot 888: `pd_rmsnorm_e4m3_row_xn` (x, w, xn, q, rscale, n, eps, rows,
    /// stream) - `rmsnorm_e4m3_row` also landing the f32 normed row in `xn`.
    pub rmsnorm_e4m3_row_xn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 889: `pd_add_rmsnorm_e4m3_row_xn` (x, proj, w, xn, q, rscale, n,
    /// eps, rows, stream) - the same for `add_rmsnorm_e4m3_row`.
    pub add_rmsnorm_e4m3_row_xn: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 890: `pd_np_patch_u8` (canvas, out16, h, w, mean0..2, std0..2,
    /// stream) - Nemotron 3.5 Parse's pixels: an RGB8 `h` x `w` canvas (both
    /// multiples of 16) to one CLIP-normalized f16 row of 768 per 16x16 patch,
    /// (c, ky, kx) order, patches raster over the canvas.
    pub np_patch_u8: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 891: `pd_np_pen_argmax` (logits, seen, row_slot, extra, n_extra,
    /// penalty, vocab, words, rows, write_back, out_ids, stream) - the HF
    /// repetition penalty over a slot's seen-id bitmap plus `n_extra` per-row
    /// ids (`u32::MAX` = none), then the greedy pick (lowest id on ties);
    /// `write_back` leaves the penalized logits in place.
    pub np_pen_argmax: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            f32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 892: `pd_np_seen_or` (seen, slots, toks, n, words, stream) - set
    /// `toks[i]`'s bit in slot `slots[i]`'s bitmap (`words` u32 a slot).
    pub np_seen_or: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 893: `pd_np_vit_attn` (q, k, v, out, n, n_heads, in_stride, bq,
    /// bv, qscale, stream) - unmasked self-attention over one page's `n`
    /// rows at head_dim 72 exactly. q/k/v rows sit `in_stride` halves apart
    /// (the fused qkv landing reads directly); non-null `bq` makes q
    /// `(q + bq) * qscale` at its load, non-null `bv` lands in the epilogue;
    /// out `[row][head][72]` f16; cc 8.0+.
    pub np_vit_attn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 894: `pd_f16_gemm_ring` (w, x, y, bias, in_dim, out_dim, batch,
    /// epi, stream) - the f32-landing f16 GEMM on the unsplit mma rings
    /// only, never the GEMV band or the K-split, so a row's bits do not
    /// depend on how many rows share the call. `epi` 0 = `y = W x`, 1 =
    /// `y += W x + bias` (bias required); in_dim % 8 == 0.
    pub f16_gemm_ring: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 895: `pd_f16_gemm_h_swiglu` (w, x, y, in_dim, out_dim, batch,
    /// stream) - the f16 landing of `silu(gate) * up` off a gate|up weight
    /// re-laid in 16-row blocks (gate rows first), y `[batch][out / 2]`; the
    /// mma rings only, so a row's bits do not depend on the row count.
    pub f16_gemm_h_swiglu: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 896: `pd_ne_patch_u8` (canvas, out16, h, w, m0..2, s0..2,
    /// stream) - Nemotron 3.5 Embed's pixels: an RGB8 canvas (sides % 14) to
    /// one f16 row of 592 (588 + zero pad) per 14x14 patch, (c, ky, kx).
    pub ne_patch_u8: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 897: `pd_ne_rms_h` (x, w, out16, rows, d, eps, stream) - RMSNorm
    /// of f32 rows into f16, d in {1024, 2048, 4096}.
    pub ne_rms_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 898: `pd_ne_embed_rows` (src, emb, pic, out, rows, d, stream) -
    /// bf16 embedding rows widened, or (top bit) picture rows.
    pub ne_embed_rows: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 899: `pd_ne_rope_qk` (qkv, pos, cos, sin, rows, nh, nkv, hd,
    /// stride, qscale, l4_beta, l4_orig, stream) - in-place rope on the q and
    /// k heads of the fused landing, q then scaled (Llama 4's factor too).
    pub ne_rope_qk: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            f32,
            f32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 900: `pd_ne_attn` (qkv, cu, tiles, n_tiles, out, nh, nkv, hd,
    /// stream) - bidirectional packed-varlen GQA attention off the fused
    /// landing, one block a (query tile, kv head).
    pub ne_attn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 901: `pd_ne_pool` (x, cu, score, mean_out, out, n_seq, d, dims,
    /// stream) - per-sequence f64 mean, then the unit vector over `dims` or
    /// the score dot.
    pub ne_pool: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 902: `pd_ne_add_rms_h` (x, proj, w, out16, rows, d, eps,
    /// stream): `x += proj` over f32 rows, then (w non-null) slot 897's
    /// RMSNorm of the updated rows into f16.
    pub ne_add_rms_h: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 903: `pd_moe_topk_sigmoid_batch_wide` - `moe_topk_sigmoid_batch`
    /// (same arguments, same picks and weights where both fit) past 256
    /// experts / top-16: up to 512 experts, top-32. Nemotron 3.5 Super's
    /// router (512 experts, top-22).
    pub moe_topk_sigmoid_batch_wide: Option<MoeTopkSigmoidBatchFn>,
    /// Slot 904: `pd_nvl_resample` (src, dst, src_u8, lines, in, out, horiz,
    /// xmin, xsize, w, taps, ch, stream): one separable pass of torch's float
    /// antialiased bicubic over interleaved rows - `horiz` walks the taps
    /// along a row ([lines][in][ch] -> [lines][out][ch]), else down a column
    /// ([in][lines][ch] -> [out][lines][ch]); the per-output taps and f32
    /// weights come with the call. Nemotron 3.5 Super VL's processor.
    pub nvl_resample: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 905: `pd_nvl_patchify_h` (img, out, h, w, p, m0, m1, m2, s0, s1,
    /// s2, stream): an f32 HWC picture on the 0..255 scale -> (v / 255 -
    /// mean) / std, p x p patches flattened (c, ky, kx), one f16 row each.
    pub nvl_patchify_h: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 906: `pd_nvl_pos_add` (x, grid, g, m, hp, wp, d, stream): RADIO's
    /// cropped position embedding - the g x g grid bilinearly resized to
    /// m x m (align_corners=False), its top-left hp x wp corner added to the
    /// patch rows.
    pub nvl_pos_add: Option<
        unsafe extern "C" fn(
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 907: `pd_nvl_relu2` (x, n, stream): relu(x)^2 in place over f32.
    pub nvl_relu2:
        Option<unsafe extern "C" fn(*mut core::ffi::c_void, u64, *mut core::ffi::c_void) -> i32>,
    /// Slot 908: `pd_ph_linear` (x, ln_w, ln_b, mod, w, w_bf16, bias, res, gate, y, rows, in, out, eps, pro, epi, kc, vc, pos_dev, pos0, cap, esplit, hint, stream): Phonon's one-row-class linear (GEMV): y = epi(W prologue(x) + b) over BF16 or F32 weights, F32 math; prologue none / LayerNorm / LayerNorm (+affine) with adaLN modulation, epilogue none / +res / GELU-erf / SiLU / res + gate * v / the qkv rope with K/V cache writes; outputs from esplit on take no epilogue; hint = the weights' L2 policy.
    pub ph_linear: Option<PhLinearFn>,
    /// Slot 909: `pd_ph_rope_kv` (qkv, q, kc, vc, pos_dev, pos0, rows, cap, stream): Phonon's RoPE (interleaved pairs, theta 1e4, 8 heads x 64) on q/k, k/v into ring caches [cap][512] at the device-held position.
    pub ph_rope_kv: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 910: `pd_ph_attn` (q, kc, vc, part, out, ctr, pos_dev, pos0, rows, cap, window, nsplit, stream): Phonon's causal (optionally windowed) attention over the f32 ring caches, 64-key splits merged by each head's last block (ticket in ctr).
    pub ph_attn: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            *const core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 911: `pd_ph_layernorm` (x, w, b, y, rows, d, eps, stream): Phonon's LayerNorm rows (the wide passes' GEMM inputs).
    pub ph_layernorm: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 912: `pd_ph_point` (a, b, y, n, period, mode, alpha, stream): Phonon's elementwise ops: a + alpha * b (broadcast), ELU, SiLU(a + b), a * std + mean, cos/sin, y + b * a.
    pub ph_point: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u64,
            u32,
            u32,
            f32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 913: `pd_ph_im2col` (x, hist, y, rows, c, k, elu, stream): Mimi's causal conv input rows for a GEMM: k taps side by side over [hist ; x], optional ELU.
    pub ph_im2col: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 914: `pd_ph_history` (x, hist, rows, c, keep, stream): the conv history update: the last `keep` raw rows of [hist ; x].
    pub ph_history: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 915: `pd_ph_upsample` (x, hist, w, y, frames, stream): Mimi's depthwise x16 upsample (conv_transpose1d, width 32, groups 512), streamed.
    pub ph_upsample: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 916: `pd_ph_conv` (x, hist, w, bias, y, rows, cin, n, k, elu, resid, stream): Mimi's narrow causal conv straight from its input rows (no im2col plane): rows staged once a tile with their history, ELU applied; weights [n][k cin]; optional residual accumulate.
    pub ph_conv: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 917: `pd_ph_conv_gemm` (x, w, bias, y, rows, cin, n, k, resid, stream): Mimi's causal conv as the 3xTF32 GEMM (698) reading its im2col rows in place: x = [k - 1 history rows ; rows] at pitch cin, weights [n][k cin]; optional residual accumulate.
    pub ph_conv_gemm: Option<
        unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut core::ffi::c_void,
        ) -> i32,
    >,
    /// Slot 918: `pd_nvf4_moe_gu_swiglu_w16r` - the W16 expert pair's up
    /// (moe/nvf4_w16r.cuh) over ROW-MAJOR planes with a SwiGLU gate|up:
    /// routed gate/up planes + per-expert f32 factors, the shared expert's
    /// gate/up + its two factors, the 32-row sorting, bf16 rows ->
    /// `silu(g) * u` bf16 act `[rows][k * ff_r + ff_s]`. Batch-invariant.
    pub nvf4_moe_gu_swiglu_w16r: Option<Nvf4MoeGuW16rFn>,
    /// Slot 919: `pd_nvf4_moe_down_part_w16r` - its down over row-major
    /// planes: per-(token, slot) f32 partials `[rows][k + 1][embd]` with the
    /// top-k weight and expert factor folded in (slot k = the shared expert).
    pub nvf4_moe_down_part_w16r: Option<Nvf4MoeDownW16rFn>,
    /// Slot 920: `pd_nvf4_pf_gemm` - the W4A16 prefill tile (gemm/nvf4_pf.cuh):
    /// `y[c * ldy + yoff + r] = (W x_c)_r * s2` over bf16 rows `x` (row stride
    /// ldx, column offset xoff), the NVFP4 row plane decoded once a 128 x 128
    /// tile onto m16n8k16. Row-invariant (no split-K).
    pub nvf4_pf_gemm: Option<Nvf4PfGemmFn>,
    /// Slot 921: `pd_nvf4_pf_gu` - its SwiGLU twin over a gate and an up
    /// plane: `act[c * lda + aoff + ch] = bf16(silu(g * gs2) * (u * us2))`.
    pub nvf4_pf_gu: Option<Nvf4PfGuFn>,
    /// Slot 922: `pd_nvf4_pf_moe_gu` - the routed gate|up over
    /// `moe_align_bm(64)`'s blocks: `act[t * aw + slot * ff + ch]`.
    pub nvf4_pf_moe_gu: Option<Nvf4PfMoeGuFn>,
    /// Slot 923: `pd_nvf4_pf_moe_dn` - the routed down over the same blocks:
    /// per-(token, slot) bf16 partials `[rows][k][embd]`, the top-k weight and
    /// the expert factor folded in (`moe_slot_combine_bf16`'s layout).
    pub nvf4_pf_moe_dn: Option<Nvf4PfMoeDnFn>,
    /// Slot 924: `pd_add_norm16` - a prefill layer's residual tail and the
    /// next norm in one pass, with the bf16 rows the next tensor-core GEMM
    /// reads: mode 0 is `add_rmsnorm_batch` (+ the cast), mode 1 the bf16
    /// slot fold + residual add + `rmsnorm_batch` (+ the cast), each
    /// bit-identical to its launches. -2 declines (the caller keeps them).
    pub add_norm16: Option<AddNorm16Fn>,
    /// Slot 925: `pd_attn_prefill_f16_paged_o16` - slot 653 with a bf16
    /// output plane, on the f16 wide rung only (hd128 f16 pools); not
    /// supported elsewhere.
    pub attn_prefill_f16_paged_o16: Option<AttnPrefillPagedWpFn>,
    /// Slot 926: `pd_nvf4_pf_moe_gu_ne` - slot 922 with the plane's expert
    /// count, which elects its weight copy width (two k-tiles a copy below
    /// ~2.5 blocks an expert, where the expert weights stream from DRAM).
    pub nvf4_pf_moe_gu_ne: Option<Nvf4PfMoeGuNeFn>,
    /// Slot 927: `pd_nvf4_gemm_mr3` - up to three Row-plane W4A16 GEMVs
    /// (q|k|v, a gate|up pair) over the same <= 8 activation rows in one
    /// launch, each row the single-plane multi-row GEMV's bits. A plane with
    /// out_dim 0 is skipped.
    pub nvf4_gemm_mr3: Option<Nvf4GemmMr3Fn>,
    /// Slot 928: `pd_gemm_f32_tiled` - the router's exact-f32 tiled GEMM at
    /// any row count (one owner thread and K walk a logit, whatever the
    /// rows; no TF32 arm). Same signature as `gemm_f32`.
    pub gemm_f32_tiled: Option<GemmF32TiledFn>,
    /// Slot 929: `pd_qkv_norm_rope_batch_q16` - `qkv_norm_rope_batch5`'s f32
    /// NEOX arm with q landing in an f16 plane as `f16(q * qscale)`, the
    /// halves the f16 wide prefill rung forms from the f32 plane (qscale =
    /// its log2-domain Q scale); k into kn, an unnormed V left in place.
    /// cudaErrorNotSupported when the f32 entry would elect another arm.
    pub qkv_norm_rope_batch_q16: Option<QkvNormRopeQ16Fn>,
    /// Slot 930: `pd_attn_prefill_f16_paged_q16` - slot 925 reading that f16
    /// q (the same bits as 925 on the f32 plane). batch 0 is the readiness
    /// probe: 0 when the rung takes the shape, cudaErrorNotSupported else.
    pub attn_prefill_f16_paged_q16: Option<AttnPrefillPagedWpFn>,
    /// Slot 931: `pd_nvf4_pf_gemm3` - up to three slot-920 planes (q|k|v)
    /// over the same bf16 rows and in_dim in one launch, each plane its 920
    /// bits; out_dim 0 skips a plane. cudaErrorNotSupported off the register-
    /// decode arm (sm_90+), and the caller keeps three 920 launches.
    pub nvf4_pf_gemm3: Option<Nvf4PfGemm3Fn>,
    /// Slot 932: `pd_nvf4_pf_moe_gu_sh` - slot 926's routed gate|up and slot
    /// 921's shared gate|up (landing at column `aoff` of the same act rows)
    /// in one grid, each its own launch's bits. cudaErrorNotSupported off the
    /// register-decode arm.
    pub nvf4_pf_moe_gu_sh: Option<Nvf4PfMoeGuShFn>,
    /// Slot 933: `pd_nvf4_pf_moe_dn_sh` - slot 923's routed down and slot
    /// 920's shared down (reading act from column `aoff`, into `y`) in one
    /// grid, each its own launch's bits. cudaErrorNotSupported off 923's
    /// MPER-4, two-k-tile-copy arm.
    pub nvf4_pf_moe_dn_sh: Option<Nvf4PfMoeDnShFn>,
    /// Slot 934: `pd_nvf4_pf_qkv_nr` - slot 931's q|k|v grid with the q / k
    /// norm + rope (the f32 v3 arm, NEOX, head_dim 128, unnormed V) in its
    /// epilogues: q as f16 x qscale into q16 from row `dec` on (f32 into qn
    /// below it), k into kn, v as projected - each row the projection +
    /// norm + rope passes' bits. `rope` = 6 host floats (theta scale, freq
    /// scale, corr low, corr high, ext factor, mscale). cudaErrorNotSupported
    /// off the register-decode arm or under the norm + rope pins.
    pub nvf4_pf_qkv_nr: Option<Nvf4PfQkvNrFn>,
    /// Slot 935: `pd_dash_rope2d` - Unlimited-OCR-2's page-2D rope, in place on
    /// every head of q and k `[rows][n_head * 128]` and the router's q / k
    /// (`rq` / `rk`, row stride `rstride`), the router planes Gemma-RMS-normed
    /// first (`rqw` / `rkw` = 1 + w): pair j < 63 turns by `tok * inv_tok[j]`,
    /// pair 63 by the page parity, from `coords` `[rows][2]` u32 (tok, parity).
    /// (q, k, rq, rk, rqw, rkw, coords, inv_tok, rows, n_head, rstride, eps,
    /// stream)
    pub dash_rope2d: Option<DashRope2dFn>,
    /// Slot 936: `pd_dash_summary` - router block summaries: per item
    /// `[slot, blk, row0, n_chunk, n_prev, stage]` u32, the block's keys (n_prev
    /// staged rows, then n_chunk rows of `rk` at row0) summarized against
    /// `head_cls` into `kbar[slot][blk]`; `stage` copies the chunk keys into the
    /// slot's 32-row staging. (rk, rstride, staging, kbar, head_cls, items,
    /// n_items, kbar_blocks, stream)
    pub dash_summary: Option<DashSummaryFn>,
    /// Slot 937: `pd_dash_route` - per row `[slot, pos, lo, hi, nblk_m, cap]`
    /// u32: scores the remote blocks (none past `cap`) of `[lo, hi]` (every
    /// remote block when lo > hi or the clip leaves none), the top M,
    /// 1.5-entmax, the first K with their log-prior biases into `out_blk` /
    /// `out_bias` (16 a row) and `out_n`.
    /// (rq, rstride, kbar, kbar_blocks, rinfo, out_blk, out_bias, out_n, rows,
    /// local_blocks, M, K, score_scale, floor, inv_sigma, stream)
    pub dash_route: Option<DashRouteFn>,
    /// Slot 938: `pd_dash_attn_f16` - the sparse attention over the paged f16
    /// pool: per row `[slot, pos, keep, ring]` u32 (position j at pool row
    /// `j < keep ? j : keep + (j - keep) % ring`), the 128-key window plus the
    /// selected blocks with their biases, one fp32 softmax. (q, kpool, vpool,
    /// out, block_tables, bps, ainfo, sel_blk, sel_bias, sel_n, rows, n_head,
    /// scale, window, stream)
    pub dash_attn_f16: Option<DashAttnFn>,
    /// Slot 939: `pd_dash_guard` - the page-count guard on `[rows][vocab]`
    /// logits, per row mode 0 none / 1 EOS banned / 2 EOS only / 3 page token
    /// only. (logits, mode, rows, vocab, eos, page, stream)
    pub dash_guard: Option<DashGuardFn>,
    /// Slot 940: `pd_f16_gemm_h_act` - a tower FFN up landing `y16 =
    /// f16(act(W x + bias))`, act 0 = exact GELU (erf), 1 = quick GELU (`x *
    /// sigmoid(1.702 x)`): bit-identical to `f16_gemm` + bias add + the
    /// activation pass(es) + `convert_f32_f16`, which it runs through the f32
    /// `scratch` plane at shapes the fused landing cannot reproduce (slot 834's
    /// rule). (w, x, y16, bias, scratch, in_dim, out_dim, batch, act, stream)
    pub f16_gemm_h_act: Option<F16GemmHActFn>,
    /// Slot 941: `pd_qkv_bias_split` - a merged `[rows][3d]` f32 q|k|v landing
    /// split into three `[rows][d]` planes with its `[3d]` bias added: the
    /// `bias_add` and three `row_slice`s in one pass, bit-identical. d % 4 == 0.
    /// (qkv, bias, q, k, v, rows, d, stream)
    pub qkv_bias_split: Option<QkvBiasSplitFn>,
    /// Slot 942: `pd_tr_mel_norm` - Nemotron 3.5 Transcribe's per-feature
    /// log-mel normalization: each of the 128 bins over the first `valid`
    /// frames of `[frames][128]` f32 (f64 sums, unbiased variance, 1e-5 on
    /// the std), f16 out with frames past `valid` zero - eight frames a stacked
    /// encoder row. (mel, out, valid, frames, stream)
    pub tr_mel_norm: Option<TrMelNormFn>,
    /// Slot 943: `pd_tr_qk_norm_rope` - per head of a `[rows][3][heads][128]`
    /// f16 q|k|v landing, in place: LayerNorm (weight + bias) on q and on k,
    /// then the rope on the first 64 dims (rotate-half pairs c / c + 32) at
    /// `pos[row]` from the `[pos][32][cos, sin]` table. (qkv, wq, bq, wk, bk,
    /// pos, rope, rows, heads, head_dim, eps, stream)
    pub tr_qk_norm_rope: Option<TrQkNormRopeFn>,
    /// Slot 944: `pd_tr_fuse` - `f16(LN(x) * w + b + table[codes[row]])` per
    /// row: the speech encoder's states with their speaker infusion row (one
    /// of 256 activity patterns). (x, w, b, codes, table, out, rows, n, eps,
    /// stream)
    pub tr_fuse: Option<TrFuseFn>,
    /// Slot 945: `pd_f8r_moe_up_relu2` - the MTP block's FP8 expert up rows
    /// (e4m3 `[n_expert * ff][in]`, f32 per-row scales) over `rows` x `k`
    /// picks: `out[r][j][o] = relu(scale * W[idx * ff + o] . x[r])^2`, f32
    /// activations. (data, rs, idx, x, out, in, ff, k, rows, stream)
    pub f8r_moe_up_relu2: Option<F8rMoeUpRelu2Fn>,
    /// Slot 946: `pd_f8r_moe_down` - the FP8 expert down rows weighted by
    /// the picks' `w` and summed in pick order into `out [rows][hidden]`
    /// (`acc` 1 adds onto it). (data, rs, idx, w, act, out, ff, hidden, k,
    /// rows, acc, stream)
    pub f8r_moe_down: Option<F8rMoeDownFn>,
    /// Slot 947: `pd_mamba_conv_seq_runs` - `mamba_conv_seq`'s walk for every
    /// run of a verify round in one launch: `runs` holds u32 triples (slot,
    /// first row, rows); a run reads its slot's window from `win` (left
    /// alone), writes the advanced window to `win_out` (`win_elems` a slot),
    /// its conv rows into `out` at its first row. Bit-exact per run vs the
    /// window copy + `mamba_conv_seq`. (win, win_out, xbc, x_off, x_stride,
    /// w, b, out, conv_dim, k, runs, n_runs, win_elems, stream)
    pub mamba_conv_seq_runs: Option<MambaConvSeqRunsFn>,
    /// Slot 948: `pd_mamba2_scan_seq_keep_runs_f16` - slot 746's keep scan
    /// for every run of a verify round in one launch (the run table as slot
    /// 947's; `state_elems` a slot). Bit-exact per run vs slot 746.
    /// (state, state_elems, xbc, dt_raw, dt_stride, A, D, dt_bias, y, keep,
    /// runs, n_runs, n_heads, head_dim, d_state, n_groups, stream)
    pub mamba2_scan_seq_keep_runs_f16: Option<Mamba2ScanSeqKeepRunsF16Fn>,
    /// Slot 949: `pd_tr_codes` - a recording's encoder-rate speaker activity
    /// patterns from the diarizer's `[rows * 8][8]` probabilities: row r's
    /// bit s set when speaker s's eight-frame mean exceeds 0.5, rows from
    /// `valid` on 0 - the host walk's sum order, so the host's bits.
    /// (probs, codes, rows, valid, stream)
    pub tr_codes: Option<TrCodesFn>,
    /// Slot 950: `pd_diar_attention_varlen` - slot 723's attention over
    /// several windows packed in one pass: `tiles` (device) holds `n_tiles`
    /// u32 quads {first query row, queries, the window's first row, its
    /// keys}, each inside one window, cut `warps` (2 or 4) x 16 queries
    /// high. A row's bits are its window's alone. (q, k, v, out, tiles,
    /// n_tiles, warps, kvh, stream)
    pub diar_attention_varlen: Option<DiarAttentionVarlenFn>,
    /// Slot 951: `pd_f8r_moe_up_relu2_sorted` - slot 945 over expert-sorted
    /// blocks (`pd_moe_align_bm`, BM 8): a warp walks one output row of a
    /// block's expert against every token of the block, `out[r k + j][o]`
    /// as 945's bits. (data, rs, sorted_row, sorted_slot, block_expert, x,
    /// out, in, ff, k, nb, stream)
    pub f8r_moe_up_relu2_sorted: Option<F8rMoeUpRelu2SortedFn>,
    /// Slot 952: `pd_f8r_moe_down_sorted` - slot 946's per-pick scaled dots
    /// over sorted blocks into `part[r k + j][o]` (the pick weight is 953's).
    /// (data, rs, sorted_row, sorted_slot, block_expert, act, part, ff,
    /// hidden, k, nb, stream)
    pub f8r_moe_down_sorted: Option<F8rMoeDownSortedFn>,
    /// Slot 953: `pd_f8r_moe_combine` - `out[r][o] (+)= sum_j w[r][j] *
    /// part[r k + j][o]` in pick order, one fma a pick (946's sum).
    /// (part, w, out, hidden, k, rows, acc, stream)
    pub f8r_moe_combine: Option<F8rMoeCombineFn>,
    /// Slot 954: `pd_mamba2_scan_seq_runs_f16` - a prompt walk's f16 seq
    /// scans for every run of the pass in one launch (the seq walk's body a
    /// run, each slot's state read and written back); the runs the per-run
    /// entry would hand the chunked SSD scan go there from `runs_host`, one
    /// by one. `runs` (device) and `runs_host` hold the same u32 triples
    /// (slot, first row, rows). (state, state_elems, xbc, dt_raw, dt_stride,
    /// A, D, dt_bias, y, runs, runs_host, n_runs, n_heads, head_dim,
    /// d_state, n_groups, stream)
    pub mamba2_scan_seq_runs_f16: Option<Mamba2ScanSeqRunsF16Fn>,
    /// Slot 955: `pd_mamba_conv_seq_runs_chunked` - slot 947's run walk cut
    /// into 64-row chunks on grid.z (`max_rows` = the longest run sizes the
    /// grid), bit-exact with the serial walk; chunk 0 writes the advanced
    /// window, so `win == win_out` (a prompt walk, in place) is allowed.
    /// (win, win_out, xbc, x_off, x_stride, w, b, out, conv_dim, k, runs,
    /// n_runs, max_rows, win_elems, stream)
    pub mamba_conv_seq_runs_chunked: Option<MambaConvSeqRunsChunkedFn>,
    /// Slots 956-957: `pd_nvf4_moe_down_st_bf16` / `pd_nvf4_moe_down_stw_bf16`,
    /// the skinny (bm 8) and wide (bm 32) tiled down twins where token rows
    /// from `vf` on round their partials to bf16 at the store, into a bf16
    /// plane laid from the f32 plane's row `vf` on (folded by
    /// `moe_slot_combine_bf16`); the rows before `vf` keep f32. The f32
    /// twins' arguments plus `vf` after `nb`.
    pub nvf4_moe_down_st_bf16: Option<Nvf4MoeDownSplitFn>,
    pub nvf4_moe_down_stw_bf16: Option<Nvf4MoeDownSplitFn>,
    /// Slots 958-960: Transcribe's CTC timestamp head pieces (asr/
    /// transcribe.cuh). `tr_ctc_qk_norm_rope(qkv, qn_w, qn_b, kn_w, kn_b,
    /// rope, rows, heads, hd, rot, eps, stream)`: per-head LayerNorm on q and
    /// k of fused [q|k|v] f32 rows and NeoX rope on each head's first `rot`
    /// dims from a [rows][rot/2][2] (cos, sin) table. `tr_ctc_attention(qkv,
    /// out, rows, heads, hd 80, stream)`: unmasked f32 attention over the
    /// rows. `tr_ctc_lse_gather(logits, bias, rows, classes, cols, n_cols,
    /// out, stream)`: each row's log-softmax (with bias) at `cols` only.
    pub tr_ctc_qk_norm_rope: Option<TrCtcQkNormRopeFn>,
    pub tr_ctc_attention: Option<TrCtcAttentionFn>,
    pub tr_ctc_lse_gather: Option<TrCtcLseGatherFn>,
    /// Slots 961-963: Transcribe's speech encoder in the checkpoint's W8A8
    /// class (ModelOpt FP8, static per-tensor scales). `tr_w8a8_gemm(w, x,
    /// y, bias, sw, sx, inv_next, in, out, batch, epi, stream)`: e4m3 `w`
    /// `[out][in]` times e4m3 `x` `[batch][in]` into f32, landed as
    /// `sx * (sw * acc)` - epi 0 f16 `[batch][out]`, 1 `y += v + bias` on an
    /// f32 residual, 2 `e4m3(gelu(v + bias) * inv_next)`. `tr_ln_e4m3(x, w,
    /// b, out, rows, n, eps, inv, stream)`: a row LayerNorm landed as e4m3 at
    /// `inv` = 1 / scale. `tr_quant_e4m3_h(in, out, n, inv, stream)`: an f16
    /// plane to e4m3 (`n` a multiple of 8).
    pub tr_w8a8_gemm: Option<TrW8a8GemmFn>,
    pub tr_ln_e4m3: Option<TrLnE4m3Fn>,
    pub tr_quant_e4m3_h: Option<TrQuantE4m3HFn>,
    /// Slot 964: `pd_diar_gemm_p` - slot 722's GEMM with the activation's
    /// class as an argument: `parts` bf16 parts (3 slot 722's F32 class, 2
    /// to 16 significant bits, 1 the activation rounded once to bf16 - the
    /// BF16 class), `(x, w, scale, bias, y, y2, rope, K, N, M, wtype, mode,
    /// parts, stream)`.
    pub diar_gemm_p: Option<DiarGemmPFn>,
    /// Slots 965-967: the diarization encoder in the BF16 class (both GEMM
    /// operands bf16, landed so by their producers). `diar_b16_gemm(x16, w,
    /// bias, y, y2, rope, K, F, rows, epi, stream)`: epi 0 store f32, 1 GELU
    /// landed bf16, 2 accumulate into y, 3 the qkv projection's rope (F 1536,
    /// q into y2). `diar_norm_b16(x, w, b, y16, 512, rows, stream)`: slot
    /// 719's LayerNorm landed bf16. `diar_attention_b16(q, k, v, out16, rows,
    /// klen, kvh, tiles, n_tiles, warps, stream)`: slot 723 (tiles null) or
    /// 950's packed pass landed bf16.
    pub diar_b16_gemm: Option<DiarB16GemmFn>,
    pub diar_norm_b16: Option<DiarNormB16Fn>,
    pub diar_attention_b16: Option<DiarAttentionB16Fn>,
    /// Slot 968: Ripple-65B's clamped SwiGLU in place on gate,
    /// `gate = silu(min(gate, L)) * clamp(up, -L, L)`,
    /// `ripple_swiglu_clamp(gate, up, n, L, stream)`.
    pub ripple_swiglu_clamp: Option<RippleSwigluClampFn>,
    /// Slot 969: the value-residual blend `out = e + t * (x - e)` (the
    /// layer's v-projection input), `ripple_valres_mix(out, e, x, n, t,
    /// stream)`.
    pub ripple_valres_mix: Option<RippleValresMixFn>,
    /// Slot 970: `pd_nvf4_pf_gu_clamp` - slot 921's tile with Ripple's FFN
    /// clamp in the epilogue: `act = bf16(silu(min(g, L)) * clamp(u, -L,
    /// L))`; L 0 is slot 921 exactly.
    pub nvf4_pf_gu_clamp: Option<Nvf4PfGuClampFn>,
    /// Slot 971: `pd_quantize_nvf4_gs` - `quantize_nvf4` against a static
    /// per-tensor scale `gs` (ModelOpt's 1 / input_scale): block scale
    /// `e4m3(gs * amax / 6)`, elements at `gs / scale`. `(x, q, scale, n, gs,
    /// stream)`; n % 32 == 0.
    pub quantize_nvf4_gs: Option<QuantizeNvf4GsFn>,
    /// Slot 972: `pd_nvf4_gemm_f4tn64` - slot 597's tile over a 64-column
    /// batch tile (a verify round's 33..64 rows), batch <= 64; same contract
    /// and per-acc K order (bit-exact vs 430 / 597). NULL wherever 597 is.
    pub nvf4_gemm_f4tn64: Option<Nvf4GemmF4tn64Fn>,
    /// Slot 973: `pd_bf16_gemm_vb` - the bf16 dense GEMM's TMA weight arm at
    /// verify widths, `(w, x f32 [batch, in], y f32 [batch, out], in_dim,
    /// out_dim, batch, stream)`; the unsplit tile's k walk. -2 = declined
    /// (no TMA host, shape outside the box), the caller keeps its ladder.
    pub bf16_gemm_vb: Option<Bf16GemmVbFn>,
    /// Slot 974: `pd_dflash_lattice` - the DFlash2 selector's whole edge
    /// lattice (slot `dflash_select`'s edge expression for every predecessor):
    /// `(topk, pred, succ, hs, scores, ids, scale, cap, rank, k, rows, r,
    /// stream)`; scores `[blocks * (rows - 1), k, k]` (predecessor-major),
    /// ids `[blocks * (rows - 1), k]`.
    pub dflash_lattice: Option<DflashLatticeFn>,
    /// Slot 975: `pd_attn_prefill_tree` - one same-slot run of a draft
    /// tree's verify rows on the pf7rp wide rung with the ancestor mask:
    /// `(q, pool_k, pool_v, sinks, out, positions = cache slots, win_pos =
    /// logical positions, tmask = (mask, base) a row, block_tables, bps,
    /// slots, n_heads, n_kv_heads, head_dim, kv_dim, swa_window, rows, scale,
    /// kv_dtype, stream)`; -2 = declined (shape the rung does not take).
    pub attn_prefill_tree: Option<AttnPrefillTreeFn>,
    /// Slot 976: `pd_kv_tree_move` - the accepted paths' K/V rows down to
    /// their true positions in every layer, one launch: `(kp, vp, kind,
    /// layers, bt0, bps0, bt1, bps1, plan, n_groups, stride, row_bytes,
    /// stream)`; plan records `[slot, n, (src, dst) x n]` in depth order.
    pub kv_tree_move: Option<KvTreeMoveFn>,
    /// Slot 977: Inkling 2's block attention residual - per row the `ns`
    /// block states and the partial sum at unit RMS, mixed by softmax over
    /// `nq` learned queries: `(states, ns, partial, query, nq, out, rows,
    /// width, qstride, eps, stream)`; query `q`'s rows at `out + q * qstride`.
    pub inkling2_attn_res: Option<Inkling2AttnResFn>,
    /// Slot 978: the loop controller's gate input `[bf16(rms(h)),
    /// bf16(rms(m))]` a row: `(h, m, out, rows, width, eps, stream)`.
    pub inkling2_msg_cat: Option<Inkling2MsgCatFn>,
    /// Slot 979: the loop controller's mix `(1 - tanh(F z)) h + tanh(G z) m`
    /// over z = bf16(down output): `(z, F, G, h, m, out, rows, width, rank,
    /// stream)`; F / G bf16 [width][rank].
    pub inkling2_msg_mix: Option<Inkling2MsgMixFn>,
    /// Slot 980: the attention's per-head prep in place - optional bf16
    /// scale, then an L2 clip (or unit RMS), then the log scale over `pos`:
    /// `(x, rows, heads, d, stride, scale, clip, rms, eps, pos, alpha,
    /// floor, stream)`.
    pub inkling2_head_prep: Option<Inkling2HeadPrepFn>,
    /// Slot 981: the short causal conv (4 taps) with carried state over
    /// runs of one sequence each, static (`w` [C][4]) or dynamic (`w` [4][C]
    /// by lag + per-token head taps `dyn`): `(x, xstride, out, ostride, C, w,
    /// dyn, dstride, heads, state, run_off, run_slot, n_runs, max_run,
    /// stream)`; out = (x + conv) / sqrt(5) (static) or / 3 (dynamic).
    pub inkling2_sconv: Option<Inkling2SconvFn>,
    /// Slot 982: the softcapped SwiGLU `gc tanh(g / gc) sigmoid(g) uc tanh(u
    /// / uc)`: `(g, u, out, n, gc, uc, stream)`.
    pub inkling2_swiglu_cap: Option<Inkling2SwigluCapFn>,
    /// Slot 983: per-row activation quantize, NVFP4 four-over-six (fmt 0:
    /// codes, e4m3 scales, outer = amax / 1536) or MXFP8 (1: e4m3, ue8m0),
    /// optionally times gamma[row] and through bf16 first: `(x, xstride,
    /// gamma, bf16_in, fmt, q, scales, outer, rows, K, stream)`; `bf16_in`
    /// 2 (packs with slot 1006): x holds bf16 rows, read as they are (no
    /// gamma).
    pub inkling2_quant: Option<Inkling2QuantFn>,
    /// Slot 984: the experts' gate|up at decode widths, every (row, slot)
    /// pair, softcapped SwiGLU in the epilogue: `(w, wscale, wfac, xq, xs,
    /// xo, idx, topk, act, rows, K, ff, fmt, gcap, ucap, stream)`.
    pub inkling2_moe_gu: Option<Inkling2MoeGuFn>,
    /// Slot 985: the experts' down at decode widths, a row's topk pairs
    /// summed in slot order: `(w, wscale, wfac, aq, as, ao, idx, topk, out,
    /// rows, ff, hidden, fmt, stream)`.
    pub inkling2_moe_dn: Option<Inkling2MoeDnFn>,
    /// Slot 986: Inkling 2's relative-bias attention with per-token sinks
    /// over a contiguous f32 history: `(q, qs, rel, rs, sink, ss, k, v,
    /// proj, out, rows, p0, heads, kv_heads, head_dim, d_rel, window,
    /// extent, scale, stream)`.
    pub inkling2_attn: Option<Inkling2AttnFn>,
    /// Slot 987: the experts' gate|up at prompt widths over moe_align's
    /// 32-row blocks (one weight tile a block's pairs): `(w, wscale, wfac,
    /// xq, xs, xo, sorted_row, sorted_slot, block_expert, max_blocks, topk,
    /// act, K, ff, fmt, gcap, ucap, stream)`; act as slot 984's.
    pub inkling2_moe_gu_grp: Option<Inkling2MoeGuGrpFn>,
    /// Slot 988: the experts' down at prompt widths into per-pair partials
    /// `part[token * topk + slot]` (moe_slot_combine folds them): `(w,
    /// wscale, wfac, aq, as, ao, sorted_row, sorted_slot, block_expert,
    /// max_blocks, topk, part, ff, hidden, fmt, stream)`.
    pub inkling2_moe_dn_grp: Option<Inkling2MoeDnGrpFn>,
    /// Slot 989: Inkling 2's serving K / V store - `rows` prepped rows at
    /// their (slot, pos) in a visit's paged pool (`bt` the block tables,
    /// 16-row blocks) or rings (`bt` null, `ring` rows a slot): `(src,
    /// stride, slots, pos, base, bt, bps, ring, dtype, kv_dim, rows,
    /// stream)`; dtype 0 f16, 1 fp8 e4m3, 2 f32.
    pub inkling2_kv_store: Option<Inkling2KvStoreFn>,
    /// Slot 990: the relative-bias attention over those stores, a row at its
    /// own (slot, pos), keys split `splits` ways and folded with the sink
    /// (the combine runs inside when splits > 1): `(q, qs, rel, rs, sink, ss,
    /// kbase, vbase, bt, bps, ring, dtype, slots, pos, proj, out, part_o,
    /// part_ml, rows, heads, kv_heads, window, extent, splits, scale,
    /// stream)`.
    pub inkling2_attn_kv: Option<Inkling2AttnKvFn>,
    /// Slot 991: slot 987 (gate|up of a sorted wave) on the block-scale
    /// tensor cores - the codes and their block scales straight into the
    /// MMA (NVFP4: e2m1 + e4m3 a 16, the outer scale and expert factor in
    /// the epilogue; MXFP8: e4m3 + ue8m0 a 32): `(w, wsc, wfac, xq, xsc, xo,
    /// sorted_row, sorted_slot, block_expert, max_blocks, topk, act, K, ff,
    /// fmt, gcap, ucap, stream)`. Not supported where the die has no
    /// block-scale MMA.
    pub inkling2_moe_gu_tc: Option<Inkling2MoeGuTcFn>,
    /// Slot 992: slot 988 (down into per-pair partials) likewise: `(w, wsc,
    /// wfac, aq, asc, ao, sorted_row, sorted_slot, block_expert, max_blocks,
    /// topk, part, ff, hidden, fmt, stream)`.
    pub inkling2_moe_dn_tc: Option<Inkling2MoeDnTcFn>,
    /// Slot 993: slot 990's attention for runs of consecutive positions
    /// (prompt rows) on the tensor cores, f16 / fp8 stores: `(q, qs, rel,
    /// rs, sink, ss, kbase, vbase, bt, bps, ring, dtype, tiles, n_tiles,
    /// projT, out, heads, kv_heads, window, extent, scale, stream)` - `tiles`
    /// [n][4] of (first row, rows <= 32, slot, first position), `projT` the
    /// relative-bias bank transposed to [extent][16] bf16; up to 3 query
    /// heads a K / V head.
    pub inkling2_attn_tile: Option<Inkling2AttnTileFn>,
    /// Slot 994: the DSpark draft's tap mix, `out[r] = bf16(rmsnorm(sum_t
    /// alpha[t] feat[r][t]) * weight)`: `(feat, fstride, taps, alpha,
    /// weight, out, rows, width, eps, stream)`.
    pub inkling2_mix_norm: Option<Inkling2MixNormFn>,
    /// Slot 995: per (row, 128-wide head) in place, an optional RMSNorm x
    /// bf16 weight (rounded to bf16), then neox RoPE at the row's position:
    /// `(x, xs, col0, rows, heads, weight, pos, inv_freq, eps, stream)`.
    pub inkling2_qk_rope: Option<Inkling2QkRopeFn>,
    /// Slot 996: the draft block's attention (8 query rows a block, each
    /// seeing its slot's keys up to the block's end, a window optional) over
    /// a slot-989 store: `(q, qs, blk, n_blocks, kbase, vbase, bt, bps, ring,
    /// dtype, out, os, part_o, part_ml, heads, kv_heads, window, splits,
    /// scale, stream)`; `blk` [n][2] = (slot, first position).
    pub inkling2_draft_attn: Option<Inkling2DraftAttnFn>,
    /// Slot 997: the draft's recurrent gate over its f32 projection (the
    /// step's input term + its context term), the state in place at row
    /// stride `ss`: `(raw, ctx, state, ss, latent, rows, rank, stream)`.
    pub inkling2_markov_gate: Option<Inkling2MarkovGateFn>,
    /// Slot 998: a draft step's pick, the first index of the largest
    /// `bf16(cap tanh(bf16(bf16(base) + bf16(gemm + fold_bias)) / cap))` a
    /// row: `(base, gemm, fold_bias, best, ids, rows, vocab, stride, cap,
    /// stream)`; `best` [rows] u64 scratch.
    pub inkling2_markov_argmax: Option<Inkling2MarkovArgmaxFn>,
    /// Slot 999: strided f32 rows into f32 or (rounded) bf16 rows, a zero
    /// source stride broadcasting one row: `(src, src_off, ss, dst, dst_off,
    /// ds, width, rows, bf16, stream)`, offsets and strides in elements.
    pub inkling2_copy2d: Option<Inkling2Copy2dFn>,
    /// Slot 1000: before a verify pass's short conv, each run's 3 carried
    /// rows and its (<= 8) input rows into `stash` [slot][11][C]: `(x, xs,
    /// C, state, run_off, run_slot, n_runs, stash, stream)`.
    pub inkling2_conv_stash: Option<Inkling2ConvStashFn>,
    /// Slot 1001: a slot's carried rows after `keep` accepted rows of its
    /// stashed run (`items` [n][2] = (slot, keep)): `(stash, state, C,
    /// items, n_items, stream)`.
    pub inkling2_conv_restore: Option<Inkling2ConvRestoreFn>,
    /// Slot 1002: slot 991's NVFP4 class on 64-pair blocks (`moe_align_bm`
    /// with bm 64) through a 3-deep ring: same arguments less `fmt`; K a
    /// multiple of 128.
    pub inkling2_moe_gu_ms: Option<Inkling2MoeGuMsFn>,
    /// Slot 1003: slot 992's NVFP4 class on 64-pair blocks, a block's pairs
    /// resident for the whole K: same arguments less `fmt`; ff a multiple of
    /// 128 and at most 1664.
    pub inkling2_moe_dn_ms: Option<Inkling2MoeDnMsFn>,
    /// Slot 1004: slot 981's static-tap conv over the sum of `k` (1 or 8)
    /// partial rows (folded from 0 in slot order, slot_combine's fold), onto
    /// a residual: `out[t] = res[t] + conv(x)[t]` (`res` null: the conv
    /// alone): `(in, k, res, out, C, w, state, run_off, run_slot, n_runs,
    /// max_run, stream)`, planes C wide; `res` may be `out`.
    pub inkling2_sconv_sum: Option<Inkling2SconvSumFn>,
    /// Slot 1005: slot 993 with the attention's output gate folded in, out =
    /// attention x sigmoid(gate): slot 993's arguments, then `(gate,
    /// gstride, out_bf16)` before the stream (`out_bf16`: the rows land as
    /// bf16, the next GEMM's narrowing).
    pub inkling2_attn_tile_g: Option<Inkling2AttnTileGFn>,
    /// Slot 1006: slot 1002 with `act` as bf16(act x gamma[pair]), gamma the
    /// router weights [pairs] (what slot 983 forms from an f32 act; read it
    /// back with `bf16_in` 2): slot 1002's arguments with `gamma` after
    /// `act`.
    pub inkling2_moe_gu_ms16: Option<Inkling2MoeGuMs16Fn>,
    /// Slot 1007: `rmsnorm_batch` with its rows rounded to bf16 on the way
    /// out (the same width election and accumulator: convert_f32_bf16 of its
    /// output to the bit): `(x, w, out16, n, eps, batch, stream)`.
    pub rmsnorm_batch_bf16: Option<RmsnormBatchBf16Fn>,
    /// Slot 1008: a loop controller's slot 978 (cat) and its down
    /// projection in one pass, `z [rows][rank] = D [bf16(h ia) | bf16(m
    /// ib)]` (D [rank][2 width] bf16; ia / ib slot 978's): `(h, m, dw, z,
    /// rows, width, rank, eps, stream)`; width % 32 == 0, rank <= 64 and %
    /// 8 == 0.
    pub inkling2_msg_down: Option<Inkling2MsgDownFn>,
    /// Slot 1009: slot 993 split over keys, `(q, qs, rel, rs, sink, ss,
    /// kbase, vbase, bt, bps, ring, dtype, tiles, n_tiles, projT, out,
    /// part_o, part_ml, rows, heads, kv_heads, window, extent, scale,
    /// splits, stream)`: each (tile, K / V head, split) into slot 990's
    /// partials, folded with the sinks by its combine over rows [0, rows) -
    /// the tiles cover them all, splits <= 64 (rows x splits within the
    /// partials); ungated f32 out.
    pub inkling2_attn_tile_split: Option<Inkling2AttnTileSplitFn>,
    /// Slot 1010: slot 996 (the draft block's attention) on the tensor
    /// cores - slot 996's arguments; the bf16 draft stores and three query
    /// heads a K / V head, else NotSupported.
    pub inkling2_draft_attn_tc: Option<Inkling2DraftAttnFn>,
    /// Slot 1011: Inkling 2's picture processor, `(rgb, w, h, trows, cols,
    /// out, stream)`: the w x h 8-bit RGB picture padded to the 40-pixel cell
    /// grid (trows x cols cells) with -1, rescaled + normalized (mean = std =
    /// 0.5), cut into 4 trows cols native 20 x 20 patches in token-major
    /// order, one (py, px, c) row of 1200 halves each.
    pub inkling2_vis_patches: Option<Inkling2VisPatchesFn>,
    /// Slot 1012: Inkling 2's tower embedding in place, `(x, grid, cls, ln_w,
    /// ln_b, trows, cols, side, eps, stream)`: patch row r (holding its patch
    /// GEMM row) + the side x side position field resampled (bilinear,
    /// align_corners False) onto the 2 trows x 2 cols native grid; row
    /// 4 trows cols = cls; then ln_pre, over x [4T + 1][1024] f32.
    pub inkling2_vis_embed: Option<Inkling2VisEmbedFn>,
    /// Slot 1013: Inkling 2's q | k | v split, `(qkv, bq, bk, bv, q, k, v,
    /// trows, cols, hd, theta, qscale, stream)`: the f16 [4T + 1][3072]
    /// landing plus every bias into half [row][heads][hd] planes, q and k on
    /// the axial interleaved rope (x for the first hd / 4 pairs, y above,
    /// patches at (y + 1, x + 1), the class row at 0), q times qscale.
    pub inkling2_vis_qkv_rope: Option<Inkling2VisQkvRopeFn>,
    /// Slot 1014: a short conv's carried state at a cut inside a run, `(x,
    /// k, xstride, C, state, items, n_items, out, dst, stream)`: item i =
    /// {r0, kk, slot, off} u32 writes out[off + dst + j C + c], j < 3, = the
    /// conv input at run row kk - 3 + j (k = 1 reads x[t xstride + c]; k = 8
    /// folds 8 partial rows from 0.0 as slot 1004 does, xstride = C) or the
    /// run's old state row (state + slot 3 C) before the run. Launched before
    /// the conv overwrites the state.
    pub inkling2_conv_capture: Option<Inkling2ConvCaptureFn>,
    /// Slot 1015: Kolibri 1.1's NVFP4 rounding in place, `(x, n_groups,
    /// stream)`: every group of 16 consecutive f32 values takes scale =
    /// e4m3(max(amax / 6, 2^-9)) and value = scale * e2m1(x / scale), both
    /// rounded to nearest even and saturated (IEEE divisions).
    pub kolibri11_round_nvfp4: Option<Kolibri11RoundNvfp4Fn>,
    /// Slot 1016: Kolibri 1.1's routing queries, `(q, qr, q_stride, rows,
    /// stream)`: each row's first 12 query heads of q (f32 [rows][q_stride]),
    /// NVFP4-rounded, as f16 [rows][12][128].
    pub kolibri11_q_route: Option<Kolibri11QRouteFn>,
    /// Slot 1017: block summaries, `(kpool, summ, pos, slots, bt, bps, kv_dim,
    /// rows, stream)`: for each row completing a block ((pos + 1) % 16 == 0),
    /// the mean of the block's 16 stored keys of KV head 0 (f16 pool),
    /// NVFP4-rounded, into summ[pool block][128] f16.
    pub kolibri11_block_summary: Option<Kolibri11BlockSummaryFn>,
    /// Slot 1018: the indexer's scores, `(qr, keys, mode, pos, slots, bt,
    /// bps, kv_dim, pool, pool_stride, w, out, out_stride, rows, max_c,
    /// stream)`: per row, w * sum over 12 heads of relu(q . k) for each
    /// candidate into out[row][c] f32 (-inf where not live). Mode 0 the
    /// positions [8, p - 128], 1 the row's pool blocks ([rows][1 + n]: count,
    /// ascending logical blocks), 2 its complete blocks (keys = summaries).
    pub kolibri11_index_scores: Option<Kolibri11IndexScoresFn>,
    /// Slot 1019: the top-k select, `(scores, stride, mode, pos, pool,
    /// pool_stride, k, out, out_stride, rows, stream)`: per row the top k
    /// candidates (ties to the earlier), out [rows][1 + k] u32 = the pick
    /// count, then the picks' positions (logical blocks in mode 2) ascending.
    pub kolibri11_topk: Option<Kolibri11TopkFn>,
    /// Slot 1020: the sparse attention, `(q, kpool, vpool, pos, slots, bt,
    /// bps, kv_dim, sel, sel_stride, nh, n_kv, scale, out, part_o, part_ml,
    /// n_splits, rows, stream)`: per row over its sinks, its last 128 keys
    /// and its picks (slot 1019's list), 12 query heads a KV head; one split
    /// writes out [rows][nh][128] f32, more write the decode combine's
    /// partials.
    pub kolibri11_sparse_attn: Option<Kolibri11SparseAttnFn>,
    /// Slot 1021: slot 1018's mode 0 for rows of one slot, 8 rows sharing
    /// each key tile, `(qr, kpool, pos, slots, bt, bps, kv_dim, w, out,
    /// out_stride, rows, max_c, stream)` - the same scores.
    pub kolibri11_index_scores_rows: Option<Kolibri11IndexScoresRowsFn>,
    /// Slot 1022: the union of each group of 4 rows' attended keys (one
    /// slot), `(pos, slots, bt, bps, sel, sel_stride, rows, urow, umask,
    /// ucount, stream)`: ascending cache rows + a row mask each, the count.
    pub kolibri11_union: Option<Kolibri11UnionFn>,
    /// Slot 1023: the groups' attention over their unions, `(q, kpool,
    /// vpool, kv_dim, urow, umask, ucount, nh, n_kv, scale, rows, out,
    /// stream)` - slot 1020's result a row, out [rows][nh][128] f32.
    pub kolibri11_union_attn: Option<Kolibri11UnionAttnFn>,
    /// Slot 1024: the faces lane's letterbox resize, OpenCV INTER_LINEAR
    /// for u8, `(src, sw, sh, spitch, src_bgr, dst, dw, dh, cw, ch, dst_bgr,
    /// n, stream)` - the top-left dw x dh of a zeroed cw x ch canvas.
    pub face_resize: Option<FaceResizeFn>,
    /// Slot 1025: aligned face crops, OpenCV 5 warpAffine INTER_LINEAR
    /// (BORDER_CONSTANT 0), `(src, sw, sh, spitch, src_bgr, m, img_of, n,
    /// dst, ow, oh, dst_bgr, stream)`, m f64 [n][6] forward matrices.
    pub face_warp: Option<FaceWarpFn>,
    /// Slot 1026: five-landmark similarity fits to a template, `(lm,
    /// lm_stride, tpl, m, n, stream)` - m f64 [n][6].
    pub face_similarity: Option<FaceSimilarityFn>,
    /// Slot 1027: the implicit-GEMM NHWC f16 conv with its fused epilogue,
    /// `(args, stream)`.
    pub face_conv: Option<FaceConvFn>,
    /// Slot 1028: depthwise k x k conv (f32 weights, BN folded), `(args,
    /// stream)`.
    pub face_dwconv: Option<FaceConvFn>,
    /// Slot 1029: a 3-channel stem off u8 pixels with the model's
    /// normalization, `(args, stem, stream)`.
    pub face_stem: Option<FaceStemFn>,
    /// Slot 1030: RetinaFace anchor decode into per-image candidates,
    /// `(head, priors, cw, ch, factor, conf, cand, cap, count, n, stream)`.
    pub face_retina_decode: Option<FaceRetinaDecodeFn>,
    /// Slot 1031: the candidates' score sort + greedy NMS, `(cand, cap,
    /// count, keys, kcap, pre_k, post_k, iou, faces, nfaces, dead, n,
    /// stream)` - faces [n][post_k][15].
    pub face_nms: Option<FaceNmsFn>,
    /// Slot 1032: rows to unit length in place, `(x, rows, dim, stream)`.
    pub face_l2norm: Option<FaceL2normFn>,
    /// Slot 1033: the quality statistics of each face's box crop, `(src, sw,
    /// sh, spitch, src_bgr, box, box_stride, out, n, stream)` - i64 [n][4]
    /// pixels, sum gray, sum Laplacian, sum Laplacian^2.
    pub face_quality: Option<FaceQualityFn>,
    /// Slot 1034: a decoded NV12 surface to interleaved RGB / BGR u8,
    /// `(luma, chroma, pitch, w, h, color, dst, dst_pitch, dst_bgr, stream)`:
    /// bilinear chroma at the H.264 default siting, the stream's matrix and
    /// range as [`PdVideoColor`].
    pub video_nv12_rgb: Option<VideoNv12RgbFn>,
    /// Slot 1035: squeeze-and-excitation's gate with the residual,
    /// `(x, g, res, out, n, hw, c, f32io, stream)`: out = x * sigmoid(g) +
    /// res over NHWC planes, g f32 [n][c].
    pub face_se_gate: Option<FaceSeGateFn>,
    /// Slot 1036: k x k max pooling over dense NHWC planes,
    /// `(in, out, n, ih, iw, c, k, stride, pad, f32io, stream)`.
    pub face_maxpool: Option<FaceMaxpoolFn>,
    /// Slot 1037: slot 1024 with the picture placed at (ox, oy) of the
    /// canvas, `(src, sw, sh, spitch, src_bgr, dst, dw, dh, cw, ch, ox, oy,
    /// dst_bgr, n, stream)` - a centered letterbox.
    pub face_resize_at: Option<FaceResizeAtFn>,
    /// Slot 1038: slot 1027 as a grouped conv in one launch, `(args, groups,
    /// stream)` - `args.cin` / `args.cout` one group's, weights
    /// [groups * cout][kh][kw][cin], outputs and per-channel vectors
    /// groups * cout wide, no split output.
    pub face_conv_groups: Option<FaceConvGroupsFn>,
    /// Slot 1039: out = x * g over dense NHWC planes [n][hw][c], the gate
    /// f32 [n][c] as given, `(x, g, out, n, hw, c, f32io, stream)` -
    /// MobileNetV3's squeeze-and-excitation.
    pub face_scale: Option<FaceScaleFn>,
    /// Slot 1040: PIPNet's landmark decode, `(maps, n, hw, gw, cstride, lms,
    /// nb, rev, max_len, inv_scale, out, stream)` - maps f32
    /// [n][hw][cstride] (cls, x, y, neighbour x, neighbour y), rev int32
    /// [lms][max_len][2], out f32 [n][lms][2] in the crop's unit square.
    pub face_pipnet: Option<FacePipnetFn>,
    /// Slot 1041: feature-map resampling at torch's interpolate arithmetic,
    /// `(x, out, n, ih, iw, oh, ow, c, gate, add, mode, f32io, stream)` -
    /// mode 0 nearest, 1 bilinear align_corners, 2 bilinear half-pixel; then
    /// x sigmoid(gate[n][c]) and + add[n][c] when given (f32, nullable).
    pub face_upsample: Option<FaceUpsampleFn>,
    /// Slot 1042: logits f32 [n][ih][iw][cstride] resampled (slot 1041's
    /// modes) and argmaxed into a u8 class mask, `(logits, n, ih, iw,
    /// cstride, classes, oh, ow, mode, out, stream)`.
    pub face_seg_argmax: Option<FaceSegArgmaxFn>,
    /// Slot 1043: slot 1038's conv with its own column stride, `(args,
    /// groups, stride_x, stream)` - `args.stride` steps the rows; act code 9
    /// (SiLU) is this slot's and 1044's.
    pub face_conv_xs: Option<FaceConvXsFn>,
    /// Slot 1044: slot 1028's depthwise conv with its own column stride,
    /// kh != kw kernels (weights f32 [c][kh * kw]), an optional same-size
    /// residual added after the activation (`res_mode` 1) and an f16 class's
    /// output landed in f32 (`out_f32`), `(args, stride_x, stream)`.
    pub face_dwconv_xs: Option<FaceDwconvXsFn>,
    /// Slot 1045: NHWC layout ops (see [`PdFaceLayout`]): max / average
    /// pooling, integer-factor nearest upsampling into a channel slice, 2 x 2
    /// depth-to-space, the whole-plane channel mean, `(args, stream)`.
    pub face_layout: Option<FaceLayoutFn>,
    /// Slot 1046: CTC log-probabilities over a class subset, `(logits, frames,
    /// cstride, classes, idx, k, out, stream)` - logits f32
    /// [frames][cstride], out f32 [frames][k] = logits[idx[j]] minus the
    /// log-sum-exp over all `classes`.
    pub ctc_subset: Option<CtcSubsetFn>,
    /// Slot 1047: `vision_attn_x` on its exact f32 kernel whatever the head
    /// size (the MMA path rounds q / k / v to f16), same arguments - the f32
    /// classes of the small towers that hold a reference's f32 numbers.
    pub vision_attn_x_f32: Option<VisionAttnXFn>,
    /// Slot 1048: K or V rows into an NVFP4 paged pool (Qwen4's trained KV
    /// class: per 16 values e2m1 codes + one e4m3 scale, a 256-wide head row
    /// 144 bytes), `(kv, pool, positions, slots, block_tables,
    /// blocks_per_slot, n_kv, head_dim, batch, stream)`.
    pub kv_append_nvf4_paged: Option<KvAppendNvf4PagedFn>,
    /// Slot 1049: QSA attention over an NVFP4 pool - `q4x_qsa_attn_paged`'s
    /// arguments with `mma` (1 tensor cores, 0 the f32 SIMT anchor) in place
    /// of `kv_dtype`; -1 for a shape it does not take.
    pub q4x_qsa_attn_nvf4_paged: Option<Q4xQsaAttnNvf4PagedFn>,
    /// Slot 1050: the expert-major twin of the token-batched Q8_0 gate|up
    /// (`act` 0 SwiGLU, 1 GEGLU) over moe_align_bm's blocks - every pair's
    /// value bit-identical to `q8_0_moe_gate_up(_geglu)`, each expert read
    /// once a block, `(gate, gate_scale, up, up_scale, sorted_row,
    /// sorted_slot, block_expert, xq, xs, out, in_dim, ff, n_active, bm,
    /// max_blocks, act, stream)`.
    pub q8_0_moe_gate_up_xm: Option<Q80MoeGateUpXmFn>,
    /// Slot 1051: its down twin into per-pair partials (fold with
    /// `moe_slot_combine(_init)`), `(down, down_scale, sorted_row,
    /// sorted_slot, block_expert, topk_w, fq, fs, part, ff, embd, n_active,
    /// bm, max_blocks, stream)`; bm <= 16.
    pub q8_0_moe_down_xm: Option<Q80MoeDownXmFn>,
    /// Slot 1052: a verify walk's GDN conv + SiLU over its continuing runs
    /// in one launch, each run's taps reaching back into its slot's window
    /// and the window shifted in place - bit-identical to
    /// `causal_conv1d_silu` over [window ; run], `(wins, x, w, out, run_off,
    /// run_len, run_slot, n_runs, conv_dim, k, stream)`; -1 for k != 4.
    pub conv_runs_silu: Option<ConvRunsSiluFn>,
    /// Slot 1053: the sorted Q8_0 routed gate|up at prefill widths on the
    /// dense mmq tile - moe_align_bm's 128-row blocks gathered from the
    /// walk's mmq-layout activations (`yq`, `tok_pad` rows), the GLU landing
    /// quantized into the down's input in the mmq layout (`yo`, `[ff / 128]
    /// [n_blocks * 128]` records), every value the q8 prefill pair's; `(gate,
    /// gate_scale, up, up_scale, sorted_row, block_expert, yq, yo, in_dim, ff,
    /// tok_pad, n_blocks, act, stream)`.
    pub q8_0_moe_gate_up_pm: Option<Q80MoeGateUpPmFn>,
    /// Slot 1054: its down over the same blocks into per-pair partials (fold
    /// with `moe_slot_combine`), `(down, down_scale, sorted_row, sorted_slot,
    /// block_expert, topk_w, yo, part, ff, embd, n_active, n_blocks, stream)`.
    pub q8_0_moe_down_pm: Option<Q80MoeDownPmFn>,
    /// Slot 1055: QSA prefill attention over an e4m3 paged pool - two
    /// consecutive positions of a slot share one 16-row tile over the union
    /// of their selections, the normalized output straight into `out`
    /// `[rows, nh, hd]` (no partials, no combine), `(q, pool_k, pool_v, pos,
    /// slots, block_tables, blocks_per_slot, sel, cnt, out, rows, nh, nkv,
    /// hd, k, cr, scale, kv_dtype, stream)`; -1 for a shape it does not take.
    pub q4x_qsa_attn_pair_paged: Option<Q4xQsaAttnPairPagedFn>,
    /// Slot 1056: f32 rows `[rows, k]` -> e4m3 records `[k/128][rows][144]`
    /// (f32 scale = max(amax, 1e-10) / 448, 12 pad bytes, 128 e4m3 of x /
    /// scale) - the activation side of the 128x128 FP8 experts, `(x, out,
    /// rows, k, stream)`; -1 when k is not a multiple of 128.
    pub f8g_quant: Option<F8gQuantFn>,
    /// Slot 1057: the 128x128 block-scaled FP8 routed gate|up + SwiGLU over
    /// moe_align_bm's blocks of bm (8 / 16 / 32 / 64) tokens, the SwiGLU
    /// output quantized per token per 128 ff into the down's records,
    /// `(gate, gate_scale, up, up_scale, sorted_row, block_expert, yq, yo,
    /// act, in_dim, ff, tok_rows, bm, n_blocks, stream)`; `act` an f32
    /// `[n_blocks*bm][ff]` staging plane the bm-8 arm needs. Planes
    /// `[n_expert][ff][in_dim]` e4m3, scales f32 `[n_expert][ff/128]
    /// [in_dim/128]`; yq from slot 1056 over `tok_rows` rows, yo
    /// `[ff/128][n_blocks*bm][144]`. One tile at every bm: a token's values
    /// do not move with the block size or its neighbours.
    pub f8g_moe_gate_up: Option<F8gMoeGateUpFn>,
    /// Slot 1058: its down into per-pair partials (fold with
    /// `moe_slot_combine`), `(down, down_scale, sorted_row, sorted_slot,
    /// block_expert, topk_w, yo, part, ff, embd, n_active, bm, n_blocks,
    /// stream)`; plane `[n_expert][embd][ff]`, scales `[n_expert]
    /// [ceil(embd/128)][ff/128]`.
    pub f8g_moe_down: Option<F8gMoeDownFn>,
    /// Slot 1059: the multi-row twin of `bf16_gemv_f32`, row for row (its
    /// 128-thread walk, shuffle tree and cross-warp sum) - the speculative
    /// verify's exact arm, `(w, x, y, in_dim, out_dim, batch, stream)`, any
    /// batch, y `[batch, out_dim]`; `w` may be a row segment of a plane.
    pub bf16_gemv_mrow_exact_f32: Option<Bf16GemvMrowExactFn>,
    /// Slot 1060: the GDN prefill input pass in one - causal conv1d + SiLU
    /// over the walk's qkv rows (`win` = the k-1 pre-conv rows before a
    /// continued span, or null), q / k widened to the value heads, v, and the
    /// segment walk's `{exp(g), beta, rn_q / sqrt(D), rn_k}` record a
    /// (token, value head); bit for bit the conv, split-widen and prep chain.
    /// `(qkv, w, win, g, beta, q, k, v, gp, rows, taps, k_heads, v_heads,
    /// k_dim, v_dim, tiled, stream)`, k_dim = v_dim = 128 (-1 otherwise).
    pub q4x_gdn_inpass: Option<Q4xGdnInpassFn>,
    /// Slot 1061: slot 604's segment walk over records slot 1060 wrote, no
    /// prep pass - `(q, k, v, gp, state, out, n_tokens, n_heads, head_dim,
    /// stream)`.
    pub gated_delta_recurrent_seg_gp: Option<GatedDeltaRecurrentSegGpFn>,
    /// Slots 1062-1072: the hyper-connection state passes over an f16 state
    /// (a prompt walk keeps it so; the math stays f32, stores saturate) -
    /// each its f32 slot's arguments with the state pointer at f16: 1062
    /// `q4x_group_norm_1p`'s input, 1063 `q4x_hc_inject_rn`, 1064
    /// `q4x_hc_combine`, 1067-1070 the four `q4x_combine_norm*`, 1071
    /// `q8_0_gemm_mmq_pipe_hcmix_rn`; 1065 broadcasts `x [rows][hidden]` f32
    /// into every stream `(x, h, rows, hc, hidden, stream)`; 1066 adds f32
    /// into the state `(h, x, n, stream)`; 1072 widens `n` state values into
    /// f32 `(h, out, n, stream)`.
    pub q4x_group_norm_1p_h16: Option<Q4xGroupNorm1pFn>,
    pub q4x_hc_inject_rn_h16: Option<Q4xHcInjectRnFn>,
    pub q4x_hc_combine_h16: Option<Q4xHcCombineFn>,
    pub q4x_hc_bcast_h16: Option<Q4xHcBcastH16Fn>,
    pub q4x_hc_add_h16: Option<Q4xHcAddH16Fn>,
    pub q4x_combine_norm_h16: Option<Q4xCombineNormFn>,
    pub q4x_combine_norm_q8mmq_h16: Option<Q4xCombineNormQ8mmqFn>,
    pub q4x_combine_norm_q8mmq_ns_h16: Option<Q4xCombineNormQ8mmqNsFn>,
    pub q4x_combine_norm_q8mmq_nsi_h16: Option<Q4xCombineNormQ8mmqNsiFn>,
    pub q8_0_gemm_mmq_pipe_hcmix_rn_h16: Option<Q8MmqPipeHcmixRnFn>,
    pub q4x_hc_widen_h16: Option<Q4xHcWidenH16Fn>,
    /// Slot 1073: `q8_0_moe_down_pm` storing f16 partials (rounded at the
    /// store, saturated at +-65504), the same arguments.
    pub q8_0_moe_down_pm_h16: Option<Q80MoeDownPmFn>,
    /// Slot 1074: the MoE tail over slot 1073's partials in one pass - `out[t]
    /// = sum of t's n_active partials (f32, fixed slot order) + x[t] *
    /// sigmoid(s[t * srs])`, `(part, x, s, srs, out, embd, n_active, rows,
    /// stream)`: `moe_slot_combine_init` over the widened partials then
    /// `q4x_add_gated_row`, bit for bit.
    pub moe_slot_combine_gated_h16: Option<MoeSlotCombineGatedH16Fn>,
    /// Slot 1075: `q4x_gdn_gated_norm` (d = 128) straight into the out
    /// projection's mmq rows - `(x, z, w, yq, n_tok, hv, d, eps, stream)`,
    /// `yq` = `quantize_q8_mmq` of the f32 output, byte for byte.
    pub q4x_gdn_gated_norm_q8mmq: Option<Q4xGdnGatedNormQ8mmqFn>,
    /// Slot 1076: `mul_sigmoid` straight into the mmq rows - `(x, gate, yq,
    /// in_dim, batch, stream)`, `quantize_q8_mmq` of `x * sigmoid(gate)`.
    pub q4x_mul_sigmoid_q8mmq: Option<Q4xMulSigmoidQ8mmqFn>,
    /// Slot 1077: slot 1060 over a runs walk's rows - `(qkv, w, win,
    /// run_off, run_slot, run_cont, n_runs, g, beta, q, k, v, gp, rows, taps,
    /// k_heads, v_heads, k_dim, v_dim, tiled, stream)`: a row's taps read its
    /// run's rows and, where `run_cont[r]` is set, the run slot's window in
    /// `win` (`[slots][k-1][qkv row]`) before them; bit for bit slot 1060
    /// over each run alone. -1 off its shape, as slot 1060.
    pub q4x_gdn_inpass_runs: Option<Q4xGdnInpassRunsFn>,
    /// Slot 1078: slot 1061's walk over a runs walk - `(q, k, v, gp, state,
    /// out, run_off, run_len, run_slot, n_runs, n_heads, head_dim, cut_row,
    /// cut_blob, snap, snap_stride, snap_off, stream)`, run r from slot
    /// `run_slot[r]`'s state (`[slots][heads][D][D]`), bit for bit slot 1061
    /// over each run alone; `cut_row` `[runs][3]` local rows (ascending,
    /// u32::MAX none) after which the run's state is also stored at `snap +
    /// cut_blob * snap_stride + snap_off` (floats), or null for none.
    pub gated_delta_recurrent_seg_gp_runs: Option<GatedDeltaRecurrentSegGpRunsFn>,
    /// Slot 1079: `q8_0_gemm_mt_dp4a_wide`'s per-row arithmetic for 1..=8
    /// rows, activations read from global - the same arguments; bit for bit
    /// the wide kernel's rows. Declines (non-zero) past 8 rows or an in_dim
    /// off the 32-column grid.
    pub q8_0_gemv_dp4a_rows: Option<Q8_0GemmRepackedFn>,
    /// Slot 1080: slot 599's walk with the state held - each thread loads
    /// its state column once and carries it from token to token without
    /// storing it, so the rows are slot 599's bit for bit and `states` is
    /// left as it was. Slot 599's arguments and declines; a zero-run call is
    /// a probe (0 = a walk of this geometry runs, -1 = declined).
    pub gated_delta_recurrent_runs_slots_hold: Option<GatedDeltaRunsSlotsFn>,
    /// Slot 1081: the int8 decode class for narrow planes - `(data, scale,
    /// data_b, scale_b, xq, xs, y, y_b, part, cnt, in_dim, out_a, out_b, batch,
    /// split, stream)`: each row's K in `split` spans of whole 512-column
    /// chunks, a span reduced as `q8_0_gemm_mt_dp4a_wide` reduces a row, the
    /// spans folded ascending by the row's last block - batch-invariant, the
    /// split from the shape. `out_b` rows of a second plane (same K, may be 0
    /// with nulls) land in `y_b`. `part` holds `batch * (out_a + out_b) *
    /// split` floats, `cnt` `ceil((out_a + out_b) / 8) * ceil(batch / 16)`
    /// zeroed counters (left zeroed).
    pub q8_0_gemv_dp4a_sk: Option<Q8_0GemvDp4aSkFn>,
    /// Slot 1082: the Q8_0 pipe GEMM over a joint per-pair projection - `(data,
    /// scale, yq, y, y_b, in_dim, out_dim, seg, batch, stream)`: output rows
    /// are pairs of `seg`-row segments [a | b] (attention's per-head q | gate),
    /// the a rows landing in `y`, the b rows in `y_b`, each [batch][out_dim /
    /// 2] - the pipe's values at the split's addresses.
    pub q8_0_gemm_mmq_pipe_2seg: Option<Q8_0GemmMmqPipe2SegFn>,
    /// Slot 1083: slot 1071 (the hyper-connection up + mix rebuild over an f16
    /// state) that also writes its output's mmq rows - `(data, scale, yq, h,
    /// aux, out, yq_out, in_dim, hidden, batch, stream)`: `yq_out` gets what
    /// `quantize_q8_mmq(out)` would write over `batch` rows (padded to 128).
    pub q8_0_gemm_mmq_pipe_hcmix_rn_h16_biq: Option<Q8_0GemmMmqPipeHcmixRnBiqFn>,
    /// Slot 1084: slot 631 (`nvf4_moe_gu_swiglu_bs`) plus a trailing `const
    /// f32* gs_out` before the stream, one global per expert: the SwiGLU
    /// output's nvf4 block scales are taken against the block's expert's
    /// (ModelOpt's 1 / input_scale of its down projection) instead of alone -
    /// the checkpoint's own W4A4 recipe.
    pub nvf4_moe_gu_swiglu_bs_gs: Option<Nvf4MoeGuSwigluBsGsFn>,
    /// Slot 1085: `pd_nvf4_pf_moe_r2` - the W4A16 prefill tile's relu^2 up
    /// over moe_align_bm(64)'s blocks: (data, scale, s2, sorted_row,
    /// sorted_slot, block_expert, x, ldx, act, aw, aoff, in_dim, ff, n_blocks,
    /// tiled, stream); act[t * aw + aoff + slot * ff + r] =
    /// bf16(relu((W_e x_t)_r * s2[e])^2). `tiled` 1 = the nvf4_st tile layout.
    pub nvf4_pf_moe_r2: Option<NvPfMoeR2Fn>,
    /// Slot 1086: `pd_nvf4_pf_moe_dn_np` - slot 923 with (.., topk_w | NULL,
    /// act, aw, aoff, part, ff, embd, k, np, slot_off, n_blocks, tiled,
    /// stream): bf16 part[(t * np + slot_off + slot) * embd + r].
    pub nvf4_pf_moe_dn_np: Option<NvPfMoeDnNpFn>,
    /// Slot 1087: `pd_gated_delta_recurrent_runs_slots_hold_carry` - slot
    /// 1080's held walk with the previous round's commit folded in: (q, k, v,
    /// g, beta, cq, ck, cv, cg, cb, states, out, run_off, run_len, run_slot,
    /// c_off, c_len, gn_z, gn_w, gn_eps, n_runs, n_heads, head_dim, stream).
    /// Run r first replays `c_len[r]` kept rows of the c* planes from row
    /// `c_off[r]` (the store form's state bit for bit) and stores the state
    /// once, then walks its own `run_len[r]` rows held; 0 rows = the commit
    /// alone. Same declines as slot 1080; a zero-run call is a probe.
    pub gated_delta_recurrent_runs_slots_hold_carry: Option<GatedDeltaRunsSlotsCarryFn>,
    /// Slot 1088: `pd_q4x_qsa_logits_gmax_paged` - slot 694 (q, cache, pos,
    /// slots, block_tables, blocks_per_slot, scores, gmax, row0, rows, heads,
    /// hd, cap, cr, k, stream) on the streaming scorer at any row count, also
    /// writing each row's group maxima: gmax[br * ceil(cap/16) + g] = the
    /// largest order-preserving key among blocks [16g, 16g + 16) below the
    /// row's nb. -1 for a shape it does not take (4 x 128, cr 4, cap % 4).
    pub q4x_qsa_logits_gmax_paged: Option<Q4xQsaLogitsGmaxPagedFn>,
    /// Slot 1089: `pd_q4x_qsa_topk_gmax` - slot 665 (scores, gmax, pos, sel,
    /// cnt, row0, rows, cap, cr, k, stream) reading a row's scores once,
    /// bounded by slot 1088's group maxima; the same blocks, the same order.
    pub q4x_qsa_topk_gmax: Option<Q4xQsaTopkGmaxFn>,
    /// Slot 1090: `pd_matvec_f32_kwin` - [`Self::matvec_f32_batch`]'s
    /// arguments (w, x, out, in_dim, out_dim, batch, stream) in ONE f32
    /// association at every row count: K in 256-wide windows, each an
    /// ascending FMA chain from zero, the window sums added in ascending
    /// order - so a row's bits do not depend on the rows beside it (a packed
    /// prompt walk reads it). -1 unless out_dim % 32 == 0 and in_dim % 256 == 0.
    pub matvec_f32_kwin: Option<MatvecF32BatchFn>,
    /// Slot 1091: `pd_bf16_gemm_mma_inv` - [`Self::bf16_gemm_mma`]'s
    /// arguments in ONE association at every row count: the unsplit tiles
    /// only (no K-split), one row admitted to them - a row's bits do not
    /// depend on the rows beside it (a packed prompt walk's bf16 planes).
    /// -2 = declined (in_dim % 16).
    pub bf16_gemm_mma_inv: Option<Bf16GemmF32Fn>,
    /// Slot 1092: `pd_q8_0_moe_up_raw_dp4a` - [`Self::q8_0_moe_up_relu2`]'s
    /// arguments and walk landing the raw dot (no activation): a split
    /// gate|up whose activation needs both planes (Inkling 2's capped
    /// SwiGLU) runs each half through it.
    pub q8_0_moe_up_raw: Option<Q8MoeUpRelu2Fn>,
    /// Slot 1093: `pd_q8_0_moe_up_raw_sorted` - the sorted twin
    /// ([`Self::q8_0_moe_up_relu2_sorted`]'s arguments), PAD rows exact zeros.
    pub q8_0_moe_up_raw_sorted: Option<Q8MoeUpRelu2SortedFn>,
    /// Slot 1094: `pd_inkling2_attn_prep` - a decode pass's attention prep
    /// in one launch: slot 980 on the query / relative heads, slot 981's K
    /// / V convs (runs of one row), slot 980's key clip / value unit RMS and
    /// slot 989's store, per row, bit-identical to those launches.
    pub inkling2_attn_prep: Option<Inkling2AttnPrepFn>,
    /// Slot 1095: `pd_l2_prefetch` - up to 8 device ranges (`ptrs[i]`,
    /// `bytes[i]`, host arrays) staged into L2 by bulk prefetches, on the
    /// stream given: weights a GEMV reads next, fetched while the critical
    /// path runs latency-bound glue.
    pub l2_prefetch: Option<L2PrefetchFn>,
    /// Slot 1096: `pd_nvf4_embed_gather` - rows `ids[0..n]` of a ModelOpt
    /// NVFP4 table (codes `[V, embd/2]`, e4m3 scales `[V, embd/16]`, f32
    /// global) decoded exactly into `out [n, embd]`, times `mul`.
    pub nvf4_embed_gather: Option<Nvf4EmbedGatherFn>,
    /// Slot 1097: `pd_rope2d_qkv_h` - muse-glimmer's tower q / k / v off
    /// the three f32 GEMM planes into the half attention's operands: bias,
    /// the 2D NORM-pair rope on q and k, q pre-scaled by `q_mul`, one f16
    /// round each.
    pub rope2d_qkv_h: Option<Rope2dQkvHFn>,
    /// Slot 1098: `pd_video_nv12_rgb_ref` - slot 1034's arguments with the
    /// chroma replicated over its 2 x 2 luma block instead of interpolated:
    /// the frames transformers' PyAV loader (FFmpeg's unscaled yuv420p ->
    /// rgb24) hands a video model.
    pub video_nv12_rgb_ref: Option<VideoNv12RgbFn>,
    /// Slot 1099: `pd_f16_gemm_qkv_rope2d` - Muse Glimmer's tower q | k | v
    /// projection as one GEMM over the stacked `[3 d][in_dim]` weight,
    /// landed as the three half planes with the biases, the 2D NORM-pair
    /// rope and q's scale in the epilogue: slot 1097's bits without the
    /// three f32 planes it reads.
    pub f16_gemm_qkv_rope2d: Option<F16GemmQkvRope2dFn>,
    /// Slot 1100: `pd_nvf4_dequant_bf16` - a ModelOpt NVFP4 plane (row
    /// layout) decoded to bf16, `bf16((e2m1 * e4m3) * scale2)` rounded once:
    /// the W4A16 plane a prefill-width bf16 GEMM multiplies.
    pub nvf4_dequant_bf16: Option<Nvf4DequantBf16Fn>,
    /// Slot 1101: `pd_bf16_gemm_pf_sc` - slot 756 (no bias) with the sums
    /// scaled once before landing: the W4A16 prefill route's tile, an NVFP4
    /// plane's global scale applied to its exactly-decoded weights' sums.
    pub bf16_gemm_pf_sc: Option<Bf16GemmPfScFn>,
    /// Slot 1102: `pd_swiglu_quantize_nvf4_gs` - `pd_swiglu_kernel`'s value
    /// and slot 971's static-scale nvf4 codes of it in one pass (the f32
    /// swiglu plane never written): a W4A4 down projection's activations.
    pub swiglu_quantize_nvf4_gs: Option<SwigluQuantizeNvf4GsFn>,
    /// Slot 1103: `pd_rope2d_table` - the 2D NORM-pair rope's sin / cos for
    /// every (position, pair) at one theta step, `[n_pos][hd / 4]` float2
    /// `{sinf, cosf}` of the serial theta slot 1097 forms: built once a
    /// tower pass for slot 1104.
    pub rope2d_table: Option<Rope2dTableFn>,
    /// Slot 1104: `pd_f16_gemm_qkv_rope2d_t` - slot 1099 reading each
    /// rotation's sin / cos from slot 1103's table instead of forming them
    /// per element: the same bits.
    pub f16_gemm_qkv_rope2d_t: Option<F16GemmQkvRope2dTFn>,
    /// Slot 1105: `pd_nvf4_gemm_f4t_swq2_gs` - the SWQ tile (f4t2) over the
    /// gate and up planes as they are (no interleaved copy), landing the down
    /// projection's activations quantized against its static input scale:
    /// the codes of f4 GEMM gate + f4 GEMM up + slot 1102, without the two
    /// f32 planes.
    pub nvf4_gemm_f4t_swq2_gs: Option<Nvf4GemmF4tSwq2GsFn>,
    /// Slot 1106: `pd_nvf4_dequant_bf16_tf` - slot 1100 over a FRAGMENT-
    /// ordered plane (the tc_tf layout), landed row-major: the same bf16
    /// weights for the W4A16 prefill route's tile.
    pub nvf4_dequant_bf16_tf: Option<Nvf4DequantBf16Fn>,
    /// Slot 1107: `pd_nvf4_gemm_tc_tf16` - slot `nvf4_gemm_tc_tf`'s tile over
    /// activations already in bf16 (`x` is a bf16 `[batch, in_dim]` plane),
    /// streamed by cp.async instead of converted from f32 every K-stage.
    /// Bit-identical to the f32 entry on the rows the copy came from.
    pub nvf4_gemm_tc_tf16: Option<Nvf4GemvBatchFn>,
    /// Slot 1108: `pd_rmsnorm_add_scale_norm2` - slot 777 with the post norm
    /// and the next norm at their own eps, each output optional (f32, bf16,
    /// and the next norm's NVFP4 codes against a static global scale - the
    /// bytes `quantize_nvf4_gs` writes). `-2` outside its band (rows < 256,
    /// n % 4 / n % 128 with codes, unaligned planes): the caller keeps the
    /// chain.
    pub rmsnorm_add_scale_norm2: Option<RmsnormAddScaleNorm2Fn>,
    /// Slot 1109: `pd_mul_sigmoid_bf16` - `mul_sigmoid`'s product landed as
    /// bf16 rows (`convert_f32_bf16`'s rounding), the f32 product written
    /// back only when `wx`. `-2` on n % 4 or unaligned planes.
    pub mul_sigmoid_bf16: Option<MulSigmoidBf16Fn>,
    /// Slot 1110: `pd_scale_softcap` - the logit epilogue in one pass,
    /// `x = cap * tanh((x * s) / cap)` (cap 0: `x * s`), the scale and
    /// softcap kernels' expression in their order: their bits, one read and
    /// one write of the logits plane.
    pub scale_softcap: Option<ScaleSoftcapFn>,
    /// Slot 1111: `pd_nvf4_blocked_mark` - register a W4A4 NVFP4 plane the
    /// engine uploaded BLOCKED (`[row tile 128][256-K chunk][128 rows][128
    /// B]` codes, `[..][16 B]` scales): the f4 TMA tiles' map builders read
    /// it through 4D maps, every row-major entry refuses it. `-2` off `out %
    /// 128` / `in % 256`.
    pub nvf4_blocked_mark: Option<Nvf4BlockedMarkFn>,
    /// Slot 1112: `pd_nvf4_tcw_group` - the weights-as-B W4A16 tile over 2..4
    /// fragment planes reading the same bf16 activations in ONE launch
    /// (`x16`, `data[]`, `scale[]`, `y[]`, `s2[]`, `M[]`, `np`, `K`, `N`):
    /// the stacked row tiles fill the die where each plane alone leaves SMs
    /// idle; a thin last wave splits its tail over K. `-2` where it does not
    /// apply (M % 128, np, N <= 16) - the caller keeps the per-plane GEMMs.
    pub nvf4_tcw_group: Option<Nvf4TcwGroupFn>,
    /// Slot 1113: `pd_attn_verify_rows_paged` - the spec verify chunk's
    /// attention partial over fp8 paged pools, four rows of a slot a CTA
    /// with every KV tile staged once (the per-row partial's args + `k1`
    /// before `scale`), into the per-row partial's layout. `-2` off its
    /// shapes (hd 128, G 9..16, fp8, k1 % 4, rows % k1, rows >= 64).
    pub attn_verify_rows_paged: Option<AttnVerifyRowsPagedFn>,
    /// Slot 1114: `pd_rmsnorm_bres` - the sandwich norms over a bf16
    /// residual stream: `x = bf16((x + rmsnorm(bf16(proj)) * w_post) * s)`
    /// when `proj` is set (f32, or bf16 with `proj16`), then the next norm of
    /// the stored row when `wpre` is set, landed as any of f32 `xn`, bf16
    /// `x16`, the NVFP4 codes `q4` / `qs4` at static scale `gs`. Any row
    /// count; `-2` off n % 4 (n % 128 with q4) or the planes' alignment.
    pub rmsnorm_bres: Option<RmsnormBresFn>,
    /// Slot 1115: `pd_nvf4_gemm_tc16_o16` - tcw (slot 1110's fragment-plane
    /// GEMM over staged bf16 rows) landed as BF16: the f32 landing rounded
    /// to nearest, the projection class of a bf16 residual stream. No bias,
    /// no general K-split; `-2` off tcw's shapes - the caller lands f32.
    pub nvf4_gemm_tc16_o16: Option<Nvf4GemmTc16O16Fn>,
    /// Slot 1116: `pd_nvf4_gemm_f4_o16` - the W4A4 f4 GEMM's f32 landing
    /// (`pd_nvf4_gemm_f4t`, no bias) landed as BF16, rounded to nearest, on
    /// the f4w tile: `(data, scale, xq, xs, y16, scale2, in, out, batch,
    /// stream)`. `-2` off f4w's shapes and rows - the caller lands f32.
    pub nvf4_gemm_f4_o16: Option<Nvf4GemmF4O16Fn>,
    /// Slot 1117: `pd_sample_rows_ep` - the logit epilogue (slot 1110's
    /// scale + softcap) fused into `sample_rows`: greedy / categorical rows
    /// apply it in registers (same bits), every other row's plane is
    /// written back as before. `(logits, params, out, rows, n, scale, cap,
    /// stream)`; `-2` off the chunked sampler's shapes.
    pub sample_rows_ep: Option<SampleRowsEpFn>,
    /// Slot 1118: `pd_attn_prefill_paged_gate16` - the paged prefill
    /// attention (hd128, G 16, fp8 or f16 pools, the wide rung) with
    /// muse-glimmer's output gate in the store: `x16` rows =
    /// `bf16(o * sigmoid(gate))`, slot 1109's bits without the f32 plane.
    /// Slot 925's args with `x16` for `out`, then `gate` before `stream`;
    /// `-2` off that rung.
    pub attn_prefill_paged_gate16: Option<AttnPrefillPagedGate16Fn>,
    /// Slot 1119: `pd_sample_rows_ept` - slot 1117 with the top-k rows
    /// (mode 5) in it: they read the raw logits through the segmented chunk
    /// heads and the trunc tail with the epilogue inline, so only modes 0,
    /// 4 and 6 get the plane written back. `(logits, params, trunc, out,
    /// rows, n, scale, cap, stream)`; `-2` off the shapes - the caller runs
    /// slot 1117 / 1110 and `sample_rows_t`.
    pub sample_rows_ept: Option<SampleRowsEptFn>,
    /// Slot 1120: `pd_nvf4_tcw_group_o16` - slot 1112 with plane `p`
    /// landing bf16 (the f32 landing rounded to nearest, in the plane's own
    /// storage) where bit `p` of `o16m` is set: slot 1112's args with `o16m`
    /// before `stream`.
    pub nvf4_tcw_group_o16: Option<Nvf4TcwGroupO16Fn>,
    /// Slot 1121: `pd_attn_prefill_paged_gate16q` - slot 1118 over q as f16
    /// already scaled (slot 1122 / 929's rows: the halves the Q stage forms,
    /// so 1118's bits). Slot 1118's args; `-2` off the rung, where the
    /// caller has no f32 q to fall back on.
    pub attn_prefill_paged_gate16q: Option<AttnPrefillPagedGate16Fn>,
    /// Slot 1122: `pd_qkv_norm_rope_batch_q16i` - slot 929 over bf16 q / k /
    /// v with rope factors kept: q as f16(value * qscale) from the f32 value
    /// the i16 launcher would write. `-2` off the v3 closed-form arm.
    pub qkv_norm_rope_batch_q16i: Option<QkvNormRopeBatchQ16iFn>,
    /// Slot 1123: `pd_m5_embed` - Mistral 5: embedding rows into the 3 bf16 streams `(table, ids, streams, rows, width, stream)`.
    pub m5_embed: Option<M5EmbedFn>,
    /// Slot 1124: `pd_m5_wide_read` - Mistral 5: one or two wide-residual reads + RMSNorm into f32 rows of bf16 values `(streams, la, wa, oa, lb, wb, ob, rows, width, eps, values, stream)` - `values`: la / lb are f32 gate values (a GGUF export's), else bf16 read logits; `-2` past width 4096.
    pub m5_wide_read: Option<M5WideReadFn>,
    /// Slot 1125: `pd_m5_wide_write` - Mistral 5: wide-residual write of one or two f32 updates (bf16-rounded on read) `(streams, ua, ub, write_logit, retention_logit, rows, width, max_forget, values, stream)` - `values`: the two are f32 write gates and retention diagonal (a GGUF export's), else bf16 logits.
    pub m5_wide_write: Option<M5WideWriteFn>,
    /// Slot 1126: `pd_m5_act` - Mistral 5: the tanh-clamped squared ReLU over f32 planes `(x, y, n, clamp, round_clamp, stream)`.
    pub m5_act: Option<M5ActFn>,
    /// Slot 1127: `pd_m5_route` - Mistral 5: sigmoid + score-space bias top-k router `(logits, bias, ids, wts, rows, n_exp, k, scale, stream)`; `-2` past 1024 experts / k 16.
    pub m5_route: Option<M5RouteFn>,
    /// Slot 1128: `pd_m5_mxf8_fold` - Mistral 5: load-time bf16 + power-of-two qscale -> MXFP8 codes + E8M0 bytes `(w, qs, data, scale, n_blocks, bad, stream)`.
    pub m5_mxf8_fold: Option<M5Mxf8FoldFn>,
    /// Slot 1129: `pd_m5_layernorm` - Mistral 5: LayerNorm (weight + bias, bf16) over f32 rows, bf16 values out `(x, w, b, y, rows, width, eps, stream)`.
    pub m5_layernorm: Option<M5LayernormFn>,
    /// Slot 1130: `pd_m5_gdp_conv` - Mistral 5: GDP causal conv + SiLU over runs with the carried inputs `(x, x_stride, w, state, run_of, run_first, run_len, run_slot, out, rows, runs, ch, stash, run_stash, cap, run_cap, stream)` - a run with a stash base also lands its carried inputs after every row; a run with a capture its window at one row into a prefix checkpoint.
    pub m5_gdp_conv: Option<M5GdpConvFn>,
    /// Slot 1131: `pd_m5_gdp_prep` - Mistral 5: GDP q/k L2 norms in place + beta / log-decay `(qkv, pr, pr_stride, boff, doff, a_log, dt_bias, beta, g, rows, ch, a_direct, stream)` - `a_direct`: a_log holds A = -exp(A_log) itself.
    pub m5_gdp_prep: Option<M5GdpPrepFn>,
    /// Slot 1132: `pd_m5_gdp_gnorm` - Mistral 5: GDP gated RMSNorm per 64-group `(o, z, z_stride, zoff, w, y, rows, eps, stream)`.
    pub m5_gdp_gnorm: Option<M5GdpGnormFn>,
    /// Slot 1133: `pd_m5_rmsnorm` - Mistral 5: bf16-rounding RMSNorm over f32 rows (bf16 weight) `(x, w, y, rows, width, eps, stream)`.
    pub m5_rmsnorm: Option<M5RmsnormFn>,
    /// Slot 1134: `pd_m5_gdp_recur` - Mistral 5: Gated DeltaProduct recurrence over runs `(qkv, ch, beta, g, state, slot_stride, run_first, run_len, run_slot, o, runs, stash, run_stash, cap, run_cap, max_len, stream)` - a run with a stash base also lands the state after every row; a run with a capture the state after one row into a prefix checkpoint; max_len: the pass's longest run (<= 8 takes the 2-token ring).
    pub m5_gdp_recur: Option<M5GdpRecurFn>,
    /// Slot 1135: `pd_m5_kv_store` - Mistral 5: K / V rows into the paged fp8 store (528-byte rows) `(x, x_stride, koff, voff, row_sp, bt, bt_stride, pool, rows, stream)`.
    pub m5_kv_store: Option<M5KvStoreFn>,
    /// Slot 1136: `pd_m5_idx_store` - Mistral 5: indexer keys into the paged fp8 store `(k, row_sp, bt, bt_stride, codes, scales, rows, stream)`.
    pub m5_idx_store: Option<M5IdxStoreFn>,
    /// Slot 1137: `pd_m5_idx_query` - Mistral 5: indexer queries -> fp8 per head + folded head weights `(q, w, w_stride, q8, wq, rows, wscale, stream)`.
    pub m5_idx_query: Option<M5IdxQueryFn>,
    /// Slot 1138: `pd_m5_idx_scores` - Mistral 5: indexer scores over a slot's keys `(q8, wq, row_sp, bt, bt_stride, codes, scales, out, lmax, groups, gout, n_groups, stream)`.
    pub m5_idx_scores: Option<M5IdxScoresFn>,
    /// Slot 1139: `pd_m5_topk` - Mistral 5: top-k positions a row (ascending) `(scores, lmax, row_sp, rows_list, idx, count, rows, k, stream)`; `-2` past k 2048.
    pub m5_topk: Option<M5TopkFn>,
    /// Slot 1140: `pd_m5_mqa` - Mistral 5: sparse MQA attention, dense causal groups + per-row key lists `(q, q_stride, groups, n_groups, sparse_rows, n_sparse, row_sp, idx, idx_stride, count, bt, bt_stride, pool, out, scale, part, part_rows, stream)` - a pass of at most part_rows key-list rows splits each row's keys over 16 spans through `part` (part_rows x 16 x 4128 f32) and a merge.
    pub m5_mqa: Option<M5MqaFn>,
    /// Slot 1141: `pd_m5_moe_sort` - Mistral 5: group routed pairs by expert `(ids, pairs, n_exp, off, list, active, n_active, stream)`.
    pub m5_moe_sort: Option<M5MoeSortFn>,
    /// Slot 1142: `pd_m5_mxf8_rows` - Mistral 5: dynamic MXFP8 over f32 rows in place `(x, n_blocks, stream)`.
    pub m5_mxf8_rows: Option<M5Mxf8RowsFn>,
    /// Slot 1143: `pd_m5_moe_up` - Mistral 5: grouped expert w1 (MXFP4 x MXFP8) + clamped relu^2 `(x8, list, off, active, n_active, max_active, w1, s1, h, topk, clamp, stream)`.
    pub m5_moe_up: Option<M5MoeUpFn>,
    /// Slot 1144: `pd_m5_moe_down` - Mistral 5: grouped expert w2 (MXFP4 x MXFP8) `(h8, list, off, active, n_active, max_active, w2, s2, y, stream)`.
    pub m5_moe_down: Option<M5MoeDownFn>,
    /// Slot 1145: `pd_m5_moe_combine` - Mistral 5: weighted routed sum `(y, w, out, rows, topk, width, stream)`.
    pub m5_moe_combine: Option<M5MoeCombineFn>,
    /// Slot 1146: `pd_m5_fp4_split` - Mistral 5: repack MXFP4 codes from the interleaved to the split nibble order in place `(w, n_blocks, stream)`.
    pub m5_fp4_split: Option<M5Fp4SplitFn>,
    /// Slot 1147: `pd_m5_mxf8_quant` - Mistral 5: f32 rows to MXFP8 codes + E8M0 bytes `(x, q, s, n_blocks, stream)`.
    pub m5_mxf8_quant: Option<M5Mxf8QuantFn>,
    /// Slot 1148: `pd_m5_moe_tiles` - Mistral 5: the 64-pair expert tiles from slot 1141 `(off, active, n_active, tiles, n_tiles, cap, stream)`.
    pub m5_moe_tiles: Option<M5MoeTilesFn>,
    /// Slot 1149: `pd_m5_moe_tc` - Mistral 5: the grouped expert GEMM on the block-scale tensor cores, mode 0 w1 + relu^2 + MXFP8 / mode 1 w2 `(mode, wq, ws, xq, xs, list, off, tiles, n_tiles, max_tiles, hq, hs, y, topk, clamp, stream)`.
    pub m5_moe_tc: Option<M5MoeTcFn>,
    /// Slot 1150: `pd_m5_mtp_in` - Mistral 5: the MTP head's input rows `[rmsnorm(embed) | rmsnorm(h)]` `(embed, ids, h, norm_e, norm_h, out, rows, eps, stream)`.
    pub m5_mtp_in: Option<M5MtpInFn>,
    /// Slot 1151: `pd_m5_add3` - Mistral 5: `y = bf16((bf16(a) + bf16(b)) + bf16(c))`, b / c nullable `(a, b, c, y, n, stream)`.
    pub m5_add3: Option<M5Add3Fn>,
    /// Slot 1152: `pd_m5_img_prep` - Mistral 5: a picture's f16 patch rows through mistral_common's processor (cv2 INTER_AREA resize, CLIP mean / std) `(src, sw, sh, dw, dh, mean, std, out, row0, stream)`.
    pub m5_img_prep: Option<M5ImgPrepFn>,
    /// Slot 1153: `pd_m5_img_rows` - Mistral 5: picture rows over the embedded streams `(streams, rows, feats, n, width, stream)`.
    pub m5_img_rows: Option<M5ImgRowsFn>,
    /// Slot 1154: `pd_m5_top2` - Mistral 5: greedy pick + runner-up + log-probs of a few long rows (the draft head's), split over the row `(logits, out, alt, stats, part, rows, n, stream)` - part: rows x 32 x 24 bytes; stats {log p(top1), 0, log p(top2), H2}.
    pub m5_top2: Option<M5Top2Fn>,
    /// Slot 1155: `pd_m5_moe_plan` - Mistral 5: a small pass's routing plan in one block - slots 1127 + 1141 + 1148 `(logits, bias, ids, wts, rows, n_exp, k, scale, off, list, active, n_active, tiles, n_tiles, cap, stream)`; `-2` past 1024 pairs or 512 experts.
    pub m5_moe_plan: Option<M5MoePlanFn>,
    /// Slot 1156: `pd_ca_mel_norm` - Cohere Transcribe 2: per-bin mel normalization over each chunk's valid frames (mean, unbiased variance, 1e-5 on the deviation; f64 sums) `(mel, out, segs[n][3] = (row0, valid, frames), n, stream)`.
    pub ca_mel_norm: Option<CaMelNormFn>,
    /// Slot 1157: `pd_ca_sub_stem` - Cohere Transcribe 2: the subsampler's first conv (1 -> C, 3x3, stride 2, pad 1) + bias + SiLU into f16 `[t][64][C]` `(mel, w, b, out, segs[n][4] = (in_row0, in_len, out_row0, out_len), n, rows, channels, stream)`.
    pub ca_sub_stem: Option<CaSubStemFn>,
    /// Slot 1158: `pd_ca_sub_dw` - Cohere Transcribe 2: a depthwise 3x3 / stride 2 / pad 1 conv + bias over f16 `[t][f][C]` rows `(in, w, b, out, segs, n, rows, channels, fin, stream)`.
    pub ca_sub_dw: Option<CaSubDwFn>,
    /// Slot 1159: `pd_ca_rms_h` - Cohere Transcribe 2: RMSNorm of f32 rows into f16 `(x, w, y, rows, d, eps, stream)`.
    pub ca_rms_h: Option<CaRmsHFn>,
    /// Slot 1160: `pd_ca_qk_rope` - Cohere Transcribe 2: per-head q / k RMSNorm then the rotate-half rope, in place on a fused q|k|v f16 landing, optionally appending k / v to a `[slots][max_pos][hk][hd]` cache `(qkv, wq, wk, pos, slot, cos, sin, kc, vc, max_pos, rows, hq, hk, hd, eps, stream)`.
    pub ca_qk_rope: Option<CaQkRopeFn>,
    /// Slot 1161: `pd_ca_dwconv` - Cohere Transcribe 2: the conformer conv module's depthwise conv (BatchNorm folded) + SiLU within each chunk, f16 in / out `(x, w, b, y, cu, n, rows, d, k, stream)`.
    pub ca_dwconv: Option<CaDwconvFn>,
    /// Slot 1162: `pd_ca_gemm_glu` - Cohere Transcribe 2: the f16 ring with a gated landing - mode 0 SwiGLU with both biases, 1 GLU over a biased projection (weight + bias re-laid in 16-row blocks) `(w, x, y, bias, in_dim, out_dim, batch, mode, stream)`.
    pub ca_gemm_glu: Option<CaGemmGluFn>,
    /// Slot 1163: `pd_ca_kv_norm` - Cohere Transcribe 2: RMSNorm of each cross-attention K head in place in `[rows][L][2][d]` rows `(kv, wn, rows, layers, heads, hd, eps, stream)`.
    pub ca_kv_norm: Option<CaKvNormFn>,
    /// Slot 1164: `pd_ca_embed` - Cohere Transcribe 2: f16 token rows into the f32 residual `(ids, table, out, rows, d, stream)`.
    pub ca_embed: Option<CaEmbedFn>,
    /// Slot 1165: `pd_ca_dec_attn` - Cohere Transcribe 2: decode attention per (row, q head) - self over the GQA cache to the row's position, or cross over a chunk's K/V rows with q RMSNorm'd `(q, q_stride, kc, vc, slot, len, qn, out, rows, hq, hk, hd, max_pos, kv_stride, slot_stride, eps, stream)`.
    pub ca_dec_attn: Option<CaDecAttnFn>,
    /// Slot 1166: `pd_ca_pick` - Cohere Transcribe 2: greedy pick (first on a tie) + its log-probability per row `(logits, ids, lp, rows, v, stream)`.
    pub ca_pick: Option<CaPickFn>,
    /// Slot 1167: `pd_ca_ctc_lp` - Cohere Transcribe 2: the word timestamp head's log-softmax gathered at a text's classes `(logits, stride, v, cls, n_cls, out, rows, stream)`.
    pub ca_ctc_lp: Option<CaCtcLpFn>,
    /// Slot 1168: `pd_ca_bnd` - Cohere Transcribe 2: the word boundary head's glue over one chunk, mode 0 projector, 1 GroupNorm + im2col, 2 exact GELU, 3 classifier `(mode, x, enc, sub, mel, w, b, out, stats, frames, h, k, dil, stream)`.
    pub ca_bnd: Option<CaBndFn>,
    /// Slot 1169: `pd_ca_w8a8_gemm` - Cohere Transcribe 2: the encoder's FP8 class (Cohere's fp8_scales recipe), e4m3 x e4m3 into f32 with per-channel weight scales `(w, x, y, bias, sw, sx, s_next, in_dim, out_dim, batch, epi, stream)` - epi 0 f16, 1 bias + residual, 2 SwiGLU -> e4m3 at `s_next`, 3 GLU -> f16 (2 / 3 off the 16-row re-lay).
    pub ca_w8a8_gemm: Option<CaW8a8GemmFn>,
    /// Slot 1170: `pd_ca_rms_q` - Cohere Transcribe 2: RMSNorm of f32 rows into e4m3 at a static scale `(x, w, y, rows, d, eps, scale, stream)`.
    pub ca_rms_q: Option<CaRmsQFn>,
    /// Slot 1171: `pd_ca_gemv` - Cohere Transcribe 2: the decoder's linears at any step width on the tensor cores, one summation order whatever the width `(w, x, y, bias, in_dim, out_dim, batch, epi, stream)` - epi 0 f16, 1 bias + residual onto f32, 2 SwiGLU -> f16 off the 16-row re-lay (bias may be null), 3 f32.
    pub ca_gemv: Option<CaGemvFn>,
    /// Slot 1172: `pd_bf16_draft_seen` - a speculative draft's pick among
    /// the ids each row's slot has seen past the lm_head prefix it drafts
    /// over: (w, x, logits, prefix, ids, cnt, cap, row_slot, ext, pick,
    /// rows, n_max, in_dim, stream). Row r's logits over
    /// `ids[row_slot[r] * cap..][..cnt]` land in `ext` (`[rows, cap]`); where
    /// the best beats `logits` row r's at `pick[r]` strictly, `pick[r]`
    /// becomes `prefix + j`.
    pub bf16_draft_seen: Option<Bf16DraftSeenFn>,
    /// Slot 1173: `pd_b12_pack` - a bf16 plane `[rows, in_dim]` (in_dim a
    /// multiple of 64) into the lossless 12-bit layout slot 1174 reads, in
    /// two phases around the host's prefix sum: (w, rows, in_dim, tb, cnt,
    /// rx, lo, cd, exc, phase, stream). Phase 0 lands `tb` (a u16 a
    /// 64-weight tile: its base exponent, or 0x8000 | its rank among the
    /// row's raw tiles) and `cnt` (raw tiles a row); phase 1 lands `lo`,
    /// `cd` and `exc` given `rx`, the exclusive prefix sum of `cnt`.
    pub b12_pack: Option<B12PackFn>,
    /// Slot 1174: `pd_b12_gemv_nk_mr_f32` - slot 522's staged multi-row arm
    /// over a slot-1173 plane: (lo, cd, tb, rx, exc, x, y, in_dim, out_dim,
    /// batch, stream), no bias. Every row bit-identical to slot 522's (and so
    /// to the one-row narrow-K GEMV's). Serves 2 to 16 rows of the deep, wide
    /// planes that arm takes; 801 for anything else.
    pub b12_gemv_nk_mr_f32: Option<B12GemvNkMrFn>,
    /// Slot 1175: `pd_bf16_gemv_mrow_exact_2seg_f32` - slot 1059 over two
    /// row segments of one plane in one launch: (w, x, y, y2, in_dim,
    /// out_dim, split, silu_inv, batch, stream). Rows `[0, split)` land in
    /// `y` (`[batch, split]`), through `q4x_scale_silu`'s scale + silu when
    /// `silu_inv != 0`; rows `[split, out_dim)` in `y2`. Every row slot
    /// 1059's bit for bit; 801 on a K that is not a multiple of 16.
    pub bf16_gemv_mrow_exact_2seg_f32: Option<Bf16GemvMrowExact2segFn>,
    /// Slot 1176: `pd_matvec_f32_rows_exact` - out = W x over `batch` rows,
    /// every row the f32 batch matvec's decode-row kernel's bits (its walk,
    /// shuffle tree and cross-warp sum), any batch in one launch: (w, x, out,
    /// in_dim, out_dim, batch, stream), `matvec_f32_batch`'s arguments.
    pub matvec_f32_rows_exact: Option<MatvecF32BatchFn>,
    /// Slot 1177: `pd_q4x_moe_gu_swiglu_grp` - `q4x_moe_gu_swiglu`'s output
    /// with an expert's slots walked by one CTA column off its rows staged
    /// once: every (slot, row) the staged pair kernel's bits. `cols` is
    /// scratch for the routing's columns, `1 + batch * k` u32 pairs. 801
    /// where that kernel does not serve or `batch * k > 256`. A null `idx`
    /// (a pack with slot 1210) takes `cols` as the routing front laid them
    /// out.
    pub q4x_moe_gu_swiglu_grp: Option<Q4xMoeGuSwigluGrpFn>,
    /// Slot 1178: `pd_tp_reduce_f32` - a tensor-parallel rank group's
    /// one-shot all-reduce: y = x_0 + x_1 + ... folded in rank order, so
    /// every rank lands the same bits: (link, x, y, n, wire, stream). `y` may
    /// be `x`; wire 0 sends f32 (exact), 1 sends f16. `link` is a
    /// [`TpLinkRaw`], read during the call. Every rank issues the same calls
    /// with the same sizes on a link.
    pub tp_reduce_f32: Option<TpReduceF32Fn>,
    /// Slot 1179: `pd_tp_gather_f32` - the ranks' `[rows, widths[r]]` parts
    /// side by side on every rank: (link, part, y, rows, widths, stream).
    /// `widths` is host memory with one entry a rank, read during the call.
    pub tp_gather_f32: Option<TpGatherF32Fn>,
    /// Slot 1180: `pd_tp_scatter_f32` - the all-reduce's first half: y
    /// `[len[me]]` = the ranks' `x[at[me]..]` summed in rank order: (link, x,
    /// y, at, len, wire, stream). `at` and `len` are host memory, one a rank,
    /// in values, read during the call; a rank may have none. `y` is not `x`.
    pub tp_scatter_f32: Option<TpRunsF32Fn>,
    /// Slot 1181: `pd_tp_spread_f32` - its second half: `y[at[r]..]` = rank
    /// r's part, on every rank: (link, part, y, at, len, wire, stream). Wire 1
    /// rounds a rank's own part as its peers receive it.
    pub tp_spread_f32: Option<TpRunsF32Fn>,
    /// Slot 1182: `pd_bf16_gemm_inv16` - `x W^T` over bf16 activations into
    /// one or two row segments, a row's bits the same in a call of any
    /// `batch`: (w, bias, x16, ya, yb, in_dim, oq, ob, batch, stream). `yb`
    /// null with `ob` 0; no bias with two segments. -2 = declined, by shape.
    pub bf16_gemm_inv16: Option<Bf16GemmInv16Fn>,
    /// Slot 1183: `pd_gated_delta_recurrent_blk` - slot 1078's runs walk in
    /// blocks of 16 tokens, for the f16 state class: (q, k, v, gp, state, out,
    /// run_off, run_len, run_slot, n_runs, rows, max_run, n_heads, head_dim,
    /// cut_row, cut_blob, snap, snap_stride, snap_off, cf, cf_len, stream).
    /// `run_off` null = one run of `max_run` rows against `state`. `q` is
    /// consumed. A cut row is a multiple of 16 or its run's end. `cf` is
    /// scratch of [`gdn_blk_scratch`] floats. `out` null = the chunks'
    /// coefficients alone, into `cf`; `gp` null = the walk alone, off them.
    /// -2 = declined, by state class or head width.
    pub gated_delta_recurrent_blk: Option<GatedDeltaRecurrentBlkFn>,
    /// Slot 1184: `pd_nvf4_moe_gu_swiglu_ring` - the W4A4 gate|up of slots 631
    /// and 1084 on a ring over `moe_align_bm(bm)` blocks, `bm` 32 or 64, the
    /// same bytes a (token, slot): (gdata, gscale, gscale2, udata, uscale,
    /// uscale2, sorted_row, block_expert, xq, xs, fq, fs, in_dim, ff, nblocks,
    /// bm, gs_out, stream). `gs_out` null = block scales alone. in_dim a
    /// multiple of 256. -2 = declined, by shape or die.
    pub nvf4_moe_gu_swiglu_ring: Option<Nvf4MoeGuRingFn>,
    /// Slot 1185: `pd_nvf4_moe_down_ring` - its down: (data, scale, scale2,
    /// sorted_row, sorted_slot, block_expert, topk_w, fq, fs, part, ff, embd,
    /// kw, np, slot_off, nb, bm, half, stream). `bm` 32 with `half` 0 = slot
    /// 408's f32 partials bit for bit; `bm` 64 with `half` 1 = the same values
    /// rounded to f16 (fold with slot 1074). ff a multiple of 256 up to 1024.
    /// -2 = declined.
    pub nvf4_moe_down_ring: Option<Nvf4MoeDownRingFn>,
    /// Slot 1186: `pd_tp_fold_f16` - f16 parts a copy engine brought, summed
    /// in rank order with mine: (from, x, y, rank, ranks, n, stream). `x` is
    /// f32 and rounds to f16 as the peers' did; `from[p]` is rank p's, host
    /// memory read during the call. `n` a multiple of 8, planes 16-byte
    /// aligned; `y` may be `x`. Slot 1180's bits on wire 1.
    pub tp_fold_f16: Option<TpFoldF16Fn>,
    /// Slot 1187: `pd_tp_land_f16` - the peers' rows at their places: (from,
    /// y, y16, at, len, ranks, stream). `y[at[p]..]` = `len[p]` values of rank
    /// p, f16 at `from[p]`; `y16` the same in bf16; either may be null. Multiples of 8;
    /// a rank may have none. Slot 1181's bits.
    pub tp_land_f16: Option<TpLandF16Fn>,
    /// Slot 1188: `pd_q4x_hc_turn_h16` - from a block's output to the next
    /// one's input over the f16 hyper-connection state, the bits of slots
    /// 1067, 1182, `q4x_scale_silu`, 1182 and `q4x_hc_mix`: (h, block_out,
    /// inj, norm_w, down, up, scratch, out, out16, wire, rows, hidden,
    /// lowrank, eps, stream). `inj` holds this block's logits and then the
    /// next mix's. `down` is `[lowrank + 4, 4 * hidden]`, `up` as
    /// `bf16_hcmix_permute` leaves it. `out16`, or null, is `out` in bf16;
    /// `wire`, or null, `out` in f16, and `out` is then rounded to it.
    /// `scratch`: [`hc_turn_scratch`] bytes. -2 = declined, by shape.
    pub q4x_hc_turn_h16: Option<Q4xHcTurnH16Fn>,
    /// Slot 1189: `pd_gdn_commit_jobs` - slot 1087's commit alone for any
    /// (layer, slot) list in one launch: (jobs, n_jobs, n_heads, head_dim,
    /// stream). `jobs`: device memory, six u64 a job - the k, v, g and beta
    /// planes at the job's first kept row, the slot's state, the rows. No two
    /// jobs of one state. -1 = declined as slot 1087; zero jobs probe it.
    pub gdn_commit_jobs: Option<GdnCommitJobsFn>,
    /// Slot 1190: `pd_mla_store` - (y, stride, off, norm_w, eps, inv, pos3,
    /// row_sp, bt, bt_stride, pool, rows, stream) - latent-attention rows into
    /// the paged store: 656 B a token, attn/mla.cuh
    pub mla_store: Option<MlaStoreFn>,
    /// Slot 1191: `pd_mla_heads` - (mode, in, side, stride, off, w, heads, out,
    /// inv, pos3, rows, stream) - every head's own projection: mode 0 a query
    /// into the latent, 1 a latent into the gated value, 2 the same in bf16.
    /// -2 = declined
    pub mla_heads: Option<MlaHeadsFn>,
    /// Slot 1192: `pd_mla_attn` - (q, heads, sink, list, row_sp, sel, sel_k,
    /// cnt, window, bt, bt_stride, pool, lat, rows, splits, span, part, stream):
    /// the attention over the shared rows, causal, windowed or over picked
    /// 4-token groups; part holds rows * heads / 16 * splits * 8224 floats.
    /// -2 = declined
    pub mla_attn: Option<MlaAttnFn>,
    /// Slot 1193: `pd_ipool_keys` - (y, stride, off, tok_w, value, gate, ape,
    /// key_w, eps, inv, pos3, row_sp, run_of, run_len, bt, bt_stride, ring,
    /// pool, rows, stream) - a pooled index's group keys and raw-key ring
    pub ipool_keys: Option<IpoolKeysFn>,
    /// Slot 1194: `pd_ipool_scores` - (y, ys, qoff, x, xs, woff, inv, pos3,
    /// list, row_sp, bt, bt_stride, pool, scores, lmax, rows, stream) - its
    /// scores, [rows][lmax]
    pub ipool_scores: Option<IpoolScoresFn>,
    /// Slot 1195: `pd_hy4_turn` - (h, y, post_w, fold, sb, g, hc_eps, mag, eps,
    /// read_w, gates, x, x16, wire, part, rows, flags, stream) - the
    /// four-stream state from a sublayer's output to the next one's input;
    /// flags 1 write, 2 init, 4 read, 8 the input through f16 (and that to
    /// `wire`, if given); x or x16 may be null; sb: 10 floats of host memory;
    /// part [rows][72] f32 takes the form for a tick's few rows, null a prompt's
    pub hy4_turn: Option<Hy4TurnFn>,
    /// Slot 1196: `pd_hy4_engram_in` - (raw, w, eps, out, rows, stream) -
    /// looked-up rows, each to its head's norm
    pub hy4_engram_in: Option<Hy4EngramInFn>,
    /// Slot 1197: `pd_hy4_engram` - (h, kv, col, eps, at, rows, stream) - the
    /// Engram's update of the state
    pub hy4_engram: Option<Hy4EngramFn>,
    /// Slot 1198: `pd_nvf4_moe_gu_swiglu_lim` - slot 1184's arguments with
    /// (lim, ring, stream) at the end - its and slot 1084's launches with a
    /// clamped SwiGLU. -2 = declined
    pub nvf4_moe_gu_swiglu_lim: Option<Nvf4MoeGuSwigluLimFn>,
    /// Slot 1199: `pd_moe_route_at` - (logits, stride, off, bias, ids, wts,
    /// rows, n_exp, k, scale, stream) - slot 1127 over columns of a wider
    /// plane. -2 = declined
    pub moe_route_at: Option<MoeRouteAtFn>,
    /// Slot 1200: `pd_quantize_nvf4_gs_at` - (x, stride, off, width, q, scale,
    /// rows, gs, stream) - slot 971 over columns of a wider plane, codes and
    /// scales packed
    pub quantize_nvf4_gs_at: Option<QuantizeNvf4GsAtFn>,
    /// Slot 1201: `pd_rmsnorm_at` - (x, stride, off, w, width, eps, y, y16,
    /// rows, stream) - w * rms(columns of a wider plane), f32 and / or bf16 out
    pub rmsnorm_at: Option<RmsnormAtFn>,
    /// Slot 1202: `pd_moe_fold_gated` - (part, half, k, width, gu, stride, off,
    /// ff, y, y16, rows, stream) - a row's k partials summed, then silu(g) * u
    /// of columns [off, off + 2 ff), f32 and / or bf16 out
    pub moe_fold_gated: Option<MoeFoldGatedFn>,
    /// Slot 1203: `pd_hy4d_seed` - (embed, ids, kept, seat, enorm, hnorm, eps,
    /// x, x16, blocks, stream) - a draft block's fusion input: the next
    /// token's embedding and the target's last hidden, each normed
    pub hy4d_seed: Option<Hy4dSeedFn>,
    /// Slot 1204: `pd_hy4d_open` - (embed, ids, mask, fused, gates, q, h,
    /// blocks, stream) - a block's first state, `[blocks * q][3072]`
    pub hy4d_open: Option<Hy4dOpenFn>,
    /// Slot 1205: `pd_hy4d_turn` - (h, y, post, w, eps, x, x16, rows, stream) -
    /// h += y, or post * rms(y); x = w * rms(h). y, post, x, x16 may be null
    pub hy4d_turn: Option<Hy4dTurnFn>,
    /// Slot 1206: `pd_hy4d_keep` - (x, x16, sel, sel_rows, layers, k, src,
    /// seat, kept, kept_sel, seats, n, stream) - target rows a later block
    /// starts from; bit 31 of a `src`: the row picked no groups
    pub hy4d_keep: Option<Hy4dKeepFn>,
    /// Slot 1207: `pd_hy4d_sel` - (kept_sel, seats, layers, k, more, q, seat,
    /// from, out, blocks, stream) - the groups a block's rows attend
    pub hy4d_sel: Option<Hy4dSelFn>,
    /// Slot 1208: `pd_hy4d_step` - (embed, ids, prev, ranks, norm, eps, gu,
    /// pre, down, scale, base, up, vocab, v0, x, ch, cb, q, step, blocks, work,
    /// conf, top, stream) - every block's next token over a rank's part of the
    /// vocabulary; `top`: a u64 a block that orders as (value, lower id), `prev`
    /// every rank's of the step before, null at the first; `work`: 3200 floats
    /// a block. -2 = declined
    pub hy4d_step: Option<Hy4dStepFn>,
    /// Slot 1209: `pd_bf16ks_lane` - (stream, on): give a stream that runs
    /// beside another a bf16 K-split partial plane of its own (`on != 0`;
    /// allocates, so never mid-capture; -1 where eight streams have one
    /// already), or free it (`on == 0`; the stream
    /// drained and every graph captured on it dropped, before the stream is
    /// destroyed). Streams without one share the process plane, which two
    /// concurrent launches would interleave their partials in.
    pub bf16ks_lane: Option<Bf16ksLaneFn>,
    /// Slot 1210: `pd_q4x_route_front` - a verify walk's MoE routing in one
    /// launch: slot 1176's router logits (`w` the f32 plane, or with
    /// `w_bf16 != 0` the bf16 plane it widens, so the same products), then
    /// `moe_topk_batch`'s picks and weights, then slot 1177's columns into
    /// `cols` (null: none) - each the unfused launch's bits. `tickets`:
    /// `1 + ceil(batch / 4)` u32, zero at the first launch, one stream's.
    /// 801 past 256 experts, k 16, batch 64, or `batch * k > 256` with
    /// columns.
    pub q4x_route_front: Option<Q4xRouteFrontFn>,
    /// Slot 1211: `pd_lane_share` - what the launches on `stream` that ask for
    /// it (lanes.cuh) leave to other streams' from here on: those the memory
    /// paces have `sms` blocks, and the blocks of those the products pace, a
    /// prompt walk's long ones, end after `stay` tasks. 0 and 0: the device to
    /// itself, as a stream has of which nothing was said. A captured launch
    /// keeps what held at its capture. No value depends on either. -1: sixteen
    /// streams have a share already.
    pub lane_share: Option<
        unsafe extern "C" fn(stream: *const core::ffi::c_void, sms: u32, stay: u32) -> KernelStatus,
    >,
    /// Slot 1212: `pd_nvf4_hc_chain_size` - `(what, hc, hidden, lr, bits)`:
    /// what slot 1214 wants, 0 the bytes of a mix's planes, 1 the u32 words of
    /// its scratch, 2 the rows a launch takes at most, 3 the parts of a block's
    /// output it sums. 0 where the device does not elect it or the shape is
    /// not its own.
    pub nvf4_hc_chain_size: Option<unsafe extern "C" fn(u32, u32, u32, u32, u32) -> u64>,
    /// Slot 1213: `pd_nvf4_hc_chain_pack` - a mix's planes in the order slot
    /// 1214 reads them, out of its images (`bits` as slot 1212's), its inject
    /// rows in f16 (null: it injects nothing) and its grouped norm's weight.
    /// Once, at load.
    pub nvf4_hc_chain_pack: Option<Nvf4HcChainPackFn>,
    /// Slot 1214: `pd_nvf4_hc_chain` - a decode walk's hyper-connection mix
    /// in one launch over the f32 state: the block's output (null: none)
    /// added by the logits `inj`, the grouped norm, the down with the mix's
    /// own logits into `inj_out` (null: dropped), the silu, the up and the
    /// gated mix into `bi`. With `more` the output is yet to be summed: `out`
    /// `[rows, parts, hidden]` and `more` `[rows, hidden]` times the sigmoid
    /// of `open[row * open_stride]` on top. A row's bits do not depend on the
    /// rows beside it.
    /// `ws` is slot 1212's words, zero between launches; `turn` counts the
    /// launches over it, which may overlap by one. -1 where slot 1212 says 0,
    /// or above its rows.
    pub nvf4_hc_chain: Option<Nvf4HcChainFn>,
    /// Slot 1215: `pd_nvf4_gemm_stream_takes` - `(in, out)`: the rows a
    /// launch of slot 1216 takes at most over a plane of that shape. 0 where
    /// the device does not elect it or the plane is not its own: too small
    /// for a stream, K not 512, 1024, 2048 or 4096, or no whole tiles of 16
    /// outputs.
    pub nvf4_gemm_stream_takes: Option<unsafe extern "C" fn(u32, u32) -> u32>,
    /// Slot 1216: `pd_nvf4_gemm_stream` - up to three row-major planes
    /// `(data, scale, global scale, y, rows)`, all NVFP4 (`bits` 4) or all B8
    /// (8: a byte code a weight, an exponent a 32), over the same f32 rows
    /// `x [rows, in]`, each into its `y [rows, rows of the plane]`, which may
    /// be a prefix of the plane's rows, a multiple of 16 (0: no such plane).
    /// A row's bits do not depend on the rows beside it. `room`: slot 1217's
    /// bytes, zero at first, then this stream's launches'; `turn`: one more
    /// from launch to launch. -1 where slot 1215 says 0, or above its rows.
    pub nvf4_gemm_stream: Option<Nvf4GemmStreamFn>,
    /// Slot 1217: `pd_nvf4_gemm_stream_room` - the bytes of the room that slot
    /// 1216's launches on one stream share.
    pub nvf4_gemm_stream_room: Option<unsafe extern "C" fn() -> u64>,
    /// Slot 1218: `pd_moe_band_room` - `(embd, ff, experts, k)`: the bytes of
    /// the room slots 1219 and 1220 work in. 0 where the device does not elect
    /// them or the experts' shape is not their own.
    pub moe_band_room: Option<unsafe extern "C" fn(u32, u32, u32, u32) -> u64>,
    /// Slot 1219: `pd_nvf4_moe_band` - a decode walk's routed NVFP4 experts in
    /// one launch: `part [rows * k, embd]` = `topk_w * (silu(gate x) * up x)
    /// down^T` for 1 to 64 f32 rows `x [rows, embd]` and their picks `idx
    /// [rows, k]`, each expert read once for up to eight of them; the sum over
    /// a row's picks is the caller's (slot 485). `act [rows * k, ff]`: what
    /// lies between, in an order of its own. A pick's bits depend neither on
    /// the rows beside it nor on their number. `room`: slot 1218's bytes, zero
    /// at first, then this slot's and slot 1220's alone; `turn`: one more from
    /// launch to launch. The experts' shape is the one slot 1218 was asked
    /// with: the launch takes none. -1: declined, nothing touched.
    pub nvf4_moe_band: Option<Nvf4MoeBandFn>,
    /// Slot 1220: `pd_f8g_moe_band` - slot 1219 over FP8 experts as slots
    /// 1056-1058 take them: e4m3 codes `[expert][output][K]` and an f32 scale
    /// a 128 x 128. The rows stay in f16, where those take them to e4m3.
    pub f8g_moe_band: Option<F8gMoeBandFn>,
    /// Slot 1221: `pd_gdn_band_slot` - `(k_heads, v_heads, head_dim, taps,
    /// run)`: the bytes a slot of slots 1222 and 1223 has of a GDN layer of
    /// that shape with runs of up to `run` rows. 0 where the device does not
    /// elect the launch, the layer is not its own or the state class is
    /// neither f16 nor f32.
    pub gdn_band_slot: Option<unsafe extern "C" fn(u32, u32, u32, u32, u32) -> u64>,
    /// Slot 1222: `pd_gdn_band` - the linear attention of a decode walk from
    /// its projections to the out projection's rows `out [rows, v_heads *
    /// head_dim]` in one launch: the gates off the block input `x`, the conv,
    /// the unit norms, the recurrence and the gated norm. `runs [n_runs, 8]`:
    /// each a slot's next rows `(slot, off, len, pos, base, since, fresh,
    /// to)`; `band` holds the slot's state as of `base`, in f16, and its rows
    /// since. A `fresh` run takes the state off `state`, which is in the
    /// state class; that and the conv window `win` stay as they are. A run 16
    /// or more rows behind `base` moves the state on by 16. A row's bits
    /// depend neither on the rows beside it nor on how its sequence came in
    /// runs. -1: declined, nothing touched.
    pub gdn_band: Option<GdnBandFn>,
    /// Slot 1223: `pd_gdn_band_leave` - what slot 1222's slots stand for:
    /// each run's state at its `pos` (in the state class) and the conv's last
    /// inputs (f32) into slot `to` of `to_state` and `to_win` (which may be
    /// `win`). No run is `fresh`: the launch has no state to take one from.
    /// The band stays as it is. -1: declined, nothing touched.
    pub gdn_band_leave: Option<GdnBandLeaveFn>,
    /// Slot 1224: `pd_q4x_qsa_append` - what a decode walk's rows leave in an
    /// attention layer's caches and what their indexer asks with, in one
    /// launch off the projections: `k [rows, 512]` normed, turned and, as
    /// `v`, in e4m3 at its place in the pools; the index queries `idx_q
    /// [rows, 4, 128]`, normed and turned; the raw keys of `iqk [rows, 640]`
    /// in the slots' rings and the pooled key of every block a row closes in
    /// `keys`. `k_norm` carries its one, `iq_norm` and `ik_norm` do not.
    /// `mpos [4, rows]`: the rotary positions by axis; `bpos` those of the
    /// first token of each row's block. The turn is `pd_imrope`'s at
    /// `freq_scale` 1, `ext_factor` 0 and `mscale` 1: the launch takes none
    /// of the three. Rows of one slot are neighbours at consecutive
    /// positions, at most `run` of them. -1: declined, nothing touched.
    pub q4x_qsa_append: Option<Q4xQsaAppendFn>,
    /// Slot 1225: `pd_q4x_qsa_row_room` - the bytes the launches of slot 1226
    /// on one stream share, for rows of up to `k` picks. 0 where `k` is not a
    /// multiple of 4 from 4 to 512, or the device is another than GB10.
    pub q4x_qsa_row_room: Option<unsafe extern "C" fn(k: u32) -> u32>,
    /// Slot 1226: `pd_q4x_qsa_row` - the attention of a decode walk's rows
    /// over their picks `sel [rows, k]`, ascending, and the tokens of the
    /// block each stands in, from the q | gate projection's rows `qg [rows,
    /// 16, 512]` to `out [rows, 4096]`, gated: the norm and the turn of q, the
    /// 8-bit products, the softmax and the gate. The turn is `pd_imrope`'s at
    /// `freq_scale` 1, `ext_factor` 0 and `mscale` 1: the launch takes none
    /// of the three. A row's bits depend neither on the rows beside it nor on
    /// their number. `room`: slot 1225's bytes, zero at first, one stream's.
    /// -1: declined, nothing touched.
    pub q4x_qsa_row: Option<Q4xQsaRowFn>,
    /// Slot 1227: `pd_head_pick_room` - `(in_dim, vocab)`: the bytes of the
    /// room slot 1228 works in over output heads of up to `vocab` rows. 0 where
    /// the device does not elect it or the head is not its own.
    pub head_pick_room: Option<unsafe extern "C" fn(u32, u32) -> u64>,
    /// Slot 1228: `pd_head_pick` - the 64 best of the ids it reads of each of
    /// 1 to 32 f32 rows `x [rows, in_dim]` over the first `vocab` outputs of a
    /// head in NVFP4 (`bits` 4) or B8 (8), in slot 434's order of slot 1216's
    /// logits: `out [rows, 64, 2]` = (id, the logit's bits), here best first,
    /// ids up among equals. No logits are made: `image`, the head's copy in
    /// two bits a weight (gemm/head_pick.cuh), tells which ids lie within
    /// `margin[row]` logits of a row's best, 64 at least and 1024 at most, and
    /// the head is read for those. An id the copy puts lower than that is
    /// missed, so the 64 are slot 434's only where the copy read all of
    /// those: a tie or near-tie of the 64th that it did not read is not among
    /// them.
    /// `margin`: host bytes, null for 8 each. A row the copy cannot tell -
    /// fewer than 64 ids it counts, more than 1024 to read, or a margin that
    /// reaches under the ids it counts - is 0xFFFFFFFF and -inf throughout:
    /// nothing is trimmed. A row's result depends neither on the rows beside
    /// it nor on their number. `room`: slot 1227's bytes, zero at
    /// first, one stream's. -1: declined, nothing touched.
    pub head_pick: Option<HeadPickFn>,
    /// Slot 1229: `pd_f16_gemm_inv` - [`Self::f16_gemm`]'s arguments in ONE
    /// association at every row count, as slot 1091 is the bf16 tile's: the
    /// unsplit tiles only (no K-split, no GEMV band), so a row's bits do not
    /// depend on the rows beside it (a packed prompt walk's f16 planes).
    /// -2 = declined (in_dim % 8, or the wmma path forced).
    pub f16_gemm_inv: Option<F16GemmFn>,
    /// Slot 1230: `pd_f16_hc_chain` - what stands between two blocks of a
    /// prompt walk, over its f16 hyper-connection state in one launch: the
    /// combine of the block's output, the grouped norm, the down with its
    /// silu and its inject logits, the up + mix, each group of 128 rows
    /// through them while its state is in the L2 and nothing normalized
    /// stored. `down` holds the low-rank rows and then the `hc` inject rows,
    /// each column times the norm's `1 + w`; `up` is in slot 530's row order;
    /// both f16. The state and each stream's 1/rms (`nscale [rows][hc]`) are
    /// slot 1067's bit for bit; with `out` null no block came before: the
    /// state stands as it is and `inj` is not read. `m16 [rows][lr]` takes the
    /// low-rank rows. The
    /// mixed rows land in each of `bi` (f32), `bi16` (f16) and `q4` / `qs`
    /// (NVFP4: slot 971's bytes against `gs`, or with `gs` 0
    /// `quantize_nvf4`'s) that is not null. A row's bits depend neither on
    /// the rows beside it nor on their number. `part` is scratch, `ctl` zero
    /// between launches; slot 1231 has their sizes. -1 where it has none for
    /// the shape, a plane it needs is null or a pointer is off 16 bytes.
    pub f16_hc_chain: Option<F16HcChainFn>,
    /// Slot 1231: `pd_f16_hc_chain_size` - `(what, rows, hc, hidden, lr)`: what
    /// slot 1230 wants, 0 the u32 counters for walks of up to `rows` rows, 1
    /// the floats of `part`. 0 where the device does not elect it or the shape
    /// is not its own (hc 4, lr 256, hidden a multiple of 512).
    pub f16_hc_chain_size: Option<unsafe extern "C" fn(u32, u32, u32, u32, u32) -> u32>,
    /// Slot 1232: `pd_q4x_ple_weigh` - the first of two passes that run a
    /// prompt walk's PLE layer over the f16 state: off the keys
    /// `[rows][hc][hidden]`, the state and the values `[rows][hidden]`, all
    /// f16, each (row, stream)'s gate `g [rows][hc]` f32 (slot 510's) and `c =
    /// g / rms(g * V)`. -1 unless `hidden % 4 == 0`.
    pub q4x_ple_weigh: Option<
        unsafe extern "C" fn(
            key: *const core::ffi::c_void,
            h: *const core::ffi::c_void,
            value: *const core::ffi::c_void,
            norm_key: *const core::ffi::c_void,
            norm_query: *const core::ffi::c_void,
            g: *mut core::ffi::c_void,
            c: *mut core::ffi::c_void,
            rows: u32,
            hc: u32,
            hidden: u32,
            eps: f32,
            stream: *mut core::ffi::c_void,
        ) -> KernelStatus,
    >,
    /// Slot 1233: `pd_q4x_ple_add` - the second, over the rows of one
    /// sequence: `h += g * V + silu(conv of P)`, `P[r][s] = c * V * (1 +
    /// norm_conv[s])` the conv's source and `w [hc * hidden][k]` its taps.
    /// `prev`: the `(k - 1) * dil` rows of P before the first, in order, f32;
    /// null: zeros. A row's bits do not depend on where its walk began: the
    /// taps add up in their order, each over the value slot 1234 writes. -1
    /// unless `k == 4` and `hidden % 8 == 0`.
    pub q4x_ple_add: Option<
        unsafe extern "C" fn(
            h: *mut core::ffi::c_void,
            value: *const core::ffi::c_void,
            g: *const core::ffi::c_void,
            c: *const core::ffi::c_void,
            w: *const core::ffi::c_void,
            norm_conv: *const core::ffi::c_void,
            prev: *const core::ffi::c_void,
            rows: u32,
            hc: u32,
            hidden: u32,
            k: u32,
            dil: u32,
            stream: *mut core::ffi::c_void,
        ) -> KernelStatus,
    >,
    /// Slot 1234: `pd_q4x_ple_source` - rows of that P in f32, `out
    /// [rows][hc][hidden]`: what the window behind a walk and the checkpoints
    /// inside it keep.
    pub q4x_ple_source: Option<
        unsafe extern "C" fn(
            value: *const core::ffi::c_void,
            c: *const core::ffi::c_void,
            norm_conv: *const core::ffi::c_void,
            out: *mut core::ffi::c_void,
            rows: u32,
            hc: u32,
            hidden: u32,
            stream: *mut core::ffi::c_void,
        ) -> KernelStatus,
    >,
    /// Slot 1235: `pd_q4x_gdn_seg_blk` - rows `[row0, row0 + n_tokens)` of a
    /// prompt's run through the linear attention, off its projections' rows:
    /// slot 1060's input pass, slot 1061's walk and slot 513's gated norm,
    /// sixteen tokens at a time, a value head a block, the products with the
    /// state on the tensor cores. The run's planes are f16 but for the gates:
    /// `qkv` before the conv, `z`, and `out`, the normed rows, which may be
    /// `z`. `win`: the `taps - 1` raw rows before the run in f32, null for a
    /// fresh one. `state`: one slot's, in the state class. `lead`: the place
    /// of row `row0` in its sequence, mod 16; the sixteens end at multiples of
    /// 16 of the position, so a run cut there keeps its bits. A
    /// re-association of slot 1061 at f16 operands, not its bits. -1 where
    /// slot 1236 does not take the shape.
    pub q4x_gdn_seg_blk: Option<Q4xGdnSegBlkFn>,
    /// Slot 1236: `pd_q4x_gdn_seg_blk_takes` - `(k_heads, v_heads, k_dim,
    /// v_dim, taps)`: whether slot 1235 walks such heads on this device, in
    /// this state class. Asked once, at load.
    pub q4x_gdn_seg_blk_takes: Option<unsafe extern "C" fn(u32, u32, u32, u32, u32) -> i32>,
    /// Slot 1237: `pd_nvf4_moe_walk_room` - `(rows, embd, ff, np)`: the bytes
    /// of the room slot 1238 wants for walks of up to `rows` tokens, the same
    /// for every one. 0 where the experts are not its own: the device, their
    /// shape. Asked at load.
    pub nvf4_moe_walk_room: Option<unsafe extern "C" fn(u32, u32, u32, u32) -> u64>,
    /// Slot 1238: `pd_nvf4_moe_walk` - the routed experts of a prompt walk and
    /// the layer's tail, over `moe_align_bm(64)` blocks: gate and up into `fq`
    /// / `fs`, slot 1084's bytes for a token's pick, then `out[t]` = the sum of
    /// `t`'s picks' outputs (slot 408's, summed on the chip in fixed point) +
    /// `shared[t] * sigmoid(gates[t * srs])`. A row depends neither on the
    /// order the blocks come in nor on the walk's other tokens. `shared` and
    /// `out` in f16. `room`: slot 1237's bytes, zero at first and then this
    /// slot's alone. -1 as slot 1237's 0.
    pub nvf4_moe_walk: Option<Nvf4MoeWalkFn>,
    /// Slot 1239: `pd_q4x_qsa_walk_room` - `(groups, nh, nkv, hd, n_rot, k,
    /// kv_dtype)`: the bytes of the room slot 1240 wants for walks of up to
    /// `groups` groups. 0 where the attention is not its own: the device, the
    /// shape, the pools' type. Asked at load.
    pub q4x_qsa_walk_room: Option<unsafe extern "C" fn(u32, u32, u32, u32, u32, u32, u32) -> u64>,
    /// Slot 1240: `pd_q4x_qsa_walk` - a prompt walk's sparse attention by
    /// groups of eight positions, from the projection's q | gate halves
    /// `[rows][nh][2 hd]` to `out` `[rows][nh hd]` halves: slot 1055's softmax
    /// with the q norm and the rotary positions before it and the sigmoid gate
    /// behind. `grp` `[groups][2]`: a group's first row and its rows,
    /// consecutive positions of one slot with the same position / 8. `mpos`
    /// `[4][rows]`: the rotary positions by axis, `s0 + s1 + s2` = 32 pairs.
    /// `sel` `[rows][k]` / `cnt`: the blocks of four tokens of each row that
    /// sees more than `k` of them whole; the others' are not read. Queries and
    /// weights in e4m3 as the pools are. A row's bits depend on its group
    /// alone, not on the order of its picks. `room`: slot 1239's bytes, any
    /// content. -1 as slot 1239's 0.
    pub q4x_qsa_walk: Option<Q4xQsaWalkFn>,
    /// Slot 1241: `pd_pf_tile_seg` - where slot 1242 takes planes over
    /// `in_dim` columns on this device, how many of them a stretch has that
    /// shares a unit; else 0. Asked at load.
    pub pf_tile_seg: Option<unsafe extern "C" fn(in_dim: u32) -> u32>,
    /// Slot 1242: `pd_pf_tile` - the dense planes of a prompt walk in eight
    /// bits on both sides: `y_p [rows][out_p] = x [rows][in] * W_p^T` for up to
    /// three planes over the same rows (`out_p` 0: none), `W_p` s8 over `ws_p
    /// [out_p]` f32, `x` s8 over `2^xe [in / seg][rows to a whole 16]` (i8);
    /// `y` f32, or with `h16` f16; `h16` 2: `y_0 = silu(x * W_0^T) * (x *
    /// W_1^T)` in f16, two planes of one shape. The first two have whole 256s
    /// of rows; the third lands in f32 whatever `h16` is and may have any
    /// number: its weights and scales then hold a whole 256 of them, and `y_2`
    /// is `[rows][out_2 to a whole 8]`. A row's values depend on no other row.
    /// -1: declined, nothing touched.
    pub pf_tile: Option<PfTileFn>,
    /// Slot 1243: `pd_f16_to_s8_rows` - rows of halves as slot 1242 reads them,
    /// `x8 [rows][in]` over the units `xe`: a stretch's the least power of two
    /// that holds it, but none further under `2^top` than a sum has room for.
    /// `top`: the exponent no value of any row passes 127 times of, or 1000
    /// for each row's own. A row that holds a value which is no number has the
    /// unit -128 throughout, and slot 1242 lands no number for it.
    pub f16_to_s8_rows: Option<
        unsafe extern "C" fn(
            x16: *const core::ffi::c_void,
            x8: *mut core::ffi::c_void,
            xe: *mut core::ffi::c_void,
            in_dim: u32,
            rows: u32,
            top: i32,
            stream: *mut core::ffi::c_void,
        ) -> KernelStatus,
    >,
    /// Slot 1244: `pd_f16_to_s8_plane` - a plane of halves as slot 1242 reads
    /// it, `w8 [out][in]` over `scale [out]` f32.
    pub f16_to_s8_plane: Option<
        unsafe extern "C" fn(
            w16: *const core::ffi::c_void,
            w8: *mut core::ffi::c_void,
            scale: *mut core::ffi::c_void,
            in_dim: u32,
            out_dim: u32,
            stream: *mut core::ffi::c_void,
        ) -> KernelStatus,
    >,
    /// Slot 1245: `pd_f16_hc_chain_s8` - slot 1230 landing the mixed rows in
    /// s8, the bytes slot 1243 makes of its halves: `x8 [rows][hidden]` over
    /// the units `xe [hidden / 256][rows to a whole 16]`. `bi16` and `m16` are
    /// scratch and hold nothing afterwards. -1 also where the rows have other
    /// stretches.
    pub f16_hc_chain_s8: Option<F16HcChainS8Fn>,
    /// Slot 1246: `pd_q4x_gdn_seg_blk_s8` - slot 1235 landing its rows in s8,
    /// the bytes slot 1243 makes of its halves under the same `top` (a head
    /// that is no number lands zeros): `x8 [rows][v_heads * v_dim]` over the
    /// units `xe [v_heads][xn]`, `xn` the rows of the planes to a whole 16. -1
    /// also where a row's stretches are not its heads.
    pub q4x_gdn_seg_blk_s8: Option<Q4xGdnSegBlkS8Fn>,
}

/// Bytes of scratch slot 1188 needs.
pub const fn hc_turn_scratch(rows: usize, hidden: usize, lowrank: usize) -> usize {
    rows * (8 * hidden + 2 * lowrank + 16)
}

/// Tokens a block of slot 1183 covers.
pub const GDN_BLK_TOKENS: usize = 16;
/// Floats of scratch slot 1183 needs for `rows` rows in `runs` runs.
pub const fn gdn_blk_scratch(rows: usize, runs: usize, heads: usize) -> usize {
    (rows / GDN_BLK_TOKENS + runs) * heads * 548
}

/// The most ranks a [`TpLinkRaw`] describes.
pub const TP_MAX_RANKS: usize = 8;
/// Call counters a link keeps on its device; one more word holds "failed".
pub const TP_COUNTERS: usize = 512;
/// f32 values a numbered 16-byte unit carries beside its call number.
pub const TP_UNIT_F32: usize = 3;

/// One rank's end of a tensor-parallel link (`PdTpLink`): slots 1178 to 1181.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TpLinkRaw {
    /// Every rank's receive buffer, peer-mapped: `[2 slots][source][units]`
    /// numbered units of 16 bytes, then `[2 slots][source][full +
    /// TP_COUNTERS]` full ones; zeroed once before the first call.
    pub rx: [*mut CVoid; TP_MAX_RANKS],
    /// `TP_COUNTERS + 1` u32 on this rank's device, zeroed once.
    pub ctr: *mut CVoid,
    /// Two u32 of device-mapped host memory: the call that failed, and the
    /// host's request to stop waiting.
    pub host: *mut CVoid,
    /// Numbered units one source rank has in a slot.
    pub units: u32,
    pub rank: u32,
    pub ranks: u32,
    /// How long a call waits for a peer before it fails the link.
    pub spin_ms: u32,
    /// Full units, 16 bytes of payload each, one source rank has in a slot:
    /// large calls go in these, behind one flag a block.
    pub full: u32,
}

/// See [`KernelTableV1::mla_store`] (slot 1190).
pub type MlaStoreFn = unsafe extern "C" fn(
    y: *const CVoid,
    stride: u32,
    off: u32,
    norm_w: *const CVoid,
    eps: f32,
    inv: *const CVoid,
    pos3: *const CVoid,
    row_sp: *const CVoid,
    bt: *const CVoid,
    bt_stride: u32,
    pool: *mut CVoid,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::mla_heads`] (slot 1191).
pub type MlaHeadsFn = unsafe extern "C" fn(
    mode: u32,
    input: *const CVoid,
    side: *const CVoid,
    stride: u32,
    off: u32,
    w: *const CVoid,
    heads: u32,
    out: *mut CVoid,
    inv: *const CVoid,
    pos3: *const CVoid,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::mla_attn`] (slot 1192).
pub type MlaAttnFn = unsafe extern "C" fn(
    q: *const CVoid,
    heads: u32,
    sink: *const CVoid,
    list: *const CVoid,
    row_sp: *const CVoid,
    sel: *const CVoid,
    sel_k: u32,
    cnt: *const CVoid,
    window: u32,
    bt: *const CVoid,
    bt_stride: u32,
    pool: *const CVoid,
    lat: *mut CVoid,
    rows: u32,
    splits: u32,
    span: u32,
    part: *mut CVoid,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::ipool_keys`] (slot 1193).
pub type IpoolKeysFn = unsafe extern "C" fn(
    y: *const CVoid,
    stride: u32,
    off: u32,
    tok_w: *const CVoid,
    value: *const CVoid,
    gate: *const CVoid,
    ape: *const CVoid,
    key_w: *const CVoid,
    eps: f32,
    inv: *const CVoid,
    pos3: *const CVoid,
    row_sp: *const CVoid,
    run_of: *const CVoid,
    run_len: *const CVoid,
    bt: *const CVoid,
    bt_stride: u32,
    ring: *mut CVoid,
    pool: *mut CVoid,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::ipool_scores`] (slot 1194).
pub type IpoolScoresFn = unsafe extern "C" fn(
    y: *const CVoid,
    ys: u32,
    qoff: u32,
    x: *const CVoid,
    xs: u32,
    woff: u32,
    inv: *const CVoid,
    pos3: *const CVoid,
    list: *const CVoid,
    row_sp: *const CVoid,
    bt: *const CVoid,
    bt_stride: u32,
    pool: *const CVoid,
    scores: *mut CVoid,
    lmax: u32,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4_turn`] (slot 1195).
pub type Hy4TurnFn = unsafe extern "C" fn(
    h: *mut CVoid,
    y: *const CVoid,
    post_w: *const CVoid,
    fold: *const CVoid,
    sb: *const f32,
    g: u32,
    hc_eps: f32,
    mag: f32,
    eps: f32,
    read_w: *const CVoid,
    gates: *mut CVoid,
    x: *mut CVoid,
    x16: *mut CVoid,
    wire: *mut CVoid,
    part: *mut CVoid,
    rows: u32,
    flags: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4_engram_in`] (slot 1196).
pub type Hy4EngramInFn = unsafe extern "C" fn(
    raw: *const CVoid,
    w: *const CVoid,
    eps: f32,
    out: *mut CVoid,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4_engram`] (slot 1197).
pub type Hy4EngramFn = unsafe extern "C" fn(
    h: *mut CVoid,
    kv: *const CVoid,
    col: *const CVoid,
    eps: f32,
    at: *const CVoid,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_moe_gu_swiglu_lim`] (slot 1198).
pub type Nvf4MoeGuSwigluLimFn = unsafe extern "C" fn(
    gdata: *const CVoid,
    gscale: *const CVoid,
    gscale2: *const CVoid,
    udata: *const CVoid,
    uscale: *const CVoid,
    uscale2: *const CVoid,
    sorted_row: *const CVoid,
    block_expert: *const CVoid,
    xq: *const CVoid,
    xs: *const CVoid,
    fq: *mut CVoid,
    fs: *mut CVoid,
    in_dim: u32,
    ff: u32,
    nblocks: u32,
    bm: u32,
    gs_out: *const CVoid,
    lim: f32,
    ring: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::moe_route_at`] (slot 1199).
pub type MoeRouteAtFn = unsafe extern "C" fn(
    logits: *const CVoid,
    stride: u32,
    off: u32,
    bias: *const CVoid,
    ids: *mut CVoid,
    wts: *mut CVoid,
    rows: u32,
    n_exp: u32,
    k: u32,
    scale: f32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::quantize_nvf4_gs_at`] (slot 1200).
pub type QuantizeNvf4GsAtFn = unsafe extern "C" fn(
    x: *const CVoid,
    stride: u32,
    off: u32,
    width: u32,
    q: *mut CVoid,
    scale: *mut CVoid,
    rows: u32,
    gs: f32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::rmsnorm_at`] (slot 1201).
pub type RmsnormAtFn = unsafe extern "C" fn(
    x: *const CVoid,
    stride: u32,
    off: u32,
    w: *const CVoid,
    width: u32,
    eps: f32,
    y: *mut CVoid,
    y16: *mut CVoid,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::moe_fold_gated`] (slot 1202).
pub type MoeFoldGatedFn = unsafe extern "C" fn(
    part: *const CVoid,
    half: u32,
    k: u32,
    width: u32,
    gu: *const CVoid,
    stride: u32,
    off: u32,
    ff: u32,
    y: *mut CVoid,
    y16: *mut CVoid,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4d_seed`] (slot 1203).
pub type Hy4dSeedFn = unsafe extern "C" fn(
    embed: *const CVoid,
    ids: *const CVoid,
    kept: *const CVoid,
    seat: *const CVoid,
    enorm: *const CVoid,
    hnorm: *const CVoid,
    eps: f32,
    x: *mut CVoid,
    x16: *mut CVoid,
    blocks: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4d_open`] (slot 1204).
pub type Hy4dOpenFn = unsafe extern "C" fn(
    embed: *const CVoid,
    ids: *const CVoid,
    mask: u32,
    fused: *const CVoid,
    gates: *const CVoid,
    q: u32,
    h: *mut CVoid,
    blocks: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4d_turn`] (slot 1205).
pub type Hy4dTurnFn = unsafe extern "C" fn(
    h: *mut CVoid,
    y: *const CVoid,
    post: *const CVoid,
    w: *const CVoid,
    eps: f32,
    x: *mut CVoid,
    x16: *mut CVoid,
    rows: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4d_keep`] (slot 1206).
pub type Hy4dKeepFn = unsafe extern "C" fn(
    x: *const CVoid,
    x16: *const CVoid,
    sel: *const CVoid,
    sel_rows: u32,
    layers: u32,
    k: u32,
    src: *const CVoid,
    seat: *const CVoid,
    kept: *mut CVoid,
    kept_sel: *mut CVoid,
    seats: u32,
    n: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4d_sel`] (slot 1207).
pub type Hy4dSelFn = unsafe extern "C" fn(
    kept_sel: *const CVoid,
    seats: u32,
    layers: u32,
    k: u32,
    more: u32,
    q: u32,
    seat: *const CVoid,
    from: *const CVoid,
    out: *mut CVoid,
    blocks: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::hy4d_step`] (slot 1208).
pub type Hy4dStepFn = unsafe extern "C" fn(
    embed: *const CVoid,
    ids: *const CVoid,
    prev: *const CVoid,
    ranks: u32,
    norm: *const CVoid,
    eps: f32,
    gu: *const CVoid,
    pre: *const CVoid,
    down: *const CVoid,
    scale: f32,
    base: *const CVoid,
    up: *const CVoid,
    vocab: u32,
    v0: u32,
    x: *const CVoid,
    ch: *const CVoid,
    cb: f32,
    q: u32,
    step: u32,
    blocks: u32,
    work: *mut CVoid,
    conf: *mut CVoid,
    top: *mut CVoid,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::tp_reduce_f32`] (slot 1178).
pub type TpReduceF32Fn = unsafe extern "C" fn(
    link: *const TpLinkRaw,
    x: *const CVoid,
    y: *mut CVoid,
    n: u32,
    wire: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::tp_gather_f32`] (slot 1179).
pub type TpGatherF32Fn = unsafe extern "C" fn(
    link: *const TpLinkRaw,
    part: *const CVoid,
    y: *mut CVoid,
    rows: u32,
    widths: *const u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::tp_scatter_f32`] and
/// [`KernelTableV1::tp_spread_f32`] (slots 1180, 1181).
pub type TpRunsF32Fn = unsafe extern "C" fn(
    link: *const TpLinkRaw,
    x: *const CVoid,
    y: *mut CVoid,
    at: *const u32,
    len: *const u32,
    wire: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::tp_fold_f16`] (slot 1186).
pub type TpFoldF16Fn = unsafe extern "C" fn(
    from: *const *const CVoid,
    x: *const CVoid,
    y: *mut CVoid,
    rank: u32,
    ranks: u32,
    n: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::tp_land_f16`] (slot 1187).
pub type TpLandF16Fn = unsafe extern "C" fn(
    from: *const *const CVoid,
    y: *mut CVoid,
    y16: *mut CVoid,
    at: *const u32,
    len: *const u32,
    ranks: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::gdn_commit_jobs`] (slot 1189).
pub type GdnCommitJobsFn = unsafe extern "C" fn(
    jobs: *const CVoid,
    n_jobs: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_hc_turn_h16`] (slot 1188).
pub type Q4xHcTurnH16Fn = unsafe extern "C" fn(
    h: *mut CVoid,
    block_out: *const CVoid,
    inj: *mut CVoid,
    norm_w: *const CVoid,
    down: *const CVoid,
    up: *const CVoid,
    scratch: *mut CVoid,
    out: *mut CVoid,
    out16: *mut CVoid,
    wire: *mut CVoid,
    rows: u32,
    hidden: u32,
    lowrank: u32,
    eps: f32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::bf16_gemm_inv16`] (slot 1182).
pub type Bf16GemmInv16Fn = unsafe extern "C" fn(
    w: *const CVoid,
    bias: *const CVoid,
    x16: *const CVoid,
    ya: *mut CVoid,
    yb: *mut CVoid,
    in_dim: u32,
    oq: u32,
    ob: u32,
    batch: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_moe_gu_swiglu_ring`] (slot 1184).
pub type Nvf4MoeGuRingFn = unsafe extern "C" fn(
    gdata: *const CVoid,
    gscale: *const CVoid,
    gscale2: *const CVoid,
    udata: *const CVoid,
    uscale: *const CVoid,
    uscale2: *const CVoid,
    sorted_row: *const CVoid,
    block_expert: *const CVoid,
    xq: *const CVoid,
    xs: *const CVoid,
    fq: *mut CVoid,
    fs: *mut CVoid,
    in_dim: u32,
    ff: u32,
    nblocks: u32,
    bm: u32,
    gs_out: *const CVoid,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_moe_down_ring`] (slot 1185).
pub type Nvf4MoeDownRingFn = unsafe extern "C" fn(
    data: *const CVoid,
    scale: *const CVoid,
    scale2: *const CVoid,
    sorted_row: *const CVoid,
    sorted_slot: *const CVoid,
    block_expert: *const CVoid,
    topk_w: *const CVoid,
    fq: *const CVoid,
    fs: *const CVoid,
    part: *mut CVoid,
    ff: u32,
    embd: u32,
    kw: u32,
    np: u32,
    slot_off: u32,
    nb: u32,
    bm: u32,
    half: u32,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::gated_delta_recurrent_blk`] (slot 1183).
pub type GatedDeltaRecurrentBlkFn = unsafe extern "C" fn(
    q: *mut CVoid,
    k: *const CVoid,
    v: *const CVoid,
    gp: *const CVoid,
    state: *mut CVoid,
    out: *mut CVoid,
    run_off: *const CVoid,
    run_len: *const CVoid,
    run_slot: *const CVoid,
    n_runs: u32,
    rows: u32,
    max_run: u32,
    n_heads: u32,
    head_dim: u32,
    cut_row: *const CVoid,
    cut_blob: *const CVoid,
    snap: *mut CVoid,
    snap_stride: u64,
    snap_off: u64,
    cf: *mut CVoid,
    cf_len: u64,
    stream: *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::qkv_norm_rope_batch_q16i`] (slot 1122).
pub type QkvNormRopeBatchQ16iFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    f32,
    f32,
    f32,
    f32,
    f32,
    f32,
    f32,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::nvf4_tcw_group_o16`] (slot 1120).
pub type Nvf4TcwGroupO16Fn = unsafe extern "C" fn(
    *const CVoid,
    *const *const CVoid,
    *const *const CVoid,
    *const *mut CVoid,
    *const f32,
    *const u32,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::sample_rows_ept`] (slot 1119).
pub type SampleRowsEptFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    f32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::attn_prefill_paged_gate16`] (slot 1118).
pub type AttnPrefillPagedGate16Fn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    *const CVoid,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::sample_rows_ep`] (slot 1117).
pub type SampleRowsEpFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    f32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::nvf4_gemm_f4_o16`] (slot 1116).
pub type Nvf4GemmF4O16Fn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    f32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::nvf4_gemm_tc16_o16`] (slot 1115).
pub type Nvf4GemmTc16O16Fn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    f32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::rmsnorm_bres`] (slot 1114).
pub type RmsnormBresFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    f32,
    f32,
    f32,
    f32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::attn_verify_rows_paged`] (slot 1113).
pub type AttnVerifyRowsPagedFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::nvf4_tcw_group`] (slot 1112).
pub type Nvf4TcwGroupFn = unsafe extern "C" fn(
    *const CVoid,
    *const *const CVoid,
    *const *const CVoid,
    *const *mut CVoid,
    *const f32,
    *const u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::nvf4_blocked_mark`] (slot 1111).
pub type Nvf4BlockedMarkFn = unsafe extern "C" fn(*const CVoid, *const CVoid, u32, u32) -> i32;

/// See [`KernelTableV1::scale_softcap`] (slot 1110).
pub type ScaleSoftcapFn = unsafe extern "C" fn(*mut CVoid, u32, f32, f32, *mut CVoid) -> i32;

/// See [`KernelTableV1::mul_sigmoid_bf16`] (slot 1109).
pub type MulSigmoidBf16Fn =
    unsafe extern "C" fn(*mut CVoid, *const CVoid, *mut CVoid, u32, u32, *mut CVoid) -> i32;

/// See [`KernelTableV1::rmsnorm_add_scale_norm2`] (slot 1108).
pub type RmsnormAddScaleNorm2Fn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    f32,
    f32,
    f32,
    f32,
    u32,
    *mut CVoid,
) -> i32;

type CVoid = core::ffi::c_void;

/// See [`KernelTableV1::q4x_qsa_logits_gmax_paged`] (slot 1088).
pub type Q4xQsaLogitsGmaxPagedFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_qsa_topk_gmax`] (slot 1089).
pub type Q4xQsaTopkGmaxFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::gated_delta_recurrent_runs_slots_hold_carry`] (slot 1087).
pub type GatedDeltaRunsSlotsCarryFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    f32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_pf_moe_r2`] (slot 1085).
pub type NvPfMoeR2Fn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_pf_moe_dn_np`] (slot 1086).
pub type NvPfMoeDnNpFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    u32,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_moe_gu_swiglu_bs_gs`] (slot 1084).
pub type Nvf4MoeGuSwigluBsGsFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    *const CVoid,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_gemm_mmq_pipe_hcmix_rn_h16_biq`] (slot 1083).
pub type Q8_0GemmMmqPipeHcmixRnBiqFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_gemm_mmq_pipe_2seg`] (slot 1082).
pub type Q8_0GemmMmqPipe2SegFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_gemv_dp4a_sk`] (slot 1081).
pub type Q8_0GemvDp4aSkFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::gated_delta_recurrent_runs_slots_hold`] (slot 1080;
/// slot 599's shape).
pub type GatedDeltaRunsSlotsFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    f32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_hc_inject_rn_h16`] (slot 1063; slot 607's shape).
pub type Q4xHcInjectRnFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_hc_bcast_h16`] (slot 1065).
pub type Q4xHcBcastH16Fn =
    unsafe extern "C" fn(*const CVoid, *mut CVoid, u32, u32, u32, *mut CVoid) -> KernelStatus;

/// See [`KernelTableV1::q4x_hc_add_h16`] (slot 1066).
pub type Q4xHcAddH16Fn =
    unsafe extern "C" fn(*mut CVoid, *const CVoid, u64, *mut CVoid) -> KernelStatus;

/// See [`KernelTableV1::q4x_hc_widen_h16`] (slot 1072).
pub type Q4xHcWidenH16Fn =
    unsafe extern "C" fn(*const CVoid, *mut CVoid, u64, *mut CVoid) -> KernelStatus;

/// See [`KernelTableV1::q4x_gdn_gated_norm_q8mmq`] (slot 1075).
pub type Q4xGdnGatedNormQ8mmqFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    f32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_mul_sigmoid_q8mmq`] (slot 1076).
pub type Q4xMulSigmoidQ8mmqFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::moe_slot_combine_gated_h16`] (slot 1074).
pub type MoeSlotCombineGatedH16Fn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_combine_norm_q8mmq_h16`] (slot 1068; slot 602's shape).
pub type Q4xCombineNormQ8mmqFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_combine_norm_q8mmq_ns_h16`] (slot 1069; slot 606's shape).
pub type Q4xCombineNormQ8mmqNsFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_combine_norm_q8mmq_nsi_h16`] (slot 1070; slot 609's shape).
pub type Q4xCombineNormQ8mmqNsiFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_gemm_mmq_pipe_hcmix_rn_h16`] (slot 1071; slot 608's shape).
pub type Q8MmqPipeHcmixRnFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_gdn_inpass`] (slot 1060).
pub type Q4xGdnInpassFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    win: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    gp: *mut core::ffi::c_void,
    rows: u32,
    taps: u32,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    tiled: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_gdn_inpass_runs`] (slot 1077).
pub type Q4xGdnInpassRunsFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    win: *const core::ffi::c_void,
    run_off: *const core::ffi::c_void,
    run_slot: *const core::ffi::c_void,
    run_cont: *const core::ffi::c_void,
    n_runs: u32,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    gp: *mut core::ffi::c_void,
    rows: u32,
    taps: u32,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    tiled: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::gated_delta_recurrent_seg_gp_runs`] (slot 1078).
pub type GatedDeltaRecurrentSegGpRunsFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    gp: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    run_off: *const core::ffi::c_void,
    run_len: *const core::ffi::c_void,
    run_slot: *const core::ffi::c_void,
    n_runs: u32,
    n_heads: u32,
    head_dim: u32,
    cut_row: *const core::ffi::c_void,
    cut_blob: *const core::ffi::c_void,
    snap: *mut core::ffi::c_void,
    snap_stride: u64,
    snap_off: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::gated_delta_recurrent_seg_gp`] (slot 1061).
pub type GatedDeltaRecurrentSegGpFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    gp: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::bf16_gemv_mrow_exact_f32`] (slot 1059).
pub type Bf16GemvMrowExactFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::f8g_quant`] (slot 1056).
pub type F8gQuantFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::f8g_moe_gate_up`] (slot 1057).
#[allow(clippy::too_many_arguments)]
pub type F8gMoeGateUpFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    yo: *mut core::ffi::c_void,
    act: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    tok_rows: u32,
    bm: u32,
    n_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::f8g_moe_down`] (slot 1058).
#[allow(clippy::too_many_arguments)]
pub type F8gMoeDownFn = unsafe extern "C" fn(
    down: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    yo: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    bm: u32,
    n_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_qsa_attn_pair_paged`] (slot 1055).
#[allow(clippy::too_many_arguments)]
pub type Q4xQsaAttnPairPagedFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    sel: *const core::ffi::c_void,
    cnt: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
    k: u32,
    cr: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_moe_gate_up_pm`] (slot 1053).
#[allow(clippy::too_many_arguments)]
pub type Q80MoeGateUpPmFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    yo: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    tok_pad: u32,
    n_blocks: u32,
    act: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_moe_down_pm`] (slot 1054).
#[allow(clippy::too_many_arguments)]
pub type Q80MoeDownPmFn = unsafe extern "C" fn(
    down: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    yo: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    n_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::conv_runs_silu`] (slot 1052).
#[allow(clippy::too_many_arguments)]
pub type ConvRunsSiluFn = unsafe extern "C" fn(
    wins: *mut core::ffi::c_void,
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    run_off: *const core::ffi::c_void,
    run_len: *const core::ffi::c_void,
    run_slot: *const core::ffi::c_void,
    n_runs: u32,
    conv_dim: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_moe_gate_up_xm`] (slot 1050).
#[allow(clippy::too_many_arguments)]
pub type Q80MoeGateUpXmFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    bm: u32,
    max_blocks: u32,
    act: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_moe_down_xm`] (slot 1051).
#[allow(clippy::too_many_arguments)]
pub type Q80MoeDownXmFn = unsafe extern "C" fn(
    down: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    bm: u32,
    max_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::kv_append_nvf4_paged`] (slot 1048).
#[allow(clippy::too_many_arguments)]
pub type KvAppendNvf4PagedFn = unsafe extern "C" fn(
    kv: *const core::ffi::c_void,
    pool: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_kv: u32,
    head_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::q4x_qsa_attn_nvf4_paged`] (slot 1049).
#[allow(clippy::too_many_arguments)]
pub type Q4xQsaAttnNvf4PagedFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    sel: *const core::ffi::c_void,
    cnt: *const core::ffi::c_void,
    part_o: *mut core::ffi::c_void,
    part_ml: *mut core::ffi::c_void,
    rows: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
    k: u32,
    cr: u32,
    splits: u32,
    scale: f32,
    mma: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::face_conv_xs`] (slot 1043).
pub type FaceConvXsFn = unsafe extern "C" fn(
    args: *const PdFaceConv,
    groups: u32,
    stride_x: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_dwconv_xs`] (slot 1044).
pub type FaceDwconvXsFn = unsafe extern "C" fn(
    args: *const PdFaceConv,
    stride_x: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_layout`] (slot 1045).
pub type FaceLayoutFn =
    unsafe extern "C" fn(args: *const PdFaceLayout, stream: *mut core::ffi::c_void) -> i32;

/// See [`KernelTableV1::ctc_subset`] (slot 1046).
#[allow(clippy::too_many_arguments)]
pub type CtcSubsetFn = unsafe extern "C" fn(
    logits: *const f32,
    frames: u32,
    cstride: u32,
    classes: u32,
    idx: *const u32,
    k: u32,
    out: *mut f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Slot 1045's arguments, mirrored by `PdFaceLayout` in face/layout.cuh.
/// `op`: 0 max pool, 1 average pool (over the whole window), 2 nearest
/// upsample by whole factors, 3 depth-to-space 2 x 2 (out channel `c` of
/// pixel (2y + dy, 2x + dx) from channel (dy * 2 + dx) * c + c of (y, x)),
/// 4 each channel's mean over the whole plane (`oh` = `ow` = 1).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PdFaceLayout {
    pub input: *const core::ffi::c_void,
    pub out: *mut core::ffi::c_void,
    pub n: u32,
    pub c: u32,
    pub ih: u32,
    pub iw: u32,
    pub in_cstride: u32,
    pub in_coff: u32,
    pub oh: u32,
    pub ow: u32,
    pub out_cstride: u32,
    pub out_coff: u32,
    pub op: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub pad_t: u32,
    pub pad_l: u32,
    /// pools: a read past the plane is 0 (F.pad before the pool), else skipped
    pub pad_zero: u32,
    pub f32io: u32,
}

/// See [`KernelTableV1::kolibri11_index_scores_rows`] (slot 1021).
pub type Kolibri11IndexScoresRowsFn = unsafe extern "C" fn(
    qr: *const core::ffi::c_void,
    kpool: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    kv_dim: u32,
    w: f32,
    out: *mut core::ffi::c_void,
    out_stride: u32,
    rows: u32,
    max_c: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::kolibri11_union`] (slot 1022).
pub type Kolibri11UnionFn = unsafe extern "C" fn(
    pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    sel: *const core::ffi::c_void,
    sel_stride: u32,
    rows: u32,
    urow: *mut core::ffi::c_void,
    umask: *mut core::ffi::c_void,
    ucount: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> i32;

/// The faces lane's conv arguments (slots 1027-1029), mirrored by
/// `PdFaceConv` in face/conv.cuh: planes, geometry and the fused epilogue.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PdFaceConv {
    pub input: *const core::ffi::c_void,
    pub w: *const core::ffi::c_void,
    pub scale: *const f32,
    pub bias: *const f32,
    pub alpha: *const f32,
    pub res: *const core::ffi::c_void,
    pub out: *mut core::ffi::c_void,
    pub out_b: *mut core::ffi::c_void,
    pub out2: *mut core::ffi::c_void,
    pub out2_scale: *const f32,
    pub out2_bias: *const f32,
    pub n: u32,
    pub ih: u32,
    pub iw: u32,
    pub cin: u32,
    pub in_cstride: u32,
    pub in_coff: u32,
    pub oh: u32,
    pub ow: u32,
    pub cout: u32,
    pub kh: u32,
    pub kw: u32,
    pub stride: u32,
    pub pad_t: u32,
    pub pad_l: u32,
    pub out_cstride: u32,
    pub out_coff: u32,
    pub out_f32: u32,
    pub outb_cstride: u32,
    pub outb_coff: u32,
    pub split: u32,
    pub out2_cstride: u32,
    pub act1: u32,
    pub act2: u32,
    pub slope: f32,
    pub res_mode: u32,
    pub rh: u32,
    pub rw: u32,
    pub r_cstride: u32,
    pub r_stride: u32,
    /// 0 the f16 class, 1 TF32 (f32 planes), 2 F32 (f32 planes, 3xTF32)
    pub f32io: u32,
}

/// The 3-channel stem's input normalization (slot 1029), mirrored by
/// `PdFaceStem` in face/conv.cuh: model channel c reads pixel channel
/// perm[c] as (x - mean[c]) * inv_std[c].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PdFaceStem {
    pub mean: [f32; 3],
    pub inv_std: [f32; 3],
    pub perm: [u32; 3],
}

/// See [`KernelTableV1::face_resize`] (slot 1024).
pub type FaceResizeFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    sw: u32,
    sh: u32,
    spitch: u32,
    src_bgr: u32,
    dst: *mut core::ffi::c_void,
    dw: u32,
    dh: u32,
    cw: u32,
    ch: u32,
    dst_bgr: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_warp`] (slot 1025).
pub type FaceWarpFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    sw: u32,
    sh: u32,
    spitch: u32,
    src_bgr: u32,
    m: *const core::ffi::c_void,
    img_of: *const core::ffi::c_void,
    n: u32,
    dst: *mut core::ffi::c_void,
    ow: u32,
    oh: u32,
    dst_bgr: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_similarity`] (slot 1026).
pub type FaceSimilarityFn = unsafe extern "C" fn(
    lm: *const core::ffi::c_void,
    lm_stride: u32,
    tpl: *const core::ffi::c_void,
    m: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_conv`] (slot 1027) and `face_dwconv` (1028).
pub type FaceConvFn =
    unsafe extern "C" fn(args: *const PdFaceConv, stream: *mut core::ffi::c_void) -> i32;

/// See [`KernelTableV1::face_stem`] (slot 1029).
pub type FaceStemFn = unsafe extern "C" fn(
    args: *const PdFaceConv,
    stem: *const PdFaceStem,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_retina_decode`] (slot 1030).
pub type FaceRetinaDecodeFn = unsafe extern "C" fn(
    head: *const core::ffi::c_void,
    priors: u32,
    cw: u32,
    ch: u32,
    factor: *const core::ffi::c_void,
    conf: f32,
    cand: *mut core::ffi::c_void,
    cap: u32,
    count: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_nms`] (slot 1031).
pub type FaceNmsFn = unsafe extern "C" fn(
    cand: *const core::ffi::c_void,
    cap: u32,
    count: *const core::ffi::c_void,
    keys: *mut core::ffi::c_void,
    kcap: u32,
    pre_k: u32,
    post_k: u32,
    iou: f32,
    faces: *mut core::ffi::c_void,
    nfaces: *mut core::ffi::c_void,
    dead: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// YCbCr to RGB coefficients for slot 1034, mirrored by `PdVideoColor` in
/// video/nv12.cuh: yl = (Y - y_off) y_scale, cb / cr = (C - 128) c_scale,
/// R = yl + r_cr cr, G = yl - g_cb cb - g_cr cr, B = yl + b_cb cb.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PdVideoColor {
    pub y_off: f32,
    pub y_scale: f32,
    pub c_scale: f32,
    pub r_cr: f32,
    pub g_cb: f32,
    pub g_cr: f32,
    pub b_cb: f32,
    pub pad: f32,
}

/// See [`KernelTableV1::face_resize_at`] (slot 1037).
#[allow(clippy::too_many_arguments)]
pub type FaceResizeAtFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    sw: u32,
    sh: u32,
    spitch: u32,
    src_bgr: u32,
    dst: *mut core::ffi::c_void,
    dw: u32,
    dh: u32,
    cw: u32,
    ch: u32,
    ox: u32,
    oy: u32,
    dst_bgr: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_upsample`] (slot 1041).
#[allow(clippy::too_many_arguments)]
pub type FaceUpsampleFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    ih: u32,
    iw: u32,
    oh: u32,
    ow: u32,
    c: u32,
    gate: *const core::ffi::c_void,
    add: *const core::ffi::c_void,
    mode: u32,
    f32io: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_seg_argmax`] (slot 1042).
#[allow(clippy::too_many_arguments)]
pub type FaceSegArgmaxFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    n: u32,
    ih: u32,
    iw: u32,
    cstride: u32,
    classes: u32,
    oh: u32,
    ow: u32,
    mode: u32,
    out: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_pipnet`] (slot 1040).
#[allow(clippy::too_many_arguments)]
pub type FacePipnetFn = unsafe extern "C" fn(
    maps: *const core::ffi::c_void,
    n: u32,
    hw: u32,
    gw: u32,
    cstride: u32,
    lms: u32,
    nb: u32,
    rev: *const core::ffi::c_void,
    max_len: u32,
    inv_scale: f32,
    out: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_scale`] (slot 1039).
#[allow(clippy::too_many_arguments)]
pub type FaceScaleFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    hw: u32,
    c: u32,
    f32io: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_conv_groups`] (slot 1038).
pub type FaceConvGroupsFn = unsafe extern "C" fn(
    args: *const PdFaceConv,
    groups: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_maxpool`] (slot 1036).
#[allow(clippy::too_many_arguments)]
pub type FaceMaxpoolFn = unsafe extern "C" fn(
    input: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    ih: u32,
    iw: u32,
    c: u32,
    k: u32,
    stride: u32,
    pad: u32,
    f32io: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_se_gate`] (slot 1035).
#[allow(clippy::too_many_arguments)]
pub type FaceSeGateFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    res: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    hw: u32,
    c: u32,
    f32io: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::video_nv12_rgb`] (slot 1034).
#[allow(clippy::too_many_arguments)]
pub type VideoNv12RgbFn = unsafe extern "C" fn(
    luma: *const core::ffi::c_void,
    chroma: *const core::ffi::c_void,
    pitch: u32,
    w: u32,
    h: u32,
    color: *const PdVideoColor,
    dst: *mut core::ffi::c_void,
    dst_pitch: u32,
    dst_bgr: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_quality`] (slot 1033).
pub type FaceQualityFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    sw: u32,
    sh: u32,
    spitch: u32,
    src_bgr: u32,
    boxes: *const core::ffi::c_void,
    box_stride: u32,
    out: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::face_l2norm`] (slot 1032).
pub type FaceL2normFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    rows: u32,
    dim: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::kolibri11_union_attn`] (slot 1023).
pub type Kolibri11UnionAttnFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    kpool: *const core::ffi::c_void,
    vpool: *const core::ffi::c_void,
    kv_dim: u32,
    urow: *const core::ffi::c_void,
    umask: *const core::ffi::c_void,
    ucount: *const core::ffi::c_void,
    nh: u32,
    n_kv: u32,
    scale: f32,
    rows: u32,
    out: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::kolibri11_q_route`] (slot 1016).
pub type Kolibri11QRouteFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    qr: *mut core::ffi::c_void,
    q_stride: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::kolibri11_block_summary`] (slot 1017).
pub type Kolibri11BlockSummaryFn = unsafe extern "C" fn(
    kpool: *const core::ffi::c_void,
    summ: *mut core::ffi::c_void,
    pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    kv_dim: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::kolibri11_index_scores`] (slot 1018).
pub type Kolibri11IndexScoresFn = unsafe extern "C" fn(
    qr: *const core::ffi::c_void,
    keys: *const core::ffi::c_void,
    mode: u32,
    pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    kv_dim: u32,
    pool: *const core::ffi::c_void,
    pool_stride: u32,
    w: f32,
    out: *mut core::ffi::c_void,
    out_stride: u32,
    rows: u32,
    max_c: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::kolibri11_topk`] (slot 1019).
pub type Kolibri11TopkFn = unsafe extern "C" fn(
    scores: *const core::ffi::c_void,
    stride: u32,
    mode: u32,
    pos: *const core::ffi::c_void,
    pool: *const core::ffi::c_void,
    pool_stride: u32,
    k: u32,
    out: *mut core::ffi::c_void,
    out_stride: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::kolibri11_sparse_attn`] (slot 1020).
pub type Kolibri11SparseAttnFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    kpool: *const core::ffi::c_void,
    vpool: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    kv_dim: u32,
    sel: *const core::ffi::c_void,
    sel_stride: u32,
    nh: u32,
    n_kv: u32,
    scale: f32,
    out: *mut core::ffi::c_void,
    part_o: *mut core::ffi::c_void,
    part_ml: *mut core::ffi::c_void,
    n_splits: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::kolibri11_round_nvfp4`] (slot 1015).
pub type Kolibri11RoundNvfp4Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    n_groups: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::inkling2_conv_capture`] (slot 1014).
pub type Inkling2ConvCaptureFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    k: u32,
    xstride: u32,
    c: u32,
    state: *const core::ffi::c_void,
    items: *const core::ffi::c_void,
    n_items: u32,
    out: *mut core::ffi::c_void,
    dst: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::inkling2_vis_patches`] (slot 1011).
pub type Inkling2VisPatchesFn = unsafe extern "C" fn(
    rgb: *const core::ffi::c_void,
    w: u32,
    h: u32,
    trows: u32,
    cols: u32,
    out: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::inkling2_vis_embed`] (slot 1012).
pub type Inkling2VisEmbedFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    grid: *const core::ffi::c_void,
    cls: *const core::ffi::c_void,
    ln_w: *const core::ffi::c_void,
    ln_b: *const core::ffi::c_void,
    trows: u32,
    cols: u32,
    side: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::inkling2_vis_qkv_rope`] (slot 1013).
pub type Inkling2VisQkvRopeFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    bq: *const core::ffi::c_void,
    bk: *const core::ffi::c_void,
    bv: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    trows: u32,
    cols: u32,
    hd: u32,
    theta: f32,
    qscale: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::inkling2_moe_gu_tc`] (slot 991).
pub type Inkling2MoeGuTcFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wsc: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xsc: *const core::ffi::c_void,
    xo: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    max_blocks: u32,
    topk: u32,
    act: *mut core::ffi::c_void,
    k: u32,
    ff: u32,
    fmt: u32,
    gcap: f32,
    ucap: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_moe_dn_tc`] (slot 992).
pub type Inkling2MoeDnTcFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wsc: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    aq: *const core::ffi::c_void,
    asc: *const core::ffi::c_void,
    ao: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    max_blocks: u32,
    topk: u32,
    part: *mut core::ffi::c_void,
    ff: u32,
    hidden: u32,
    fmt: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_moe_gu_ms`] (slot 1002).
pub type Inkling2MoeGuMsFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wsc: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xsc: *const core::ffi::c_void,
    xo: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    max_blocks: u32,
    topk: u32,
    act: *mut core::ffi::c_void,
    k: u32,
    ff: u32,
    gcap: f32,
    ucap: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_moe_dn_ms`] (slot 1003).
pub type Inkling2MoeDnMsFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wsc: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    aq: *const core::ffi::c_void,
    asc: *const core::ffi::c_void,
    ao: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    max_blocks: u32,
    topk: u32,
    part: *mut core::ffi::c_void,
    ff: u32,
    hidden: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_sconv_sum`] (slot 1004).
pub type Inkling2SconvSumFn = unsafe extern "C" fn(
    input: *const core::ffi::c_void,
    k: u32,
    res: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    c: u32,
    w: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    run_off: *const core::ffi::c_void,
    run_slot: *const core::ffi::c_void,
    n_runs: u32,
    max_run: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_moe_gu_ms16`] (slot 1006).
pub type Inkling2MoeGuMs16Fn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wsc: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xsc: *const core::ffi::c_void,
    xo: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    max_blocks: u32,
    topk: u32,
    act16: *mut core::ffi::c_void,
    gamma: *const core::ffi::c_void,
    k: u32,
    ff: u32,
    gcap: f32,
    ucap: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_attn_tile_split`] (slot 1009).
pub type Inkling2AttnTileSplitFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    qs: u32,
    rel: *const core::ffi::c_void,
    rs: u32,
    sink: *const core::ffi::c_void,
    ss: u32,
    kbase: *mut core::ffi::c_void,
    vbase: *mut core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    ring: u32,
    dtype: u32,
    tiles: *const core::ffi::c_void,
    n_tiles: u32,
    proj_t: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    part_o: *mut core::ffi::c_void,
    part_ml: *mut core::ffi::c_void,
    rows: u32,
    heads: u32,
    kv_heads: u32,
    window: u32,
    extent: u32,
    scale: f32,
    splits: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_msg_down`] (slot 1008).
pub type Inkling2MsgDownFn = unsafe extern "C" fn(
    h: *const core::ffi::c_void,
    m: *const core::ffi::c_void,
    dw: *const core::ffi::c_void,
    z: *mut core::ffi::c_void,
    rows: u32,
    width: u32,
    rank: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::rmsnorm_batch_bf16`] (slot 1007).
pub type RmsnormBatchBf16Fn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out16: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_attn_tile_g`] (slot 1005).
pub type Inkling2AttnTileGFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    qs: u32,
    rel: *const core::ffi::c_void,
    rs: u32,
    sink: *const core::ffi::c_void,
    ss: u32,
    kbase: *mut core::ffi::c_void,
    vbase: *mut core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    ring: u32,
    dtype: u32,
    tiles: *const core::ffi::c_void,
    n_tiles: u32,
    proj_t: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    heads: u32,
    kv_heads: u32,
    window: u32,
    extent: u32,
    scale: f32,
    gate: *const core::ffi::c_void,
    gstride: u32,
    out_bf16: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_conv_stash`] (slot 1000).
pub type Inkling2ConvStashFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    xs: u32,
    c: u32,
    state: *const core::ffi::c_void,
    run_off: *const core::ffi::c_void,
    run_slot: *const core::ffi::c_void,
    n_runs: u32,
    stash: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_conv_restore`] (slot 1001).
pub type Inkling2ConvRestoreFn = unsafe extern "C" fn(
    stash: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    c: u32,
    items: *const core::ffi::c_void,
    n_items: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_copy2d`] (slot 999).
pub type Inkling2Copy2dFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    src_off: u64,
    ss: u32,
    dst: *mut core::ffi::c_void,
    dst_off: u64,
    ds: u32,
    width: u32,
    rows: u32,
    bf16: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_mix_norm`] (slot 994).
pub type Inkling2MixNormFn = unsafe extern "C" fn(
    feat: *const core::ffi::c_void,
    fstride: u32,
    taps: u32,
    alpha: *const core::ffi::c_void,
    weight: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    width: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_qk_rope`] (slot 995).
pub type Inkling2QkRopeFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    xs: u32,
    col0: u32,
    rows: u32,
    heads: u32,
    weight: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    inv_freq: *const core::ffi::c_void,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_draft_attn`] (slot 996).
pub type Inkling2DraftAttnFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    qs: u32,
    blk: *const core::ffi::c_void,
    n_blocks: u32,
    kbase: *mut core::ffi::c_void,
    vbase: *mut core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    ring: u32,
    dtype: u32,
    out: *mut core::ffi::c_void,
    os: u32,
    part_o: *mut core::ffi::c_void,
    part_ml: *mut core::ffi::c_void,
    heads: u32,
    kv_heads: u32,
    window: u32,
    splits: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_markov_gate`] (slot 997).
pub type Inkling2MarkovGateFn = unsafe extern "C" fn(
    raw: *const core::ffi::c_void,
    ctx: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    ss: u32,
    latent: *mut core::ffi::c_void,
    rows: u32,
    rank: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_markov_argmax`] (slot 998).
pub type Inkling2MarkovArgmaxFn = unsafe extern "C" fn(
    base: *const core::ffi::c_void,
    gemm: *const core::ffi::c_void,
    fold_bias: *const core::ffi::c_void,
    best: *mut core::ffi::c_void,
    ids: *mut core::ffi::c_void,
    rows: u32,
    vocab: u32,
    stride: u32,
    cap: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_attn_tile`] (slot 993).
pub type Inkling2AttnTileFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    qs: u32,
    rel: *const core::ffi::c_void,
    rs: u32,
    sink: *const core::ffi::c_void,
    ss: u32,
    kbase: *mut core::ffi::c_void,
    vbase: *mut core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    ring: u32,
    dtype: u32,
    tiles: *const core::ffi::c_void,
    n_tiles: u32,
    proj_t: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    heads: u32,
    kv_heads: u32,
    window: u32,
    extent: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_kv_store`] (slot 989).
pub type Inkling2KvStoreFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    stride: u32,
    slots: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    base: *mut core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    ring: u32,
    dtype: u32,
    kv_dim: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::swiglu_quantize_nvf4_gs`] (slot 1102).
pub type SwigluQuantizeNvf4GsFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    gs: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::bf16_gemm_pf_sc`] (slot 1101).
pub type Bf16GemmPfScFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x16: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    scale: f32,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_dequant_bf16`] (slot 1100).
pub type Nvf4DequantBf16Fn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    scale2: f32,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_gemm_f4t_swq2_gs`] (slot 1105).
pub type Nvf4GemmF4tSwq2GsFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    scale2: f32,
    gs: f32,
    in_dim: u32,
    ff: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::rope2d_table`] (slot 1103).
pub type Rope2dTableFn = unsafe extern "C" fn(
    tab: *mut core::ffi::c_void,
    n_pos: u32,
    head_dim: u32,
    theta_scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::f16_gemm_qkv_rope2d_t`] (slot 1104).
pub type F16GemmQkvRope2dTFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    bias: *const core::ffi::c_void,
    pos_x: *const core::ffi::c_void,
    pos_y: *const core::ffi::c_void,
    tab: *const core::ffi::c_void,
    n_pos: u32,
    in_dim: u32,
    d: u32,
    head_dim: u32,
    batch: u32,
    q_scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::f16_gemm_qkv_rope2d`] (slot 1099).
pub type F16GemmQkvRope2dFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    bias: *const core::ffi::c_void,
    pos_x: *const core::ffi::c_void,
    pos_y: *const core::ffi::c_void,
    in_dim: u32,
    d: u32,
    head_dim: u32,
    batch: u32,
    theta_scale: f32,
    q_scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::rope2d_qkv_h`] (slot 1097).
pub type Rope2dQkvHFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    bq: *const core::ffi::c_void,
    bk: *const core::ffi::c_void,
    bv: *const core::ffi::c_void,
    pos_x: *const core::ffi::c_void,
    pos_y: *const core::ffi::c_void,
    q16: *mut core::ffi::c_void,
    k16: *mut core::ffi::c_void,
    v16: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    q_mul: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_embed_gather`] (slot 1096).
pub type Nvf4EmbedGatherFn = unsafe extern "C" fn(
    codes: *const core::ffi::c_void,
    scales: *const core::ffi::c_void,
    global: f32,
    ids: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    embd: u32,
    n: u32,
    mul: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::l2_prefetch`] (slot 1095).
pub type L2PrefetchFn = unsafe extern "C" fn(
    ptrs: *const *const core::ffi::c_void,
    bytes: *const u64,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_attn_prep`] (slot 1094).
pub type Inkling2AttnPrepFn = unsafe extern "C" fn(
    qrs: *mut core::ffi::c_void,
    qs: u32,
    heads: u32,
    d_rel: u32,
    q_scale: *const core::ffi::c_void,
    rel_scale: *const core::ffi::c_void,
    q_clip: f32,
    rel_clip: f32,
    log: u32,
    alpha: f32,
    floor: f32,
    ksrc: *const core::ffi::c_void,
    vsrc: *const core::ffi::c_void,
    ss: u32,
    kw: *const core::ffi::c_void,
    vw: *const core::ffi::c_void,
    kstate: *mut core::ffi::c_void,
    vstate: *mut core::ffi::c_void,
    kstore: *mut core::ffi::c_void,
    vstore: *mut core::ffi::c_void,
    dyn_taps: u32,
    run_off: *const core::ffi::c_void,
    run_slot: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    ring: u32,
    dtype: u32,
    kv_heads: u32,
    k_clip: f32,
    eps: f32,
    runs: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_attn_kv`] (slot 990).
pub type Inkling2AttnKvFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    qs: u32,
    rel: *const core::ffi::c_void,
    rs: u32,
    sink: *const core::ffi::c_void,
    ss: u32,
    kbase: *mut core::ffi::c_void,
    vbase: *mut core::ffi::c_void,
    bt: *const core::ffi::c_void,
    bps: u32,
    ring: u32,
    dtype: u32,
    slots: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    proj: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    part_o: *mut core::ffi::c_void,
    part_ml: *mut core::ffi::c_void,
    rows: u32,
    heads: u32,
    kv_heads: u32,
    window: u32,
    extent: u32,
    splits: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_moe_gu_grp`] (slot 987).
pub type Inkling2MoeGuGrpFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wscale: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    xo: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    max_blocks: u32,
    topk: u32,
    act: *mut core::ffi::c_void,
    k: u32,
    ff: u32,
    fmt: u32,
    gcap: f32,
    ucap: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_moe_dn_grp`] (slot 988).
pub type Inkling2MoeDnGrpFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wscale: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    aq: *const core::ffi::c_void,
    as_: *const core::ffi::c_void,
    ao: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    max_blocks: u32,
    topk: u32,
    part: *mut core::ffi::c_void,
    ff: u32,
    hidden: u32,
    fmt: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_attn_res`] (slot 977).
pub type Inkling2AttnResFn = unsafe extern "C" fn(
    states: *const *const core::ffi::c_void,
    ns: u32,
    partial: *const core::ffi::c_void,
    query: *const core::ffi::c_void,
    nq: u32,
    out: *mut core::ffi::c_void,
    rows: u32,
    width: u32,
    qstride: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_msg_cat`] (slot 978).
pub type Inkling2MsgCatFn = unsafe extern "C" fn(
    h: *const core::ffi::c_void,
    m: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    width: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_msg_mix`] (slot 979).
pub type Inkling2MsgMixFn = unsafe extern "C" fn(
    z: *const core::ffi::c_void,
    fw: *const core::ffi::c_void,
    gw: *const core::ffi::c_void,
    h: *const core::ffi::c_void,
    m: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    width: u32,
    rank: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_head_prep`] (slot 980).
pub type Inkling2HeadPrepFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    rows: u32,
    heads: u32,
    d: u32,
    stride: u32,
    scale: *const core::ffi::c_void,
    clip: f32,
    rms: u32,
    eps: f32,
    pos: *const core::ffi::c_void,
    alpha: f32,
    floor: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_sconv`] (slot 981).
pub type Inkling2SconvFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    xstride: u32,
    out: *mut core::ffi::c_void,
    ostride: u32,
    c: u32,
    w: *const core::ffi::c_void,
    dyn_taps: *const core::ffi::c_void,
    dstride: u32,
    heads: u32,
    state: *mut core::ffi::c_void,
    run_off: *const core::ffi::c_void,
    run_slot: *const core::ffi::c_void,
    n_runs: u32,
    max_run: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_swiglu_cap`] (slot 982).
pub type Inkling2SwigluCapFn = unsafe extern "C" fn(
    g: *const core::ffi::c_void,
    u: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    gc: f32,
    uc: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_quant`] (slot 983).
pub type Inkling2QuantFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    xstride: u32,
    gamma: *const core::ffi::c_void,
    bf16_in: u32,
    fmt: u32,
    q: *mut core::ffi::c_void,
    scales: *mut core::ffi::c_void,
    outer: *mut core::ffi::c_void,
    rows: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_moe_gu`] (slot 984).
pub type Inkling2MoeGuFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wscale: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    xo: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk: u32,
    act: *mut core::ffi::c_void,
    rows: u32,
    k: u32,
    ff: u32,
    fmt: u32,
    gcap: f32,
    ucap: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_moe_dn`] (slot 985).
pub type Inkling2MoeDnFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    wscale: *const core::ffi::c_void,
    wfac: *const core::ffi::c_void,
    aq: *const core::ffi::c_void,
    as_: *const core::ffi::c_void,
    ao: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk: u32,
    out: *mut core::ffi::c_void,
    rows: u32,
    ff: u32,
    hidden: u32,
    fmt: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::inkling2_attn`] (slot 986).
pub type Inkling2AttnFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    qs: u32,
    rel: *const core::ffi::c_void,
    rs: u32,
    sink: *const core::ffi::c_void,
    ss: u32,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    proj: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    p0: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    window: u32,
    extent: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::attn_prefill_tree`] (slot 975).
pub type AttnPrefillTreeFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    win_pos: *const core::ffi::c_void,
    tmask: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    slots: *const core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    swa_window: u32,
    rows: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::kv_tree_move`] (slot 976).
pub type KvTreeMoveFn = unsafe extern "C" fn(
    kp: *const core::ffi::c_void,
    vp: *const core::ffi::c_void,
    kind: *const core::ffi::c_void,
    layers: u32,
    bt0: *const core::ffi::c_void,
    bps0: u32,
    bt1: *const core::ffi::c_void,
    bps1: u32,
    plan: *const core::ffi::c_void,
    n_groups: u32,
    stride: u32,
    row_bytes: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dflash_lattice`] (slot 974).
pub type DflashLatticeFn = unsafe extern "C" fn(
    topk: *const core::ffi::c_void,
    pred: *const core::ffi::c_void,
    succ: *const core::ffi::c_void,
    hs: *const core::ffi::c_void,
    scores: *mut core::ffi::c_void,
    ids: *mut core::ffi::c_void,
    scale: f32,
    cap: f32,
    rank: u32,
    k: u32,
    rows: u32,
    r: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_gemm_f4tn64`] (slot 972).
pub type Nvf4GemmF4tn64Fn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    scale2: f32,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::bf16_gemm_vb`] (slot 973).
pub type Bf16GemmVbFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::quantize_nvf4_gs`] (slot 971).
pub type QuantizeNvf4GsFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    gs: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_pf_gu_clamp`] (slot 970).
pub type Nvf4PfGuClampFn = unsafe extern "C" fn(
    gdata: *const core::ffi::c_void,
    gscale: *const core::ffi::c_void,
    gs2: f32,
    udata: *const core::ffi::c_void,
    uscale: *const core::ffi::c_void,
    us2: f32,
    x: *const core::ffi::c_void,
    ldx: u32,
    act: *mut core::ffi::c_void,
    lda: u32,
    aoff: u32,
    in_dim: u32,
    ff: u32,
    ntok: u32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::ripple_swiglu_clamp`] (slot 968).
pub type RippleSwigluClampFn = unsafe extern "C" fn(
    gate: *mut core::ffi::c_void,
    up: *const core::ffi::c_void,
    n: u32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::ripple_valres_mix`] (slot 969).
pub type RippleValresMixFn = unsafe extern "C" fn(
    out: *mut core::ffi::c_void,
    e: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    n: u32,
    t: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::tr_ctc_qk_norm_rope`] (slot 958).
pub type TrCtcQkNormRopeFn = unsafe extern "C" fn(
    qkv: *mut core::ffi::c_void,
    qn_w: *const core::ffi::c_void,
    qn_b: *const core::ffi::c_void,
    kn_w: *const core::ffi::c_void,
    kn_b: *const core::ffi::c_void,
    rope: *const core::ffi::c_void,
    rows: u32,
    heads: u32,
    hd: u32,
    rot: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_ctc_attention`] (slot 959).
pub type TrCtcAttentionFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    heads: u32,
    hd: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_ctc_lse_gather`] (slot 960).
pub type TrCtcLseGatherFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    rows: u32,
    classes: u32,
    cols: *const core::ffi::c_void,
    n_cols: u32,
    out: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_w8a8_gemm`] (slot 961).
pub type TrW8a8GemmFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    bias: *const core::ffi::c_void,
    sw: f32,
    sx: f32,
    inv_next: f32,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    epi: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_ln_e4m3`] (slot 962).
pub type TrLnE4m3Fn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    eps: f32,
    inv: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_quant_e4m3_h`] (slot 963).
pub type TrQuantE4m3HFn = unsafe extern "C" fn(
    input: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u64,
    inv: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::diar_b16_gemm`] (slot 965).
pub type DiarB16GemmFn = unsafe extern "C" fn(
    x16: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    y2: *mut core::ffi::c_void,
    rope: *const core::ffi::c_void,
    k: u32,
    f: u32,
    rows: u32,
    epi: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::diar_norm_b16`] (slot 966).
pub type DiarNormB16Fn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    y16: *mut core::ffi::c_void,
    d: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::diar_attention_b16`] (slot 967).
pub type DiarAttentionB16Fn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    out16: *mut core::ffi::c_void,
    rows: u32,
    klen: u32,
    kvh: u32,
    tiles: *const core::ffi::c_void,
    n_tiles: u32,
    warps: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::diar_gemm_p`] (slot 964).
pub type DiarGemmPFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_moe_down_st_bf16`] (slots 956-957).
pub type Nvf4MoeDownSplitFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    scale2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    kw: u32,
    np: u32,
    slot_off: u32,
    nb: u32,
    vf: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::mamba_conv_seq_runs_chunked`] (slot 955).
pub type MambaConvSeqRunsChunkedFn = unsafe extern "C" fn(
    win: *const core::ffi::c_void,
    win_out: *mut core::ffi::c_void,
    xbc: *const core::ffi::c_void,
    x_off: u32,
    x_stride: u32,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    conv_dim: u32,
    k: u32,
    runs: *const core::ffi::c_void,
    n_runs: u32,
    max_rows: u32,
    win_elems: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::mamba2_scan_seq_runs_f16`] (slot 954).
pub type Mamba2ScanSeqRunsF16Fn = unsafe extern "C" fn(
    state: *mut core::ffi::c_void,
    state_elems: u32,
    xbc: *const core::ffi::c_void,
    dt_raw: *const core::ffi::c_void,
    dt_stride: u32,
    a: *const core::ffi::c_void,
    d: *const core::ffi::c_void,
    dt_bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    runs: *const core::ffi::c_void,
    runs_host: *const core::ffi::c_void,
    n_runs: u32,
    n_heads: u32,
    head_dim: u32,
    d_state: u32,
    n_groups: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::f8r_moe_up_relu2_sorted`] (slot 951).
pub type F8rMoeUpRelu2SortedFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    rs: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    k: u32,
    nb: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::f8r_moe_down_sorted`] (slot 952).
pub type F8rMoeDownSortedFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    rs: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    act: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    hidden: u32,
    k: u32,
    nb: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::f8r_moe_combine`] (slot 953).
pub type F8rMoeCombineFn = unsafe extern "C" fn(
    part: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    hidden: u32,
    k: u32,
    rows: u32,
    acc: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::diar_attention_varlen`] (slot 950).
pub type DiarAttentionVarlenFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    tiles: *const core::ffi::c_void,
    n_tiles: u32,
    warps: u32,
    kvh: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_codes`] (slot 949).
pub type TrCodesFn = unsafe extern "C" fn(
    probs: *const core::ffi::c_void,
    codes: *mut core::ffi::c_void,
    rows: u32,
    valid: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::mamba_conv_seq_runs`] (slot 947).
pub type MambaConvSeqRunsFn = unsafe extern "C" fn(
    win: *const core::ffi::c_void,
    win_out: *mut core::ffi::c_void,
    xbc: *const core::ffi::c_void,
    x_off: u32,
    x_stride: u32,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    conv_dim: u32,
    k: u32,
    runs: *const core::ffi::c_void,
    n_runs: u32,
    win_elems: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::mamba2_scan_seq_keep_runs_f16`] (slot 948).
pub type Mamba2ScanSeqKeepRunsF16Fn = unsafe extern "C" fn(
    state: *const core::ffi::c_void,
    state_elems: u32,
    xbc: *const core::ffi::c_void,
    dt_raw: *const core::ffi::c_void,
    dt_stride: u32,
    a: *const core::ffi::c_void,
    d: *const core::ffi::c_void,
    dt_bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    keep: *mut core::ffi::c_void,
    runs: *const core::ffi::c_void,
    n_runs: u32,
    n_heads: u32,
    head_dim: u32,
    d_state: u32,
    n_groups: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::f8r_moe_up_relu2`] (slot 945).
pub type F8rMoeUpRelu2Fn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    rs: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    k: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::f8r_moe_down`] (slot 946).
pub type F8rMoeDownFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    rs: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    act: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    ff: u32,
    hidden: u32,
    k: u32,
    rows: u32,
    acc: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_mel_norm`] (slot 942).
pub type TrMelNormFn = unsafe extern "C" fn(
    mel: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    valid: u32,
    frames: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_qk_norm_rope`] (slot 943).
pub type TrQkNormRopeFn = unsafe extern "C" fn(
    qkv: *mut core::ffi::c_void,
    wq: *const core::ffi::c_void,
    bq: *const core::ffi::c_void,
    wk: *const core::ffi::c_void,
    bk: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    rope: *const core::ffi::c_void,
    rows: u32,
    heads: u32,
    head_dim: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::tr_fuse`] (slot 944).
pub type TrFuseFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    codes: *const core::ffi::c_void,
    table: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::dash_rope2d`] (slot 935).
pub type DashRope2dFn = unsafe extern "C" fn(
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    rq: *mut core::ffi::c_void,
    rk: *mut core::ffi::c_void,
    rqw: *const core::ffi::c_void,
    rkw: *const core::ffi::c_void,
    coords: *const core::ffi::c_void,
    inv_tok: *const core::ffi::c_void,
    rows: u32,
    n_head: u32,
    rstride: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::dash_summary`] (slot 936).
pub type DashSummaryFn = unsafe extern "C" fn(
    rk: *const core::ffi::c_void,
    rstride: u32,
    staging: *mut core::ffi::c_void,
    kbar: *mut core::ffi::c_void,
    head_cls: *const core::ffi::c_void,
    items: *const core::ffi::c_void,
    n_items: u32,
    kbar_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::dash_route`] (slot 937).
pub type DashRouteFn = unsafe extern "C" fn(
    rq: *const core::ffi::c_void,
    rstride: u32,
    kbar: *const core::ffi::c_void,
    kbar_blocks: u32,
    rinfo: *const core::ffi::c_void,
    out_blk: *mut core::ffi::c_void,
    out_bias: *mut core::ffi::c_void,
    out_n: *mut core::ffi::c_void,
    rows: u32,
    local_blocks: u32,
    m: u32,
    k: u32,
    score_scale: f32,
    floor: f32,
    inv_sigma: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::dash_attn_f16`] (slot 938).
pub type DashAttnFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    kpool: *const core::ffi::c_void,
    vpool: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    bps: u32,
    ainfo: *const core::ffi::c_void,
    sel_blk: *const core::ffi::c_void,
    sel_bias: *const core::ffi::c_void,
    sel_n: *const core::ffi::c_void,
    rows: u32,
    n_head: u32,
    scale: f32,
    window: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::dash_guard`] (slot 939).
pub type DashGuardFn = unsafe extern "C" fn(
    logits: *mut core::ffi::c_void,
    mode: *const core::ffi::c_void,
    rows: u32,
    vocab: u32,
    eos: u32,
    page: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::f16_gemm_h_act`] (slot 940).
pub type F16GemmHActFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y16: *mut core::ffi::c_void,
    bias: *const core::ffi::c_void,
    scratch: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    act: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::qkv_bias_split`] (slot 941).
pub type QkvBiasSplitFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    rows: u32,
    d: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_qkv_nr`] (slot 934).
pub type Nvf4PfQkvNrFn = unsafe extern "C" fn(
    dq: *const core::ffi::c_void,
    sq: *const core::ffi::c_void,
    fq: f32,
    dk: *const core::ffi::c_void,
    sk: *const core::ffi::c_void,
    fk: f32,
    dv: *const core::ffi::c_void,
    sv: *const core::ffi::c_void,
    fv: f32,
    q16: *mut core::ffi::c_void,
    qn: *mut core::ffi::c_void,
    kn: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    n_head: u32,
    n_kv: u32,
    qw: *const core::ffi::c_void,
    kw: *const core::ffi::c_void,
    positions: *const core::ffi::c_void,
    dec: u32,
    eps: f32,
    rope: *const f32,
    qscale: f32,
    x: *const core::ffi::c_void,
    in_dim: u32,
    ntok: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_moe_gu_sh`] (slot 932): slot 926's arguments,
/// then the shared gate (data, scale, s2) and up (data, scale, s2), sff, aoff,
/// ntok, stream.
pub type Nvf4PfMoeGuShFn = unsafe extern "C" fn(
    gdata: *const core::ffi::c_void,
    gscale: *const core::ffi::c_void,
    gs2: *const core::ffi::c_void,
    udata: *const core::ffi::c_void,
    uscale: *const core::ffi::c_void,
    us2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    act: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    aw: u32,
    n_blocks: u32,
    n_expert: u32,
    sgdata: *const core::ffi::c_void,
    sgscale: *const core::ffi::c_void,
    sgs2: f32,
    sudata: *const core::ffi::c_void,
    suscale: *const core::ffi::c_void,
    sus2: f32,
    sff: u32,
    aoff: u32,
    ntok: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_moe_dn_sh`] (slot 933): slot 923's
/// arguments, then the shared down (data, scale, s2), y, sff, aoff, ntok,
/// stream.
pub type Nvf4PfMoeDnShFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    s2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    act: *const core::ffi::c_void,
    aw: u32,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    k: u32,
    n_blocks: u32,
    sdata: *const core::ffi::c_void,
    sscale: *const core::ffi::c_void,
    ss2: f32,
    y: *mut core::ffi::c_void,
    sff: u32,
    aoff: u32,
    ntok: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_gemm3`] (slot 931): per plane (data, scale,
/// s2, y, ldy, out_dim), then x, ldx, xoff, in_dim, ntok, stream.
pub type Nvf4PfGemm3Fn = unsafe extern "C" fn(
    d0: *const core::ffi::c_void,
    s0: *const core::ffi::c_void,
    f0: f32,
    y0: *mut core::ffi::c_void,
    ldy0: u32,
    n0: u32,
    d1: *const core::ffi::c_void,
    s1: *const core::ffi::c_void,
    f1: f32,
    y1: *mut core::ffi::c_void,
    ldy1: u32,
    n1: u32,
    d2: *const core::ffi::c_void,
    s2: *const core::ffi::c_void,
    f2: f32,
    y2: *mut core::ffi::c_void,
    ldy2: u32,
    n2: u32,
    x: *const core::ffi::c_void,
    ldx: u32,
    xoff: u32,
    in_dim: u32,
    ntok: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::qkv_norm_rope_batch_q16`] (slot 929): (q, k, v, qw,
/// kw, q16, kn, vn, positions, n_head, n_kv, head_dim, eps, theta_scale,
/// freq_scale, corr_low, corr_high, ext_factor, mscale, rows, qscale, stream).
pub type QkvNormRopeQ16Fn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    qw: *const core::ffi::c_void,
    kw: *const core::ffi::c_void,
    q16: *mut core::ffi::c_void,
    kn: *mut core::ffi::c_void,
    vn: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    rows: u32,
    qscale: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::gemm_f32_tiled`] (slot 928): (w [out, in], x [batch,
/// in], out [batch, out], in_dim, out_dim, batch, stream).
pub type GemmF32TiledFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_gemm_mr3`] (slot 927): per plane (data, scale,
/// scale2, y, out_dim), then x, in_dim, batch, stream.
pub type Nvf4GemmMr3Fn = unsafe extern "C" fn(
    d0: *const core::ffi::c_void,
    s0: *const core::ffi::c_void,
    f0: f32,
    y0: *mut core::ffi::c_void,
    n0: u32,
    d1: *const core::ffi::c_void,
    s1: *const core::ffi::c_void,
    f1: f32,
    y1: *mut core::ffi::c_void,
    n1: u32,
    d2: *const core::ffi::c_void,
    s2: *const core::ffi::c_void,
    f2: f32,
    y2: *mut core::ffi::c_void,
    n2: u32,
    x: *const core::ffi::c_void,
    in_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_moe_gu_ne`] (slot 926).
pub type Nvf4PfMoeGuNeFn = unsafe extern "C" fn(
    gdata: *const core::ffi::c_void,
    gscale: *const core::ffi::c_void,
    gs2: *const core::ffi::c_void,
    udata: *const core::ffi::c_void,
    uscale: *const core::ffi::c_void,
    us2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    act: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    aw: u32,
    n_blocks: u32,
    n_expert: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::add_norm16`] (slot 924).
pub type AddNorm16Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    part: *const core::ffi::c_void,
    k: u32,
    w: *const core::ffi::c_void,
    xn: *mut core::ffi::c_void,
    x16: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    rows: u32,
    mode: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_gemm`] (slot 920).
pub type Nvf4PfGemmFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    s2: f32,
    x: *const core::ffi::c_void,
    ldx: u32,
    xoff: u32,
    y: *mut core::ffi::c_void,
    ldy: u32,
    yoff: u32,
    in_dim: u32,
    out_dim: u32,
    ntok: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_gu`] (slot 921).
pub type Nvf4PfGuFn = unsafe extern "C" fn(
    gdata: *const core::ffi::c_void,
    gscale: *const core::ffi::c_void,
    gs2: f32,
    udata: *const core::ffi::c_void,
    uscale: *const core::ffi::c_void,
    us2: f32,
    x: *const core::ffi::c_void,
    ldx: u32,
    act: *mut core::ffi::c_void,
    lda: u32,
    aoff: u32,
    in_dim: u32,
    ff: u32,
    ntok: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_moe_gu`] (slot 922).
pub type Nvf4PfMoeGuFn = unsafe extern "C" fn(
    gdata: *const core::ffi::c_void,
    gscale: *const core::ffi::c_void,
    gs2: *const core::ffi::c_void,
    udata: *const core::ffi::c_void,
    uscale: *const core::ffi::c_void,
    us2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    act: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    aw: u32,
    n_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_pf_moe_dn`] (slot 923).
pub type Nvf4PfMoeDnFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    s2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    act: *const core::ffi::c_void,
    aw: u32,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    k: u32,
    n_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_moe_gu_swiglu_w16r`] (slot 918).
pub type Nvf4MoeGuW16rFn = unsafe extern "C" fn(
    gdata: *const core::ffi::c_void,
    gscale: *const core::ffi::c_void,
    gscale2: *const core::ffi::c_void,
    udata: *const core::ffi::c_void,
    uscale: *const core::ffi::c_void,
    uscale2: *const core::ffi::c_void,
    sgdata: *const core::ffi::c_void,
    sgscale: *const core::ffi::c_void,
    sudata: *const core::ffi::c_void,
    suscale: *const core::ffi::c_void,
    sg2: f32,
    su2: f32,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    act: *mut core::ffi::c_void,
    in_dim: u32,
    ff_r: u32,
    ff_s: u32,
    k: u32,
    n_blocks: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_moe_down_part_w16r`] (slot 919).
pub type Nvf4MoeDownW16rFn = unsafe extern "C" fn(
    rdata: *const core::ffi::c_void,
    rscale: *const core::ffi::c_void,
    rscale2: *const core::ffi::c_void,
    sdata: *const core::ffi::c_void,
    sscale: *const core::ffi::c_void,
    ss2: f32,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    act: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff_r: u32,
    ff_s: u32,
    embd: u32,
    k: u32,
    n_blocks: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::ph_linear`] (slot 908).
pub type PhLinearFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    ln_w: *const core::ffi::c_void,
    ln_b: *const core::ffi::c_void,
    modulation: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    w_bf16: u32,
    bias: *const core::ffi::c_void,
    res: *const core::ffi::c_void,
    gate: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    rows: u32,
    in_dim: u32,
    out: u32,
    eps: f32,
    pro: u32,
    epi: u32,
    kc: *mut core::ffi::c_void,
    vc: *mut core::ffi::c_void,
    pos_dev: *const core::ffi::c_void,
    pos0: u32,
    cap: u32,
    esplit: u32,
    hint: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::gated_rmsnorm_e4m3_zs_sw`].
pub type GatedRmsnormE4m3ZsSwFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    z: *const core::ffi::c_void,
    z_bstride: u32,
    heads: u32,
    weight: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n_rows: u32,
    d: u32,
    eps: f32,
    n_w: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::quantize_e4m3_sw`].
pub type QuantizeE4m3SwFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n_row: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::gated_rmsnorm_e4m3_zs`].
pub type GatedRmsnormE4m3ZsFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    z: *const core::ffi::c_void,
    z_bstride: u32,
    heads: u32,
    weight: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n_rows: u32,
    d: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::add_rmsnorm_nvf4_batch`].
pub type AddRmsnormNvf4BatchFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::rmsnorm_add_scale_norm`].
pub type RmsnormAddScaleNormFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    f32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// `(w, x, yq, yk, yv, in_dim, oq, okv, batch, stream)` - see
/// [`KernelTableV1::bf16_qkv_gemm_pf`].
pub type Bf16QkvGemmFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// `(data, scales, xq, xs, xsums, part, y, in_dim, out_dim, batch, dtype,
/// stream)` - `kquant_gemm_mma_ks`'s signature, shared by slot 852.
pub type KquantGemmMmaKsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// `(data, scales, yq, xsums, y, in_dim, out_dim, batch, dtype, stream)` - see
/// [`KernelTableV1::kquant_gemm_w4a8_pipe3`].
pub type KquantGemmW4a8Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(down_data, down_scales, sorted_row, sorted_slot, block_expert, topk_w,
/// fq, fs, fsums, part, ff, embd, n_active, max_blocks, dtype, stream)` - see
/// [`KernelTableV1::kquant_moe_down_mma_b16`].
pub type KquantMoeDownMmaFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(state, xbc, dt_raw, dt_stride, A, D, dt_bias, y, keep, n_tokens,
/// n_heads, head_dim, d_state, n_groups, stream)` - see
/// [`KernelTableV1::mamba2_scan_seq_keep_f16`].
pub type Mamba2ScanSeqKeepF16Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(descs, n, n_heads, head_dim, d_state, n_groups, stream)` - see
/// [`KernelTableV1::mamba2_rescan_f16`].
pub type Mamba2RescanF16Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(a, b, res, inv, D, rows, period, stream)` - see
/// [`KernelTableV1::kumo_stats`].
pub type KumoStatsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, w, bias, y, y2, K, N, M, mode, ainv, aw, alen, astride, hd, seq, rope,
/// hs, klen, stream)` - see [`KernelTableV1::kumo_gemm_fused`].
pub type KumoGemmFusedFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, g0w, g0b, g2w, g2b, head_scale, vecs, hd, H, klen, stream)` - see
/// [`KernelTableV1::kumo_qgate`].
pub type KumoQgateFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, means, cat, num_freq, cat_freq, out, R, C, rpm, stream)` - see
/// [`KernelTableV1::kumo_fourier_m`].
pub type KumoFourierMFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(cat, nw, cw, out, C, D, E, stream)` - see
/// [`KernelTableV1::kumo_cell_weights_m`].
pub type KumoCellWeightsMFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(out, x, cat, nb, cb, missing, target, y, R, C, D, nc, cls, rpm, stream)` -
/// see [`KernelTableV1::kumo_cell_bias_m`].
pub type KumoCellBiasMFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(pcm, window, fb, spans, twiddle, out, offset, total, start, count,
/// frames, stream)` - see [`KernelTableV1::diar_frontend`].
pub type DiarFrontendFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, w, b, y, d, rows, stream)` - see [`KernelTableV1::diar_norm`].
pub type DiarNormFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(p, rows, R, stream)` - see [`KernelTableV1::diar_conv_rows`].
pub type DiarConvRowsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, w, scale, bias, y, y2, rope, K, N, M, wtype, mode, stream)` - see
/// [`KernelTableV1::diar_gemm`].
pub type DiarGemmFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, k, v, out, rows, klen, kvh, stream)` - see
/// [`KernelTableV1::diar_attention`].
pub type DiarAttentionFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, w, b, y, d, rows, eps, stream)` - see [`KernelTableV1::clef_norm`].
pub type ClefNormFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    f32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, ld, d, spans, n, out, stream)` - see
/// [`KernelTableV1::clef_span_mean`].
pub type ClefSpanMeanFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    u32,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(table, d, ids, spans, n, out, stream)` - see
/// [`KernelTableV1::clef_lex_mean`].
pub type ClefLexMeanFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, ldq, k, ldk, v, ldv, out, ldo, ranges, nq, heads, scale, stream)` -
/// see [`KernelTableV1::clef_attention`].
pub type ClefAttentionFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    u32,
    u32,
    f32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(opts, fields, qopts, nq, d, max_opts, out, stream)` - see
/// [`KernelTableV1::clef_route`].
pub type ClefRouteFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(y, src, idx, rows, d, stream)` - see [`KernelTableV1::clef_gather_add`].
pub type ClefGatherAddFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(fields, opts, qof, nopt, d, out, stream)` - see
/// [`KernelTableV1::clef_features`].
pub type ClefFeaturesFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(lex, qvec, glob, qof, rof, fields, opts, hid, w3, b3, dd, w, ps, joint,
/// gate, nopt, logits, stream)` - see [`KernelTableV1::clef_score`].
pub type ClefScoreFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    f32,
    u32,
    u32,
    f32,
    f32,
    f32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, ldq, k, ldk, v, ldv, out, ldo, n, heads, kv_heads, scale, stream)` -
/// see [`KernelTableV1::clef_attn_tc`].
pub type ClefAttnTcFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    f32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, w, bias, y, K, N, M, mode, stream)` - see [`KernelTableV1::clef_gemm`].
pub type ClefGemmFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, heads, rows, pos, table, max_pos, hmask, wmask, stream)` - see
/// [`KernelTableV1::clef_rope`].
pub type ClefRopeFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    u32,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, w, scale, bias, y, K, N, M, mode, stream)` - see
/// [`KernelTableV1::clef_gemm_q8`].
pub type ClefGemmQ8Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(in, out, taps, xmin, xsize, w, prec, stream)` - see
/// [`KernelTableV1::clef_resample_plan`].
pub type ClefResamplePlanFn = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(src, dst, lines, in, out, horiz, xmin, xsize, w, taps, prec, stream)` -
/// see [`KernelTableV1::clef_resample`].
pub type ClefResampleFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(img, h, w, out, stream)` - see [`KernelTableV1::clef_patchify`].
pub type ClefPatchifyFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, table, info, rows, side, d, stream)` - see
/// [`KernelTableV1::clef_vpos`].
pub type ClefVposFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(qkv, heads, rows, info, table, max_pos, stream)` - see
/// [`KernelTableV1::clef_vrope`].
pub type ClefVropeFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    u32,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(qkv, out, cu, segs, max_len, heads, scale, stream)` - see
/// [`KernelTableV1::clef_vattn`].
pub type ClefVattnFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    f32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, n, op, stream)` - see [`KernelTableV1::diar_act`].
pub type DiarActFn =
    unsafe extern "C" fn(*mut core::ffi::c_void, u64, u32, *mut core::ffi::c_void) -> KernelStatus;

/// `(x, y, target, D, nc, cls, rpm, E, stream)` - see
/// [`KernelTableV1::kumo_labels_m`].
pub type KumoLabelsMFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(freq, table, half, seq, stream)` - see
/// [`KernelTableV1::kumo_rope_table`].
pub type KumoRopeTableFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(cells, cls, rows, inv, R, C, D, dir, stream)` - see
/// [`KernelTableV1::kumo_rows_stats`].
pub type KumoRowsStatsFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, w, bias, y, y2, K, N, M, mode, batch, x_bs, w_bs, y_bs, stream)` -
/// see [`KernelTableV1::kumo_gemm`].
pub type KumoGemmFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u64,
    u64,
    u64,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(a, b, w, res, y, D, rows, len, stride, period, stream)` - see
/// [`KernelTableV1::kumo_norm`].
pub type KumoNormFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, freq, y, H, hd, seq, vecs, rope, stream)` - see
/// [`KernelTableV1::kumo_heads`].
pub type KumoHeadsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, head_scale, gate, n, hd, H, klen, stream)` - see
/// [`KernelTableV1::kumo_scale`].
pub type KumoScaleFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u64,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, k, v, out, H, hd, batch, qlen, klen, kvh, q_brows, qkvh, q0, qcount,
/// stream)` - see [`KernelTableV1::kumo_attention`].
pub type KumoAttentionFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, means, cat, num_freq, cat_freq, out, R, C, stream)` - see
/// [`KernelTableV1::kumo_fourier`].
pub type KumoFourierFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(cat, nw, cw, out, C, D, stream)` - see
/// [`KernelTableV1::kumo_cell_weights`].
pub type KumoCellWeightsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(out, x, cat, nb, cb, missing, target, y, R, C, D, nc, cls, stream)` -
/// see [`KernelTableV1::kumo_cell_bias`].
pub type KumoCellBiasFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(cells, cls, rows, R, C, D, dir, stream)` - see
/// [`KernelTableV1::kumo_rows`].
pub type KumoRowsFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, y, target, D, nc, cls, stream)` - see
/// [`KernelTableV1::kumo_labels`].
pub type KumoLabelsFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(src, dst, rows, width, src_stride, dst_stride, period, stream)` - see
/// [`KernelTableV1::kumo_copy`].
pub type KumoCopyFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u64,
    u64,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(raw, out, fmt, scale, rows, width, row_bytes, stream)` - see
/// [`KernelTableV1::q4x_ple_rows`]; `fmt` is the pack's row-format code.
pub type Q4xPleRowsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    f32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, pool_k, pool_v, sinks, out, positions, slots, block_tables,
/// blocks_per_slot, tile_row0, tile_slot, n_qtiles, n_heads, n_kv_heads,
/// head_dim, kv_dim, swa_window, n_rows, scale, kv_dtype, stream)` - see
/// [`KernelTableV1::attn_prefill_batch_paged`].
pub type AttnPrefillBatchPagedFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, pool_k, pool_v, sinks, out, part, positions, slots, block_tables,
/// blocks_per_slot, n_heads, n_kv_heads, head_dim, kv_dim, swa_window, batch,
/// split, scale, kv_dtype, stream)` - see
/// [`KernelTableV1::attn_decode_fmha_sp_paged`].
pub type AttnDecodeFmhaSpPagedFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(raw, stage, pos, slots, cache, ring, block_tables, blocks_per_slot, rows,
/// hd, ld, koff, ring_len, cr, stream)` - see
/// [`KernelTableV1::q4x_idx_store_paged`].
pub type Q4xIdxStorePagedFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, cache, pos, slots, block_tables, blocks_per_slot, scores, row0, rows,
/// heads, hd, cap, cr, k, stream)` - see
/// [`KernelTableV1::q4x_qsa_logits_paged`].
pub type Q4xQsaLogitsPagedFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, pool_k, pool_v, pos, slots, block_tables, blocks_per_slot, sel, cnt,
/// part_o, part_ml, rows, nh, nkv, hd, k, cr, splits, scale, kv_dtype,
/// stream)` - see [`KernelTableV1::q4x_qsa_attn_paged`].
pub type Q4xQsaAttnPagedFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(d0, r0, d1, r1, d2, r2, xq, xs, y0, y1, y2, in_dim, o0, o1, o2, n_planes,
/// glu, cols, stream)` - see [`KernelTableV1::ternary_gemm_nb`].
pub type TernaryGemmNbFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// [`AttnRowsPartialFn`]'s arguments plus `split_keys` before the stream -
/// see [`KernelTableV1::attn_rows_partial_fixed`].
pub type AttnRowsPartialFixedFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// [`AttnRowsPartialFixedFn`]'s arguments plus `max_rows` (the largest
/// group's row count, 1..=6) before the stream - see
/// [`KernelTableV1::attn_rows_partial_kh`].
pub type AttnRowsPartialKhFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(rdata, rscale, rscale2, sdata, sscale, sscale2, sorted_row, sorted_slot,
/// block_expert, x_bf16, act_bf16, in_dim, ff_r, ff_s, k, n_blocks, rows,
/// stream)` - see [`KernelTableV1::nvf4_moe_up_relu2_w16`].
pub type Nvf4MoeUpRelu2W16Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(rdata, rscale, rscale2, sdata, sscale, sscale2, sorted_row, sorted_slot,
/// block_expert, topk_w, act_bf16, part, ff_r, ff_s, embd, k, n_blocks, rows,
/// stream)` - see [`KernelTableV1::nvf4_moe_down_part_w16`].
pub type Nvf4MoeDownPartW16Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(router_w, x, logits, bias, routed_scale, in_dim, n_expert, k, x16,
/// out_idx, out_w, sorted_row, sorted_slot, block_expert, max_blocks, rows,
/// tickets, stream)` - see [`KernelTableV1::moe_route_w16`].
pub type MoeRouteW16Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    f32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(w, rscale, x, y0, y1, y2, n0, n1, in_dim, out_dim, rows, dtype, x16,
/// stream)` - see [`KernelTableV1::dense_w16_seg`].
pub type DenseW16SegFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(w, rscale, x, y, in_dim, out_dim, rows, y_stride, dtype, x16, stream)` -
/// see [`KernelTableV1::dense_w16`].
pub type DenseW16Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(q, kc, vc, out_o, out_ml, positions, slots, groups, n_groups,
/// block_tables, blocks_per_slot, max_ctx, n_heads, n_kv_heads, head_dim,
/// kv_dim, n_rows, n_splits, window, scale, kv_dtype, paged, stream)` - see
/// [`KernelTableV1::attn_rows_partial`].
pub type AttnRowsPartialFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(w, x, y, bias, in_dim, out_dim, batch, stream)` - an f16-landing GEMM
/// with a nullable per-output f32 bias.
pub type F16GemmHBiasFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(w, x, y, in_dim, out_dim, batch, stream)` - an f16-landing GEMM.
pub type F16GemmHFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(qkv, cu, tiles, n_tiles, cos, sin, bias, out, n_heads, head_dim,
/// window, stream)` - see `KernelTableV1::enc_attn_h`.
pub type EncAttnHFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(emb, ids, w, b, x, x16, rows, n, eps, stream)`.
pub type EncEmbedLnFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    f32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(x, fw, temb, rtype, w1, b1, n16, rows, n, eps, stream)`.
pub type LayaHeadEntryFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    f32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(src, idx, dst, n_idx, row_bytes, stream)`.
pub type GatherRowsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(g, w, b, out, m, n, stream)`.
pub type LayaRowdotFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    f32,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// `(logits, qoff, xcls, w0, b0, w2, b2, out, nq, d, hid, n_act, stream)`.
pub type LayaActHeadFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> KernelStatus;

/// QSA attention over the selection (see `KernelTableV1::q4x_qsa_attn`).
pub type Q4xQsaAttnFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// QSA split combine (see `KernelTableV1::q4x_qsa_combine`).
pub type Q4xQsaCombineFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// QSA block scores (see `KernelTableV1::q4x_qsa_logits`).
pub type Q4xQsaLogitsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// QSA radix top-k (see `KernelTableV1::q4x_qsa_topk`).
pub type Q4xQsaTopkFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// The exact two-segment GEMV (see
/// `KernelTableV1::bf16_gemv_mrow_exact_2seg_f32`).
pub type Bf16GemvMrowExact2segFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// The 12-bit plane packer (see `KernelTableV1::b12_pack`).
pub type B12PackFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// The multi-row GEMV over a 12-bit plane (see
/// `KernelTableV1::b12_gemv_nk_mr_f32`).
pub type B12GemvNkMrFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// The draft's seen-id pick (see `KernelTableV1::bf16_draft_seen`).
pub type Bf16DraftSeenFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// QSA indexer query norm (see `KernelTableV1::q4x_idx_q`).
pub type Q4xIdxQFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    f32,
    *mut core::ffi::c_void,
) -> i32;

/// QSA compressed-key pool (see `KernelTableV1::q4x_idx_pool`).
pub type Q4xIdxPoolFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    *mut core::ffi::c_void,
) -> i32;

/// QSA compressed-key store + raw-key ring (see `KernelTableV1::q4x_idx_store`).
pub type Q4xIdxStoreFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Pre-normed single-sequence GDN walk (see `KernelTableV1::gated_delta_recurrent_pn`).
pub type GatedDeltaRecurrentPnFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> i32;

/// Register-tiled routed down (see `KernelTableV1::kquant_moe_down_tile`).
pub type KquantMoeDownTileFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Register-tiled grouped gate+up (see `KernelTableV1::kquant_moe_gate_up_tile`).
pub type KquantMoeGateUpTileFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Expert-grouped routed down (see `KernelTableV1::kquant_moe_down_grp`).
pub type KquantMoeDownGrpFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot fold for the grouped down (see `KernelTableV1::moe_part_fold_at`).
pub type MoePartFoldAtFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// K-split Q8_0 GEMV (see `KernelTableV1::q8_0_gemv_sk`).
pub type Q80GemvSkFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Column-tiled routed down (see `KernelTableV1::kquant_moe_down_cols`).
pub type KquantMoeDownColsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Expert-grouped gate+up (see `KernelTableV1::kquant_moe_gate_up_grp`).
pub type KquantMoeGateUpGrpFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Expert-major prefill plan (see `KernelTableV1::moe_wave_plan`).
pub type MoeWavePlanFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> i32;

/// Device-count cache resolve (see `KernelTableV1::moe_cache_resolve_dev`).
pub type MoeCacheResolveDevFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> i32;

/// Wave routing mask + compaction (see `KernelTableV1::moe_wave_mask`).
pub type MoeWaveMaskFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> i32;

/// LIST gate_up (see `KernelTableV1::kquant_moe_gate_up_list`).
pub type KquantMoeGateUpListFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
) -> i32;

/// LIST down (see `KernelTableV1::kquant_moe_down_list`).
pub type KquantMoeDownListFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
) -> i32;

/// MoE expert-offload cache resolve (see `KernelTableV1::moe_cache_resolve`).
pub type MoeCacheResolveFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
) -> i32;

/// MoE expert-offload cache fill (see `KernelTableV1::moe_cache_fill`).
pub type MoeCacheFillFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 533: see the KernelTableV1 field doc.
pub type Nvf4GemmF4tSwqFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    f32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 531: see the KernelTableV1 field doc.
pub type Nvf4GemmF4cdFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    f32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 532: see the KernelTableV1 field doc.
pub type Nvf4GemmF4cdRawFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    f32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 529: see the KernelTableV1 field doc.
pub type AddRmsnormQuantNvf4FromPartsFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    f32,
    u32,
    f32,
    f32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 530: see the KernelTableV1 field doc.
pub type SwigluQuantNvf4FromPartsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 527: see the KernelTableV1 field doc.
pub type Nvf4GemmF4cnRawFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    f32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 528: see the KernelTableV1 field doc.
pub type AddRmsnormScaledFromPartsFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    f32,
    u32,
    f32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 526: see the KernelTableV1 field doc.
pub type Nvf4GemmF4cnFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    f32,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 525: see the KernelTableV1 field doc.
pub type SwigluFusedNvf4Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 523: see the KernelTableV1 field doc.
pub type Nvf4GemmF4cRawFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Slot 524: see the KernelTableV1 field doc.
pub type QkvRopeFromPartsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    u32,
    f32,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    f32,
    f32,
    f32,
    f32,
    f32,
    f32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// pf-side rope-only twin: see the KernelTableV1 field doc.
pub type F8RowQkvRopeFromYFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    f32,
    f32,
    f32,
    f32,
    f32,
    f32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// two-segment decode GEMM: see the KernelTableV1 field doc.
pub type F8RowGemm2Fn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// prefill swiglu + e4m3-row quant: see the KernelTableV1 field doc.
pub type SwigluQuantE4m3RowFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;
pub type RmsnormQuantE4m3RowFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> i32;
pub type AddRmsnormScaledQuantE4m3RowFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    f32,
    f32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// granite fused wqkv (f8row): see the KernelTableV1 field doc.
pub type F8RowQkvRopeNormPagedFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    f32,
    f32,
    f32,
    f32,
    f32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Merged NVFP4 GEMV over up to 3 planes sharing one `x` (slot 492).
/// `segs` is `[PdNv4GemvSeg; n_segs]`: `(data, scale, bias, y, scale2, out_dim)`.
pub type Nvf4GemvMultiFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;
pub type AddRmsnormScaledFn = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    f32,
    u32,
    *mut core::ffi::c_void,
    f32,
) -> i32;

/// granite's fused residual-add + rmsnorm + Q8 quantize (slot 482).
/// `(x, proj, w, xn, q, scale, sums, n, batch, eps, res_scale, stream)`
#[allow(clippy::too_many_arguments)]
pub type AddRmsnormQ8XnFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    xn: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    sums: *mut core::ffi::c_void,
    n: u32,
    batch: u32,
    eps: f32,
    res_scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// How many function-pointer slots `KernelTableV1` carries after the 8-byte
/// `size`/`_reserved` header. **Bump this in the same edit as the append.**
///
/// It exists because the count went stale twice. The first report was the
/// table growing 3056 -> 3064 with the guard untouched; the guard
/// was then rewritten from a bare byte count into a derived `8 + N * 8`, which
/// was the right shape - and the count went stale again when slot 481
/// (`f8lin_gemv`) landed, because the shape was never what failed. A number a
/// human must remember to change is a number that is eventually not changed,
/// and the only witness was a test somebody had to run.
///
/// So the witness is the COMPILER now. `size_of` is const, so the assertion
/// below is evaluated at compile time: append a field without touching this
/// const and the crate does not build. No stale count can reach a binary and
/// wait to be found by a gate run.
///
/// The pack side needs no twin - `exports.cuh` reports
/// `(uint32_t)sizeof(KernelTableV1)` and is self-describing by construction.
/// The two are reconciled at load by `loader.rs`'s `table_fit`, which clamps
/// the copy to the smaller of declared and expected, so an old pack against a
/// new engine (or the reverse) reads missing entries as None rather than a
/// shifted slot.
pub const KERNEL_TABLE_SLOTS: usize = 1232;

const _: () = assert!(
    core::mem::size_of::<KernelTableV1>() == 8 + KERNEL_TABLE_SLOTS * 8,
    "KernelTableV1 changed size without KERNEL_TABLE_SLOTS being updated - \
     bump the const in the same edit as the slot append",
);

/// DFlash conditioning fold (see `KernelTableV1::dflash_cond_append`).
#[allow(clippy::too_many_arguments)]
pub type DflashCondAppendFn = unsafe extern "C" fn(
    fk: *const core::ffi::c_void,
    fv: *const core::ffi::c_void,
    kw: *const core::ffi::c_void,
    pool_k: *mut core::ffi::c_void,
    pool_v: *mut core::ffi::c_void,
    rows_w: *const core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    nw: u32,
    norm_batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Spec-verify hold recurrence (see `KernelTableV1::gated_delta_verify_hold`).
#[allow(clippy::too_many_arguments)]
pub type GatedDeltaVerifyHoldFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    states: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    batch: u32,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Commit-time accepted-prefix recompute (see
/// `KernelTableV1::gated_delta_commit_walk`).
#[allow(clippy::too_many_arguments)]
pub type GatedDeltaCommitWalkFn = unsafe extern "C" fn(
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    committed: *const core::ffi::c_void,
    states: *mut core::ffi::c_void,
    batch: u32,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Per-row-snapshot scan (see `KernelTableV1::mamba2_scan_seq_snap`).
pub type Mamba2ScanSeqSnapFn = unsafe extern "C" fn(
    state: *mut core::ffi::c_void,
    xbc: *const core::ffi::c_void,
    dt_raw: *const core::ffi::c_void,
    dt_stride: u32,
    a: *const core::ffi::c_void,
    d: *const core::ffi::c_void,
    dt_bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    snap: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    d_state: u32,
    n_groups: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// KV tier extent gather/scatter (see `KernelTableV1::kv_gather_blocks` /
/// `kv_scatter_blocks`). `planes` is a device u64 array of 4-tuples
/// {plane_base, src_stride, plane_bytes, dst_off}; `block_ids` a device u32
/// array; record layout `extent[b*record_stride + dst_off[p] ..+ bytes[p]]`.
/// Every base/stride/bytes/offset/record_stride must be a multiple of 16
/// (uint4-vectorized copies) - the engine wrapper validates before launch.
/// `max_plane_bytes` shapes the grid host-side (the descriptor lives on
/// device and cannot).
pub type KvXferBlocksFn = unsafe extern "C" fn(
    planes: *const core::ffi::c_void,
    block_ids: *const core::ffi::c_void,
    extent: *mut core::ffi::c_void,
    record_stride: u64,
    max_plane_bytes: u64,
    n_planes: u32,
    n_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Strided-rows copy (see `KernelTableV1::copy_rows_strided`).
pub type CopyRowsStridedFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    src_off: u32,
    src_stride: u32,
    dst: *mut core::ffi::c_void,
    len: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Token-batched Q8_0 expert up + relu^2 (see
/// `KernelTableV1::q8_0_moe_up_relu2`).
pub type Q8MoeUpRelu2Fn = unsafe extern "C" fn(
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Decode-band single-plane relu^2 expert up (see
/// `KernelTableV1::q8_0_moe_up_relu2_dec2`). `rows_pb` 0 takes the pack's
/// elected rows-per-CTA; nonzero values are the lab sweep's instrument.
pub type Q8MoeUpRelu2Dec2Fn = unsafe extern "C" fn(
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    batch: u32,
    rows_pb: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Sorted Q8_0 expert up + relu^2 (see
/// `KernelTableV1::q8_0_moe_up_relu2_sorted`).
pub type Q8MoeUpRelu2SortedFn = unsafe extern "C" fn(
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fused: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    max_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Batched slot-arena conv step (see `KernelTableV1::mamba_conv_step_batch`).
pub type MambaConvStepBatchFn = unsafe extern "C" fn(
    win: *mut core::ffi::c_void,
    x: *const core::ffi::c_void,
    x_off: u32,
    x_stride: u32,
    slots: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    conv_dim: u32,
    k: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Batched slot-arena single-token SSD scan step (see
/// `KernelTableV1::mamba2_scan_step_batch`).
pub type Mamba2ScanStepBatchFn = unsafe extern "C" fn(
    state: *mut core::ffi::c_void,
    xbc: *const core::ffi::c_void,
    dt_raw: *const core::ffi::c_void,
    dt_stride: u32,
    slots: *const core::ffi::c_void,
    a: *const core::ffi::c_void,
    d: *const core::ffi::c_void,
    dt_bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    batch: u32,
    n_heads: u32,
    head_dim: u32,
    d_state: u32,
    n_groups: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Row-batched NVFP4 GEMV (see `KernelTableV1::nvf4_gemv_batch`).
pub type Nvf4GemvBatchFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    scale2: f32,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Decode multi-task NVFP4 expert up + relu^2 (see
/// `KernelTableV1::nvf4_moe_up_relu2_mt`).
pub type Nvf4MoeUpRelu2MtFn = unsafe extern "C" fn(
    rdata: *const core::ffi::c_void,
    rscale: *const core::ffi::c_void,
    rscale2: *const core::ffi::c_void,
    sdata: *const core::ffi::c_void,
    sscale: *const core::ffi::c_void,
    sscale2: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    act: *mut core::ffi::c_void,
    in_dim: u32,
    ff_r: u32,
    ff_s: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Decode slot-split NVFP4 expert down -> pre-weighted slot partials (see
/// `KernelTableV1::nvf4_moe_down_part`).
pub type Nvf4MoeDownPartFn = unsafe extern "C" fn(
    rdata: *const core::ffi::c_void,
    rscale: *const core::ffi::c_void,
    rscale2: *const core::ffi::c_void,
    sdata: *const core::ffi::c_void,
    sscale: *const core::ffi::c_void,
    sscale2: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    act: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff_r: u32,
    ff_s: u32,
    embd: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sorted-tile NVFP4 expert up + relu^2 (see
/// `KernelTableV1::nvf4_moe_up_relu2_bs`).
pub type Nvf4MoeUpRelu2BsFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    scale2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    nb: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sorted-tile NVFP4 expert down -> per-(token, slot) partials (see
/// `KernelTableV1::nvf4_moe_down_bs`).
/// See [`KernelTableV1::nvf4_moe_gu_swiglu_bs`] (and its ring twin
/// [`KernelTableV1::nvf4_moe_gu_swiglu_ms`]).
pub type Nvf4MoeGuSwigluFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

pub type Nvf4MoeDownBsFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    scale2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    kw: u32,
    np: u32,
    slot_off: u32,
    nb: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Capture-time f16 mmaf election gate (see `KernelTableV1::f16_mmaf_set`).
pub type F16MmafSetFn = unsafe extern "C" fn(on: i32) -> KernelStatus;

/// modelopt NVFP4 checkpoint dequant (see `KernelTableV1::nvf4_dequant`).
pub type Nvf4DequantFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    scale2: f32,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// W4A16-class NVFP4 GEMV (see `KernelTableV1::nvf4_gemv`).
pub type Nvf4GemvFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    scale2: f32,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Per-row-f32-scale e4m3 GEMV (see `KernelTableV1::f8r_gemv`).
pub type F8rGemvFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    rscale: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Bulk mamba-2 conv over a token span (see `KernelTableV1::mamba_conv_seq`).
pub type MambaConvSeqFn = unsafe extern "C" fn(
    win: *mut core::ffi::c_void,
    xbc: *const core::ffi::c_void,
    x_off: u32,
    x_stride: u32,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    conv_dim: u32,
    k: u32,
    n_tokens: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Mamba-2 conv step with bias (see `KernelTableV1::mamba_conv_step`).
pub type MambaConvStepFn = unsafe extern "C" fn(
    win: *mut core::ffi::c_void,
    x_new: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    conv_dim: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sequential mamba-2 SSD scan (see `KernelTableV1::mamba2_scan_seq`).
pub type Mamba2ScanSeqFn = unsafe extern "C" fn(
    state: *mut core::ffi::c_void,
    xbc: *const core::ffi::c_void,
    dt_raw: *const core::ffi::c_void,
    dt_stride: u32,
    a: *const core::ffi::c_void,
    d: *const core::ffi::c_void,
    dt_bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    d_state: u32,
    n_groups: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Grouped gated RMSNorm (see `KernelTableV1::mamba_rmsnorm_gated_g`).
pub type MambaRmsnormGatedGFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    z: *const core::ffi::c_void,
    z_stride: u32,
    weight: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_tokens: u32,
    d: u32,
    n_groups: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// NVFP4 MoE expert up GEMV + squared-relu (see
/// `KernelTableV1::nvf4_moe_up_relu2`).
pub type Nvf4MoeUpRelu2Fn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    scale2: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    k: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// NVFP4 MoE expert down GEMV + weighted combine (see
/// `KernelTableV1::nvf4_moe_down_acc`).
pub type Nvf4MoeDownAccFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    scale2: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    xr: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    k: u32,
    batch: u32,
    accumulate: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// SAM ViTDet attention with the decomposed rel-pos bias (see
/// `KernelTableV1::sam_attn`).
pub type SamAttnFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    rh: *const core::ffi::c_void,
    rw: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_batch: u32,
    side: u32,
    n_heads: u32,
    hd: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Alignment-head cross-attention read-out (see
/// `KernelTableV1::whisper_xattn_probs`).
pub type WhisperXattnProbsFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    qbias: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    heads: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    kv_stride: u32,
    n_enc: u32,
    n_heads: u32,
    hd: u32,
    n_sel: u32,
    batch: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// bf16 dense GEMV (see `KernelTableV1::bf16_gemv_f32`).
pub type Bf16GemvF32Fn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// bf16 dense GEMM (see `KernelTableV1::bf16_gemm_f32`).
pub type Bf16GemmF32Fn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// In-house f16xf16->f32 tensor-core dense GEMM (see `KernelTableV1::f16_gemm`).
pub type F16GemmFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    beta: f32,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// bf16 embedding gather (see `KernelTableV1::embed_gather_bf16`).
pub type EmbedGatherBf16Fn = unsafe extern "C" fn(
    table: *const core::ffi::c_void,
    tokens: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    embd: u32,
    n_tokens: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// flat-scale e4m3 sorted MoE down (see `KernelTableV1::f8row_moe_down_mma`).
#[allow(clippy::type_complexity)]
pub type F8RowMoeDownFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_rs: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    bm: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// f32 -> per-32-scaled e4m3 (see `KernelTableV1::quantize_e4m3_b32f`).
pub type QuantizeE4m3B32fFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// flat-scale e4m3 sorted MoE gate+up
/// (see `KernelTableV1::f8row_moe_gate_up_mma_geglu`).
#[allow(clippy::type_complexity)]
pub type F8RowMoeGateUpFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_rs: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_rs: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    max_blocks: u32,
    bm: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Two-buffer fused-plane prefill GEMM (see
/// `KernelTableV1::f8_gemm_lin_kt_split`).
pub type F8GemmLinKtSplitFn = unsafe extern "C" fn(
    wlin: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    y2: *mut core::ffi::c_void,
    ncut: u32,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Standalone scalar multiply (see `KernelTableV1::scale_f32`).
pub type ScaleF32Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    s: f32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Qwen3.5 fused-plane prefill consumer (see
/// `KernelTableV1::q36_qkg_nra_rows`).
#[allow(clippy::type_complexity)]
pub type Q36QkgNraRowsFn = unsafe extern "C" fn(
    qkg: *const core::ffi::c_void,
    q_off: u32,
    row_stride: u32,
    k_off: u32,
    v_off: u32,
    qw: *const core::ffi::c_void,
    kw: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    gate_out: *mut core::ffi::c_void,
    k_pool: *mut core::ffi::c_void,
    v_pool: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    mpos: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_rot: u32,
    eps: f32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    s0: u32,
    s1: u32,
    s2: u32,
    s3: u32,
    rows: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Laguna decode-tick epilogue fold (see `KernelTableV1::lag_qk_nra_rows`).
#[allow(clippy::type_complexity)]
pub type LagQkNraRowsFn = unsafe extern "C" fn(
    q_src: *const core::ffi::c_void,
    q_off: u32,
    q_stride: u32,
    k_src: *const core::ffi::c_void,
    k_off: u32,
    k_stride: u32,
    v_src: *const core::ffi::c_void,
    v_stride: u32,
    qw: *const core::ffi::c_void,
    kw: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    k_pool: *mut core::ffi::c_void,
    v_pool: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    mpos: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_rot: u32,
    eps: f32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    s0: u32,
    s1: u32,
    s2: u32,
    s3: u32,
    rows: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Laguna per-head softplus gate (see `KernelTableV1::mul_softplus_head`).
pub type MulSoftplusHeadFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    gate: *const core::ffi::c_void,
    n_heads: u32,
    head_dim: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Laguna sigmoid MoE router (see `KernelTableV1::moe_topk_sigmoid_batch`).
pub type MoeTopkSigmoidBatchFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    routed_scale: f32,
    n_expert: u32,
    k: u32,
    out_idx: *mut core::ffi::c_void,
    out_w: *mut core::ffi::c_void,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Shared fold-in topk (see `KernelTableV1::moe_topk_sigmoid_batch_sh`).
pub type MoeTopkSigmoidBatchShFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    routed_scale: f32,
    n_expert: u32,
    k: u32,
    ns: u32,
    sh0: u32,
    out_idx: *mut core::ffi::c_void,
    out_w: *mut core::ffi::c_void,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Drafter xh stitch (see `KernelTableV1::spec_xh_stitch`).
pub type SpecXhStitchFn = unsafe extern "C" fn(
    emb: *const core::ffi::c_void,
    h: *const core::ffi::c_void,
    xh: *mut core::ffi::c_void,
    r: u32,
    n_main: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Host-indexed row gather (see `KernelTableV1::hrow_gather`).
pub type HrowGatherFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    n: u32,
    n_main: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sampled draft draw + q-store write (see `KernelTableV1::draft_rs`).
pub type DraftRsFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    invt: *const core::ffi::c_void,
    uplane: *const core::ffi::c_void,
    step: *const core::ffi::c_void,
    qstore: *mut core::ffi::c_void,
    qsum: *mut core::ffi::c_void,
    tok: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    rmax: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Canonical rejection-sampling verify resolve (see
/// `KernelTableV1::spec_rs_resolve`).
pub type SpecRsResolveFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    drafts: *const core::ffi::c_void,
    qstore: *const core::ffi::c_void,
    qsum: *const core::ffi::c_void,
    par: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    nrs: u32,
    rr: u32,
    n: u32,
    rmax: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused DN input conv + split + norm (see `KernelTableV1::causal_conv1d_silu_qkv`).
pub type ConvSiluQkvFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    n_rows: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    s: u32,
    conv_k: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Fused-layout bf16 swiglu quant (see `KernelTableV1::quantize_e4m3_swiglu_b16_gu`).
pub type QuantSwigluB16GuFn = unsafe extern "C" fn(
    gu: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    ff: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Byte-passthrough lin repack (see `KernelTableV1::f8w_repack_lin_bs`).
pub type F8wRepackLinBsFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Block-scale tile-linear decode GEMM (see `KernelTableV1::f8_gemm_lin_bs`).
pub type F8GemmLinBsFn = unsafe extern "C" fn(
    wlin: *const core::ffi::c_void,
    wsc: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Fused gated-rmsnorm + e4m3 quant (see `KernelTableV1::gated_rmsnorm_e4m3`).
pub type GatedRmsnormE4m3Fn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    z: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n_rows: u32,
    d: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Load-time f8w tile-linear repack (see `KernelTableV1::f8w_repack_lin`).
pub type F8LinGemvFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

pub type F8wRepackLinFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Tile-linear decode GEMM (see `KernelTableV1::f8_gemm_lin`).
pub type F8GemmLinFn = unsafe extern "C" fn(
    wlin: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Tile-linear prefill GEMM (see `KernelTableV1::f8_gemm_lin_kt`).
pub type F8GemmLinKtFn = unsafe extern "C" fn(
    wlin: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    o16: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Decode norm+e4m3 fuse (see `KernelTableV1::add_rmsnorm_e4m3_xn`).
pub type AddRmsnormE4m3XnFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    xn: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    batch: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused swiglu+e4m3 over a merged landing (see `KernelTableV1::swiglu_fused_e4m3`).
pub type SwigluFusedE4m3Fn = unsafe extern "C" fn(
    fused: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    ff: u32,
    n_rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// bf16 -> f8r conversion (see `KernelTableV1::bf16_to_f8r`).
pub type Bf16ToF8rFn = unsafe extern "C" fn(
    bf16: *const core::ffi::c_void,
    f8_data: *mut core::ffi::c_void,
    f8_scale: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// bf16 -> f8w conversion (see `KernelTableV1::bf16_to_f8w`).
pub type Bf16ToF8wFn = unsafe extern "C" fn(
    bf16: *const core::ffi::c_void,
    f8_data: *mut core::ffi::c_void,
    f8_scale: *mut core::ffi::c_void,
    n_blocks: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// bf16-input swiglu+e4m3 quant (see `KernelTableV1::quantize_e4m3_swiglu_b16`).
pub type QuantE4m3SwigluB16Fn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// e4m3 decode-band ks GEMM (see `KernelTableV1::f8d_gemm_mma_ks`).
pub type F8dGemmMmaKsFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused-landing row slice (see `KernelTableV1::row_slice`).
pub type RowSliceFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    src_stride: u32,
    col_off: u32,
    width: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused-plane SwiGLU (see `KernelTableV1::swiglu_fused`).
pub type SwigluFusedFn = unsafe extern "C" fn(
    fused: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    ff: u32,
    n_rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// dec3 gate_up (see `KernelTableV1::q8_0_moe_gu_dec3_geglu`).
pub type Q8MoeGuDec3Fn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    bexp: *const core::ffi::c_void,
    srow: *const core::ffi::c_void,
    sslot: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    max_blocks: u32,
    pairs: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// dec3 down (see `KernelTableV1::q8_0_moe_dn_dec3`).
pub type Q8MoeDnDec3Fn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    bexp: *const core::ffi::c_void,
    srow: *const core::ffi::c_void,
    sslot: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    pairs: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// dec3 combine (see `KernelTableV1::moe_combine_dec3`).
pub type MoeCombineDec3Fn = unsafe extern "C" fn(
    part: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    n_active: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Q8_0 -> per-row e4m3 requant (see `KernelTableV1::q8_0_to_f8row`).
pub type Q8ToF8RowFn = unsafe extern "C" fn(
    q8_data: *const core::ffi::c_void,
    q8_scale: *const core::ffi::c_void,
    f8_data: *mut core::ffi::c_void,
    row_scale: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// per-row e4m3 activation quant (see `KernelTableV1::quantize_e4m3_row`).
pub type QuantizeE4m3RowFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    row_scale: *mut core::ffi::c_void,
    n_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// fold-free per-row e4m3 GEMM (see `KernelTableV1::f8row_gemm`).
pub type F8RowGemmFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    w_rowscale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    x_rowscale: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// e4m3 GEMV (see `KernelTableV1::f8_gemv`).
pub type F8GemvFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// e4m3 batched GEMV (see `KernelTableV1::f8_gemv_batch`).
pub type F8GemvBatchFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// f8 K-split block-scale MMA GEMM (see `KernelTableV1::f8_gemm_mma_ks`).
pub type F8GemmMmaKsFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// kv_dtype-aware gemma qkv epilogue (see `KernelTableV1::gemma_qkv_nra2`).
pub type GemmaQkvNra2Fn = unsafe extern "C" fn(
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    wq_norm: *const core::ffi::c_void,
    wk_norm: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    kc: *mut core::ffi::c_void,
    vc: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    factors: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    bps: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    max_ctx: u32,
    batch: u32,
    eps: f32,
    theta_scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Wide-batch spec-verify attention (see `KernelTableV1::attn_spec_batch_paged`).
pub type AttnSpecBatchPagedFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    out_o: *mut core::ffi::c_void,
    out_ml: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    swa_window: u32,
    n_splits: u32,
    rows: u32,
    k1: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// GEGLU-fused mmq quantize (see `KernelTableV1::quantize_q8_mmq_geglu`).
pub type QuantizeQ8MmqGegluFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    yq: *mut core::ffi::c_void,
    in_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Fused post-norm + residual + scale (see `KernelTableV1::rmsnorm_add_scale`).
pub type RmsnormAddScaleFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    n: u32,
    eps: f32,
    s: f32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Fused residual+scale (see `KernelTableV1::add_scale`).
pub type AddScaleFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    y: *const core::ffi::c_void,
    s: f32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Paired-layout GEGLU (see `KernelTableV1::geglu_pair`).
pub type GegluPairFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    ff: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Gemma4 fused QKV epilogue (see `KernelTableV1::gemma_qkv_nra`).
#[allow(clippy::too_many_arguments)]
pub type GemmaQkvNraFn = unsafe extern "C" fn(
    qp: *mut core::ffi::c_void,
    kp: *mut core::ffi::c_void,
    vp: *mut core::ffi::c_void,
    wq_norm: *const core::ffi::c_void,
    wk_norm: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    kc: *mut core::ffi::c_void,
    vc: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    factors: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    bps: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    max_ctx: u32,
    batch: u32,
    eps: f32,
    theta_scale: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Q8_0 embedding gather over the repacked streams (see
/// `KernelTableV1::embed_gather_q8r`). `(data, scales, tokens, out, embd,
/// n_tokens, scale, stream)`
#[allow(clippy::too_many_arguments)]
pub type EmbedGatherQ8rFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scales: *const core::ffi::c_void,
    tokens: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    embd: u32,
    n_tokens: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Q8_0 embedding gather (see `KernelTableV1::embed_gather_q8`).
pub type EmbedGatherQ8Fn = unsafe extern "C" fn(
    table: *const core::ffi::c_void,
    tokens: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    embd: u32,
    n_tokens: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Elementwise softcap (see `KernelTableV1::softcap`).
pub type SoftcapFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    n: u32,
    cap: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Vision 2D NEOX rope (see `KernelTableV1::rope2d_neox`).
pub type Rope2dNeoxFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    pos_x: *const core::ffi::c_void,
    pos_y: *const core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// GEGLU elementwise (see `KernelTableV1::geglu`).
pub type GegluFn = unsafe extern "C" fn(
    gate: *mut core::ffi::c_void,
    up: *const core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Factored batched rope (see `KernelTableV1::rope_factors_batch`).
#[allow(clippy::too_many_arguments)]
pub type RopeFactorsBatchFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    factors: *const core::ffi::c_void,
    n_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Tail split-K mmq (see `KernelTableV1::q8_0_gemm_mmq_pipe_sk`).
#[allow(clippy::too_many_arguments)]
pub type Q8GemmMmqPipeSkFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    partials: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    sm_count: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused-QKV norm/rope/scatter (see `KernelTableV1::qkv_norm_rope_append`).
#[allow(clippy::too_many_arguments)]
pub type QkvNormRopeAppendFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    wq_norm: *const core::ffi::c_void,
    wk_norm: *const core::ffi::c_void,
    qn_out: *mut core::ffi::c_void,
    kcache: *mut core::ffi::c_void,
    vcache: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    eps: f32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused q-side RMSNorm + rope (see `KernelTableV1::q_norm_rope`).
#[allow(clippy::too_many_arguments)]
pub type QNormRopeFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused k-side RMSNorm + rope + cache append (see
/// `KernelTableV1::k_norm_rope_append`).
#[allow(clippy::too_many_arguments)]
pub type KNormRopeAppendFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    cache: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    eps: f32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused SwiGLU + smooth + nvf4 quantize (see
/// `KernelTableV1::quantize_nvf4_swiglu_smooth`).
pub type QuantizeNvf4SwigluSmoothFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    sinv: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    in_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Per-column f32 abs-max (see `KernelTableV1::col_absmax`).
pub type ColAbsmaxFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Per-column Q8_0 weight abs-max (see `KernelTableV1::q8_0_col_absmax`).
pub type Q8ColAbsmaxFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// SmoothQuant-folded nvf4 activation quantize (see
/// `KernelTableV1::quantize_nvf4_smooth`).
pub type QuantizeNvf4SmoothFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    sinv: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    in_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// SmoothQuant-folded nvf4 weight requant (see
/// `KernelTableV1::q8_0_to_nvf4_smooth`).
pub type Q8ToNvf4SmoothFn = unsafe extern "C" fn(
    q8_data: *const core::ffi::c_void,
    q8_scale: *const core::ffi::c_void,
    svec: *const core::ffi::c_void,
    mx_data: *mut core::ffi::c_void,
    mx_scale: *mut core::ffi::c_void,
    n_blocks: u64,
    in_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused gate+up+swiglu->nvf4 (see `KernelTableV1::mxfp4_gemm_bs_gu`).
pub type Mxfp4GemmBsGuFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused SwiGLU + e4m3 quantize (see `KernelTableV1::quantize_e4m3_swiglu`).
pub type QuantizeE4m3SwigluFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Q8_0 -> mxfp4 device weight re-quant (see `KernelTableV1::q8_0_to_mxfp4`).
pub type Q8ToMxfp4Fn = unsafe extern "C" fn(
    q8_data: *const core::ffi::c_void,
    q8_scale: *const core::ffi::c_void,
    mx_data: *mut core::ffi::c_void,
    mx_scale: *mut core::ffi::c_void,
    n_blocks: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Dense block-scale GEMM (see `KernelTableV1::mxfp4_gemm_bs`).
pub type Mxfp4GemmBsFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Multi-slot batched tiled prefill attention (see `KernelTableV1::attn_prefill_batch`).
#[allow(clippy::too_many_arguments)]
pub type AttnPrefillBatchFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    kc: *const core::ffi::c_void,
    vc: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    tile_row0: *const core::ffi::c_void,
    tile_slot: *const core::ffi::c_void,
    n_qtiles: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    kv_dim: u32,
    swa_window: u32,
    n_rows: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused add + RMSNorm (see `KernelTableV1::add_rmsnorm_batch`).
pub type AddRmsnormBatchFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// int8-MMA sorted MoE gate+up (see `KernelTableV1::q8_0_moe_gate_up_mma`).
#[allow(clippy::too_many_arguments)]
pub type Q8MoeGateUpMmaFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    max_blocks: u32,
    bm: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// int8-MMA sorted MoE single-plane relu^2 up (see
/// `KernelTableV1::q8_0_moe_up_relu2_mma`).
pub type Q8MoeUpRelu2MmaFn = unsafe extern "C" fn(
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    max_blocks: u32,
    bm: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// int8-MMA sorted MoE down (see `KernelTableV1::q8_0_moe_down_mma`).
#[allow(clippy::too_many_arguments)]
pub type Q8MoeDownMmaFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    bm: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// P1 dn64 down twin: `Q8MoeDownMmaFn` + trailing `pbf16` flag.
#[allow(clippy::too_many_arguments)]
pub type Q8MoeDownMmaFs64Fn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    bm: u32,
    pbf16: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// v3t TMA gate_up (slot 502): `Q8MoeGateUpMmaFn` shape + n_expert.
#[allow(clippy::too_many_arguments)]
pub type Q8MoeGateUpMma2tFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_expert: u32,
    max_blocks: u32,
    bm: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// v3t TMA down (slot 503): `Q8MoeDownMmaFn` shape + n_expert.
#[allow(clippy::too_many_arguments)]
pub type Q8MoeDownMma2tFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_expert: u32,
    n_active: u32,
    max_blocks: u32,
    bm: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// dual-output align (slot 505).
#[allow(clippy::too_many_arguments)]
pub type MoeAlignDualFn = unsafe extern "C" fn(
    idx: *const core::ffi::c_void,
    sr32: *mut core::ffi::c_void,
    ss32: *mut core::ffi::c_void,
    be32: *mut core::ffi::c_void,
    sr16: *mut core::ffi::c_void,
    ss16: *mut core::ffi::c_void,
    be16: *mut core::ffi::c_void,
    pmap: *mut core::ffi::c_void,
    rows: u32,
    n_active: u32,
    n_expert: u32,
    mb32: u32,
    mb16: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// qwen4_exp grouped RMSNorm with the Gemma (1+w) affine (slot 506).
/// `(x, w, out, rows, groups, gd, eps, stream)` - w spans `groups*gd`.
#[allow(clippy::too_many_arguments)]
pub type Q4xGroupNorm1pFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    out16: *mut core::ffi::c_void,
    rows: u32,
    groups: u32,
    gd: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// hyper-connection mix reduce (slot 507): `(xn, gate, out, rows, hc, hidden, stream)`.
pub type Q4xHcMixFn = unsafe extern "C" fn(
    xn: *const core::ffi::c_void,
    gate: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    out16: *mut core::ffi::c_void,
    rows: u32,
    hc: u32,
    hidden: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// hyper-connection combine (slot 508): `(h, block_out, inj, rows, hc, hidden, stream)`.
pub type Q4xHcCombineFn = unsafe extern "C" fn(
    h: *mut core::ffi::c_void,
    block_out: *const core::ffi::c_void,
    inj: *const core::ffi::c_void,
    rows: u32,
    hc: u32,
    hidden: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// in-place `silu(m * inv)` (slot 509).
pub type Q4xScaleSiluFn = unsafe extern "C" fn(
    m: *mut core::ffi::c_void,
    n: u32,
    inv: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// PLE per-stream gate (slot 510): `(kn, qn, value, gv, rows, hc, hidden, stream)`,
/// kn/qn already group-normalized.
#[allow(clippy::too_many_arguments)]
pub type Q4xPleGateFn = unsafe extern "C" fn(
    kn: *const core::ffi::c_void,
    qn: *const core::ffi::c_void,
    value: *const core::ffi::c_void,
    gv: *mut core::ffi::c_void,
    rows: u32,
    hc: u32,
    hidden: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// dilated causal conv1d + silu (slot 511): `(src, w, out, n_tokens, dim, k, dil, stream)`.
/// `src` and `out` must be distinct buffers.
#[allow(clippy::too_many_arguments)]
pub type Q4xConvDilFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n_tokens: u32,
    dim: u32,
    k: u32,
    dil: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// one-token dilated conv off a carried window (slot 512):
/// `(x, win, w, out, dim, k, dil, stream)`; `win` is `[(k-1)*dil, dim]` oldest-first.
#[allow(clippy::too_many_arguments)]
pub type Q4xConvDilStepFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    win: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    dim: u32,
    k: u32,
    dil: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// GDN gated norm, plain w + sigmoid gate (slot 513):
/// `(x, z, w, out, n_rows, d, eps, stream)`.
#[allow(clippy::too_many_arguments)]
pub type Q4xGdnGatedNormFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    z: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    out16: *mut core::ffi::c_void,
    n_rows: u32,
    d: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// GDN conv split + repeat-interleave widening (slot 514):
/// `(conv, q, k, v, rows, k_heads, v_heads, k_dim, v_dim, stream)`.
#[allow(clippy::too_many_arguments)]
pub type Q4xGdnSplitWidenFn = unsafe extern "C" fn(
    conv: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    k: *mut core::ffi::c_void,
    v: *mut core::ffi::c_void,
    rows: u32,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// fused hyper-connection combine + grouped (1+w) norm (slot 517):
/// `(h, block_out, inj, norm_w, xn, rows, hc, hidden, eps, stream)`.
#[allow(clippy::too_many_arguments)]
pub type Q4xCombineNormFn = unsafe extern "C" fn(
    h: *mut core::ffi::c_void,
    block_out: *const core::ffi::c_void,
    inj: *const core::ffi::c_void,
    norm_w: *const core::ffi::c_void,
    xn: *mut core::ffi::c_void,
    rows: u32,
    hc: u32,
    hidden: u32,
    eps: f32,
    xn16: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// narrow-K bf16 GEMV (slot 518): `y[o] = dot(w[o,:], x) + bias[o]`, f32
/// accumulation, one warp per output row. Identical contract to
/// `Bf16GemvF32Fn`; differs only in the block decomposition and therefore in
/// reduction ORDER, which is why it is a separate slot.
pub type Bf16GemvNkF32Fn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// batch-1 split-K f32 matvec (slot 519):
/// `(w, x, out, partials, counters, in_dim, out_dim, split, stream)`.
/// `partials` is `out_dim * split` f32 and `counters` is `out_dim` u32, both
/// CALLER-OWNED and address-stable; the kernel leaves `counters` zeroed so a
/// captured graph replays cleanly.
pub type MatvecF32SkFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    partials: *mut core::ffi::c_void,
    counters: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    split: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// bf16 GEMV + fused silu epilogue (slot 520):
/// `(w, bias, x, y, in_dim, out_dim, silu_rows, inv, stream)` -
/// `y[o] = dot(w[o,:], x) + bias[o]`, then `silu(y[o] * inv)` for
/// `o < silu_rows`. Bit-identical to the GEMV followed by a separate
/// scale+silu pass.
pub type Bf16GemvSiluF32Fn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    y16: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    silu_rows: u32,
    inv: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// multi-row narrow-K GEMV (slot 522):
/// `(w, bias, x, y, in_dim, out_dim, batch, stream)` - `x` is `[batch, in_dim]`
/// and `y` is `[batch, out_dim]`, row-major, like every other batched entry.
pub type Bf16GemvNkMrF32Fn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// per-slot dilated conv window step (slot 521):
/// `(x, win, w, out, slots, dim, k, dil, rows, stream)`.
pub type Q4xConvDilStepSlotsFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    win: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    slots: *const core::ffi::c_void,
    dim: u32,
    k: u32,
    dil: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// shared-expert scalar-gate fold (slot 515):
/// `(y, x, s, rows, n, stream)` - `y[r,:] += x[r,:] * sigmoid(s[r])`.
pub type Q4xAddGatedRowFn = unsafe extern "C" fn(
    y: *mut core::ffi::c_void,
    x: *const core::ffi::c_void,
    s: *const core::ffi::c_void,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// NVFP4 MoE gate+up GEMV + fused swiglu (slot 516). Operands are the two
/// planes' `(data, scale, scale2)` triples, then
/// `(idx, x, y, in_dim, ff, k, batch, stream)`.
#[allow(clippy::too_many_arguments)]
pub type Q4xMoeGuSwigluFn = unsafe extern "C" fn(
    gdata: *const core::ffi::c_void,
    gscale: *const core::ffi::c_void,
    gscale2: *const core::ffi::c_void,
    udata: *const core::ffi::c_void,
    uscale: *const core::ffi::c_void,
    uscale2: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    k: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A stream's own bf16 K-split plane (see `KernelTableV1::bf16ks_lane`).
pub type Bf16ksLaneFn = unsafe extern "C" fn(stream: *mut core::ffi::c_void, on: i32) -> i32;

/// The verify walk's MoE routing front (see `KernelTableV1::q4x_route_front`).
pub type Q4xRouteFrontFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    w_bf16: i32,
    x: *const core::ffi::c_void,
    logits: *mut core::ffi::c_void,
    bias: *const core::ffi::c_void,
    in_dim: u32,
    n_expert: u32,
    k: u32,
    batch: u32,
    out_idx: *mut core::ffi::c_void,
    out_w: *mut core::ffi::c_void,
    cols: *mut core::ffi::c_void,
    tickets: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A prompt's run through the linear attention, sixteen tokens at a time (see
/// [`KernelTableV1::q4x_gdn_seg_blk`]).
pub type Q4xGdnSegBlkFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    conv_w: *const core::ffi::c_void,
    win: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    z: *const core::ffi::c_void,
    norm_w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    eps: f32,
    row0: u32,
    lead: u32,
    n_tokens: u32,
    taps: u32,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    tiled: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// ...its rows in s8 (see [`KernelTableV1::q4x_gdn_seg_blk_s8`]).
pub type Q4xGdnSegBlkS8Fn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    conv_w: *const core::ffi::c_void,
    win: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    z: *const core::ffi::c_void,
    norm_w: *const core::ffi::c_void,
    x8: *mut core::ffi::c_void,
    xe: *mut core::ffi::c_void,
    xn: u32,
    top: i32,
    eps: f32,
    row0: u32,
    lead: u32,
    n_tokens: u32,
    taps: u32,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    tiled: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A prompt walk's hyper-connection chain in one launch (see
/// `KernelTableV1::f16_hc_chain`).
pub type F16HcChainFn = unsafe extern "C" fn(
    h16: *mut core::ffi::c_void,
    out: *const core::ffi::c_void,
    out16: u32,
    inj: *const core::ffi::c_void,
    norm_w: *const core::ffi::c_void,
    down: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    nscale: *mut core::ffi::c_void,
    part: *mut core::ffi::c_void,
    m16: *mut core::ffi::c_void,
    inj_out: *mut core::ffi::c_void,
    bi: *mut core::ffi::c_void,
    bi16: *mut core::ffi::c_void,
    q4: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    gs: f32,
    ctl: *mut core::ffi::c_void,
    eps: f32,
    rows: u32,
    hc: u32,
    hidden: u32,
    lr: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// ...its mixed rows in s8 (see `KernelTableV1::f16_hc_chain_s8`).
pub type F16HcChainS8Fn = unsafe extern "C" fn(
    h16: *mut core::ffi::c_void,
    out: *const core::ffi::c_void,
    out16: u32,
    inj: *const core::ffi::c_void,
    norm_w: *const core::ffi::c_void,
    down: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    nscale: *mut core::ffi::c_void,
    part: *mut core::ffi::c_void,
    m16: *mut core::ffi::c_void,
    inj_out: *mut core::ffi::c_void,
    bi: *mut core::ffi::c_void,
    bi16: *mut core::ffi::c_void,
    q4: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    gs: f32,
    x8: *mut core::ffi::c_void,
    xe: *mut core::ffi::c_void,
    ctl: *mut core::ffi::c_void,
    eps: f32,
    rows: u32,
    hc: u32,
    hidden: u32,
    lr: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A mix's planes for the decode walk's chain (see
/// `KernelTableV1::nvf4_hc_chain_pack`).
pub type Nvf4HcChainPackFn = unsafe extern "C" fn(
    down: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    inject: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    norm_w: *const core::ffi::c_void,
    plane: *mut core::ffi::c_void,
    hc: u32,
    hidden: u32,
    lr: u32,
    bits: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A decode walk's hyper-connection mix in one launch (see
/// `KernelTableV1::nvf4_hc_chain`).
pub type Nvf4HcChainFn = unsafe extern "C" fn(
    h: *mut core::ffi::c_void,
    out: *const core::ffi::c_void,
    more: *const core::ffi::c_void,
    open: *const core::ffi::c_void,
    open_stride: u32,
    inj: *const core::ffi::c_void,
    plane: *const core::ffi::c_void,
    scale_down: f32,
    scale_up: f32,
    ws: *mut core::ffi::c_void,
    turn: u32,
    inj_out: *mut core::ffi::c_void,
    bi: *mut core::ffi::c_void,
    eps: f32,
    rows: u32,
    hc: u32,
    hidden: u32,
    lr: u32,
    bits: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Up to three dense planes over the same rows, streamed (see
/// `KernelTableV1::nvf4_gemm_stream`).
pub type Nvf4GemmStreamFn = unsafe extern "C" fn(
    data0: *const core::ffi::c_void,
    scale0: *const core::ffi::c_void,
    global0: f32,
    y0: *mut core::ffi::c_void,
    rows0: u32,
    data1: *const core::ffi::c_void,
    scale1: *const core::ffi::c_void,
    global1: f32,
    y1: *mut core::ffi::c_void,
    rows1: u32,
    data2: *const core::ffi::c_void,
    scale2: *const core::ffi::c_void,
    global2: f32,
    y2: *mut core::ffi::c_void,
    rows2: u32,
    x: *const core::ffi::c_void,
    in_dim: u32,
    batch: u32,
    bits: u32,
    room: *mut core::ffi::c_void,
    turn: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A decode walk's linear attention in one launch (see
/// `KernelTableV1::gdn_band`).
pub type GdnBandFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    qkv: *const core::ffi::c_void,
    z: *const core::ffi::c_void,
    ab: *const core::ffi::c_void,
    ssm_a: *const core::ffi::c_void,
    dt: *const core::ffi::c_void,
    conv: *const core::ffi::c_void,
    norm_w: *const core::ffi::c_void,
    state: *const core::ffi::c_void,
    win: *const core::ffi::c_void,
    band: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    runs: *const core::ffi::c_void,
    n_runs: u32,
    eps: f32,
    hidden: u32,
    k_heads: u32,
    v_heads: u32,
    tiled: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// What a band's slots stand for (see `KernelTableV1::gdn_band_leave`).
pub type GdnBandLeaveFn = unsafe extern "C" fn(
    win: *const core::ffi::c_void,
    band: *const core::ffi::c_void,
    runs: *const core::ffi::c_void,
    n_runs: u32,
    to_state: *mut core::ffi::c_void,
    to_win: *mut core::ffi::c_void,
    k_heads: u32,
    v_heads: u32,
    tiled: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A decode walk's routed FP8 experts in one launch (see
/// `KernelTableV1::f8g_moe_band`).
pub type F8gMoeBandFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    down: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    rows: u32,
    act: *mut core::ffi::c_void,
    part: *mut core::ffi::c_void,
    room: *mut core::ffi::c_void,
    turn: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// What a decode walk's rows leave in an attention layer's caches (see
/// `KernelTableV1::q4x_qsa_append`).
pub type Q4xQsaAppendFn = unsafe extern "C" fn(
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    iqk: *const core::ffi::c_void,
    k_norm: *const core::ffi::c_void,
    iq_norm: *const core::ffi::c_void,
    ik_norm: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    mpos: *const core::ffi::c_void,
    bpos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    pool_k: *mut core::ffi::c_void,
    pool_v: *mut core::ffi::c_void,
    keys: *mut core::ffi::c_void,
    ring: *mut core::ffi::c_void,
    ring_len: u32,
    idx_q: *mut core::ffi::c_void,
    rows: u32,
    run: u32,
    nkv: u32,
    hd: u32,
    idx_heads: u32,
    idx_hd: u32,
    block: u32,
    n_rot: u32,
    theta_scale: f32,
    s0: u32,
    s1: u32,
    s2: u32,
    eps: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// The attention of a decode walk's rows over their picks (see
/// `KernelTableV1::q4x_qsa_row`).
pub type Q4xQsaRowFn = unsafe extern "C" fn(
    qg: *const core::ffi::c_void,
    q_norm: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    mpos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    sel: *const core::ffi::c_void,
    cnt: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    room: *mut core::ffi::c_void,
    rows: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
    k: u32,
    n_rot: u32,
    theta_scale: f32,
    s0: u32,
    s1: u32,
    s2: u32,
    eps: f32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// The best tokens of rows through an output head's copy in two bits (see
/// `KernelTableV1::head_pick`).
pub type HeadPickFn = unsafe extern "C" fn(
    image: *const core::ffi::c_void,
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    scale2: f32,
    bits: u32,
    x: *const core::ffi::c_void,
    in_dim: u32,
    vocab: u32,
    rows: u32,
    margin: *const u8,
    out: *mut core::ffi::c_void,
    room: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A prompt walk's sparse attention by groups (see
/// `KernelTableV1::q4x_qsa_walk`).
pub type Q4xQsaWalkFn = unsafe extern "C" fn(
    grp: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    mpos: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    sel: *const core::ffi::c_void,
    cnt: *const core::ffi::c_void,
    qg: *const core::ffi::c_void,
    q_norm: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    room: *mut core::ffi::c_void,
    groups: u32,
    rows: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
    n_rot: u32,
    k: u32,
    theta_scale: f32,
    s0: u32,
    s1: u32,
    s2: u32,
    eps: f32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Up to three dense planes of a prompt walk in eight bits (see
/// `KernelTableV1::pf_tile`).
pub type PfTileFn = unsafe extern "C" fn(
    w0: *const core::ffi::c_void,
    ws0: *const core::ffi::c_void,
    y0: *mut core::ffi::c_void,
    out0: u32,
    w1: *const core::ffi::c_void,
    ws1: *const core::ffi::c_void,
    y1: *mut core::ffi::c_void,
    out1: u32,
    w2: *const core::ffi::c_void,
    ws2: *const core::ffi::c_void,
    y2: *mut core::ffi::c_void,
    out2: u32,
    x: *const core::ffi::c_void,
    xe: *const core::ffi::c_void,
    in_dim: u32,
    rows: u32,
    h16: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// The routed experts of a prompt walk and the layer's tail (see
/// `KernelTableV1::nvf4_moe_walk`).
pub type Nvf4MoeWalkFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_scale2: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_scale2: *const core::ffi::c_void,
    gs_mid: *const core::ffi::c_void,
    down: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_scale2: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    shared: *const core::ffi::c_void,
    gates: *const core::ffi::c_void,
    srs: u32,
    out: *mut core::ffi::c_void,
    room: *mut core::ffi::c_void,
    embd: u32,
    ff: u32,
    np: u32,
    rows: u32,
    nb: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A decode walk's routed experts in one launch (see
/// `KernelTableV1::nvf4_moe_band`).
pub type Nvf4MoeBandFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_scale2: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_scale2: *const core::ffi::c_void,
    down: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_scale2: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    rows: u32,
    act: *mut core::ffi::c_void,
    part: *mut core::ffi::c_void,
    room: *mut core::ffi::c_void,
    turn: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// The expert-grouped gate|up (see `KernelTableV1::q4x_moe_gu_swiglu_grp`):
/// [`Q4xMoeGuSwigluFn`]'s arguments and a `cols` scratch plane after `y`.
pub type Q4xMoeGuSwigluGrpFn = unsafe extern "C" fn(
    gdata: *const core::ffi::c_void,
    gscale: *const core::ffi::c_void,
    gscale2: *const core::ffi::c_void,
    udata: *const core::ffi::c_void,
    uscale: *const core::ffi::c_void,
    uscale2: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    cols: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    k: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// g2 token-major gate_up (slot 504): bm16 CSR + sorted_slot + pair map.
#[allow(clippy::too_many_arguments)]
pub type Q8MoeGateUpG2Fn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    pmap: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_expert: u32,
    n_active: u32,
    max_blocks: u32,
    bm: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sorted Q8_0 MoE gate+up (see `KernelTableV1::q8_0_moe_gate_up_sorted`).
#[allow(clippy::too_many_arguments)]
pub type Q8MoeGateUpSortedFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fused: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    max_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sorted Q8_0 MoE down (see `KernelTableV1::q8_0_moe_down_sorted`).
#[allow(clippy::too_many_arguments)]
pub type Q8MoeDownSortedFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Q8_0 routed-expert gate+up (see `KernelTableV1::q8_0_moe_gate_up_dp4a`).
#[allow(clippy::too_many_arguments)]
pub type Q8MoeGateUpDp4aFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Q8_0 routed-expert down (see `KernelTableV1::q8_0_moe_down_dp4a`).
#[allow(clippy::too_many_arguments)]
pub type Q8MoeDownDp4aFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Q8_0 -> e4m3 K-padded planes (see `KernelTableV1::q8_0_to_f8w_pad`).
pub type Q8ToF8wPadFn = unsafe extern "C" fn(
    q8_data: *const core::ffi::c_void,
    q8_scale: *const core::ffi::c_void,
    f8_data: *mut core::ffi::c_void,
    f8_scale: *mut core::ffi::c_void,
    rows: u64,
    bpr: u32,
    bpr_pad: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Sorted e4m3 activation gather (see `KernelTableV1::moe_gather_e4m3`).
pub type MoeGatherE4m3Fn = unsafe extern "C" fn(
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    srow: *const core::ffi::c_void,
    xg: *mut core::ffi::c_void,
    sg: *mut core::ffi::c_void,
    in_dim: u32,
    srows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Padded-stride fused GEGLU quantize (see `KernelTableV1::quantize_e4m3_geglu2_pad`).
pub type QuantizeE4m3Geglu2PadFn = unsafe extern "C" fn(
    gu: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n_ff: u32,
    n_ff_pad: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// PAD-block-aware GEGLU quantize (see `KernelTableV1::quantize_e4m3_geglu2_pad_b`).
#[allow(clippy::too_many_arguments)]
pub type QuantizeE4m3Geglu2PadBFn = unsafe extern "C" fn(
    gu: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    bexp: *const core::ffi::c_void,
    n_ff: u32,
    n_ff_pad: u32,
    bm: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Uniq-experts histogram accumulate (see `KernelTableV1::moe_uniq_hist`).
pub type MoeUniqHistFn = unsafe extern "C" fn(
    idx: *const core::ffi::c_void,
    pairs: u32,
    n_expert: u32,
    out_accum: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Grouped tc5 e4m3 MoE gate_up (see `KernelTableV1::f8bs_moe_gemm_gu`).
#[allow(clippy::too_many_arguments)]
pub type F8bsMoeGemmGuFn = unsafe extern "C" fn(
    wdata: *const core::ffi::c_void,
    wsc: *const core::ffi::c_void,
    xg: *const core::ffi::c_void,
    sg: *const core::ffi::c_void,
    bexp: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    rows_per_e: u32,
    n_expert: u32,
    srows_pad: u32,
    max_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Grouped tc5 e4m3 MoE down (see `KernelTableV1::f8bs_moe_gemm_dn`).
#[allow(clippy::too_many_arguments)]
pub type F8bsMoeGemmDnFn = unsafe extern "C" fn(
    wdata: *const core::ffi::c_void,
    wsc: *const core::ffi::c_void,
    xg: *const core::ffi::c_void,
    sg: *const core::ffi::c_void,
    bexp: *const core::ffi::c_void,
    srow: *const core::ffi::c_void,
    sslot: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    in_dim: u32,
    rows_per_e: u32,
    n_expert: u32,
    srows_pad: u32,
    max_blocks: u32,
    n_active: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Dual-weight MoE head norm + q8 quant (see `KernelTableV1::moe_head`).
pub type MoeHeadFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    gamma: *const core::ffi::c_void,
    pre2: *const core::ffi::c_void,
    rn: *mut core::ffi::c_void,
    pn: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// topk + per-expert scale fold (see `KernelTableV1::moe_topk_scaled`).
pub type MoeTopkScaledFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    n_expert: u32,
    k: u32,
    out_idx: *mut core::ffi::c_void,
    out_w: *mut core::ffi::c_void,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// MoE combine trailer fusion (see `KernelTableV1::moe_tail`).
pub type MoeTailFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    dn: *const core::ffi::c_void,
    pn1: *const core::ffi::c_void,
    pn2: *const core::ffi::c_void,
    postw: *const core::ffi::c_void,
    n: u32,
    eps: f32,
    os: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Per-expert scalar fold into top-k weights (see `KernelTableV1::moe_scale_w`).
pub type MoeScaleWFn = unsafe extern "C" fn(
    w: *mut core::ffi::c_void,
    idx: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Shared-expert sigmoid gate fold (see `KernelTableV1::shexp_gate_add`).
pub type ShexpGateAddFn = unsafe extern "C" fn(
    dst: *mut core::ffi::c_void,
    src: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    n_out: u32,
    n_in: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// K-split mma GEMM (see `KernelTableV1::q8_0_gemm_mma_ks`).
#[allow(clippy::too_many_arguments)]
pub type Q8GemmMmaKsFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Bias-folding K-split mma GEMM (see `KernelTableV1::q8_0_gemm_mma_ks_b`).
pub type Q8GemmMmaKsBFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Bias-folding small-batch dp4a GEMM (see `KernelTableV1::q8_0_gemm_mt_dp4a_b`).
pub type Q8GemmMtDp4aBFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Bias-folding stream-k mmq GEMM (see `KernelTableV1::q8_0_gemm_mmq_b`).
pub type Q8GemmMmqBFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    fixup: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// f32 -> e4m3 + ue8m0 quantize (see `KernelTableV1::quantize_e4m3`).
pub type QuantizeE4m3Fn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Block-scale sorted-MoE gate+up (see `KernelTableV1::mxfp4_moe_gate_up_bs`).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpBsFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    ys: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    max_blocks: u32,
    rows: u32,
    alpha: f32,
    limit: f32,
    // SwiGLU up-term: 1.0 = gpt-oss (u+1); 0.0 = qwen plain silu(g)*u.
    up_add: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Block-scale sorted-MoE down (see `KernelTableV1::mxfp4_moe_down_bs`).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeDownBsFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused qkv rope/append (see `KernelTableV1::qkv_rope_append_batch`).
pub type QkvRopeAppendBatchFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    k_cache: *mut core::ffi::c_void,
    v_cache: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Paged twin of `QkvRopeAppendBatchFn` (gpt-oss G1): block-table K/V append.
/// `max_ctx` dropped; `block_tables` + `blocks_per_slot` appended before
/// `kv_dtype`. See `KernelTableV1::qkv_rope_append_batch_paged`.
#[allow(clippy::too_many_arguments)]
pub type QkvRopeAppendBatchPagedFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    k_cache: *mut core::ffi::c_void,
    v_cache: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// bm-parameterized moe_align (see `KernelTableV1::moe_align_bm`).
pub type MoeAlignBmFn = unsafe extern "C" fn(
    idx: *const core::ffi::c_void,
    sorted_row: *mut core::ffi::c_void,
    sorted_slot: *mut core::ffi::c_void,
    block_expert: *mut core::ffi::c_void,
    rows: u32,
    n_active: u32,
    n_expert: u32,
    bm: u32,
    max_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// down_bs with fused residual fold (see `KernelTableV1::mxfp4_moe_down_bs_res`).
pub type Mxfp4MoeDownBsResFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    cnt: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Bias-carrying repacked dp4a GEMV (see `KernelTableV1::q8_0_gemv_dp4a_nc_b`).
#[allow(clippy::too_many_arguments)]
pub type Q8_0GemvDp4aNcBFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    ncols: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// f32 batched matvec (see `KernelTableV1::matvec_f32_batch`).
pub type MatvecF32BatchFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// K-split decode router matvec (slot 486).
pub type MatvecF32KsFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    scratch: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Two-projection fused GEMM with a segmented store (slot 529).
pub type Bf16Seg2GemmMmaFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Load-time permute of the hc up plane (slot 530).
pub type Bf16HcmixPermuteFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Co-residency gate for the f16 tensor-core lane (535). `0` declares that
/// another kernel may be resident, which clamps the tc5g/tc5gp K-split to 1
/// and makes its cross-CTA spin unreachable; `1` restores the free election.
pub type F16KsplitSetFn = unsafe extern "C" fn(i32) -> i32;

/// Batched-runs gated-delta recurrence (534): `(q, k, v, g, beta, state, out,
/// run_off, run_len, run_slot, n_runs, n_heads, head_dim, stream)`. grid is
/// (n_heads, n_runs); run `r` walks rows `run_off[r] .. +run_len[r]` against
/// slot `run_slot[r]`'s state.
pub type GatedDeltaRecurrentRunsFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Per-slot dilated conv step over a POSITION-indexed ring window (533):
/// `(x, win, w, out, slots, pos, dim, k, dil, rows, stream)`. The window
/// advance is fused in - the row for position `q` lives at ring row
/// `q % ((k-1)*dil)`, so nothing host-side enters the launch and one capture
/// serves every slot set.
pub type Q4xConvDilStepRingFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// PLE n-gram row gather off the device-resident fp8 table (532):
/// `(table, ids[rows*heads], out[rows*heads*width], scale, rows, heads,
/// width, stream)`. `ids` carries GLOBAL row ids - the per-head table offset
/// is folded in by the host hash, which touches no table memory.
pub type Q4xPleGatherFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    f32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// Up-GEMM with the hyper-connection mix tail fused into its epilogue (531).
pub type Bf16HcmixGemmFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *const core::ffi::c_void,
    *mut core::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    *mut core::ffi::c_void,
) -> i32;

/// head+router+topk fusion (slot 487).
#[allow(clippy::too_many_arguments)]
pub type MoeRouterStageFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    logits: *mut core::ffi::c_void,
    dscale: *const core::ffi::c_void,
    out_idx: *mut core::ffi::c_void,
    out_w: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

pub type MoeHeadRouterFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    gamma: *const core::ffi::c_void,
    pre2: *const core::ffi::c_void,
    rw: *const core::ffi::c_void,
    dscale: *const core::ffi::c_void,
    pn: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    out_idx: *mut core::ffi::c_void,
    out_w: *mut core::ffi::c_void,
    n: u32,
    n_expert: u32,
    k: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Pair map for the prefill dn hybrid (slot 489).
pub type MoePairMapFn = unsafe extern "C" fn(
    srow32: *const core::ffi::c_void,
    sslot32: *const core::ffi::c_void,
    map: *mut core::ffi::c_void,
    n_active: u32,
    srp32: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// q8 GEGLU remap quantize (slot 490).
#[allow(clippy::too_many_arguments)]
pub type QuantQ8GegluRemapFn = unsafe extern "C" fn(
    gu: *const core::ffi::c_void,
    srow128: *const core::ffi::c_void,
    sslot128: *const core::ffi::c_void,
    map: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    n_ff: u32,
    n_active: u32,
    srp128: u32,
    act: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// tail+combine fold (slot 491).
#[allow(clippy::too_many_arguments)]
pub type MoeTailCombineFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    part: *const core::ffi::c_void,
    pn1: *const core::ffi::c_void,
    pn2: *const core::ffi::c_void,
    postw: *const core::ffi::c_void,
    n: u32,
    n_active: u32,
    eps: f32,
    os: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Batched fused dp4a MoE gate+up+swiglu (see
/// `KernelTableV1::mxfp4_moe_gate_up_dp4a_b`).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpDp4aBatchFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    n_active: u32,
    batch: u32,
    alpha: f32,
    limit: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched fused dp4a MoE down (see `KernelTableV1::mxfp4_moe_down_dp4a_b`).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeDownDp4aBatchFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fused_q: *const core::ffi::c_void,
    fused_s: *const core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Deterministic MoE partials fold (see `KernelTableV1::moe_slot_combine`).
pub type MoeSlotCombineFn = unsafe extern "C" fn(
    part: *const core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    embd: u32,
    n_active: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched device-to-device copy (see `KernelTableV1::batched_copy`).
pub type BatchedCopyFn = unsafe extern "C" fn(
    descs: *const core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// int8 MoE gate+up mmq GEMM (see `KernelTableV1::mxfp4_moe_gate_up_mmq`).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeGateUpMmqFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    gate_bias: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    up_bias: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    fq: *mut core::ffi::c_void,
    fs: *mut core::ffi::c_void,
    in_dim: u32,
    ff: u32,
    max_blocks: u32,
    alpha: f32,
    limit: f32,
    // SwiGLU up-term offset: 1.0 = gpt-oss `silu(alpha*g)*(clamp(u)+up_add)`;
    // 0.0 = qwen plain `silu(g)*u`. See b2-fp4-grouped-moe-scope.
    up_add: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// int8 MoE down mmq GEMM (see `KernelTableV1::mxfp4_moe_down_mmq`).
#[allow(clippy::too_many_arguments)]
pub type Mxfp4MoeDownMmqFn = unsafe extern "C" fn(
    down_data: *const core::ffi::c_void,
    down_scale: *const core::ffi::c_void,
    down_bias: *const core::ffi::c_void,
    sorted_row: *const core::ffi::c_void,
    sorted_slot: *const core::ffi::c_void,
    block_expert: *const core::ffi::c_void,
    topk_w: *const core::ffi::c_void,
    fq: *const core::ffi::c_void,
    fs: *const core::ffi::c_void,
    residual: *mut core::ffi::c_void,
    ff: u32,
    embd: u32,
    n_active: u32,
    max_blocks: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Chunked gated delta rule (see `KernelTableV1::gated_delta_chunked`).
#[allow(clippy::too_many_arguments)]
pub type GatedDeltaChunkedFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    state: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    dw: *mut core::ffi::c_void,
    du: *mut core::ffi::c_void,
    aqk: *mut core::ffi::c_void,
    cg: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Device-side position advance (see `KernelTableV1::bump_rows_u32`).
pub type BumpRowsU32Fn = unsafe extern "C" fn(
    pos: *mut core::ffi::c_void,
    mrope: *mut core::ffi::c_void,
    r: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// int8 tensor-core Q8_0 GEMM (see `KernelTableV1::q8_0_gemm_mma`).
#[allow(clippy::too_many_arguments)]
pub type Q8GemmMmaFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// mmq-layout activation quantize (see `KernelTableV1::quantize_q8_mmq`).
pub type QuantizeQ8MmqFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    yq: *mut core::ffi::c_void,
    in_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused add+rmsnorm+quantize (see `KernelTableV1::add_rmsnorm_quant_mmq`).
#[allow(clippy::too_many_arguments)]
pub type AddRmsnormQuantMmqFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    xn: *mut core::ffi::c_void,
    yq: *mut core::ffi::c_void,
    n: u32,
    batch: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Prefill add+rmsnorm+quantize with an e4m3 / nvf4 epilogue (see
/// `KernelTableV1::add_rmsnorm_quant_e4m3_pf`). `proj_b16` != 0 reads the
/// residual as bf16.
#[allow(clippy::too_many_arguments)]
pub type AddRmsnormQuantPfFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    xn: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    scale: *mut core::ffi::c_void,
    n: u32,
    batch: u32,
    eps: f32,
    proj_b16: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused SwiGLU + mmq quantize (see `KernelTableV1::quantize_q8_mmq_swiglu`).
pub type QuantizeQ8MmqSwigluFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    yq: *mut core::ffi::c_void,
    in_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// mmq-class int8 tensor-core GEMM (see `KernelTableV1::q8_0_gemm_mmq`).
#[allow(clippy::too_many_arguments)]
pub type Q8GemmMmqFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    fixup: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// High-occupancy tiled mmq GEMM (see `KernelTableV1::q8_0_gemm_mmq_hi`) - as
/// `Q8GemmMmqFn` without the stream-k `fixup` pointer (tiled only).
pub type Q8GemmMmqHiFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Like `Q8GemmMmqHiFn` but with a folded per-output-row bias - the K-padded
/// cp.async pipe GEMM used for the dense prefill rung (mm_pre b>64).
pub type Q8GemmMmqPipeBFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Row-wise argmax (see `KernelTableV1::argmax_rows`).
pub type ArgmaxRowsFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Row-wise argmax with the runner-up and the confidence readouts (see
/// `KernelTableV1::argmax_top2_rows`).
pub type ArgmaxTop2RowsFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    alt: *mut core::ffi::c_void,
    stats: *mut core::ffi::c_void,
    probe: u32,
    mask: *const core::ffi::c_void,
    n_mask: u32,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Whisper timestamp grammar (see `KernelTableV1::whisper_ts_rules`).
pub type WhisperTsRulesFn = unsafe extern "C" fn(
    logits: *mut core::ffi::c_void,
    state: *const core::ffi::c_void,
    rows: u32,
    vocab: u32,
    eot: u32,
    no_ts: u32,
    ts_begin: u32,
    max_init: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused per-row token sampling (see `KernelTableV1::sample_rows`).
pub type SampleRowsFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    params: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused rmsnorm+q8 quantize (see `KernelTableV1::rmsnorm_quant_q8_batch`).
pub type RmsnormQuantQ8BatchFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused add+rmsnorm+e4m3 quantize (see
/// `KernelTableV1::add_rmsnorm_quant_e4m3_batch`).
#[allow(clippy::too_many_arguments)]
pub type AddRmsnormQuantE4m3BatchFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    s8: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// wqkv GEMM + fused combine/rope/append (see
/// `KernelTableV1::q8_0_gemm_mma_ks_qkv_rope`).
#[allow(clippy::too_many_arguments)]
pub type Q8GemmMmaKsQkvRopeFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    k_cache: *mut core::ffi::c_void,
    v_cache: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    in_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_ctx: u32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Paged twin of `Q8GemmMmaKsQkvRopeFn` (gpt-oss G1): same GEMM, block-table
/// K/V append. `max_ctx` dropped; `block_tables` + `blocks_per_slot` appended
/// before `kv_dtype`. See `KernelTableV1::q8_0_gemm_mma_ks_qkv_rope_paged`.
#[allow(clippy::too_many_arguments)]
pub type Q8GemmMmaKsQkvRopePagedFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    k_cache: *mut core::ffi::c_void,
    v_cache: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    in_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    freq_scale: f32,
    corr_low: f32,
    corr_high: f32,
    ext_factor: f32,
    mscale: f32,
    batch: u32,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Cross-layer combine+norm+quantize fold (see
/// `KernelTableV1::moe_combine_rmsnorm_quant_q8`).
#[allow(clippy::too_many_arguments)]
pub type MoeCombineRmsnormQuantQ8Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    part: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    q: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    n: u32,
    n_active: u32,
    eps: f32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Load-time g||u weight interleave (see `KernelTableV1::mxfp4_gu_interleave`).
pub type Mxfp4GuInterleaveFn = unsafe extern "C" fn(
    gate: *const core::ffi::c_void,
    up: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    n_kb: u32,
    rows: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Pipelined-decode tick advance (see `KernelTableV1::pipe_advance`).
pub type PipeAdvanceFn = unsafe extern "C" fn(
    out: *const core::ffi::c_void,
    tokens: *mut core::ffi::c_void,
    positions: *mut core::ffi::c_void,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Conv-ext staging for batched spec (see `KernelTableV1::conv_ext_build_slots`).
#[allow(clippy::too_many_arguments)]
pub type ConvExtBuildSlotsFn = unsafe extern "C" fn(
    wins: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    mixed: *const core::ffi::c_void,
    ext: *mut core::ffi::c_void,
    batch: u32,
    km1: u32,
    r: u32,
    conv_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Segmented causal conv+SiLU (see `KernelTableV1::conv_chunk_ext`).
#[allow(clippy::too_many_arguments)]
pub type ConvChunkExtFn = unsafe extern "C" fn(
    ext: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    batch: u32,
    km1: u32,
    r: u32,
    conv_dim: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Ragged spec state restore (see `KernelTableV1::state_restore_slots`).
#[allow(clippy::too_many_arguments)]
pub type StateRestoreSlotsFn = unsafe extern "C" fn(
    states: *mut core::ffi::c_void,
    snap: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    committed: *const core::ffi::c_void,
    batch: u32,
    r: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Ragged spec conv-window commit (see `KernelTableV1::conv_commit_slots`).
#[allow(clippy::too_many_arguments)]
pub type ConvCommitSlotsFn = unsafe extern "C" fn(
    ext: *const core::ffi::c_void,
    wins: *mut core::ffi::c_void,
    slots: *const core::ffi::c_void,
    committed: *const core::ffi::c_void,
    batch: u32,
    km1: u32,
    r: u32,
    conv_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Gated delta recurrence v2 (see `KernelTableV1::gated_delta_recurrent_v2`).
#[allow(clippy::too_many_arguments)]
pub type GatedDeltaRecurrentV2Fn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    states: *mut core::ffi::c_void,
    snap: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    batch: u32,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Slot-indexed gated delta recurrence - B sequences each advance their own
/// state by one token (continuous-batching decode). q/k/v [B, n_heads, D],
/// g/beta [B, n_heads], states [n_slots, n_heads, D, D], slots [B].
pub type GatedDeltaRecurrentSlotsFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    g: *const core::ffi::c_void,
    beta: *const core::ffi::c_void,
    slots: *const core::ffi::c_void,
    states: *mut core::ffi::c_void,
    out: *mut core::ffi::c_void,
    batch: u32,
    n_heads: u32,
    head_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Slot-indexed single-token conv+silu: B sequences advance their own persistent
/// window. wins [n_slots, k-1, conv_dim], x_new/out [B, conv_dim], slots [B].
pub type ConvStepSlotsFn = unsafe extern "C" fn(
    wins: *mut core::ffi::c_void,
    x_new: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    slots: *const core::ffi::c_void,
    batch: u32,
    conv_dim: u32,
    k: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Row-wise LayerNorm (mean/var + weight + bias) - the ViT norm.
/// `(x, w, b, out, rows, n, eps, stream)`.
pub type LayernormFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// In-place GELU (tanh approximation, exactly ggml_gelu_f32) over n elements.
pub type GeluFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    n: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Broadcast bias add: `x[row][i] += bias[i]` over rows × n.
pub type BiasAddFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    bias: *const core::ffi::c_void,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Vision M-RoPE (ggml ROPE_TYPE_VISION, indep_sects): full-head pairs
/// (p, p+head_dim/2); pair p < head_dim/4 rotates by pos_y·ts^p, else
/// pos_x·ts^(p-head_dim/4). positions [4, n_tokens] axis-major = [y, x, y, x].
pub type MropeVisionFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused bias + GELU + f16 store over rows × n:
/// `out[r][i] = f16(gelu(x[r][i] + bias[i]))` (tanh or erf form per slot).
pub type GeluBiasF16Fn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused residual + projection bias: `x[r][i] += src[r][i] + bias[i]`.
pub type AddBiasResFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    src: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// [`MropeVisionFn`] with the q/k projection bias folded into the load:
/// `x = rope(x + bias)`, bias broadcast per head-feature (n_heads·head_dim).
pub type MropeVisionBiasFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    bias: *const core::ffi::c_void,
    positions: *const core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_u8_to_h`].
pub type DlU8ToHFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_im2row_h`].
pub type DlIm2rowHFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    ih: u32,
    iw: u32,
    c: u32,
    oh: u32,
    ow: u32,
    kh: u32,
    kw: u32,
    stride: u32,
    pad_t: i32,
    pad_l: i32,
    kpad: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_dwconv_h`].
pub type DlDwconvHFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    ih: u32,
    iw: u32,
    c: u32,
    oh: u32,
    ow: u32,
    k: u32,
    stride: u32,
    act: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_maxpool2_h`].
pub type DlMaxpool2HFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    h: u32,
    w: u32,
    c: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_concat_h`].
pub type DlConcatHFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    rows: u32,
    c: u32,
    ctot: u32,
    off: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_up2_h`].
pub type DlUp2HFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    add: *const core::ffi::c_void,
    h: u32,
    w: u32,
    c: u32,
    mode: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_rowscale_h`].
pub type DlRowscaleHFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    scale: *const core::ffi::c_void,
    rows: u32,
    cols: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_gather_rows`].
pub type DlGatherRowsFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    idx: *const core::ffi::c_void,
    n: u32,
    words: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_mask_ref`].
pub type DlMaskRefFn = unsafe extern "C" fn(
    logits: *const core::ffi::c_void,
    ref_: *mut core::ffi::c_void,
    q: u32,
    h: u32,
    w: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_msda`].
pub type DlMsdaFn = unsafe extern "C" fn(
    value: *const core::ffi::c_void,
    off: *const core::ffi::c_void,
    logit: *const core::ffi::c_void,
    ref_: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    q: u32,
    h0: u32,
    w0: u32,
    h1: u32,
    w1: u32,
    h2: u32,
    w2: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_ref_step`].
pub type DlRefStepFn = unsafe extern "C" fn(
    ref_: *mut core::ffi::c_void,
    delta: *const core::ffi::c_void,
    ref16: *mut core::ffi::c_void,
    q: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_gemm`].
pub type NasrGemmFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    k: u32,
    n: u32,
    m: u32,
    mode: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_sub_stem`].
pub type NasrSubStemFn = unsafe extern "C" fn(
    mel: *const core::ffi::c_void,
    base: i64,
    rows: u32,
    valid: i64,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    first: i64,
    count: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_sub_dw`].
pub type NasrSubDwFn = unsafe extern "C" fn(
    input: *const core::ffi::c_void,
    base: i64,
    rows: u32,
    valid: i64,
    fin: u32,
    w: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    first: i64,
    count: u32,
    relu_in: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_sub_flatten`].
pub type NasrSubFlattenFn = unsafe extern "C" fn(
    input: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_attention`].
pub type NasrAttentionFn = unsafe extern "C" fn(
    qkv: *const core::ffi::c_void,
    segs: *const core::ffi::c_void,
    nseg: u32,
    chunks: u32,
    layer: u32,
    rel: *const core::ffi::c_void,
    bu: *const core::ffi::c_void,
    bv: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_ring_put`].
pub type NasrRingPutFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    ld: u32,
    col0: u32,
    segs: *const core::ffi::c_void,
    nseg: u32,
    layer: u32,
    which0: u32,
    count: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_dwconv`].
pub type NasrDwconvFn = unsafe extern "C" fn(
    g: *const core::ffi::c_void,
    segs: *const core::ffi::c_void,
    nseg: u32,
    rows: u32,
    layer: u32,
    w: *const core::ffi::c_void,
    nw: *const core::ffi::c_void,
    nb: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_greedy`].
pub type NasrGreedyFn = unsafe extern "C" fn(
    w: *const *const core::ffi::c_void,
    proj: *const core::ffi::c_void,
    jobs: *mut core::ffi::c_void,
    count: u32,
    tokens: *mut core::ffi::c_void,
    frames: *mut core::ffi::c_void,
    part: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nasr_prompt_relu`].
pub type NasrPromptReluFn = unsafe extern "C" fn(
    y: *mut core::ffi::c_void,
    n: u32,
    rows: u32,
    segs: *const core::ffi::c_void,
    nseg: u32,
    table: *const core::ffi::c_void,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::g4u_patches`].
pub type G4uPatchesFn = unsafe extern "C" fn(
    rgb: *const core::ffi::c_void,
    w: u32,
    gw: u32,
    n: u32,
    ln_w: *const core::ffi::c_void,
    ln_b: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::g4u_post`].
pub type G4uPostFn = unsafe extern "C" fn(
    h: *mut core::ffi::c_void,
    ln2_w: *const core::ffi::c_void,
    ln2_b: *const core::ffi::c_void,
    pos: *const core::ffi::c_void,
    pos_size: u32,
    gw: u32,
    ln3_w: *const core::ffi::c_void,
    ln3_b: *const core::ffi::c_void,
    n: u32,
    dim: u32,
    eps_ln: f32,
    eps_rms: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::g4u_audio`].
pub type G4uAudioFn = unsafe extern "C" fn(
    samples: *const core::ffi::c_void,
    n_samples: u32,
    n_tok: u32,
    out: *mut core::ffi::c_void,
    eps: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_gemm_tc5w`].
pub type Nvf4GemmTc5wFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale_tiled: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    scale2: f32,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    part: *mut core::ffi::c_void,
    part_floats: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::conv_step_slots_qkvn`].
pub type ConvStepSlotsQkvnFn = unsafe extern "C" fn(
    wins: *mut core::ffi::c_void,
    x_new: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    k_out: *mut core::ffi::c_void,
    v_out: *mut core::ffi::c_void,
    slots: *const core::ffi::c_void,
    batch: u32,
    x_stride: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    s: u32,
    conv_k: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::nvf4_gemm_tc5_swq`].
pub type Nvf4GemmTc5SwqFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale_tiled: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    qs: *mut core::ffi::c_void,
    scale2: f32,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::causal_conv1d_silu_qkv_win_qkc`].
pub type ConvSiluQkvWinQkcFn = unsafe extern "C" fn(
    x: *const core::ffi::c_void,
    w: *const core::ffi::c_void,
    win: *const core::ffi::c_void,
    q_out: *mut core::ffi::c_void,
    k_out: *mut core::ffi::c_void,
    v_out: *mut core::ffi::c_void,
    n_rows: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    s: u32,
    conv_k: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::attn_prefill_tc5_vl`] (slot 322's argument list).
pub type AttnPrefillTc5VlFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    pool_k: *const core::ffi::c_void,
    pool_v: *const core::ffi::c_void,
    sinks: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    positions: *const core::ffi::c_void,
    items: *const core::ffi::c_void,
    n_tiles: u32,
    block_tables: *const core::ffi::c_void,
    blocks_per_slot: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    swa_window: u32,
    scale: f32,
    kv_dtype: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::qwv_patchify`].
pub type QwvPatchifyFn = unsafe extern "C" fn(
    rgb: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    m0: f32,
    m1: f32,
    m2: f32,
    s0: f32,
    s1: f32,
    s2: f32,
    tw: u32,
    th: u32,
    patch: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::f8row_gemm_tc5x`].
pub type F8rowGemmTc5xFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    w_rowscale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    x_rowscale: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::f8_gemm_tc5x`].
pub type F8GemmTc5xFn = unsafe extern "C" fn(
    data: *const core::ffi::c_void,
    scale: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xs: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    part: *mut core::ffi::c_void,
    part_floats: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::nvf4_tc5_tile_scales`].
pub type Nvf4Tc5TileScalesFn = unsafe extern "C" fn(
    scale: *const core::ffi::c_void,
    tiled: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::rmsnorm_add_scale_norm_q8`].
pub type RmsnormAddScaleNormQ8Fn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    proj: *const core::ffi::c_void,
    wpost: *const core::ffi::c_void,
    wpre: *const core::ffi::c_void,
    xn: *mut core::ffi::c_void,
    yq: *mut core::ffi::c_void,
    n: u32,
    eps: f32,
    s: f32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::q8_0_gemm_mmq_gu`].
pub type Q8GemmMmqGuFn = unsafe extern "C" fn(
    gate_data: *const core::ffi::c_void,
    gate_scale: *const core::ffi::c_void,
    up_data: *const core::ffi::c_void,
    up_scale: *const core::ffi::c_void,
    yq: *const core::ffi::c_void,
    yo: *mut core::ffi::c_void,
    in_dim: u32,
    n_ff: u32,
    batch: u32,
    act: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::stop_mask_rows`].
pub type StopMaskRowsFn = unsafe extern "C" fn(
    logits: *mut core::ffi::c_void,
    par: *const core::ffi::c_void,
    flags: *mut core::ffi::c_void,
    rows: u32,
    n: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_order_votes`].
pub type DlOrderVotesFn = unsafe extern "C" fn(
    s: *const core::ffi::c_void,
    votes: *mut core::ffi::c_void,
    q: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// See [`KernelTableV1::dl_add_h`].
pub type DlAddHFn = unsafe extern "C" fn(
    a: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    dst: *mut core::ffi::c_void,
    n: u64,
    act: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// A tower GEMM with its seam in the epilogue and an f32 fallback plane (see
/// `KernelTableV1::f16_gemm_h_gelu_tanhf`): `(w, x, y, bias, scratch, in_dim,
/// out_dim, batch, stream)`.
#[allow(clippy::too_many_arguments)]
pub type F16GemmEpiScratchFn = unsafe extern "C" fn(
    w: *const core::ffi::c_void,
    x: *const core::ffi::c_void,
    y: *mut core::ffi::c_void,
    bias: *const core::ffi::c_void,
    scratch: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// The tower's q/k/v landing for the half attention (see
/// `KernelTableV1::mrope_vision_qkv_h`).
#[allow(clippy::too_many_arguments)]
pub type MropeVisionQkvHFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    bq: *const core::ffi::c_void,
    bk: *const core::ffi::c_void,
    bv: *const core::ffi::c_void,
    positions: *const core::ffi::c_void,
    q16: *mut core::ffi::c_void,
    k16: *mut core::ffi::c_void,
    v16: *mut core::ffi::c_void,
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    theta_scale: f32,
    q_mul: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Non-causal (bidirectional) ViT attention: q/k/v [n, heads, hd] f32 ->
/// out [n, heads*hd], online softmax over all n keys.
pub type VisionAttnFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    n: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Batched cross/self attention (see `KernelTableV1::vision_attn_x`). q/out are
/// `[n_batch, nq, heads, hd]`, k/v are `[n_batch, nkv, heads, hd]`; each batch
/// entry attends independently. Self-attention passes nq == nkv with the same
/// pointer three times; granite-vision's Q-Former cross-attention runs 16
/// queries against 64 encoder rows, batched over the windows.
pub type VisionAttnXFn = unsafe extern "C" fn(
    q: *const core::ffi::c_void,
    k: *const core::ffi::c_void,
    v: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    nq: u32,
    nkv: u32,
    n_heads: u32,
    head_dim: u32,
    n_batch: u32,
    scale: f32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Row gather with averaging fan-in (see `KernelTableV1::gather_rows_avg`):
/// `out[r][d] = mean over j<k of src[idx[r*k + j]][d]`. k == 1 is a plain
/// `get_rows`; k == 4 is a 2×2 average pool expressed through its index table.
pub type GatherRowsAvgFn = unsafe extern "C" fn(
    src: *const core::ffi::c_void,
    idx: *const core::ffi::c_void,
    out: *mut core::ffi::c_void,
    rows: u32,
    k: u32,
    width: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// In-place exact-erf GELU (see `KernelTableV1::gelu_erf`) - `0.5x(1+erf(x/√2))`,
/// ggml's `gelu_erf`. Distinct from [`GeluFn`], which is the tanh approximation:
/// granite-vision uses tanh in the tower and erf in the Q-Former FFN.
pub type GeluErfFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    n: u64,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Broadcast row add (see `KernelTableV1::add_rows_bcast`):
/// `x[r][d] += src[r % src_rows][d]`. Generalizes [`BiasAddFn`] (src_rows == 1)
/// to a cycling table - the Q-Former's learned query and encoder-position rows
/// repeat across windows.
pub type AddRowsBcastFn = unsafe extern "C" fn(
    x: *mut core::ffi::c_void,
    src: *const core::ffi::c_void,
    rows: u32,
    src_rows: u32,
    width: u32,
    stream: *mut core::ffi::c_void,
) -> KernelStatus;

/// Fused-layout DeltaNet decay gate (see `KernelTableV1::delta_gate_ab`).
pub type DeltaGateAbFn = unsafe extern "C" fn(
    *const core::ffi::c_void, // ab [n_tokens, 2*n_heads] f32 (alpha||beta)
    *const core::ffi::c_void, // ssm_a [n_heads]
    *const core::ffi::c_void, // dt_bias [n_heads]
    *mut core::ffi::c_void,   // g [n_tokens, n_heads]
    *mut core::ffi::c_void,   // beta [n_tokens, n_heads]
    u32,                      // n_tokens
    u32,                      // n_heads
    *mut core::ffi::c_void,   // stream
) -> i32;

/// Two-weight fused repacked GEMM (see `KernelTableV1::q8_0_gemm_repacked_x2`).
pub type Q8GemmRepackedX2Fn = unsafe extern "C" fn(
    *const core::ffi::c_void, // weight A data (repacked Q8 int8)
    *const core::ffi::c_void, // weight A scales (f16 per-32)
    *const core::ffi::c_void, // weight B data
    *const core::ffi::c_void, // weight B scales
    *const core::ffi::c_void, // x [batch, in_dim] f32
    *mut core::ffi::c_void,   // yA [batch, outA]
    *mut core::ffi::c_void,   // yB [batch, outB]
    u32,                      // in_dim
    u32,                      // outA
    u32,                      // outB
    u32,                      // batch
    *mut core::ffi::c_void,   // stream
) -> i32;

/// Tile-image repack for the v4 decode plane (see `KernelTableV1::f8_repack_tiles`).
pub type F8RepackTilesFn = unsafe extern "C" fn(
    rowmajor: *const core::ffi::c_void,
    tiles: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Rowwise tcgen05 decode GEMM over the tile plane (see `KernelTableV1::f8t_gemm`).
pub type F8TGemmFn = unsafe extern "C" fn(
    wtiles: *const core::ffi::c_void,
    wrs: *const core::ffi::c_void,
    xq: *const core::ffi::c_void,
    xrs: *const core::ffi::c_void,
    part: *mut core::ffi::c_void,
    y: *mut core::ffi::c_void,
    in_dim: u32,
    out_dim: u32,
    batch: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// Fused GEGLU + row-quant, compact output (see `KernelTableV1`).
pub type QuantizeE4m3Geglu2RowFn = unsafe extern "C" fn(
    gu: *const core::ffi::c_void,
    q: *mut core::ffi::c_void,
    rscale: *mut core::ffi::c_void,
    n_ff: u32,
    rows: u32,
    stream: *mut core::ffi::c_void,
) -> i32;

/// See [`KernelTableV1::m5_embed`] (slot 1123).
pub type M5EmbedFn =
    unsafe extern "C" fn(*const CVoid, *const CVoid, *mut CVoid, u32, u32, *mut CVoid) -> i32;

/// See [`KernelTableV1::m5_wide_read`] (slot 1124).
pub type M5WideReadFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    f32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_wide_write`] (slot 1125).
pub type M5WideWriteFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    u32,
    f32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_act`] (slot 1126).
pub type M5ActFn = unsafe extern "C" fn(*const CVoid, *mut CVoid, u64, f32, i32, *mut CVoid) -> i32;

/// See [`KernelTableV1::m5_route`] (slot 1127).
pub type M5RouteFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_mxf8_fold`] (slot 1128).
pub type M5Mxf8FoldFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u64,
    *mut CVoid,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_layernorm`] (slot 1129).
pub type M5LayernormFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_gdp_conv`] (slot 1130).
pub type M5GdpConvFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    *mut CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_gdp_prep`] (slot 1131).
pub type M5GdpPrepFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_gdp_gnorm`] (slot 1132).
pub type M5GdpGnormFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    u32,
    u32,
    *const CVoid,
    *mut CVoid,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_rmsnorm`] (slot 1133).
pub type M5RmsnormFn =
    unsafe extern "C" fn(*const CVoid, *const CVoid, *mut CVoid, u32, u32, f32, *mut CVoid) -> i32;

/// See [`KernelTableV1::m5_gdp_recur`] (slot 1134).
pub type M5GdpRecurFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u64,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    *mut CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_kv_store`] (slot 1135).
pub type M5KvStoreFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    u32,
    u32,
    *const CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_idx_store`] (slot 1136).
pub type M5IdxStoreFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
    *mut CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_idx_query`] (slot 1137).
pub type M5IdxQueryFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
    *mut CVoid,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_idx_scores`] (slot 1138).
pub type M5IdxScoresFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_topk`] (slot 1139).
pub type M5TopkFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_mqa`] (slot 1140).
pub type M5MqaFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    *const CVoid,
    u32,
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    u32,
    *const CVoid,
    *mut CVoid,
    f32,
    *mut CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_moe_sort`] (slot 1141).
pub type M5MoeSortFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    u32,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_mxf8_rows`] (slot 1142).
pub type M5Mxf8RowsFn = unsafe extern "C" fn(*mut CVoid, u64, *mut CVoid) -> i32;

/// See [`KernelTableV1::m5_moe_up`] (slot 1143).
pub type M5MoeUpFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_moe_down`] (slot 1144).
pub type M5MoeDownFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_moe_combine`] (slot 1145).
pub type M5MoeCombineFn =
    unsafe extern "C" fn(*const CVoid, *const CVoid, *mut CVoid, u32, u32, u32, *mut CVoid) -> i32;

/// See [`KernelTableV1::m5_fp4_split`] (slot 1146).
pub type M5Fp4SplitFn = unsafe extern "C" fn(*mut CVoid, u64, *mut CVoid) -> i32;

/// See [`KernelTableV1::m5_mxf8_quant`] (slot 1147).
pub type M5Mxf8QuantFn =
    unsafe extern "C" fn(*const CVoid, *mut CVoid, *mut CVoid, u64, *mut CVoid) -> i32;

/// See [`KernelTableV1::m5_moe_tiles`] (slot 1148).
pub type M5MoeTilesFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_moe_tc`] (slot 1149).
pub type M5MoeTcFn = unsafe extern "C" fn(
    i32,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    u32,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_mtp_in`] (slot 1150).
pub type M5MtpInFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_add3`] (slot 1151).
pub type M5Add3Fn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u64,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_img_prep`] (slot 1152).
pub type M5ImgPrepFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    u32,
    u32,
    u32,
    *const f32,
    *const f32,
    *mut CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_img_rows`] (slot 1153).
pub type M5ImgRowsFn =
    unsafe extern "C" fn(*mut CVoid, *const CVoid, *const CVoid, u32, u32, *mut CVoid) -> i32;

/// See [`KernelTableV1::ca_mel_norm`] (slot 1156).
pub type CaMelNormFn =
    unsafe extern "C" fn(*const CVoid, *mut CVoid, *const CVoid, u32, *mut CVoid) -> i32;

/// See [`KernelTableV1::ca_sub_stem`] (slot 1157).
pub type CaSubStemFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_sub_dw`] (slot 1158).
pub type CaSubDwFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_rms_h`] (slot 1159).
pub type CaRmsHFn =
    unsafe extern "C" fn(*const CVoid, *const CVoid, *mut CVoid, u32, u32, f32, *mut CVoid) -> i32;

/// See [`KernelTableV1::ca_qk_rope`] (slot 1160).
pub type CaQkRopeFn = unsafe extern "C" fn(
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_dwconv`] (slot 1161).
pub type CaDwconvFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_gemm_glu`] (slot 1162).
pub type CaGemmGluFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_kv_norm`] (slot 1163).
pub type CaKvNormFn =
    unsafe extern "C" fn(*mut CVoid, *const CVoid, u32, u32, u32, u32, f32, *mut CVoid) -> i32;

/// See [`KernelTableV1::ca_embed`] (slot 1164).
pub type CaEmbedFn =
    unsafe extern "C" fn(*const CVoid, *const CVoid, *mut CVoid, u32, u32, *mut CVoid) -> i32;

/// See [`KernelTableV1::ca_dec_attn`] (slot 1165).
pub type CaDecAttnFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    u32,
    u64,
    u64,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_pick`] (slot 1166).
pub type CaPickFn =
    unsafe extern "C" fn(*const CVoid, *mut CVoid, *mut CVoid, u32, u32, *mut CVoid) -> i32;

/// See [`KernelTableV1::ca_ctc_lp`] (slot 1167).
pub type CaCtcLpFn = unsafe extern "C" fn(
    *const CVoid,
    u32,
    u32,
    *const CVoid,
    u32,
    *mut CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_w8a8_gemm`] (slot 1169).
pub type CaW8a8GemmFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    *const CVoid,
    f32,
    f32,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_rms_q`] (slot 1170).
pub type CaRmsQFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    u32,
    u32,
    f32,
    f32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_gemv`] (slot 1171).
pub type CaGemvFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *const CVoid,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::ca_bnd`] (slot 1168).
pub type CaBndFn = unsafe extern "C" fn(
    u32,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_moe_plan`] (slot 1155).
pub type M5MoePlanFn = unsafe extern "C" fn(
    *const CVoid,
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    u32,
    f32,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    *mut CVoid,
) -> i32;

/// See [`KernelTableV1::m5_top2`] (slot 1154).
pub type M5Top2Fn = unsafe extern "C" fn(
    *const CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    *mut CVoid,
    u32,
    u32,
    *mut CVoid,
) -> i32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_info_layout_is_stable() {
        // if this changes, PACK_ABI_VERSION must bump - the test is the tripwire
        assert_eq!(std::mem::size_of::<PackInfo>(), 4 + 4 + 16 + 12);
    }

    #[test]
    fn kernel_table_layout_is_stable() {
        // 4 + 4 header, then 8 bytes per entry; niche optimization guarantees
        // Option<fn> == nullable pointer. Appends are ABI-compatible by the
        // growth rule (bump this count with the append); anything other than
        // a pure append must bump PACK_ABI_VERSION.
        // MERGE ORDER (append-only): when two branches both append, the
        // entries that were PUSHED first keep their positions and the later
        // appends move to the end. Renumbering a pushed entry instead would
        // shift a slot under any binary already built against it - the
        // phantom "CUDA error 1" failure, which is invisible to profilers and
        // to compute-sanitizer alike. The canonical order below is what every
        // pack rebuilds against, and every entry in it is a PURE APPEND unless
        // marked otherwise.
        //
        // The other recurring hazard is a slot landing without this count
        // being bumped: the assertion then sits red, and a stale number
        // disarms it for every later append too - a non-append edit would
        // slide through without the PACK_ABI_VERSION bump it owes. Re-derive
        // the count from the struct, never assume it.
        //
        // 223..229 f8w_pad..dec2, 230..232 moe_head / topk_scaled / tail,
        // 233 kquant_gemv_w4a8_nc, 234 matvec_ab_gate.
        // 235..237: the dec3 decode-band trio (gu/dn/combine).
        // 238..240: the decode-band f8 trio (gu_d32/dn_d32/geglu2_pad_b).
        // 241: the uniq-routing diagnostic (moe_uniq_hist).
        // 242: the fusion-program swiglu_fused (merged gate_up planes).
        // 243: row_slice (DN in_proj fusion split epilogue).
        // 244: f8d_gemm_mma_ks (native-fp8 decode lane).
        // 245/246: f8_gemm_w8_o16 + quantize_e4m3_swiglu_b16 (bf16 prefill
        // epilogue pair). 247: add_rmsnorm_quant_mmq_b16 (bf16 residual
        // consumer). 248: add_inplace_b16 (tail add). 249: bf16_to_f8w
        // (fp8-native ingestion).
        // 250/251: bf16_to_f8r + f8r_gemm_mma_ks (per-row scale-free stream).
        // 252: swiglu_fused_e4m3 (decode step-glue fusion).
        // 253: add_rmsnorm_e4m3_xn (decode norm+quant fuse).
        // 575/576: moe_cache_resolve + moe_cache_fill (MoE expert offload,
        // device-managed LRU slot cache over host-mapped expert planes).
        // 577: kquant_iq - i-quant family capability marker.
        // 254..256: the tile-linear f8 lane (f8w_repack_lin / f8_gemm_lin /
        // f8_gemm_lin_kt - access-pattern fix).
        // 257: add_rmsnorm_e4m3_xn_b16 (prefill glue fusion).
        // 258: gated_rmsnorm_e4m3 (DN out_proj prefill glue).
        // 259/260: f8w_repack_lin_bs + f8_gemm_lin_bs (official-FP8 byte
        // passthrough: data-only boxes + f32 block-scale plane).
        // 261: quantize_e4m3_swiglu_b16_gu (fused gate|up single-GEMM
        // prefill FFN epilogue).
        // 262: causal_conv1d_silu_qkv (DN prefill conv+split+norm fusion).
        // 263: causal_conv1d_silu_qkv_b16 (bf16-operand chain).
        // 264: gated_delta_chunked_vb16 (per-call v-bf16 route).
        // 265: addnorm_e4m3_b32 (per-32 wide-decode band-boundary fusion).
        // 266: attn_spec_batch_fin (spec-verify in-kernel finalize at one
        // split).
        // 267..269: gu epilogue-fusion trio - f8w_repack_lin_gui /
        // quantize_e4m3_geglu2i / f8_gemm_lin_gu (interleaved gu plane +
        // fused geglu+quant kt3 epilogue).
        // 270: attn_spec_lco_paged (in-kernel last-CTA-out combine on the
        // krs spec-FA arms).
        // 271: f8_gemm_lin_gu_pc (kt4a scale-free per-channel gu).
        // 272: f8_gemm_w8_pc (kt4 scale-free qkv/wo lin twin).
        // 277: spec_prep + spec_hgather (rung B2 pipeline).
        // 278: kv_nra_rows (kv-epilogue fold).
        // 279..280: draft_rs + spec_rs_resolve (canonical spec rejection
        // sampling - sampled drafts + full-q verify).
        // 281..282: spec_xh_stitch + hrow_gather (the drafter round's 224
        // single-row DtoD memcpys -> 4 launches).
        // 283..289: rowwise (strip-free) pc plane lane -
        // f8w_repack_lin_bs_gui + f8_gemm_lin_r / lin_kt_r / lin_gu_r /
        // lin_gu_pc_r / w8_pc_r / w8_pcd_r (data-only boxes + per-row wse).
        // 290: f8_gemm_w8_pc_qkv_r (fused qkv single-launch on the rowwise
        // plane - admission grid-width rung).
        // 291..295: chunk-band 16-bit streams - f8_gemm_w8_pc_qkv_r2 (o16
        // flag) + the bf16-in consumer twins qkv_norm_rope_batch2 /
        // kv_nra_rows2 / addnorm_e4m3_row2 / rmsnorm_add_scale2.
        // 296..303: attention streams - f16 pf_qn/pf_attn planes on the
        // mixed-tick route: qkv_norm_rope_batch3 (o16 q out),
        // attn_prefill_f16_paged2 / attn_spec_batch_paged2 /
        // attn_decode_batch_paged2 / attn_decode_batch_partial_paged2 /
        // attn_decode_batch_combine2 (a16/o16 flags), quantize_e4m3_i16 /
        // quantize_e4m3_row_i16 (f16-in twins).
        // 304..305: mul_softplus_head + moe_topk_sigmoid_batch (laguna
        // bring-up: per-head softplus attention gate + sigmoid router with
        // selection-only bias; slotted after the gemma4 16-bit and attention
        // lanes - trunk offsets never move).
        // 306: lag_qk_nra_rows (laguna decode-tick epilogue fold - q/k norm
        // + rope + paged k/v append, 6 launches -> 1).
        // 307..308: granite bring-up - scale_f32 (standalone x *= s for the
        // embedding/logit multipliers) and rope_yarn_batch_norm
        // (ROPE_TYPE_NORM interleaved pairs; granite is the first non-NEOX
        // family here).
        // 309: q36_qkg_nra_rows (qwen3.5 fused-plane prefill consumer -
        // split_qg + norms + mropes + appends off the one-GEMM plane,
        // 7 launches -> 1).
        // 310: f8_gemm_lin_kt_split (q36 DN - fused in_qkv|gate prefill
        // GEMM, two-buffer kt3 epilogue).
        // 311..314: granite-vision - vision_attn_x (the windowed Q-Former's
        // batched cross/self attention), gather_rows_avg (window
        // permutations + the 2x2 area downsampler), gelu_erf (the tower's
        // exact-erf GELU, not the tanh one) and add_rows_bcast (cycling
        // learned-query / encoder-position rows).
        // 315: kquant_gemm_w4a8_pipe (pipelined k-quant W4A8 GEMM, cp.async
        // off the >64-batch tile).
        // 316: kquant_gemm_w4a8_pipe2 (its genuinely-double-buffered sibling,
        // 2-deep raw ring + half-width tile_x, __launch_bounds__(256,1)).
        // 317: q8_0_gemv_repacked_multi (decode QKV / gate|up one-launch
        // merge).
        // 318: rope_norm_qk_append_paged (granite's rope+append band folded
        // to one launch).
        // 319: kquant_gemv_w4a8_multi (granite-30b decode QKV / gate|up
        // one-launch merge on the k-quant family).
        // 320: q8_0_gemv_dp4a_nc_multi (laguna batched-decode q|k|v|g /
        // gate|up one-launch merge on the nc class).
        // 321: gated_delta_recurrent_v2_packed (qwen GDN decode rows + short
        // prefill span walks in one launch).
        // 322: attn_prefill_f16_paged_vl (pf7 varlen packed prefill
        // attention, one launch/layer over all spans).
        // 323: gated_delta_chunked_rs_vl (varlen chunked-GDN, one stage1+walk
        // pair over all eligible spans).
        // 324: kquant_gemv_w4a8_glu (fused gate+up+SwiGLU decode GEMV).
        // 325-327: add_rmsnorm_e4m3_row, row_slice4, swiglu_e4m3_row - the
        // qwen decode-epilogue trio.
        // 328-334: the whisper decode lane - whisper_dec_attn,
        // whisper_embed_pos, whisper_qkv_split, whisper_kv_store,
        // whisper_ln_f16, whisper_res_ln_f16, whisper_bias_gelu_f16.
        // 335-341: the granite-speech conformer tower - gs_bias_silu_f16,
        // gs_bias_glu, gs_dwconv_bn_silu_f16, gs_conf_attn,
        // gs_bias_softmax_f16, gs_res_ln_f16, gs_post_ln_f16.
        // 342: gated_rmsnorm_e4m3_row (DN out_proj decode row fuse).
        // 343: argmax_top2_rows - the greedy pick plus log p(argmax) and one
        // probe token's probability, out of one log-sum-exp pass; whisper's
        // per-token confidence and no_speech_prob ride it.
        //   WIDENED in PLACE: the same slot now also returns the runner-up's
        //   id and log-probability plus the row's Renyi-2 entropy - margin
        //   (p1-p2) is what makes a confidence mark mean something, and all
        //   of it is free inside the pass that was already running.
        //   Deliberately not a new slot: the callers are all in this repo,
        //   and the rename (argmax_logprob_rows -> argmax_top2_rows) turns a
        //   stale call site into a compile error instead of a shifted
        //   argument list. Rebuild every consumer, examples included.
        //   WIDENED in PLACE again (mask_u32, n_mask): the reference's
        //   SuppressTokens for whisper - `<|nospeech|>` and the prompt tokens
        //   were reaching transcripts on near-empty windows and failing the
        //   word-timing precondition. Same rule, same rebuild.
        // 344: whisper_ts_rules - whisper's own ApplyTimestampRules as a
        // device-side logit filter; without it greedy decoding picks
        // `<|notimestamps|>` and the timestamp mode silently does nothing.
        // 345: row_slice2_gate (delta-gate fold).
        // 346-347: quantize_e4m3_b32f + f8row_moe_gate_up_mma_geglu - the
        // flat per-output-row e4m3 expert lane, whose k loop carries no
        // weight scale at all. The weight converter reuses the dense lane's
        // existing q8_0_to_f8row.
        // 348-349: f8row_moe_gate_up_mma_geglu_f8 + f8row_moe_down_mma (the
        // down half of the same lane, plus the gate_up epilogue variant that
        // feeds it e4m3 instead of int8).
        // 350: conv_win_store_vl - the batched pass's conv-window store with
        // span geometry in device contents; graph-capture enabler and a
        // 576->48 launch fold.
        // 351-354: bf16_gemv_f32 / bf16_gemm_f32 / bf16_dequant_f32 /
        // embed_gather_bf16 - per-tensor quant dispatch, so a mixed UD file's
        // bf16 planes serve in their own class instead of being
        // down-quantized into the Q8_0 lane.
        // 355-363: the SiLU twins of the gated-FFN carrier set - muse-glimmer
        // is SwiGLU where gemma4 is GeGLU. Same kernels on the other branch of
        // the pack's pd_glu_act template; separate slots rather than an act
        // argument precisely so the append rule holds.
        // 364-365: rope_factors_batch_norm / qkv_norm_rope_batch4 - the
        // ROPE_TYPE_NORM twins of this engine's two rope carriers
        // (muse-glimmer ropes NORM where gemma4 ropes NEOX).
        // 366-367: qkv_norm_rope_batch5 / kv_nra_rows3 - the same two rope+V
        // arch constants on the fused QK epilogue and on the K/V-fold twin
        // that owns the paged append (gemma4 norms V weightlessly and
        // muse-glimmer does not touch V at all).
        // 368: gemma_qkv_nra3 - the same constants plus freq_scale on the
        // BATCHED DECODE epilogue.
        // 369: whisper_xattn_probs - softmax(QK^T) over the encoder frames
        // for the alignment heads only, which is what word-level timing is
        // derived from; the decode kernel is flash-style and never
        // materialises it.
        // 370-371: rope2d / pixel_shuffle_rows - muse-glimmer's VISION tower:
        // the NORM-paired 2D rope and the channel-outer pixel-shuffle merge.
        // 372-378: the vendored-CUTLASS fp8 decode set (f8cut_gemm,
        // f8t_detile, vdim_sync/register, pf_runs_register, f8cut_gemm_b16,
        // quantize_e4m3_glu2_row_b16), authored on a B200.
        // 379: bf16_to_f8row.
        // 380: sam_attn - SAM ViTDet attention with the decomposed rel-pos
        // bias, DeepSeek-OCR's first tower.
        // 381: moe_topk_softmax_all - DeepSeek-greedy router epilogue,
        // full-softmax topk weights.
        // 382: attn_decode_fused_gqa16.
        // 383: f16_gemm - in-house f16 GEMM for cuBLAS removal.
        // 384-386: rope_qk_append_paged_ring / add_rmsnorm_quant_q8_batch /
        // swiglu_quant_q8 - the deepseek-ocr decode launch folds.
        // 387: ocr_patches_u8 - the u8 tower patch stem.
        // 388-389: whisper_enc_qkv_split / whisper_kv_store_batch (encoder
        // fusion).
        // 390: bf16_gemv_mr_f32 - decode-band multi-row bf16 GEMV (the tile
        // GEMM collapses at batch <= 8).
        // 391: bf16_gemm_mma - bf16 tensor-core prefill GEMM, bf16-cast
        // activations (the reference's batched class).
        // 392-396: layernorm_f16 / gelu_bias_f16 / gelu_erf_bias_f16 /
        // add_bias_res / mrope_vision_bias - the PaddleOCR-VL tower
        // elementwise fusions, each bit-identical to the unfused ops it
        // replaces.
        // 397-398: nvf4_dequant / nvf4_gemv - modelopt NVFP4 checkpoint
        // consumers (the tensor-level dequant oracle and the W4A16-class GEMV
        // over the shipped triple).
        // 399-402: f8r_gemv / mamba_conv_step / mamba2_scan_seq /
        // mamba_rmsnorm_gated_g - the nemotron_h_moe mamba-2 lane,
        // arch-generic SIMT.
        // 403-404: nvf4_moe_up_relu2 / nvf4_moe_down_acc - NVFP4 MoE expert
        // consumers, cc-gated with 397-398.
        // 405: whisper_kv_store_slots - slot 389's store with a rows_per_slot
        // axis for batched admission; 389's signature stays frozen.
        // 406: mamba_conv_seq (bulk prefill) - the conv step over a token
        // span, arch-generic SIMT.
        // 407-408: nvf4_moe_up_relu2_bs / nvf4_moe_down_bs - sorted-tile
        // NVFP4 expert GEMMs over the moe_align layout, cc-gated with
        // 397-398.
        // 409-410: nvf4_moe_up_relu2_mt / nvf4_moe_down_part - wave-dense
        // fused decode expert GEMVs, cc-gated with 397-398.
        // 411: f16_mmaf_set - capture-time mmaf election gate for whisper's
        // dual-graph overlap routing.
        // 412-414: mamba_conv_step_batch / mamba2_scan_step_batch /
        // nvf4_gemv_batch - batched decode steps over slot arenas for the
        // continuous-batching tick (412-413 arch-generic SIMT, 414 cc-gated
        // with 397-398).
        // 415-416: q8_0_moe_up_relu2 / q8_0_moe_up_relu2_sorted - Q8_0
        // up-only relu^2 expert kernels for the nemotron GGUF lane,
        // arch-generic dp4a.
        // 417-418: mamba2_scan_seq_snap / copy_rows_strided - per-row-snapshot
        // scan for the verify rollback + the conv-input row snapshots.
        // Arch-generic SIMT.
        // 419: nvf4_gemm_mr - multi-row W4A16 nvf4 GEMM, the gemv_batch twin
        // with once-per-16-rows weight streaming.
        // 420: moe_topk_sigmoid_batch_sh - topk rows widened to k+ns with
        // constant shared pseudo-expert picks. Arch-generic SIMT.
        // 421: gemma_qkv_nra3_b16 - packed-bf16 q/k/v read twin for the
        // spec-verify b16-D election.
        // 422: nvf4_gemm_tc - tensor-core NVFP4 GEMM (exact-dequant bf16
        // mma), the batched lm_head class.
        // 423: attn_spec_batch_fin_e4 - fin twin with the in-kernel wo-in row
        // quantize (e4m3 plane + row scales).
        // 424: bf16_qkv_gemm_mma - fused q|k|v decode-band bf16 GEMM with
        // segmented store.
        // 425: attn_spec_batch_fin_e4s - fin twin storing e4m3 at static
        // scale 1.0 into pf_e4q (ones xrs).
        // 426: nvf4_gemm_f4 - checkpoint-plane W4A4 GEMM (fp4 x fp4
        // block-scale mma + Nvf4Plane epilogue).
        // 427: nvf4_gemm_f4b - v2, async scale planes + one barrier per
        // K-step, st ring.
        // 428: nvf4_gemm_f4s - split-K twin + reduce for starved tile grids.
        // 429: nvf4_gemm_f4c - KC=256 arm.
        // 430: nvf4_gemm_f4t - TMA + mbarrier ring.
        // 431: attn_decode_tc5_paged - tcgen05 decode attention,
        // final-output contract.
        // 432-433: f8cut_gemm_gluq / f8t_detile_gui - fused geglu+quantize gu
        // GEMM and its interleaved detiler.
        // 442: add_rmsnorm_quant_nvf4_batch - the nemotron MoE prologue's
        // three launches as one.
        // 443-445: the f16 SSM-state class - seq, seq+snap and
        // batched-decode walks over a half-width state arena.
        // 446-447: f16 SSM state <-> f32 checkpoint blob.
        // 448-449: the QKC compact-bf16 q/k pair (conv emitter + vl
        // chunked-GDN reader; one caller-side latch drives both).
        // 450: q8_0_moe_up_relu2_dec2 - the decode-band relu^2 expert up.
        // 451: quantize_q8_relu2 - activation-fused quantize, the seam that
        // puts the shared expert on the dense ladder.
        // 452-454: tile-major NVFP4 plane twins (lm_head repack rung) -
        // gemv_batch / mr / tc over the [tile][stage][row] layout.
        // 455-457: fragment-layout NVFP4 plane twins - the same trio over the
        // mma-fragment-ordered blocks.
        // 458: attn_decode_fmha16 - Q16xKv128 tensor-core decode attention
        // for the muse hd128/G16 geometry.
        // 459: dflash_conv - DFlash2's grouped dynamic convolution.
        // 460-461: dflash_cand_ids / dflash_select - DFlash2's candidate
        // selector.
        // 462-463: gated_delta_verify_hold / gated_delta_commit_walk - the
        // snapshot-free spec-verify pair.
        // 464: dflash_chain_picks - the async block round's device-side pick
        // copy into the chain layout.
        // 465-468: nv4cut_sf_bytes / sf_repack / quant_a / gemm - the
        // checkpoint-native NVFP4 decode GEMM (CUTLASS sm100 block-scaled).
        // 469: dflash_cond_append - the conditioning fold (rung C).
        // 470-471: dflash_select_rs / dflash_rs_resolve - the sampled
        // selector walk + K-candidate rejection-sampling resolve (rung G).
        // 472-477: the tiled-layout NVFP4 MoE family: up/down _st (BM=8
        // skinny decode), _stw (BM=32 prefill twins), _mtt/_part_tt (r=1
        // mt-class group-GEMV twins).
        // 478: kquant_q40 - Q4_0-serves capability marker.
        // 479-480: kv_gather_blocks / kv_scatter_blocks - tier extent
        // pack/unpack, arch-generic SIMT; slot presence is the tier-transfer
        // capability probe.
        // 481: f8lin_gemv - b=1 GEMV over the tile-linear boxes.
        // 482: add_rmsnorm_q8_xn - granite's residual+norm+quantize fusion.
        // 492: nvf4_gemv_multi - merged q|k|v NVFP4 GEMV; the small-out_dim
        // occupancy fix.
        //
        // The size guard itself is now a COMPILE-TIME assertion at the struct,
        // against KERNEL_TABLE_SLOTS - this runtime one went stale twice, at
        // 3056 -> 3064 and again at slot 481, each time silently until someone
        // ran it. What is left here is the reading a const assert cannot make:
        // that the layout the loader assumes still holds.
        assert_eq!(
            std::mem::size_of::<KernelTableV1>(),
            8 + KERNEL_TABLE_SLOTS * 8
        );
        assert_eq!(
            std::mem::size_of::<Option<DequantF32Fn>>(),
            std::mem::size_of::<usize>()
        );
        // A nullable fn pointer must be exactly one slot wide, or "8 + N*8" is
        // arithmetic about nothing and every index past the first mis-sized
        // field resolves to the wrong function.
        assert_eq!(std::mem::size_of::<Option<F8LinGemvFn>>(), 8);
    }

    #[test]
    fn arch_str_stops_at_nul() {
        let mut info = PackInfo {
            magic: PACK_MAGIC,
            abi_version: PACK_ABI_VERSION,
            arch: [0; 16],
            pack_version: [0, 1, 0],
        };
        info.arch[..10].copy_from_slice(b"cuda-sm86\0");
        assert_eq!(info.arch_str(), Some("cuda-sm86"));
    }
}
