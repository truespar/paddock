//! A layer's weights as the lane holds them: the mixer's, the experts', the
//! hyper-connection mixes' and the n-gram layer's.

use super::*;

/// The token embedding table: bf16 as shipped (safetensors), or the GGUF's
/// k-quant plane on the k-quant gather.
pub enum Embed {
    Bf16(QuantTensor),
    Kq(RepackedKQ),
    /// raw Q8_0 blocks on the Q8_0 row gather (UD-Q4_K_XL keeps token_embd
    /// at Q8_0): only the gathered rows dequantize, the table stays 8.5 bpw
    Q8(QuantTensor),
}

/// One routed-expert plane of the GGUF lane: in VRAM, or in device-mapped
/// host memory under `[moe_offload]` (same `RepackedKQ` view either way, so
/// every launch is unchanged - the qwen35 `ExpW` shape).
pub enum KqSeat {
    Dev(RepackedKQ),
    Host(HostMappedKq),
}

impl KqSeat {
    pub fn kq(&self) -> &RepackedKQ {
        match self {
            KqSeat::Dev(w) => w,
            KqSeat::Host(w) => w,
        }
    }
    pub fn host(&self) -> Option<&HostMappedKq> {
        match self {
            KqSeat::Dev(_) => None,
            KqSeat::Host(w) => Some(w),
        }
    }
    /// Bytes this seat holds, and where (device, host).
    pub fn bytes(&self) -> (u64, u64) {
        match self {
            KqSeat::Dev(w) => ((w.data.len() + w.scales.len()) as u64, 0),
            KqSeat::Host(w) => (0, w.host_bytes()),
        }
    }
}

/// A W4A4 NVFP4 expert layer's activation calibration - the checkpoint's
/// static `input_scale`s as the globals its activations are quantized
/// against, folded into the weight globals so every accumulator comes out in
/// real units (`scale2 * input_scale`):
/// - the block input: ONE global, the max over the layer's experts' gate / up
///   scales - one quantization of the block input feeds every expert;
/// - the SwiGLU output: one global an expert, its down's own - its rows are
///   grouped by expert, and a quantization-aware export's down scales spread
///   12x within a layer (Flash-Next), where the layer max pushes most
///   experts' blocks into e4m3's subnormals.
pub struct Nvf4MoeCal {
    /// 1 / max input_scale over the gate and up projections
    pub gs_in: f32,
    /// 1 / each expert's down input_scale
    pub gs_mid: CudaSlice<f32>,
    pub gate_s2: CudaSlice<f32>,
    pub up_s2: CudaSlice<f32>,
    pub down_s2: CudaSlice<f32>,
}

/// The routed experts of one layer, by residency class.
pub enum ExpertSeats {
    /// NVFP4 safetensors planes, checkpoint nibbles unchanged (the parity
    /// lane).
    Nvf4 {
        gate: Nvf4MoePlane,
        up: Nvf4MoePlane,
        down: Nvf4MoePlane,
        /// The checkpoint's activation calibration (ModelOpt W4A4
        /// `input_scale`s): the prompt walk's W4A4 pair quantizes its
        /// activations against it. None is a W4A16 export, served W4A16.
        cal: Option<Box<Nvf4MoeCal>>,
    },
    /// GGUF k-quant / i-quant expert seats on the repacked stream
    /// (`moe/kquant.cuh`, IQ1_S..IQ4_NL through `quant/iquant.cuh`), with
    /// the optional VRAM slot cache over host-mapped planes
    /// (`gpu/moe_cache.rs`) that `enable_moe_cache` seats.
    Kq {
        gate: KqSeat,
        up: KqSeat,
        down: KqSeat,
        cache: Option<Box<ExpertCache>>,
    },
    /// All three planes Q8_0 - what the MTP head's block ships (the UD
    /// trunk never elects it), or a BF16 MTP block requantized at load.
    /// Rides the qwen3.6-A3B Q8_0 SwiGLU streams:
    /// token-batched at draft widths, expert-sorted above them. VRAM only.
    Q8 {
        gate: RepackedQ8,
        up: RepackedQ8,
        down: RepackedQ8,
    },
    /// A 128x128 block-scaled FP8 checkpoint's experts as they ship (e4m3 +
    /// f32 block scales), W8A8 on the e4m3 tile (`gpu/moe_f8g.rs`): the same
    /// per-token values at every width, so a verify is the decode tick and a
    /// prefill row is too. VRAM only.
    F8g {
        gate: crate::gpu::F8gPlane,
        up: crate::gpu::F8gPlane,
        down: crate::gpu::F8gPlane,
    },
}

/// One hyper-connection sub-block (attn_ and mlp_ each have one; the final
/// mixer is the same minus `inject`).
pub struct HcW {
    /// group RMSNorm weight, (1+w) form, [4*hidden] f32
    pub norm: DeviceTensor,
    /// input_mix_weight_down [lowrank, 4*hidden] - with the `block_inject`
    /// rows APPENDED when `inject_rows > 0`. Both projections read the same
    /// normalized state, so one plane serves both and one launch covers them
    /// at batch 1. The inject was a [4, 10240] f32 matvec: 164 KB that cost
    /// 20.3 us because a 4-row grid is 4 blocks on a 148-SM card.
    pub down: DensePlane,
    /// The NVFP4 class's image of a folded `down`'s low-rank rows
    /// (`DenseClass::Nvf4`, `nv4_also`): what the decode band reads for
    /// them, as it reads the class's wide planes. `down` then holds the
    /// image's numbers in those rows, for the prompt walks' kernels, and the
    /// inject rows are the checkpoint's in both. (An unfolded `down` carries
    /// its image itself, as any plane of the class.)
    pub down4: Option<Box<crate::gpu::Nvf4Plane>>,
    /// rows of `down` that are the low-rank projection
    pub lowrank: usize,
    /// inject rows appended to `down`, or 0 when they were not folded (the
    /// 8-bit dense class, whose plane would QUANTIZE them, and the final
    /// mixer, which injects nothing)
    pub inject_rows: usize,
    /// input_mix_weight_up [4*hidden, lowrank]
    pub up: DensePlane,
    /// Row-permuted twin of `up` for the FUSED mix epilogue (slots 530-531):
    /// the up GEMM then emits the mixed output directly and the
    /// `[rows][hc*hidden]` gate plane is never materialised. `None` when the
    /// pack lacks the slots or the shape does not qualify.
    pub up_hcmix: Option<CudaSlice<u8>>,
    /// LOW-M ISLAND (slots 571/572): `down` padded to a multiple of 64 rows so
    /// the inject block can be read as its own gemm, and `up` in the gate
    /// epilogue's row order (branch s of hidden d at row d*hc+s), padded to
    /// `kpad`. Built only when the pack carries the island.
    pub down_p42: Option<CudaSlice<u8>>,
    pub up_p42: Option<CudaSlice<u8>>,
    /// block_inject_weight [4, 4*hidden] f32, when it was not folded in
    pub inject: Option<DeviceTensor>,
    /// The same inject rows as a Q8_0 plane, when the file ships them so (the
    /// GGUF's fused down + inject tensor): the int8 decode class reads them in
    /// the down plane's launch (`q8_int8_sk_pair`), not as an f32 matvec.
    pub inject_q8: Option<DensePlane>,
    /// The NVFP4 or the B8 class's mix as a decode walk's one launch reads it
    /// (`hc::tick_chain`): the images of its down and its up, its inject rows
    /// and its norm weight. `None` without both images, or where the device
    /// does not elect the launch.
    pub chain4: Option<crate::gpu::Nvf4HcMix>,
    /// The mix's f16 planes as a prompt walk's one launch over the f16 state
    /// reads them (`hc::walk_chain`): a second pair beside the mix's own,
    /// `[lr + hc, hc * hidden]` and `[hc * hidden, lr]` in f16 (8.5 MB a mix of
    /// Qwen4). `None` for a mixer that injects nothing, off the f16 class,
    /// where the device does not elect the launch, and for a mix whose planes
    /// the launch cannot take (the load says which).
    pub chain16: Option<crate::gpu::F16HcMix>,
}

/// The shape of every hyper-connection mix of `c`.
pub(crate) fn hc_shape(c: &paddock_models::qwen4exp::Qwen4ExpConfig) -> crate::gpu::HcShape {
    crate::gpu::HcShape {
        hc: c.hc_count,
        hidden: c.hidden,
        lr: c.hc_lowrank,
    }
}

/// The shape of every GDN layer of `c`, whose planes have the value heads
/// tiled over the key heads or not ([`GdnW::tiled_heads`]).
pub(crate) fn gdn_shape(
    c: &paddock_models::qwen4exp::Qwen4ExpConfig,
    tiled: bool,
) -> crate::gpu::GdnShape {
    crate::gpu::GdnShape {
        hidden: c.hidden,
        k_heads: c.gdn_k_heads,
        v_heads: c.gdn_v_heads,
        head_dim: c.gdn_k_dim,
        taps: c.gdn_conv,
        tiled,
    }
}

/// GDN (gated DeltaNet) mixer - split planes, sigmoid output gate.
pub struct GdnW {
    /// in_proj_qkv [10240, hidden] (rows: q 2048 | k 2048 | v 6144)
    pub qkv: DensePlane,
    /// in_proj_z [6144, hidden] (output gate; bypasses the conv)
    pub z: DensePlane,
    /// z|qkv fused at load (rows: z then qkv) for the one-launch 2-segment
    /// decode arm -- None unless PADDOCK_Q38FN_FUSE_ZQ armed the loader.
    pub zqkv: Option<QuantTensor>,
    /// in_proj_a and in_proj_b CONCATENATED: [2*v_heads, hidden] f32, rows
    /// [0, h) = a and [h, 2h) = b - which is exactly `delta_gate_ab`'s fused
    /// activation layout, so one matvec and one gate kernel replace two of
    /// each, at identical per-element math (deltanet/core.cuh:751).
    pub ab: DeviceTensor,
    /// The same rows in the checkpoint's bf16, for a prompt walk's narrowed
    /// activations (`narrow::twin`).
    pub ab16: Option<DensePlane>,
    /// what a prompt walk reads of the layer where it runs it over halves
    /// (forward/gdn_walk.rs); `None` where the device, the layer's shape or
    /// one of its planes does not.
    pub walk: Option<GdnWalkW>,
    /// conv1d [10240, 4] f32 (checkpoint [10240,1,4] squeezed); silu act
    pub conv: DeviceTensor,
    /// RAW A_log [48] f32 - the g = -exp(A_log)*softplus(a+dt_bias) fold is
    /// the graph's call, kept un-baked so the kernel lane stays flexible
    pub a_log: DeviceTensor,
    /// `-exp(A_log)`, the form `pd_delta_gate` consumes (it computes
    /// `g = ssm_a * softplus(a + dt_bias)`). Derived at load beside the raw
    /// plane above; 48 floats.
    pub ssm_a: DeviceTensor,
    pub dt_bias: DeviceTensor,
    /// gated-norm weight [128] f32 (plain w, sigmoid gate - Not qwen35 silu)
    pub norm: DeviceTensor,
    /// out_proj [hidden, 6144]
    pub out: DensePlane,
    /// Value-head order of the planes above: `false` = the checkpoint's
    /// (HF) order, key head `vh / (hv/hk)` serves value head `vh`; `true` =
    /// the GGUF lane's tiled order (llama.cpp's converter), key head
    /// `vh % hk`. Selects the conv split kernel; no permutation of the key
    /// heads converts one into the other.
    pub tiled_heads: bool,
}

/// The planes of a GDN layer that prompt walks run over halves
/// ([`GdnW::walk`]).
#[allow(clippy::large_enum_variant)]
pub enum GdnWalkW {
    /// the dense planes' f16 twins, and this one of the folded a||b
    Halves { ab: CudaSlice<half::f16> },
    /// all of them in s8 (`walks_in_s8`)
    S8 {
        z: crate::gpu::S8Plane,
        qkv: crate::gpu::S8Plane,
        ab: crate::gpu::S8Plane,
        out: crate::gpu::S8Plane,
        /// the exponent the normed rows lie under (`gdn_norm_top`)
        top: i32,
    },
}

/// The exponent of a power of two of which no value behind a GDN layer's gated
/// norm passes 127 times, `w` being the norm's weight for a head: a value
/// normed to rms 1 over the head is the square root of its width at most, and
/// the gate takes none of them further from zero.
pub(crate) fn gdn_norm_top(w: &[f32]) -> i32 {
    let most = w.iter().fold(0f32, |m, v| m.max(v.abs()));
    crate::gpu::s8_top(most * (w.len() as f32).sqrt())
}

/// Gated attention + QSA indexer mixer.
pub struct AttnW {
    /// q_proj [12288, hidden] bf16 - PER-HEAD interleave: head h owns rows
    /// [h*512, (h+1)*512), first 256 = q, last 256 = the sigmoid output gate
    /// (vLLM qwen3_next._project_qkv_gate: view(heads, 512).chunk(2))
    pub q: DensePlane,
    /// k_proj / v_proj [512, hidden]
    pub k: DensePlane,
    pub v: DensePlane,
    /// q|k|v fused at load (rows: q then k then v) for the one-launch
    /// 3-segment decode arm (slot 424) -- None unless
    /// PADDOCK_Q38FN_FUSE_QKV armed the loader.
    pub qkv_f: Option<QuantTensor>,
    /// o_proj [hidden, 6144]
    pub o: DensePlane,
    /// per-head q/k RMSNorm (1+w) [256] f32
    pub q_norm: DeviceTensor,
    pub k_norm: DeviceTensor,
    /// indexer.index_qk_proj [640, hidden] bf16 (rows: q 4x128 | k 1x128)
    /// The QSA indexer's fused q|k projection. A `DensePlane`, not a raw
    /// bf16 tensor: it is whatever class the checkpoint ships it in (bf16 on
    /// the GGUF and NVIDIA exports, MXFP8 on an MX-quantized one), and
    /// pinning it to bf16 refused a file whose every other plane loads.
    pub idx_qk: DensePlane,
    /// indexer per-head RMSNorms [128] f32
    pub idx_q_norm: DeviceTensor,
    pub idx_k_norm: DeviceTensor,
    /// the five projections in s8, where a prompt walk that runs the layer over
    /// halves (forward/attn_walk.rs) reads them so (`walks_in_s8`)
    pub s8: Option<AttnS8W>,
}

/// [`AttnW::s8`].
pub struct AttnS8W {
    pub q: crate::gpu::S8Plane,
    pub k: crate::gpu::S8Plane,
    pub v: crate::gpu::S8Plane,
    pub idx_qk: crate::gpu::S8Plane,
    pub o: crate::gpu::S8Plane,
}

#[allow(clippy::large_enum_variant)]
pub enum MixerW {
    Gdn(GdnW),
    Attn(AttnW),
}

/// MoE block: NVFP4 routed experts (bytes as shipped) + bf16 shared expert.
pub struct MoeW {
    /// router gate with the shared expert's scalar gate APPENDED as row
    /// `n_expert`: [n_expert+1, hidden] f32. Both read the same block input;
    /// the shared gate alone was a ONE-BLOCK launch costing 6.7 us for 10 KB.
    pub router: DeviceTensor,
    /// The same rows in the checkpoint's bf16, for a prompt walk's narrowed
    /// activations (`narrow::twin`).
    pub router16: Option<DensePlane>,
    /// the router plane's bf16 image for the verify walk's routing front
    /// (slot 1210): only where every weight is a bf16 value (a bf16
    /// checkpoint widened), so its products are the f32 plane's
    pub router_b16: Option<CudaSlice<u16>>,
    /// the folded router plane in B8 beside a shared expert in that format, its
    /// rows filled up with zeros to the stream's tiles: what a walk reads that
    /// streams its dense planes, in one launch with the shared expert's gate
    /// and up (`RouteFront::Auto`)
    pub router_b8: Option<crate::gpu::B8Plane>,
    /// routed expert planes, 512 experts each, by residency class
    pub seats: ExpertSeats,
    /// shared expert [640, hidden] x2 + [hidden, 640]
    pub sh_gate: DensePlane,
    /// sh_gate|sh_up fused at load (rows: gate then up) - None unless
    /// PADDOCK_Q38FN_FUSE_SH armed the loader.
    pub sh_gu: Option<QuantTensor>,
    pub sh_up: DensePlane,
    pub sh_down: DensePlane,
    /// what a prompt walk reads where it runs the layer over halves
    /// (forward/moe_walk.rs); `None` where the device, the experts' class or
    /// shape or one of the planes does not
    pub walk: Option<MoeWalkW>,
}

/// The narrower planes of a MoE layer that prompt walks run over halves
/// ([`MoeW::walk`]): `router` `[n_expert + 1, hidden]` with the shared expert's
/// gate as its last row, and that expert's own gate and up.
#[allow(clippy::large_enum_variant)]
pub enum MoeWalkW {
    Halves {
        router: CudaSlice<half::f16>,
        /// as `f16_gemm_h_swiglu` reads the two: eight rows of the one, eight
        /// of the other
        gate_up: crate::gpu::HalfTensor,
    },
    /// (`walks_in_s8`)
    S8 {
        router: crate::gpu::S8Plane,
        gate: crate::gpu::S8Plane,
        up: crate::gpu::S8Plane,
    },
}

/// The shape of every MoE layer's routed experts: hidden width, their ff, how
/// many, picks a token.
pub(crate) fn moe_shape(
    c: &paddock_models::qwen4exp::Qwen4ExpConfig,
) -> (usize, usize, usize, usize) {
    (c.hidden, c.moe_ff, c.n_expert, c.n_active)
}

/// PLE n-gram layer (decoder index 1): projections + the 51 GB fp8 table.
pub struct PleW {
    /// key_proj [4*hidden, hidden], value_proj [hidden, hidden]
    pub key: DensePlane,
    pub value: DensePlane,
    /// the two in s8, where a prompt walk reads them so (`walks_in_s8`)
    pub s8: Option<[crate::gpu::S8Plane; 2]>,
    /// conv1d [4*hidden, 4] f32 (k=4, dilation 3 -> 9-token ring); silu
    pub conv: DeviceTensor,
    /// group norms (1+w) [4*hidden] f32
    pub norm_key: DeviceTensor,
    pub norm_query: DeviceTensor,
    pub norm_conv: DeviceTensor,
    /// the n-gram table: 128 shards concatenated, e4m3 bytes as shipped,
    /// [total_rows, 160]; None until `load_ple_table` runs (51 GB upload,
    /// kept separate so partial loads and the oracle stay cheap)
    pub table: Option<CudaSlice<u8>>,
    pub table_rows: usize,
    pub table_scale: f32,
    /// I64 hash constants, host-side - n-gram ids are computed on CPU before
    /// the forward starts (addresses depend only on token ids)
    pub multipliers: Vec<i64>,
    pub head_vocab: Vec<i64>,
    pub head_offset: Vec<i64>,
}

pub struct Qwen4ExpLayer {
    pub attn_hc: HcW,
    pub mlp_hc: HcW,
    pub mixer: MixerW,
    pub moe: MoeW,
    /// present only on PLE layers (decoder index 1); loaded separately from
    /// the 51 GB table via `load.rs` so partial loads stay cheap
    pub ple: Option<PleW>,
}

impl HcW {
    /// The mix's two projections.
    pub(crate) fn dense_mut(&mut self) -> [&mut DensePlane; 2] {
        [&mut self.down, &mut self.up]
    }
}

impl Qwen4ExpLayer {
    /// Every dense plane of the layer.
    pub(crate) fn dense_mut(&mut self) -> Vec<&mut DensePlane> {
        let mut planes = match &mut self.mixer {
            MixerW::Gdn(w) => vec![&mut w.qkv, &mut w.z, &mut w.out],
            MixerW::Attn(w) => vec![&mut w.q, &mut w.k, &mut w.v, &mut w.o, &mut w.idx_qk],
        };
        let moe = &mut self.moe;
        planes.extend([&mut moe.sh_gate, &mut moe.sh_up, &mut moe.sh_down]);
        planes.extend(self.attn_hc.dense_mut());
        planes.extend(self.mlp_hc.dense_mut());
        if let Some(w) = &mut self.ple {
            planes.extend([&mut w.key, &mut w.value]);
        }
        planes
    }
}
