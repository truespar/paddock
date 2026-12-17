//! Qwen3.8-Flash-Next (`qwen4_exp`) - safetensors-primary NVFP4 family.
//!
//! Recon + rung log. 48 layers = 36 GDN +
//! 12 gated-attention-with-QSA (every 4th), 512 routed NVFP4 experts top-10 +
//! one bf16 shared expert per layer, 4-stream gated hyper-connections instead
//! of a residual, one PLE n-gram layer (decoder index 1), untied bf16 lm_head,
//! no final norm (the hyper-connection mixer feeds lm_head directly).
//!
//! CHARTER: bf16 byte-exact parity first - every residency
//! in this stage is bit-identical to the checkpoint (bf16 planes device-
//! resident as shipped, small vectors widened f32 exactly, expert nibbles
//! packed unchanged). The 8-bit dense-plane lane comes after parity, behind a
//! flag, quality-gated.
//!
//! Stage 2 = loader + GPU-side oracle only; the forward graph is the next
//! stage. MTP and vision planes are not loaded yet (spec/vision rungs).

mod forward;
mod load;
mod load_gguf;
mod narrow;
mod pages;
mod prefix;

pub(crate) use forward::{PleHostTable, PleSource};
pub use forward::{QsaMode, Qwen4ExpGpu};
pub use load::{load_layer, load_ple_projections, load_ple_table};

use cudarc::driver::CudaSlice;

use crate::gpu::{
    DeviceTensor, ExpertCache, F8RowPlane, GpuError, GpuExecutor, HostMappedKq, Nvf4MoePlane,
    QuantTensor, QuantW, RepackedKQ, RepackedQ8,
};

/// Which class the dense projections load in. bf16 is the parity class and
/// the default; anything else is the chartered throughput lane and is LOSSY,
/// so it is opt-in and every benchmark must stamp what it ran.
///
/// Chosen once at load from `PADDOCK_Q38FN_DENSE`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DenseClass {
    /// checkpoint bf16 bytes, device-resident unchanged
    #[default]
    Bf16,
    /// The same numbers on the tcgen05 datapath. bf16 -> f16 is exact for
    /// every value inside f16's normal range, and f16 carries more mantissa
    /// (11 bits vs bf16's 8): the load-time convert measured a worst absolute
    /// delta of zero on every plane of this checkpoint. So this is not a
    /// precision trade - it is the same weights through a unit that is 4x the
    /// warp-MMA roof (`bench/q4x_dense_probe.cu`, us, shipped bf16 -> f16tc):
    ///
    ///   plane      b8            b32           b128          b1024
    ///   gdn qkv    42.9 -> 16.2  31.8 -> 16.5  79.3 -> 20.6  396.0 -> 51.1
    ///   attn q     43.4 -> 16.6  34.4 -> 18.5  82.4 -> 20.6  427.5 -> 55.5
    ///   gdn out    24.7 -> 12.6  26.4 -> 14.1  44.6 -> 24.9  342.0 -> 39.0
    ///   lm_head   244.4 ->193.9 243.5 ->200.6 916.5 ->252.1 7341.1 ->1131.3
    ///
    /// Every plane, every width, one exception (hc up at b32, 8.3 -> 10.2).
    F16,
    /// Both the checkpoint's bf16 plane and its exact f16 twin, elected per
    /// call by batch. The f16 twin rides the tcgen05 GEMM (slot 383), which
    /// the plane-by-plane probe measures 1.2-7.8x faster than the warp-MMA
    /// tile - but the win is a per-WIDTH one, and a blanket f16 class loses on
    /// the decode rungs because the bf16 lane owns three fusions the f16 lane
    /// has no twin for (the hc 2-segment store, the hc mix epilogue, the
    /// batch-1 silu epilogue) and because each f16 call pays an activation
    /// cast. Measured end to end, ms/step, bf16 -> blanket f16:
    ///
    ///   c1 8.93 -> 12.17   c4 13.76 -> 17.33   c8 16.72 -> 16.31
    ///   c16 22.53 -> 21.57  c32 28.43 -> 31.84
    ///   prefill 512 103.8 -> 85.0   1024 204.2 -> 163.7   4096 952.3 -> 801.5
    ///
    /// So: keep the bf16 plane (and every fusion hanging off it) and add the
    /// f16 twin for the wide walks. Costs a second copy of the dense weights
    /// (+6.4 GB on this checkpoint).
    Dual,
    /// per-ROW e4m3: one f32 power-of-2 scale per output row, applied in the
    /// epilogue. Halves the plane and, at batch 1, `f8r_gemv` eats f32
    /// activations directly - so it adds no staging launch to a tick the
    /// profile showed is launch-sensitive. Lossy: coarser than the per-32
    /// block scales a Q8_0 lane would carry.
    F8Row,
    /// NVFP4 on the planes a decode tick's dense bytes are in
    /// (`nv4_wants`): e2m1 weights with one e4m3 scale per 16 along K,
    /// quantized at load from the checkpoint's bf16 (`gpu::bf16_to_nvf4`) -
    /// the format the routed experts ship in, and what the published all-NVFP4
    /// exports of this model hold their attention planes in. Such a plane is
    /// a `Dual` over its image: the decode band (the one-row tick, every row
    /// of a verify walk, a batched tick's rows, an MTP head pass) reads the
    /// 4.5-bit image, in launches that bring its words in a stream
    /// (`nv4_stream_plane`, and a hyper-connection mix's own) or, where those
    /// do not take the plane, through the W4A16 GEMV family, whose multi-row
    /// twin is the one-row kernel's bits a row. The prompt walks read the image's
    /// exact bf16 / f16 halves through the served class's own kernels - or,
    /// where the device's pack takes the model's shapes (GB10), most of those
    /// planes, the router and the linear attention's a||b in a format of their
    /// own, W8A8 (`walks_in_s8`). Every other plane is the served class's,
    /// untouched, the router included in decode walks. Any device but GB10
    /// (12.1), where the class is gated and was measured, is refused at load,
    /// as is a pack without that family (`load::dense_class_served`). Lossy:
    /// W4A16.
    Nvf4,
    /// B8 on the planes whose words the decode band's launches bring in a
    /// stream (`GpuExecutor::gemm_stream_takes`, and a hyper-connection
    /// mix's two projections): an integer of seven bits and a sign over a
    /// power of two a block of 32 along K, rounded at load from the
    /// checkpoint's bf16 (`gpu::bf16_to_b8`). Such a plane is a `Dual` over
    /// its image as NVFP4's is, its bf16 and f16 halves the image's numbers
    /// exactly, so the prompt walks are the served class's own kernels; the
    /// decode band reads half its bytes. Where the device's pack takes the
    /// model's shapes (GB10) the prompt walks read most of those planes in a
    /// format of their own instead, W8A8 (`walks_in_s8`). Every other plane
    /// is the served class's, untouched. The router is in B8 for the decode
    /// band's rows alone, which read it in the launch of the shared expert's
    /// gate and up ([`MoeW::router_b8`]): other decode walks route on the
    /// checkpoint's f32 router and prompt walks on it or on its W8A8 rows, so
    /// a token's experts in its decode and in a later prompt walk over it can
    /// differ where two of them nearly tie. The stream is the
    /// format's one reader, so a load where it takes none of the model's
    /// planes (off GB10, or other shapes) is refused
    /// (`load::dense_class_served`). Lossy: W8A16.
    B8,
}

impl DenseClass {
    pub fn label(self) -> &'static str {
        match self {
            DenseClass::Bf16 => "bf16",
            DenseClass::F16 => "f16",
            DenseClass::Dual => "bf16+f16",
            DenseClass::F8Row => "f8row",
            DenseClass::Nvf4 => "nvfp4",
            DenseClass::B8 => "b8",
        }
    }
    /// Bytes per weight element, for the residency ledger.
    pub fn elem_bytes(self) -> f32 {
        match self {
            DenseClass::Bf16 => 2.0,
            DenseClass::F16 => 2.0,
            DenseClass::Dual => 4.0,
            DenseClass::F8Row => 1.0,
            // the image beside its bf16 and f16 halves (a byte less where the
            // plane's s8 stands for the f16 one)
            DenseClass::Nvf4 => 4.5625,
            DenseClass::B8 => 5.03125,
        }
    }
    /// Whether the decode band reads planes of the class off an image of
    /// their own ([`DensePlane::reads_image`]).
    pub(crate) fn images(self) -> bool {
        matches!(self, DenseClass::Nvf4 | DenseClass::B8)
    }
}

/// Read the elected dense class from the environment. Unknown values are a
/// loud panic rather than a silent fallback - a board that believes it ran an
/// 8-bit class while running bf16 is worse than a crash.
/// Widest batch that takes the f16 tcgen05 twin in a walk that FORKS.
///
/// A forked walk declares co-residency, which clamps the lane's K-split to 1
/// (see `DenseStage::f16_ok`). That is what makes it safe, and it is also what
/// bounds it: without the split the lane beats the bf16 tile only while the
/// tile is on its own weak `batch <= 16` config tier. Swept at 9 widths in the
/// forked decode walk, ms/step, bf16 -> f16(KS=1):
///
///   w6  14.93 -> 14.43 (+3.4%)   w20 22.23 -> 24.20 (-8.9%)
///   w8  16.70 -> 15.70 (+6.0%)   w24 24.34 -> 26.99 (-10.9%)
///   w10 18.60 -> 17.43 (+6.3%)   w28 26.60 -> 29.80 (-12.0%)
///   w12 19.99 -> 17.68 (+11.6%)  w32 28.89 -> 32.38 (-12.1%)
///   w16 22.91 -> 21.22 (+7.4%)
///
/// The crossover sits exactly at the bf16 launcher's own tier boundary (it
/// leaves <32,32,4,2,128,1,2> above 16), so this is a mechanism and not a
/// fitted number. UNBOUNDED in a walk that does not fork: there the split is
/// free and the lane wins at every width measured.
pub(crate) fn f16_fork_max_batch() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_F16FORKMAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
}

/// Smallest batch that takes the f16 tcgen05 twin in the `Dual` class.
/// SWEPT, not guessed: `PADDOCK_Q38FN_F16MIN`. Default 64 = PREFILL WALKS
/// only, and that is a measurement, not caution.
///
/// The decode band was opened, measured and closed again. With the racy mmaf
/// arm declined (see `DenseStage::f16_ok`) the twin is worth +1.9/+3.0/+2.7/
/// +2.6% at widths 6/8/10/12 and -1.8% at 16 - inside this box's run-to-run
/// spread, so it does not buy a second numeric class in the decode tick. The
/// +6-12% an earlier sweep showed at those widths was mmaf's speed, and mmaf
/// returns garbage: a fast wrong answer is not a win.
///
/// Prefill is different and the win there is real: 512 tok 103.8 -> 84.0 ms,
/// 1024 204.2 -> 166.1, 4096 952.3 -> 822.8. Those widths are outside mmaf's
/// own 5..32 window, so nothing about them was ever riding the race.
pub(crate) fn f16_min_batch() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_F16MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64)
    })
}

pub fn dense_class_from_env() -> DenseClass {
    static ELECTED: std::sync::OnceLock<DenseClass> = std::sync::OnceLock::new();
    *ELECTED.get_or_init(parse_dense_class)
}

fn parse_dense_class() -> DenseClass {
    match std::env::var("PADDOCK_Q38FN_DENSE").as_deref() {
        Err(_) | Ok("") | Ok("dual") | Ok("bf16+f16") => DenseClass::Dual,
        Ok("bf16") => DenseClass::Bf16,
        Ok("f16") | Ok("f16tc") => DenseClass::F16,
        Ok("f8row") | Ok("f8r") => DenseClass::F8Row,
        Ok("nvfp4") | Ok("nvf4") | Ok("nv4") => DenseClass::Nvf4,
        Ok("b8") => DenseClass::B8,
        Ok(other) => panic!("PADDOCK_Q38FN_DENSE={other:?} is not a dense class this build knows"),
    }
}

/// Whether prompt walks over the f16 state read the dense planes in eight bits
/// on both sides (`GpuExecutor::pf_tile`): in the classes whose decode band has
/// them in 8 or 4 bits already, where the device's pack takes every shape of the
/// model's. The others keep the checkpoint's 16 bits here too. One answer for a
/// model's prompt walks, whatever their width (inv.rs). `PADDOCK_Q4X_PF8=0` is
/// the A/B arm.
///
/// It is a format of its own beside the class's image, so a request's prompt
/// and its decode read different weights. W8A8: a plane's weights in int8 over
/// an f32 scale an output row, rounded once more from the image
/// (`DensePlane::in_s8`: a B8 block under its row's largest weight loses its
/// low bits), and the rows in int8 over a power of two a stretch of 128 or 256
/// columns. It takes the projections of the linear and the full attention, the
/// index's too, the shared expert's gate and up and the n-gram layer's two, and
/// beside them two planes the decode walks read otherwise: the router (f32, or
/// B8 in the decode band of `DenseClass::B8`) and the linear attention's a||b
/// (f32). The mixes and the shared expert's down keep the image's numbers, in
/// f16, and the output head is read as a decode walk reads it. What it costs
/// was measured as a whole, in mean KL against the class with these walks in
/// f16. In memory a plane's s8 stands in place of its f16 half.
pub(crate) fn walks_in_s8(e: &GpuExecutor, c: &paddock_models::qwen4exp::Qwen4ExpConfig) -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    let off = *OFF.get_or_init(|| {
        matches!(
            paddock_models::dev_var!("PADDOCK_Q4X_PF8").as_deref(),
            Ok("0" | "off")
        )
    });
    let h = c.hidden;
    // (the planes of other rows go beside two of these)
    let planes = [
        (c.gdn_z_rows(), h),
        (c.gdn_qkv_rows(), h),
        (h, c.gdn_z_rows()),
        (c.attn_q_rows(), h),
        (c.n_kv_heads * c.head_dim, h),
        (h, c.attn_o_in()),
        (c.shared_ff, h),
        (c.hc_width(), h),
    ];
    // (a tensor-parallel rank's walks keep the passes, which read the twins)
    !off && e.tp().is_none()
        && matches!(dense_class_from_env(), DenseClass::B8 | DenseClass::Nvf4)
        && e.f16_hc_chain_lands_s8(hc_shape(c))
        && e.gdn_walk_lands_s8(gdn_shape(c, false))
        && planes.iter().all(|&p| e.pf_tile_takes(p))
}

/// A dense weight plane in whichever class this lane elected for it.
///
/// `Bf16` is the PARITY class - the checkpoint's own bytes, device-resident
/// unchanged, and the class every gate in `tests/gpu_qwen4exp_*.rs` was
/// stamped against. The 8-bit variants are the chartered throughput lane
/// (dense planes may move to our 8-bit class after bf16
/// parity, behind a flag, quality-gated, with every benchmark stamping the class
/// honestly) - they are lossy, and nothing elects them by default.
///
/// Routing every dense projection through one type is what keeps the class a
/// LOAD-TIME decision instead of 20 call sites that can disagree.
pub enum DensePlane {
    /// checkpoint bf16, as shipped
    Bf16(QuantTensor),
    /// the bf16 plane AND its exact f16 twin; `matmul` elects by batch and
    /// every fused entry keeps using the bf16 half.
    Dual {
        w: QuantTensor,
        /// `None` where the plane's s8 has taken its place ([`walks_in_s8`])
        w16: Option<CudaSlice<half::f16>>,
        /// the bf16 plane again in 12 bits, losslessly, on the deep, wide
        /// planes (`b12_wants`), once a draft head is attached; `None` on
        /// every other plane
        b12: Option<Box<crate::gpu::B12Plane>>,
        /// the plane's NVFP4 image under `DenseClass::Nvf4`, where it carries
        /// one (`nv4_wants`): `w` and `w16` then hold the image's numbers
        /// exactly, and the decode band reads the image (`matmul`). `None`
        /// in the served class and on every other plane.
        nv4: Option<Box<crate::gpu::Nvf4Plane>>,
        /// its B8 image under `DenseClass::B8`, where the decode band's
        /// stream takes the plane: as `nv4`, and never beside it
        b8: Option<Box<crate::gpu::B8Plane>>,
        /// the output head's copy in two bits a weight
        /// (`load::seat_head_copy`), which finds a row's best ids for a reader
        /// that wants no more (`DensePlane::best`)
        copy: Option<Box<crate::gpu::HeadCopy>>,
        in_dim: usize,
        out_dim: usize,
    },
    /// the checkpoint's bf16 numbers, exactly, in f16 - for the in-house
    /// tcgen05 GEMM (slot 383), the only datapath in this pack that has beaten
    /// nvjet on a dense plane. Carries its own dims for the same reason the
    /// 8-bit variant does.
    F16 {
        w: CudaSlice<half::f16>,
        in_dim: usize,
        out_dim: usize,
    },
    /// per-row e4m3 + f32 row scales. Carries its own dims: `F8RowPlane` has
    /// none, and a transposed GEMM off one is silent.
    F8Row {
        plane: F8RowPlane,
        in_dim: usize,
        out_dim: usize,
    },
    /// MXFP8 (OCP microscaling) straight off the checkpoint: e4m3 payload
    /// with one ue8m0 scale per 32 values along K, out-row-major. This is not
    /// a class we elect - it is what the file is, so it is detected at load
    /// and there is no bf16 to fall back to.
    ///
    /// Byte passthrough, deliberately. `RepackedMxfp4 {data, scale}` is bit
    /// for bit what a `weight` / `weight_scale` pair holds
    /// (`weight_block_size [1, 32]` -> scale cols = in_dim/32; measured on
    /// Mia's export: in_proj_qkv weight [10240, 2560] with scale [10240, 80],
    /// out_proj [2560, 6144] with [2560, 192]), and `f8_gemv_at_off` already
    /// documents that layout as "data += row_off*in, scale += row_off*in/32".
    /// So the checkpoint's own bytes reach the kernel unconverted: no
    /// dequant, no requant, no precision lost to a round trip through f32,
    /// and no load-time conversion pass to pay for.
    ///
    /// Why this matters for the lane: a recipe that quantizes only the routed
    /// experts leaves ~6.8 GB of bf16 dense to read per token (NVIDIA's
    /// export, measured 2026-09-20), which is a hard ~30 tok/s roof on a
    /// 273 GB/s die. An MX recipe quantizes the attention / GDN / shared
    /// planes too, which is the whole gap between the published 21.7-29.0 and
    /// 48.7 tok/s on this family.
    Mxf8 {
        plane: crate::gpu::RepackedMxfp4,
        in_dim: usize,
        out_dim: usize,
    },
    /// GGUF k-quant / Q8_0 plane (the Unsloth exports): the repacked
    /// streams the qwen35 dense lanes read - fused GEMV at batch 1, the
    /// int8 dp4a GEMM above it (activations quantized per 32). Exact int
    /// dots with f32 block scales, the same numeric class as qwen35's
    /// k-quant dense seats. Carries its dims like the 8-bit classes do.
    Kq {
        w: QuantW,
        in_dim: usize,
        out_dim: usize,
    },
}

/// Staging the 8-bit classes need when the activation must be quantized too
/// (the batch > 1 arm). Owned by the model, not the scratch, so a call site
/// can borrow an activation and the staging at the same time.
pub struct DenseStage {
    /// Verify walks: every `Kq` plane runs its BATCH-1 decode entry row by
    /// row, so each row's output is bit-identical to a decode tick's call on
    /// that row (`kq_matmul_rows_exact`). Set per walk, like the flags below.
    pub row_exact: bool,
    /// Slots of a verify walk that runs on the batched tick's kernels, 0 for
    /// any other walk (`tick_rows`).
    pub wide_tick: usize,
    /// The lane's dense planes take one kernel per row at EVERY width (set
    /// once, at load): the bf16 planes' fused arms elect by row count (the
    /// one-row inject+silu, up+mix and swiglu GEMVs against the 2-segment and
    /// mix GEMMs of a verify), so a lane whose verify must be the decode
    /// tick runs neither - plain `matmul` / `matmul_rows` and the separate
    /// row-independent epilogues, which a row-exact walk then takes row by
    /// row. The GGUF lane's k-quant planes carry exact multi-row arms and
    /// keep their fused elections.
    pub exact_band: bool,
    /// The lane decodes (and verifies) its wide Q8_0 planes in the int8
    /// class (`q8_int8_decode`). Set once, at load (`wide_decode_lane`).
    pub wide_decode: bool,
    /// A prefill walk (`Phase::Prefill` / `PrefillRuns`): the Q8_0 dense
    /// planes take the prefill-width rungs between 13 and 64 rows (see
    /// `kq_matmul`). Set per walk; the MTP head's passes and every decode walk
    /// leave it off, so their measured elections do not move.
    pub prefill: bool,
    /// A prompt walk reads every plane in ONE association at every walk
    /// width, so a prompt's rows are the same bits alone or packed beside
    /// other prompts (`forward/inv.rs`). Set per walk.
    pub inv: bool,
    /// The block input's mmq rows are in `d_hcq` already: the hyper-connection
    /// up + mix wrote them from its epilogue (slot 1083) for the sublayer's
    /// `bi_preq` to take instead of quantizing. Set by that launch, taken by
    /// the next `bi_preq`.
    pub bi_q_ready: bool,
    /// A pass has a branch on the side stream (`gdn_pass`, `attn_pass`,
    /// `moe_pass`): the single-row staging below is one pair of buffers, so no
    /// plane may run its rows through it until the pass has joined. A pass
    /// forks only where none of its planes would (`DensePlane::exact_twin`);
    /// with this a plane that asks anyway is an error (`staging_free`), not
    /// two streams at the same buffers. Set and cleared by the pass; one that
    /// fails in between leaves it to `device_walk`, which ends the branch.
    pub forked: bool,
    /// single-row staging for `row_exact` ([hc_width] in, [max(vocab,
    /// hc_width)] out), taken out of the stage while a row runs; None off the
    /// GGUF lane
    pub xrow: Option<CudaSlice<f32>>,
    pub yrow: Option<CudaSlice<f32>>,
    pub q: cudarc::driver::CudaSlice<i8>,
    /// The MXFP8 activation pair: raw e4m3 bytes over an i8 plane plus its
    /// ue8m0 per-32 scales, which is what the block-scale MMA reads. Only the
    /// wide arm stages anything - the gemv and its 2..16 twin take f32
    /// straight in, so a decode tick never touches these.
    pub xq8: cudarc::driver::CudaSlice<i8>,
    pub xs8: cudarc::driver::CudaSlice<u8>,
    pub rs: CudaSlice<f32>,
    /// `Kq` class only: per-32 activation scales for `q` (`quantize_q8`),
    /// the per-16 int sums the Q4/Q5 min term reads, and the split-K
    /// partials the ks GEMM wants. Empty (len 0) when no Kq plane loaded.
    pub xs: CudaSlice<f32>,
    pub ssums: CudaSlice<f32>,
    /// `Kq` class above 64 rows: the mmq-layout int8 tiles
    /// (`quantize_q8_mmq`) and their per-32 sums the W4A8 tile GEMM reads,
    /// for one `KQ_TILE_ROWS`-row chunk of the widest dense plane (the
    /// launch loops over chunks); len 1 without Kq.
    pub yq: CudaSlice<u8>,
    pub xsums: CudaSlice<f32>,
    /// K-split scratch for the narrow-out Q8 planes (slot 588): partials
    /// `[batch, out_dim, split]` and their arrival counters, both caller-owned
    /// and address-stable so the captured decode tick can see them. The
    /// counters are allocated zeroed and the kernel returns them to zero.
    pub sk_part: CudaSlice<f32>,
    pub sk_cnt: CudaSlice<u32>,
    /// what the reads of the output head's copy work in (`DensePlane::best`),
    /// where the head has one
    pub best: Option<CudaSlice<u8>>,
    /// What the streamed launches of the walk's two streams work in
    /// (`nv4_stream_plane`): theirs where the class has images, else none
    pub rooms: crate::gpu::StreamRooms,
    /// f16 view of the activation the F16 class feeds `pd_f16_gemm`. One cast
    /// per (plane, tick); the same buffer serves every plane because the walk
    /// is strictly sequential inside a layer.
    pub x16: CudaSlice<half::f16>,
    /// Phase gate for the low-M cluster arm: decode walks only (serial
    /// prefill electing it while the wave cannot split the prefill paths
    /// into different f32 orders - battery-proven).
    pub lowm_ok: bool,
    /// A prompt walk's activations in bf16 (narrow.rs).
    pub xb16: CudaSlice<half::bf16>,
    /// May this walk take the f16 tensor-core twin? Set per walk from the
    /// phase, and false wherever the walk FORKS a side stream.
    ///
    /// This is a hazard bound, not a preference. A `pd_f16_gemm` running
    /// concurrently with a forked side stream HANGS the device at batch 32 -
    /// reproduced with `PADDOCK_Q38FN_F16MIN=8`, and cleared by
    /// `PADDOCK_Q38FN_FORK=0` on the same binary, which is what identifies the
    /// interaction rather than the width. (It is the hang class the f16 tc5
    /// ledger already records: remote-mbarrier TMA completion.) Graph capture
    /// is not involved - `PADDOCK_Q38FN_NO_GRAPH=1` hangs identically - and no
    /// plane reproduces it in isolation: all fourteen of them run clean at b32
    /// in `bench/q4x_dense_probe.cu`.
    ///
    /// The decode phases fork; the prefill phases do not. So the twin is
    /// scoped to the prefill walks, which is where the probe puts its win
    /// anyway (+13-24% end to end) - and c8/c16 keep the +11% the decode
    /// widths measured, as a BLOCKED win rather than a declined one.
    pub f16_ok: bool,
    /// Widest batch the twin may take in this walk. Unbounded where the walk
    /// does not fork (the K-split is free and the lane wins at every width);
    /// `f16_fork_max_batch()` where it does, because a clamped split only beats
    /// the bf16 tile while the tile is on its weak `batch <= 16` tier.
    pub f16_max: usize,
    /// An MTP head pass (`b12_draft_on`): a plane with a 12-bit copy reads
    /// it at 2..=16 rows, where the pass's own election would take a bf16
    /// GEMM, and `draft_picks` reads the lm_head's draft rows off its copy.
    /// Set by each head pass, cleared by each trunk walk.
    pub draft_b12: bool,
    /// What `xb16` holds during a prompt walk (narrow.rs).
    pub narrow: narrow::Narrow,
}

impl DenseStage {
    /// Staging for a lane's dense planes: walks of up to `rows` rows whose
    /// widest dense input is `width` floats, `out_max` the widest plane a
    /// row-exact walk lands a row of, `kq` whether the lane carries Q8_0 /
    /// k-quant planes (their quantize, tile and K-split planes; one element
    /// otherwise). Every flag starts off - the lane sets its own, and its
    /// `best` and `rooms` where it streams planes.
    pub(crate) fn alloc(
        exec: &GpuExecutor,
        rows: usize,
        width: usize,
        out_max: usize,
        kq: bool,
    ) -> Result<Self, GpuError> {
        let kq_or = |n: usize| if kq { n } else { 1 };
        Ok(Self {
            row_exact: false,
            wide_tick: 0,
            forked: false,
            exact_band: false,
            wide_decode: false,
            prefill: false,
            inv: false,
            bi_q_ready: false,
            // every class takes a row-exact verify row by row (bf16 / MXFP8
            // planes too, `DensePlane::matmul`), so every lane stages one row
            xrow: Some(exec.alloc(width)?),
            yrow: Some(exec.alloc(out_max.max(width))?),
            q: exec.alloc_i8(rows * width)?,
            xq8: exec.alloc_i8(rows * width)?,
            xs8: exec.alloc_u8(rows * width / 32)?,
            rs: exec.alloc(rows)?,
            xs: exec.alloc(kq_or(rows * width / 32))?,
            ssums: exec.alloc(kq_or(rows * width / 16))?,
            // the > 64-row tile's mmq tiles for one KQ_TILE_ROWS-row chunk:
            // 144 B per (128-wide k chunk, row), and 4 per-32 sums per pair
            // (two KQ_TILE_ROWS of the widest input: a 992-row walk then
            // launches every other plane once - `q8_launch_rows`)
            yq: exec.alloc_u8(kq_or(width.div_ceil(128) * 2 * KQ_TILE_ROWS * 144))?,
            xsums: exec.alloc(kq_or(width.div_ceil(128) * KQ_TILE_ROWS * 4))?,
            // K-split partials (slot 588) for the narrow-out Q8 planes, sized
            // by the rung's own caps: batch <= SK_MAX_BATCH rows of
            // out <= SK_MAX_OUT, SK_MAX_SPLIT chunks each. 4 MB at the caps,
            // and the counters are the same plane one word per (row, out).
            sk_part: exec.alloc(kq_or(SK_MAX_BATCH * SK_MAX_OUT * SK_MAX_SPLIT))?,
            sk_cnt: exec.alloc_u32(kq_or(SK_MAX_BATCH * SK_MAX_OUT))?,
            best: None,
            rooms: crate::gpu::StreamRooms::none(exec)?,
            x16: exec.alloc_f16(rows * width)?,
            xb16: exec.stream_alloc_bf16(rows * width)?,
            f16_ok: false,
            lowm_ok: false,
            f16_max: usize::MAX,
            draft_b12: false,
            narrow: narrow::Narrow::new(width),
        })
    }

    /// The single-row staging may be taken: no pass has a branch on the side
    /// stream (`forked`).
    fn staging_free(&self) -> Result<(), GpuError> {
        if self.forked {
            return Err(GpuError::Unsupported(
                "row-exact matmul asked for its single-row staging inside a forked pass".into(),
            ));
        }
        Ok(())
    }

    /// Must these `n` rows each take the one-row decode kernel's class
    /// (`exact_band`)? Every row of a row-exact (verify) walk, and the
    /// one-row tick those rows are checked against. A plain multi-row walk
    /// is bound by neither: its whole planes ride the tile, which is not the
    /// one-row GEMV's class either.
    /// A prompt's rows are never exact rows, a one-row prompt walk's
    /// included: a prompt is one class at every width (`inv`), and a one-row
    /// walk that took the tick's arms would leave the class its packed walks
    /// keep.
    pub fn exact_rows(&self, n: usize) -> bool {
        self.exact_band && !self.inv && (n == 1 || self.row_exact)
    }

    /// Rows of the decode tick a verify walk's rows have to agree with, for
    /// the kernels whose bits follow a tick's width; 0 for any other walk.
    pub fn tick_rows(&self) -> usize {
        if self.row_exact { 1 } else { self.wide_tick }
    }

    /// Do these `n` rows read the small images of the decode band's planes
    /// (`DensePlane::reads_image`)? The one-row tick, every row of a row-exact
    /// walk at any width, and the narrow passes beside them: a batched tick,
    /// an MTP head pass. Of a prompt walk's rows, which are one class at every
    /// width (`inv`), only those of its output head, which run row-exact
    /// (`inv::head`).
    pub(crate) fn band_rows(&self, n: usize) -> bool {
        !self.inv && (self.row_exact || n <= NV4_MAX_ROWS)
    }
}

/// The decode band, in rows: the widest of the narrow walks beside the one-row
/// tick - a batched tick, an MTP head's draft or feed of few rows. The bf16
/// up + mix tile is elected up to it (`hc_mix_pass`), and a verify walk forks
/// its MoE layers' shared expert up to it (forward.rs, `moe_fork_ok`).
pub(crate) const DECODE_BAND_ROWS: usize = 32;

/// The batched-runs prefill wave (`forward_prefill_batch`). DEFAULT-ON;
/// `PADDOCK_Q38FN_PREFILL_WAVE=0` restores the trait default (one prompt at a
/// time), which is the A/B arm.
pub(crate) fn prefill_wave_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_PREFILL_WAVE").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// The parallel-score decode attention (slot 536). DEFAULT on;
/// `PADDOCK_Q38FN_ATTN_PS=0` restores the shipped serial-score walk.
pub(crate) fn attn_ps_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_ATTN_PS").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// FMHA-style decode attention (slot 537). Default on; `PADDOCK_Q38FN_ATTN_FMHA=0`
/// falls back to the tile walk. Its own numeric class - see the kernel comment.
/// Load-time plane fusion, the rival's own layout (qwen3_5.py fuses
/// qkv_proj and in_proj_qkvz at load; MergedColumnParallelLinear). One wide
/// launch replaces three narrow ones, and the decode-band mma kernel's total
/// warp count is M/16 -- so fusing is the occupancy lever the c8 ncu pass
/// said the band is starved on (6.7% warp occupancy, 13.7% DRAM on the
/// unsplit qkv plane). Opt-in until the serve A/B stamps it.
pub(crate) fn fuse_attn_qkv_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_FUSE_QKV").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

/// GDN twin of [`fuse_attn_qkv_on`]: in_proj_z | in_proj_qkv as one 2-segment
/// plane (the rival's in_proj_qkvz, minus ba which stays on the f32 matvec).
pub(crate) fn fuse_gdn_zq_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_FUSE_ZQ").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

/// The low-M cluster GEMM (slot 543): the pr4266-class decode kernel.
/// Opt-in until its per-shape A/B and battery land.
/// Selective tc5g-at-decode election (tc5g-direct probe 2026-08-30): at
/// b<=8 the tcgen05 skinny arm beats the GEMV band on every Dual plane
/// EXCEPT the wide-out pair (in=2560, out>=10240). Pair with
/// PADDOCK_NO_F16GEMV=1 so pd_f16_gemm reaches tc5g at these widths.
pub(crate) fn tc5b1_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_TC5B1").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

pub(crate) fn lowm_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_LOWM").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

/// Whether the deep, wide dense planes ([`b12_wants`]) that the speculative
/// verify's multi-row narrow-K GEMV reads carry a lossless 12-bit copy
/// (`gpu::B12Plane`) for it to read at 2..16 rows. The rows are bit-identical
/// either way; the copy costs ~0.77x the plane's bf16 bytes in residency
/// (~2.8 GB on Qwen4: the GDN qkv / z / out, attention q / o and the
/// lm_head), out of what the KV pool left (`load::seat_b12`). Default on, on
/// GB10 alone; in a development build PADDOCK_Q38FN_B12=0 is the A/B arm.
pub(crate) fn b12_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            paddock_models::dev_var!("PADDOCK_Q38FN_B12").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// Whether a `[in_dim -> out_dim]` bf16 plane takes the 12-bit copy: the
/// verify's multi-row narrow-K arm serves it (the shape gate of
/// `DensePlane::matmul`'s row-exact twin), and it is one of the deep, wide
/// planes the GEMV over the copy takes (`pd_bf16_nk_staged` in
/// packs/cuda/src/gemm/bf16_dense.cuh). On GB10 alone, where the copy's
/// fewer bytes are the walk's time; an RTX PRO 6000 gained 1 % from it
/// (`elected_on`), and other boards were not measured.
pub(crate) fn b12_wants(e: &GpuExecutor, in_dim: usize, out_dim: usize) -> bool {
    b12_on()
        && elected_on(e, "b12")
        && in_dim >= 2048
        && in_dim.is_multiple_of(64)
        && in_dim <= nk_gemv_max_in()
        && out_dim >= nk_gemv_min_out().max(32 * e.sm_count())
}

/// Whether a `[in_dim -> out_dim]` plane carries an NVFP4 image under
/// `DenseClass::Nvf4`: the wide-out planes the decode band's GEMV family
/// reads, the shared expert's down among them, which the 12-bit copies leave
/// out ([`b12_wants`]). They are where a tick's dense bytes are (on Qwen4
/// 3.66 GB of the 4.63 GB of bf16 dense planes: that down, the GDN and
/// attention projections and the lm_head).
pub(crate) fn nv4_wants(in_dim: usize, out_dim: usize) -> bool {
    in_dim > 256
        && in_dim.is_multiple_of(64)
        && in_dim <= nk_gemv_max_in()
        && out_dim >= nk_gemv_min_out()
}

/// The narrow planes `DenseClass::Nvf4` images as well, by name: the
/// hyper-connection's two projections (`[4 * hidden -> lowrank]` and back)
/// and the shared expert's gate and up. None is a wide-out plane, so the
/// shape gate passes them over, and on Qwen4 they are 0.84 GB of bf16 a tick
/// between them (two mixes and one shared expert a layer), where the class's
/// own wide planes are 1.03 GB in 4 bits.
pub(crate) fn nv4_also(name: &str) -> bool {
    [
        "input_mix_weight_down",
        "input_mix_weight_up",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
    ]
    .iter()
    .any(|p| name.contains(p))
}

/// Widest walk, in rows, that reads a plane's NVFP4 image off a row-exact
/// walk (which reads it at any width - its rows are the tick's): a batched
/// tick, an MTP head pass. Past it the halves' own tile (16 bits a weight,
/// read once) stays: nothing wider was measured.
pub(crate) const NV4_MAX_ROWS: usize = DECODE_BAND_ROWS;

/// Whether the decode band reads its NVFP4 planes off streams of their words
/// (slot 1216) where the pack takes them. Default on;
/// `PADDOCK_Q4X_NV4_STREAM=0` keeps the kernels that stage a ring at a time.
pub(crate) fn nv4_stream_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            paddock_models::dev_var!("PADDOCK_Q4X_NV4_STREAM").as_deref(),
            Ok("0")
        )
    })
}

/// Whether `p` is one of those planes: by its shape alone, so that the tick's
/// row, a verify walk's and a batch's are one class.
pub(crate) fn nv4_stream_plane(e: &GpuExecutor, p: &crate::gpu::Nvf4Plane) -> bool {
    nv4_stream_on() && p.words().is_some_and(|w| e.nvf4_gemm_stream_takes(w))
}

/// The first `rows` rows of the NVFP4 plane `p` for such a launch, into `y`.
pub(crate) fn stream_plane<'a>(
    p: &'a crate::gpu::Nvf4Plane,
    rows: usize,
    y: &'a mut CudaSlice<f32>,
) -> Result<crate::gpu::StreamPlane<'a>, GpuError> {
    let plane = p.words().ok_or_else(|| {
        GpuError::Unsupported("a stream over an NVFP4 plane that is not row-major".into())
    })?;
    Ok(crate::gpu::StreamPlane { plane, rows, y })
}

/// Whether the MTP head's passes read the 12-bit copies the verify keeps
/// (`DenseStage::draft_b12`, which `head_block` sets from this and the
/// head's planes and `draft_picks` read): the same rows the verify's twin
/// lands, off 0.77x the bf16 bytes. A draft only proposes, so its arm is
/// free to elect by bytes.
/// Default on; in a development build PADDOCK_Q4X_DRAFT_B12=0 is the A/B arm.
pub(crate) fn b12_draft_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        b12_on()
            && !matches!(
                paddock_models::dev_var!("PADDOCK_Q4X_DRAFT_B12").as_deref(),
                Ok("0") | Ok("off")
            )
    })
}

/// Whether a routed gate|up of three rows or more on the GEMV band - a
/// verify walk, a batched tick, an MTP head's pass - walks each expert's
/// slots in one CTA column off its rows staged once
/// ([`GpuExecutor::q4x_moe_gu_swiglu_grp`], slot 1177) instead of a column
/// per (token, pick) slot: several rows that pick one expert then stream its
/// rows once. Each slot is the same bits either way. Default on, on GB10
/// alone: an RTX PRO 6000 lost 1 % to it (`elected_on`), and other boards were
/// not measured. In a development build PADDOCK_Q38FN_GU_GROUP=0 is the A/B arm.
pub(crate) fn gu_group_on(e: &GpuExecutor) -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    elected_on(e, "gu")
        && *ON.get_or_init(|| {
            !matches!(
                paddock_models::dev_var!("PADDOCK_Q38FN_GU_GROUP").as_deref(),
                Ok("0") | Ok("off")
            )
        })
}

/// Whether a decode walk's routed NVFP4 or FP8 experts run as one launch that
/// reads an expert once ([`GpuExecutor::moe_band`], slots 1219 and 1220)
/// where the device elects it: the tick's row, a verify walk's and a batch's,
/// one class.
/// `PADDOCK_Q4X_NO_MOE_BAND=1` keeps gate|up and down apart.
pub(crate) fn moe_band_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_NO_MOE_BAND").is_none())
}

/// The routing front's arm for a verify walk ([`GpuExecutor::q4x_route_front`],
/// slot 1210): one launch for the router's rows-exact logits, the top-k and
/// the grouped gate|up's columns, each the three launches' bits.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RouteFront {
    /// the three launches
    Off,
    /// the front, on the f32 router plane
    F32,
    /// the front, on the router's bf16 image where the checkpoint stored it
    /// in bf16 (half the bytes, the same products), else the f32 plane
    Bf16,
    /// no front where a walk streams its dense planes: the router is one of
    /// them, in the launch of the shared expert's gate and up
    /// ([`MoeW::router_b8`]). Else `Bf16`
    Auto,
}

/// [`RouteFront`]: `Auto` by default. In a development build
/// PADDOCK_Q4X_ROUTE_FRONT=0 runs the three launches, =bf16 the front at
/// every width and =f32 that on the f32 plane - the A/B arms.
pub(crate) fn route_front_arm() -> RouteFront {
    use std::sync::OnceLock;
    static ARM: OnceLock<RouteFront> = OnceLock::new();
    *ARM.get_or_init(
        || match paddock_models::dev_var!("PADDOCK_Q4X_ROUTE_FRONT").as_deref() {
            Ok(v) if !matches!(v, "0" | "off" | "f32" | "bf16") => {
                tracing::warn!("PADDOCK_Q4X_ROUTE_FRONT={v:?} names no arm: the default stands");
                RouteFront::Auto
            }
            Ok("0") | Ok("off") => RouteFront::Off,
            Ok("f32") => RouteFront::F32,
            Ok("bf16") => RouteFront::Bf16,
            _ => RouteFront::Auto,
        },
    )
}

/// Whether a verify walk takes the front under `arm`. The default, `Auto`,
/// is elected on GB10, where the front was measured: another board keeps the
/// three launches, and with them the shape slot 1176 elects for its die,
/// until the front is measured there (the bits are the same either way). An
/// arm that only a development build can ask for runs on any board.
pub(crate) fn route_front_on(e: &GpuExecutor, arm: RouteFront) -> bool {
    match arm {
        RouteFront::Off => false,
        RouteFront::F32 | RouteFront::Bf16 => true,
        RouteFront::Auto => e.compute_capability() == (12, 1),
    }
}

/// Whether an exact walk runs the hyper-connection down's two segments (the
/// low-rank rows and the inject rows) and the low-rank rows' scale + silu as
/// one launch (slot 1175) instead of three; each row is the same bits either
/// way. Default on; in a development build PADDOCK_Q38FN_HCDN_2SEG=0 is the
/// A/B arm.
pub(crate) fn hc_down_2seg_exact_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            paddock_models::dev_var!("PADDOCK_Q38FN_HCDN_2SEG").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

pub(crate) fn exp_lt_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_EXP_CUBLASLT").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

pub(crate) fn dn_prenorm_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_DN_PN").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

pub(crate) fn router_fold_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_ROUTER_FOLD").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

pub(crate) fn fuse_sh_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_FUSE_SH").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

/// tcgen05 decode attention (pack slot 431, <256,6>). Rides only on e4m3
/// pools (the KV8 default, forward.rs `KV`). Default on where eligible;
/// `PADDOCK_Q38FN_ATTN_TC5=0` restores the SIMT fmha walk.
pub(crate) fn attn_tc5_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("PADDOCK_Q38FN_ATTN_TC5").as_deref(), Ok("0")))
}

pub(crate) fn sh2_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("PADDOCK_Q38FN_SH2").is_some_and(|v| v == "1"))
}

/// slot 562: fold `hc_mix` into the HC up plane's epilogue (n==1 decode lane).
/// Default on; `PADDOCK_Q38FN_FUSE_UPMIX=0` restores the up+mix pair.
pub(crate) fn fuse_upmix_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_FUSE_UPMIX").as_deref(),
            Ok("0")
        )
    })
}

/// The HC island (slots 571/572) - the rival's own mix structure: two low-M
/// GEMMs with fused epilogues. `PADDOCK_Q38FN_HC_ISLAND=0` pins the current
/// down/ks_combine/up chain.
pub(crate) fn hc_island_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    // DEFAULT off: the island measures +3.9% at c8 (686.3 vs 660.7) but its
    // output DIVERGES from the chain at every layer (hc_m relerr ~0.74 at the
    // very first attn pass), so that speed is on wrong math. Ruled out so far:
    // the xn mirror (a forced fresh cast diverges identically), graph capture
    // (NO_GRAPH is byte-identical), and both weight-prep kernels (load-time
    // self-check matches src/built exactly). The kernels themselves verify
    // end-to-end offline against an independent reference (mix relerr 1.9e-3,
    // inject 1.3e-3), so the fault is in what the walk hands them. Next step:
    // bisect by keeping the chain'''s down and swapping only the up.
    *ON.get_or_init(|| matches!(std::env::var("PADDOCK_Q38FN_HC_ISLAND").as_deref(), Ok("1")))
}

/// Route only the hc down plane through the low-M split-K gemm (the island's
/// one measured win, without the island's bolted-on inject gemm and casts).
/// `PADDOCK_Q38FN_HC_DOWN_P42=0` restores the 2seg MMA arm.
pub(crate) fn hc_down_p42_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_HC_DOWN_P42").as_deref(),
            Ok("0")
        )
    })
}

/// Block-per-row batched gemv for narrow-output planes (slot 565).
pub(crate) fn mrow_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    // MEASURED A LOSS at c8 (580.05/580.09 vs 607.34 with it off): a
    // block-per-row arm re-reads the whole activation matrix per output row -
    // 104 MB at batch 8 against the weight'''s 6.55 MB - which is exactly what
    // the tiled MMA arm stages in smem to avoid. Opt-in only.
    *ON.get_or_init(|| matches!(std::env::var("PADDOCK_Q38FN_MROW").as_deref(), Ok("1")))
}

/// Widest output the block-per-row batched arm takes (default 1024: above it
/// the tiled MMA arm has enough CTAs to fill the die).
pub(crate) fn mrow_max_out() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_MROW_MAX_OUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024)
    })
}

/// The bare bf16 bytes of a plane, where one exists (the slot-546 election
/// needs the raw pair).
pub(crate) fn plane_bytes(p: &DensePlane) -> Option<&QuantTensor> {
    match p {
        DensePlane::Bf16(w) | DensePlane::Dual { w, .. } => Some(w),
        _ => None,
    }
}

pub(crate) fn attn_fmha_sp() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_FMHA_SP")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&s| (2..=16).contains(&s))
            .unwrap_or(0)
    })
}

pub(crate) fn attn_fmha_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_ATTN_FMHA").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// The f16 lane's fine-M decode arm (batch 5..32). Default on since the
/// intra-pair park race was fixed; `PADDOCK_Q38FN_MMAF=0` declines it.
/// A/B pin for the pre-normed, P-split GDN walk (slot 596):
/// `PADDOCK_Q38FN_GDN_PN=0` puts the prefill recurrence back on the shipped
/// single-column walk. Its two dots re-associate across the split lanes, so
/// this is also how a numeric question about the recurrence gets bisected.
pub(crate) fn gdn_pn_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_GDN_PN").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// A/B pin for the REGISTER-TILED prefill MoE gate+up (slot 592):
/// `PADDOCK_Q38FN_MOE_TILE=0` puts the pair back on the grouped kernel. The
/// tile's f32 association differs from that kernel's (a thread owns whole
/// dots), so this is also how a numeric question gets bisected.
pub(crate) fn moe_tile_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_MOE_TILE").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// A/B pin for the expert-GROUPED prefill MoE gate+up (slot 586):
/// `PADDOCK_Q38FN_MOE_GRP=0` puts the routed pair back on the per-row kernel.
/// The two are bit-identical by construction, so this exists to price the
/// grouping and to bisect a pack, not to pick a regime.
pub(crate) fn moe_grp_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_MOE_GRP").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// A/B arm for the MXFP8 dense decode band: route batch 1 through the K-split
/// block-scale MMA (`f8_gemm_mma_ks`) instead of the row-per-block GEMV.
/// `PADDOCK_Q38FN_MXF8_KS=1`.
///
/// Asked because the GEMV grids one block per output row, which is the shape
/// the dense doctrine has already convicted on this die for bf16 (TGV's
/// 64-row tiles grid 160 CTAs on a 148-SM part and lose two waves of latency
/// to one wave of work). Measured on Mia's MXFP8 export: the 1-row forward
/// runs 44.5 ms against a 24.0 ms byte floor - 54% of bus - and the dense
/// planes are 4.14 GB of the 6.56 GB a token reads, so they are where that
/// deficit lives if it is a kernel-shape problem at all.
///
/// Off until it is elected in serving. The two arms are the same numbers by
/// construction, so this is a cost question, and this family has burned an
/// election taken from the wrong harness before (`spec_depth_cap`).
pub(crate) fn mxf8_ks_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_MXF8_KS").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

/// Lowest token-batch that takes the NVFP4 W4A4 routed pair (slot 631 + 408)
/// instead of the W4A16 GEMV: 8 on cc 12.0 (188 SMs), 32 elsewhere.
/// `PADDOCK_Q38FN_NVF4_BS_MIN=<n>` overrides.
///
/// A width gate, not a quality one: the bs pair is BM=32 TOKEN COLUMNS, so a
/// decode-width routing leaves a 32-wide block ~7.5% live (measured for the
/// _st arm) and the GEMV keeps that band until the BM=8 tiled twin lands. The
/// class change it does make is real and deliberate - W4A16 f32 activations
/// to W4A4 - and it is what modelopt's `group_nvfp4_routed_experts` declares
/// the export was quantized for.
pub(crate) fn nvf4_bs_min_rows(e: &GpuExecutor) -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<Option<usize>> = OnceLock::new();
    N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_NVF4_BS_MIN")
            .ok()?
            .parse()
            .ok()
    })
    .unwrap_or(match e.compute_capability() {
        (12, 0) => 8,
        _ => 32,
    })
}

/// Live streams from which an NVFP4 lane's verify walk takes the batched
/// tick's kernels instead of the one-row tick's (`DenseStage::row_exact`);
/// `None` where every width keeps the latter.
///
/// The exact twins read a plane once but reduce a row at a time, so a wide die
/// runs out of compute under them, and beside two streams or more they match
/// nothing that runs: the tick there is a batched one, whose planes are on the
/// tiles. Two RTX PRO 6000 (12.0), Qwen4-35B NVFP4, tok/s of a depth-2 round,
/// exact -> batched: 2 streams 566 -> 622, 4 861 -> 994, 6 855 -> 1410. From
/// 16 streams on its rows are that tick's bit for bit.
/// `PADDOCK_Q4X_VERIFY_WIDE=<n>` (0 = never) is the A/B.
pub(crate) fn verify_wide_from(e: &GpuExecutor) -> Option<usize> {
    use std::sync::OnceLock;
    static N: OnceLock<Option<usize>> = OnceLock::new();
    let set = N.get_or_init(|| std::env::var("PADDOCK_Q4X_VERIFY_WIDE").ok()?.parse().ok());
    match (set, e.compute_capability()) {
        (Some(0), _) => None,
        (Some(n), _) => Some(*n),
        (None, (12, 0)) => Some(2),
        (None, _) => None,
    }
}

/// Lowest batch that takes the block-scale MMA instead of the batched GEMV.
/// `PADDOCK_Q38FN_MXF8_MMA_MIN=<n>`, default 17 (i.e. the GEMV owns 2..=16,
/// which is all it is willing to serve).
///
/// This is the band the speculative verify runs in - a depth-3 round walks
/// n=4 - and the per-phase decode census says it is where this lane's deficit
/// lives: on Mia's MXFP8 export a 4-row walk spends 19.20 ms in GDN and 7.29
/// in attention, ~108 and ~82 GB/s against the MoE's 193 and the lm_head's
/// 234 on the same walk. Those two phases are exactly the MXFP8 dense planes,
/// so the question is whether the GEMV or the MMA owns 2..=16 - and the first
/// cut of that A/B answered nothing because it was gated on batch == 1, a
/// width the verify never uses.
pub(crate) fn mxf8_mma_min() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_MXF8_MMA_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| *n >= 2)
            .unwrap_or(17)
    })
}

/// One head pass for every slot's depth-1 draft (`mtp_draft_multi`); dev
/// switch `PADDOCK_Q38FN_MTP_MULTI=0` drafts slot by slot (the A/B leg).
pub(crate) fn mtp_multi_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_Q38FN_MTP_MULTI")
            .ok()
            .as_deref()
            != Some("0")
    })
}

/// Qwen4's speculation width cap (`spec_live_cap`): 32 live slots - the
/// depth-1 round's two rows a slot inside the 64-row budget `elect_spec_width`
/// sets - or `PADDOCK_Q4X_SPEC_LIVE_MAX=<n>` for the A/Bs.
pub(crate) fn q4x_spec_live_max() -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_Q4X_SPEC_LIVE_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32)
    })
}

/// Tokens between two of a reply's rolling checkpoints (stage F in
/// forward.rs): four 16-token pages on the lane they were measured on, Qwen4
/// on its NVFP4 lane (`elected`, `Qwen4ExpGpu::reply_ckpt_every`);
/// every page on the other lanes and boards until measured. In a development
/// build `PADDOCK_Q4X_REPLY_CKPT_PAGES=<n>` sets the page count on every lane;
/// 1 is the per-page cadence, for the A/B.
pub fn reply_ckpt_tokens(elected: bool) -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<Option<usize>> = OnceLock::new();
    let pinned = *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_Q4X_REPLY_CKPT_PAGES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&p| p >= 1)
    });
    let pages = pinned.unwrap_or(if elected { 4 } else { 1 });
    pages * crate::gpu_model::prefix_cache::BLOCK_TOKENS
}

/// A/B override for the elected speculative depth cap (`spec_depth_cap`),
/// `PADDOCK_Q38FN_SPEC_DEPTH=<n>`. Exists because that cap can only be elected
/// in serving on this family - the bare draft+verify harness inverts the
/// ordering, and an earlier cut of the election shipped depth 1 on the
/// harness's answer. Unset keeps the elected value.
pub(crate) fn spec_depth_override() -> Option<usize> {
    use std::sync::OnceLock;
    static D: OnceLock<Option<usize>> = OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_SPEC_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| *n >= 1 && *n <= 16)
    })
}

/// Opt-in: take the expert-grouped MoE arm at decode widths too, where the
/// rows are a speculative verify batch (K+1 consecutive positions of one
/// sentence) rather than unrelated tokens. `PADDOCK_Q38FN_MOE_GRP_DEC=1`.
///
/// Off by default until it is elected in serving - the grouped and pair
/// kernels are bit-identical, so this is purely a cost question, and this
/// family has already burned one election that was taken from a harness whose
/// ordering inverts the serving one (see `spec_depth_cap`). What the routing
/// census measured (2026-09-19, syn_128x128_c1, 23040 launches): the n 2..=8
/// band routes 35.5 rows to 26.3 distinct experts, so 26.0% of the pair
/// kernel's weight-window unpacks are repeats against a 2.5% chance baseline.
/// Whether collecting that beats the grouped arm's launch shape is what the
/// A/B answers.
pub(crate) fn moe_grp_decode_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_MOE_GRP_DEC").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

/// The tensor-core gate/up at prefill widths (`kq_moe_routed`, slot 601's
/// fused tail): `PADDOCK_Q38FN_MOE_MMA=0` keeps the register-tiled / grouped
/// gate/up and its separate quantize pass (A/B).
pub(crate) fn moe_mma_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_MOE_MMA").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// `PADDOCK_Q38FN_MOE_DOWN_MMA=0|off` keeps the routed down on the register
/// tile (slot 593, behind the unsort) when the tensor-core gate/up runs,
/// instead of the expert-major tensor-core down over its sorted rows (slot
/// 603). Dev instrument.
pub(crate) fn moe_down_mma_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_MOE_DOWN_MMA").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// `PADDOCK_Q38FN_GDN_SEG=0|off` keeps a 128-wide head's single-sequence
/// prefill walk on slot 596 instead of the segment-tiled walk (slot 604).
/// Dev instrument.
pub(crate) fn gdn_seg_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_GDN_SEG").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// `PADDOCK_Q38FN_ATTN_PF16=0|off` keeps the single-slot prefill attention on
/// the tiled f32 walk (`pd_attn_prefill`) instead of the f16 tensor-core
/// prefill (`pd_attn_prefill_f16`). Dev instrument.
pub(crate) fn attn_pf16_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_ATTN_PF16").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// `PADDOCK_Q38FN_HCUP_MIX=0|off` runs a prefill-width hyper-connection up
/// and its gated mix as two launches (pipe GEMM, then `q4x_hc_mix`) instead
/// of the fused tile (slot 605). Dev instrument.
pub(crate) fn hcup_mix_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_HCUP_MIX").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// `PADDOCK_Q38FN_HC_RN=0|off` keeps storing the normalized hyper-connection
/// state at prefill widths instead of rebuilding it inside its inject and up +
/// mix from the residual (slots 606 - 608). Dev instrument.
pub(crate) fn hc_rn_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_HC_RN").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// `PADDOCK_Q38FN_HC_INJ_FOLD=0|off` keeps a rebuilt mix's inject as its own
/// launch (slot 607) instead of folding it into the combine that precedes the
/// mix (slot 609). Dev instrument.
pub(crate) fn hc_inj_fold_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_HC_INJ_FOLD").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// The cp.async-pipelined mmq tile for Q8_0 dense planes above 64 rows
/// (`kq_matmul`): `PADDOCK_Q38FN_Q8_PIPE=0` keeps the plain tile (A/B).
pub(crate) fn q8_pipe_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_Q8_PIPE").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// The widest walk whose hyper-connection down reads mmq rows the preceding
/// combine emitted (slot 602): the rows are one group that must exist before
/// the down runs, 11.5 KB a row on Flash-Next (47 MB at this cap), so wider
/// walks keep the separate quantize.
pub(crate) const HC_PREQ_MAX_ROWS: usize = 4096;

/// `PADDOCK_Q38FN_HC_PREQ=0` keeps the separate quantize ahead of the hc down
/// (A/B for slot 602).
pub(crate) fn hc_preq_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_HC_PREQ").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// Bytes of the group-laid mmq rows for `rows` rows of an `in_dim`-wide input.
pub(crate) fn hc_preq_bytes(in_dim: usize, rows: usize) -> usize {
    in_dim.div_ceil(128) * rows.next_multiple_of(128) * 144
}

/// Rows `kq_matmul`'s > 64-row Q8_0 rung stages per launch: as many as the
/// stage's mmq buffer holds for this input width (at least `KQ_TILE_ROWS`).
/// A pipe launch is flat in rows until its tiles fill the die, and no plane
/// shape measured slower as one launch than as 512-row chunks
/// (`bench/hcdown_gb10_bench.cu`, GB10: [2560 -> 512] 38 us vs 74 at 992
/// rows, [2560 -> 640] 40 vs 74, [640 -> 2560] 68 vs 80, [6144 -> 2560] 351 vs
/// 369, [2560 -> 6144] 351 vs 367; all byte-identical, the element K order is
/// tile-invariant). `PADDOCK_Q38FN_Q8_WIDE_LAUNCH=0` keeps the 512-row step.
pub(crate) fn q8_launch_rows(in_dim: usize, yq_len: usize) -> usize {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_Q8_WIDE_LAUNCH")
                .ok()
                .as_deref(),
            Some("0") | Some("off")
        )
    });
    if !on {
        return KQ_TILE_ROWS;
    }
    ((yq_len / (in_dim.div_ceil(128) * 144)) & !127).max(KQ_TILE_ROWS)
}

/// Prefix-cache checkpoints taken inside the prefill walk (`prefill_from`):
/// `PADDOCK_Q38FN_INWALK_CKPT=0` walks the cut chunks instead (A/B).
/// Prompt rows one mixed tick carries while decode rows ride it (see
/// forward/chunked.rs). Every rider waits the whole tick for its next token,
/// and this lane prefills at a few hundred rows a second on GB10, so the
/// scheduler's 8K-row budget (elected for qwen35) made one ~3.5K admission
/// one ~10 s tick. Elected on GB10 (UD-IQ3_XXS, MTP drafter, 4K x 32 slots,
/// 2026-09-23), c8 of 1000-token prompts x 256 out, one leg each:
///
///   span      tok/s  TTFT p50/p90   gap p99/max
///   blocking  29.8   2.7 / 15.6 s   1.9 / 13.6 s   (the classic wave)
///   256       27.5   7.0 / 14.4     0.8 / 1.0
///   512       27.0   6.3 / 18.2     1.35 / 1.55
///   1024      29.9   4.1 / 13.7     1.4 / 1.9
///
/// 1024 holds the blocking lane's throughput and cuts its worst stall 7x;
/// at c32 (same shape) it takes TTFT p50 44.6 -> 7.9 s and the worst gap
/// 45.0 -> 2.5 s at 50.6 -> 52.9 tok/s. It is still a TIME of 4-5 s when a
/// span is a full 1024 rows (a long prompt, ~250 rows/s here). Narrower
/// spans buy that back at a TTFT and throughput cost - a rider on a mixed
/// tick decodes one token where a decode tick speculates (spec-in-mixed is
/// the lever that would change the trade).
///
/// The span is a TIME as much as a row count, and Qwen4-35B-A3B prefills
/// ~10x faster than the 125B it was elected on: when this was chosen its
/// 1024-row tick took ~0.4 s and a whole 4096-row walk ~1.1 s, the ~1 s a full
/// tick holds a rider on the other lanes. So Qwen4 takes that 4096-row walk as
/// its span (the pacer's knee and depth trims still apply from there): a
/// burst's prompts ingest at the walk's rate instead of 1024-row ticks at ~2/3
/// of it. The span stays there where the walk itself is wider ([`walk_rows`]):
/// it is the time a row in a mixed tick is held. Beside a decode lane it holds
/// nobody for long ([`span_rows`]), and a riderless tick takes the whole walk
/// either way.
/// `PADDOCK_Q38FN_CHUNK_ROWS` overrides (A/B sweeps).
const CHUNK_ROWS_DEFAULT: usize = 1024;
const CHUNK_ROWS_QWEN4: usize = 4096;
pub(crate) fn chunk_rows(qwen4: bool, walk_rows: usize) -> usize {
    chunk_rows_pin().unwrap_or(if qwen4 {
        walk_rows.min(CHUNK_ROWS_QWEN4)
    } else {
        CHUNK_ROWS_DEFAULT
    })
}

/// Prompt rows of a span that runs beside a decode lane (forward/lane.rs): a
/// whole walk's on Qwen4. The lane's launches wait for an SM and not for the
/// span's, since the blocks of the span's long launches leave theirs after a
/// task each (`SPAN_STAY`; the linear attention's stay, on 32 SMs), so a wide
/// span costs the streams little and its prompts the walk's fixed part once
/// for twice the rows. Whoever needs the span done first waits longer: a prompt
/// that comes in meanwhile, a forward call the lane does not serve. That was
/// measured on GB10, the one board whose walk is wider than 4096 rows
/// ([`walk_rows`]): elsewhere a whole walk is the span a mixed tick takes.
/// [`chunk_rows`]' override is this one's too.
pub(crate) fn span_rows(qwen4: bool, walk_rows: usize) -> usize {
    chunk_rows_pin().unwrap_or(if qwen4 { walk_rows } else { CHUNK_ROWS_DEFAULT })
}

fn chunk_rows_pin() -> Option<usize> {
    use std::sync::OnceLock;
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_Q38FN_CHUNK_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| (16..=8192).contains(&n))
    })
}

/// The most rows one device walk of this lane carries - the size of every
/// per-row scratch plane (activations, MoE routing, the indexer planes).
/// It used to be the context (`max_ctx`), which made the lane cost ~1 MB of
/// scratch per token of context (measured on GB10, UD-IQ3_XXS: 8K left 51 GB,
/// 16K 43 GB, 32K 28 GB; 262K ran the box out of memory, 2026-09-24) - so a
/// long context could not load at all. Now a read longer than this walks in
/// pieces of it (`forward::piece_bound`: the single-slot prefill and the
/// chunked tick alike, each from the read's own first row), and the
/// context costs only its KV, state and index caches. 4096 is the envelope
/// the lane was built and measured in (the 4K x 32 serving config, whose
/// scratch this equals). `PADDOCK_Q38FN_WALK_ROWS` overrides (sweeps);
/// multiples of 16 only (a walk boundary is a KV page boundary).
///
/// Qwen4 35B-A3B over NVFP4 experts on GB10 (`wide`) walks the tick's whole
/// row budget (the service's `prefill_tick_rows`, 8192): a walk streams every
/// touched expert's planes once however many rows ride it, and half the walks
/// is half that traffic. Beside riders a mixed tick's span stays 4096 rows
/// ([`chunk_rows`]); beside a decode lane it is the walk ([`span_rows`]).
/// Measured on GB10 alone, so the load asks for the wide
/// walk there only: other boards keep 4096 until measured, and so does a load
/// over a GGUF's k-quant experts, which the wide walk read slower. A load whose
/// KV pool needs the memory of the wider walk's planes has 4096 too.
const WALK_ROWS_DEFAULT: usize = 4096;
const WALK_ROWS_WIDE: usize = 8192;
pub(crate) fn walk_rows(wide: bool) -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<Option<usize>> = OnceLock::new();
    V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_Q38FN_WALK_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| (256..=65536).contains(&n) && n.is_multiple_of(16))
    })
    .unwrap_or(if wide {
        WALK_ROWS_WIDE
    } else {
        WALK_ROWS_DEFAULT
    })
}

/// Chunked prefill (forward/chunked.rs): admissions ride the decode walk a
/// budgeted span per tick instead of a blocking wave. DEFAULT on;
/// `PADDOCK_Q38FN_NO_CHUNKED=1` pins the classic wave for A/B.
pub(crate) fn chunked_prefill_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q38FN_NO_CHUNKED").is_none())
}

/// The prefill MoE pair's partials in f32 instead of f16 (slots 1073-1074,
/// forward/moe_q8.rs) - `PADDOCK_Q4X_MOE_PART_F32=1`, for A/B.
pub(crate) fn moe_part_f32() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_MOE_PART_F32").is_some())
}

/// A mixed tick's decode rows run as their own decode tick ahead of the
/// prompt spans' walk (forward/chunked.rs). DEFAULT on;
/// `PADDOCK_Q4X_BAND_FUSED=1` puts them back in the spans' walk for A/B.
pub(crate) fn mixed_band_fused() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_BAND_FUSED").is_some())
}

pub(crate) fn inwalk_ckpt_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_INWALK_CKPT").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

pub(crate) fn mmaf_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_MMAF").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// Whether a verify walk forks its MoE layers' shared expert onto the side
/// stream (forward.rs, `moe_fork_ok`) - the same kernels, so the same bits;
/// default on; in a development build PADDOCK_Q38FN_VERIFY_FORK=0 keeps it on
/// the walk's stream.
pub(crate) fn verify_fork_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            paddock_models::dev_var!("PADDOCK_Q38FN_VERIFY_FORK").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// Whether a verify walk forks its GDN and attention layers' side branches
/// as a decode tick does (forward.rs, `mix_fork_ok`): GDN's z and alpha ||
/// beta, the attention's k and v with their norm, rope and cache appends,
/// beside the main projection - the same kernels on the same inputs, so the
/// same bits. Default on; in a development build
/// PADDOCK_Q38FN_VERIFY_MIX_FORK=0 keeps them on the walk's stream.
pub(crate) fn verify_mix_fork_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            paddock_models::dev_var!("PADDOCK_Q38FN_VERIFY_MIX_FORK").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// Whether a prompt walk's GDN gate projection runs beside the recurrence
/// rather than beside the q|k|v one (`PADDOCK_Q4X_GDN_LATE_Z=0/1`, an A/B).
fn gdn_late_z() -> bool {
    paddock_models::dev_var!("PADDOCK_Q4X_GDN_LATE_Z").as_deref() != Ok("0")
}

pub(crate) fn gdn_fork_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_FORK").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// Kill switch for the fused scale+silu epilogue (slot 520).
fn fuse_silu_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("PADDOCK_Q38FN_FUSESILU").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// Widest batch that routes to the multi-row narrow-K arm (slot 522).
///
/// MEASURED CEILING, not a guess. The arm carries BT = 8 accumulators per warp,
/// so a batch wider than 8 costs it one extra WEIGHT read per 8-row group,
/// while the stock path above 8 is the tile GEMM, which reads the weight once.
/// (On GB10 the deep, wide planes and Qwen4-35B-A3B's hyper-connection up go in
/// groups of 16 to 32 rows past 8 now: gemm/bf16_dense.cuh. The figures here are
/// from before that.)
/// At batch 32: arm 321.9 tok/s against the tile GEMM's 479.7. Below the tile
/// GEMM's window the stock fallback is `pd_bf16_gemv_mr_f32` and the arm wins
/// (c4 150.9 -> 170.7, c8 172.5 -> 201.6). `PADDOCK_Q38FN_NKMR=0` disables it.
/// Top of the batch window the narrow-K multi-row GEMV arm serves. DEFAULT 1
/// - i.e. batch 1 only.
///
/// It was 8, from a sweep taken before the routed MoE moved to the fp4
/// tensor-core lane, and the decode-cadence profile at c8 says what that costs
/// now: `bf16_gemv_nk_mr` 13.85 ms/tick and `bf16_gemv_mr` 5.56 - 19.4 ms of a
/// 34.4 ms busy tick - where the same planes at c32 cost 7.08 ms on the
/// tensor-core tile with four times the rows. Same-load width sweep, ms/step,
/// both GEMV arms on -> both off:
///
///   c1 8.93 -> 8.92   c4 16.31 -> 13.77   c8 24.09 -> 16.70 (+44%)
///   c16 22.90 -> 22.44   c32 28.29 -> 28.48   (16/32 never used the arm)
///
/// It also explained the ladder's shape: c8 served a 21.6 ms ITL against
/// c32's 14.5 with a QUARTER of the rows.
fn nk_gemv_max_batch() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_NKMR")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

/// Whether this family's dense planes take the multi-row GEMV band (2..=8) at
/// all. Default off - see `nk_gemv_max_batch` for the measurement.
/// `PADDOCK_Q38FN_MR=1` restores it (the A/B arm).
fn mr_band_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_MR").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

/// Whether an election first measured on GB10 (cc 12.1) holds on this card.
///
/// On the RTX PRO 6000 (12.0), Qwen4-35B NVFP4 over HTTP with speculation, one
/// at a time on top of the pack's verify twins: `depth` takes one stream from
/// 218 to 293 tok/s, `fork` 5 % more (eight streams 448 -> 465 in total),
/// `keep` with `share` a 23k-token prompt's stream from 220 to 264. `gu` lost
/// 1 % there and `b12` won 1 % for a second copy of its planes: both stay off.
/// `PADDOCK_Q4X_ELECT=<name,..|all>` tries one where it is off.
pub(super) fn elected_on(e: &GpuExecutor, name: &str) -> bool {
    let here = match e.compute_capability() {
        (12, 1) => true,
        (12, 0) => matches!(name, "depth" | "fork" | "keep" | "share"),
        _ => false,
    };
    here || paddock_models::dev_var!("PADDOCK_Q4X_ELECT")
        .is_ok_and(|v| v.split(',').any(|x| x == name || x == "all"))
}

/// Whether a row segment of a dense plane takes the MMA tile at 2+ rows, on
/// the dies it was measured on. On sm_120 (RTX PRO 6000 Max-Q, 188 SMs) the
/// multi-row GEMV under it cost the hyper-connection down 83 us a mix at 8
/// rows against 10 at one; Qwen4-35B NVFP4 decode, whole model, GEMV -> tile:
/// 4 streams 374 -> 509 tok/s, 8 streams 526 -> 813.
/// `PADDOCK_Q38FN_SEG_TILE=1|0` for the A/B.
fn segment_on_tile(cc: (u32, u32)) -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<Option<bool>> = OnceLock::new();
    ON.get_or_init(|| {
        let v = std::env::var("PADDOCK_Q38FN_SEG_TILE").ok()?;
        Some(v != "0")
    })
    .unwrap_or(matches!(cc, (12, 0 | 1)))
}

fn nk_gemv_min_out() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PADDOCK_Q38FN_NKGEMV_MINOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            // 8 warps/block * 148 SMs on this die: the smallest out_dim that
            // gives the arm one block per SM. SWEPT: 512 -> 9.6 ms/tok,
            // 1184 -> 9.2, 1280 -> 9.2, 2048 -> 9.2. Below a full wave the
            // arm's grid starves (out=640 gives 80 blocks) and it loses to
            // the stock GEMV, which keeps one block per output row.
            .unwrap_or(1184)
    })
}

fn nk_gemv_max_in() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(
        || match std::env::var("PADDOCK_Q38FN_NKGEMV").ok().as_deref() {
            // MEASURED default: unbounded. With the out_dim floor below doing the
            // real gating, every wide-out decode plane wins on the arm
            // (10.6 -> 9.6 ms/tok). An in_dim ceiling only ever cost throughput
            // here; it stays configurable because it is the knob that isolates the
            // arm from the floor when a shape misbehaves.
            None => usize::MAX,
            Some("off") => 0,
            Some(v) => v.parse().unwrap_or_else(|_| {
                panic!("PADDOCK_Q38FN_NKGEMV: want an in_dim bound or `off`, got {v:?}")
            }),
        },
    )
}

/// Per-site witness of the dense election (diagnostic only, off by default).
///
/// The census-by-grid-shape approach mis-attributes planes whose grids
/// collide, so the lane a plane actually takes is recorded at its CALL SITE
/// instead: `#[track_caller]` carries the forward.rs line through, and each
/// distinct (site, shape, batch, arm) is printed once.
/// `PADDOCK_Q38FN_DENSE_WITNESS=1`.
pub(crate) fn dense_witness_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("PADDOCK_Q38FN_DENSE_WITNESS").ok().as_deref(),
            Some("1") | Some("on")
        )
    })
}

pub(crate) fn witness_once(tag: &'static str, batch: usize, n: usize, k: usize) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    if !dense_witness_on() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<(&'static str, usize, usize, usize)>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let _ = (batch, n, k);
    if seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((tag, 0, 0, 0))
    {
        eprintln!("[arm] {tag} batch={batch} n={n} k={k}");
    }
}

pub(crate) fn dense_site(
    site: &'static std::panic::Location<'static>,
    in_dim: usize,
    out_dim: usize,
    batch: usize,
    arm: &'static str,
) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    if !dense_witness_on() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<(u32, usize, usize, usize, &'static str)>>> =
        OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let key = (site.line(), in_dim, out_dim, batch, arm);
    if seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key)
    {
        eprintln!(
            "[dense-site] {}:{} in={in_dim} out={out_dim} batch={batch} arm={arm}",
            site.file().rsplit('/').next().unwrap_or(site.file()),
            site.line()
        );
    }
}

/// The bf16 dense election, shared by the `Bf16` and `Dual` planes so the two
/// cannot drift: a sub-threshold `Dual` call must be byte-for-byte the route
/// `Bf16` would have taken.
#[track_caller]
fn bf16_matmul(
    e: &GpuExecutor,
    w: &QuantTensor,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    batch: usize,
) -> Result<(), GpuError> {
    let site = std::panic::Location::caller();
    // EXPERIMENT ceiling probe: the whole bf16 decode band through cuBLASLt.
    if exp_lt_on() && batch >= 2 && e.exp_lt_gemm(&w.bytes, x, y, w.dims[0], w.dims[1], batch)? {
        dense_site(site, w.dims[0], w.dims[1], batch, "EXP_cublasLt");
        return Ok(());
    }
    // Narrow-K arm (slot 518). The stock GEMV walks each output
    // row as `base = tid*16` over 128 threads, which assumes
    // in_dim >= 2048, and gives every row its own block. The
    // hyper-connection up plane is [in=320, out=10240]: 20 of 128
    // threads load and the launch is 10240 blocks of 640 B -
    // measured 570 GB/s against 3199 GB/s this same kernel gets on
    // the lm_head. Election is by SHAPE and scoped to this model.
    // The arm gives each output row one warp and packs 8 rows per
    // block, so out_dim < 8*148 cannot fill this die: measured, the
    // hc down plane [in=10240, out=324] collapses to 41 blocks and
    // routing it here costs more than the whole arm wins. Hence a
    // floor on out_dim, not just a ceiling on in_dim.
    let shaped = w.dims[0] <= nk_gemv_max_in() && w.dims[1] >= nk_gemv_min_out();
    if shaped {
        if batch == 1 {
            if e.bf16_gemv_nk(w, None, x, y)? {
                dense_site(site, w.dims[0], w.dims[1], batch, "bf16_gemv_nk");
                return Ok(());
            }
        } else if batch <= nk_gemv_max_batch() {
            // batch > 1 without this lands on pd_bf16_gemv_mr_f32 at
            // ~39 us a launch, which is why the batched tick carried
            // none of this lane's single-row speedup.
            if e.bf16_gemv_nk_mr(w, x, y, batch)? {
                dense_site(site, w.dims[0], w.dims[1], batch, "bf16_gemv_nk_mr");
                return Ok(());
            }
        }
    }
    if mr_band_enabled() {
        dense_site(site, w.dims[0], w.dims[1], batch, "bf16_gemm(mr)");
        e.bf16_gemm(w, None, x, y, batch)
    } else {
        dense_site(site, w.dims[0], w.dims[1], batch, "bf16_gemm_tile");
        e.bf16_gemm_tile(w, None, x, y, w.dims[1], batch)
    }
}

impl DensePlane {
    /// Whether a row-exact walk serves this plane in one multi-row twin launch
    /// (a bf16 plane on a pack with the twins) rather than by its one-row
    /// entry, row by row through the stage's single-row staging. The staging
    /// is one pair of buffers, and a row's copies into it and out of it go on
    /// the walk's own stream whichever stream the launches are on: a pass puts
    /// a branch on the side stream only where this holds for its planes.
    /// The passes hold themselves to it: `DenseStage::forked`.
    pub fn exact_twin(&self, e: &GpuExecutor) -> bool {
        matches!(self, DensePlane::Bf16(_) | DensePlane::Dual { .. }) && e.has_bf16_exact_twins()
    }

    /// `y = W x` over `batch` rows. Same operand convention as the bf16 lane:
    /// `x` is `[batch, in_dim]`, `y` is `[batch, out_dim]`.
    #[track_caller]
    /// True when this plane's > 64-row Q8_0 pipe rung can run off mmq rows a
    /// quantizing combine already emitted ([`Self::matmul_preq_mmq`]). The one
    /// predicate both the producer and the consumer read, so the combine never
    /// quantizes rows nothing takes (the dead-Q8-quant trap), and it
    /// names every term `kq_matmul`'s own rung checks so the two routes launch
    /// the same pipe.
    pub fn takes_preq_mmq(&self, e: &GpuExecutor, batch: usize, stage: &DenseStage) -> bool {
        matches!(self, DensePlane::Kq { w: QuantW::Q8(_), in_dim, .. } if in_dim.is_multiple_of(128))
            && (batch > 64 || stage.inv)
            && batch <= HC_PREQ_MAX_ROWS
            && !stage.row_exact
            && hc_preq_enabled()
            && q8_pipe_enabled()
            && e.has_q8_0_gemm_mmq()
            && e.has_q8_0_gemm_mmq_pipe()
            && e.has_q4x_combine_norm_q8mmq()
            && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_Q8_TILE").is_none()
    }

    /// The > 64-row Q8_0 pipe rung off `yq` rows already in the mmq layout for
    /// the whole walk (one group padded to 128 rows - what
    /// `q4x_combine_norm_q8mmq` emits for the hyper-connection down), as one
    /// launch. On a 320-wide plane the 128x128 pipe tiles do not fill a
    /// 48-SM die, so one launch over every row costs what a 512-row chunk
    /// does (`bench/hcdown_gb10_bench.cu`: 155 us at 512 and at 1024 rows,
    /// 304 as two chunks); the element K order is tile-invariant, so it is
    /// bit-identical to `kq_matmul`'s chunked launches. `Ok(false)` when the
    /// rung does not apply - the caller then takes [`Self::matmul`].
    pub fn matmul_preq_mmq(
        &self,
        e: &GpuExecutor,
        yq: &CudaSlice<u8>,
        y: &mut CudaSlice<f32>,
        batch: usize,
        stage: &DenseStage,
    ) -> Result<bool, GpuError> {
        if !self.takes_preq_mmq(e, batch, stage) {
            return Ok(false);
        }
        let DensePlane::Kq {
            w: QuantW::Q8(q),
            in_dim,
            ..
        } = self
        else {
            return Ok(false);
        };
        if yq.len() < hc_preq_bytes(*in_dim, batch) {
            return Ok(false);
        }
        e.q8_0_gemm_mmq_pipe_rows(q, yq, 0, y, 0, batch)?;
        Ok(true)
    }

    /// [`Self::matmul_preq_mmq`] for a joint per-pair projection (rows in
    /// pairs of `seg`-row segments [a | b], attention's per-head q | gate)
    /// landing split: the a rows in `ya`, the b rows in `yb` (slot 1082). The
    /// same launch and values as the pipe, at the split's addresses -
    /// `Ok(false)` when the rung does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_preq_mmq_2seg(
        &self,
        e: &GpuExecutor,
        yq: &CudaSlice<u8>,
        ya: &mut CudaSlice<f32>,
        yb: &mut CudaSlice<f32>,
        seg: usize,
        batch: usize,
        stage: &DenseStage,
    ) -> Result<bool, GpuError> {
        if !self.takes_preq_mmq(e, batch, stage) || !e.has_q8_0_gemm_mmq_pipe_2seg() {
            return Ok(false);
        }
        let DensePlane::Kq {
            w: QuantW::Q8(q),
            in_dim,
            ..
        } = self
        else {
            return Ok(false);
        };
        if yq.len() < hc_preq_bytes(*in_dim, batch)
            || seg == 0
            || !q.dims[1].is_multiple_of(2 * seg)
        {
            return Ok(false);
        }
        e.q8_0_gemm_mmq_pipe_2seg(q, yq, ya, yb, seg, batch)?;
        Ok(true)
    }

    /// A hyper-connection up plane ([lowrank -> hc * hidden] Q8_0) and its
    /// gated mix in one launch a chunk (slot 605): `out[rows][hidden]` is what
    /// [`Self::matmul`] into a gate plane followed by `q4x_hc_mix(xn, gate)`
    /// writes, byte for byte, but the [rows][hc * hidden] gate plane never
    /// lands. The same > 64-row pipe rung and chunking `kq_matmul` takes;
    /// `Ok(false)` when it does not apply - the caller then runs the two
    /// launches.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_hcmix(
        &self,
        e: &GpuExecutor,
        x: &CudaSlice<f32>,
        xn: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        hc: usize,
        hidden: usize,
        stage: &mut DenseStage,
    ) -> Result<bool, GpuError> {
        let DensePlane::Kq {
            w: QuantW::Q8(q),
            in_dim,
            ..
        } = self
        else {
            return Ok(false);
        };
        let in_dim = *in_dim;
        let mmq_rows = in_dim.div_ceil(128) * KQ_TILE_ROWS * 144;
        if !((batch > 64 || stage.inv)
            && hc == 4
            && hidden.is_multiple_of(8)
            && q.dims[1] == hc * hidden
            && in_dim.is_multiple_of(32)
            && !stage.row_exact
            && stage.yq.len() >= mmq_rows
            && hcup_mix_enabled()
            && q8_pipe_enabled()
            && e.has_q8_0_gemm_mmq()
            && e.has_q8_0_gemm_mmq_pipe_hcmix()
            && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_Q8_TILE").is_none())
        {
            return Ok(false);
        }
        let step = q8_launch_rows(in_dim, stage.yq.len());
        let mut off = 0;
        while off < batch {
            let rows = (batch - off).min(step);
            e.quantize_q8_mmq_rows(x, off, &mut stage.yq, in_dim, rows)?;
            e.q8_0_gemm_mmq_pipe_hcmix_rows(q, &stage.yq, xn, out, off, rows, hidden)?;
            off += rows;
        }
        Ok(true)
    }

    /// Whether [`Self::matmul_hcmix_rn`] takes this plane at `batch` rows: the
    /// [`Self::matmul_hcmix`] rung in one launch (the rebuild's 1/rms tail is
    /// indexed from row 0) with the pack's rebuild slots present. A combine
    /// reads this before it decides not to store the normalized state, so a
    /// reader that would decline never meets a state that is not there.
    pub fn takes_hcmix_rn(
        &self,
        e: &GpuExecutor,
        batch: usize,
        hc: usize,
        hidden: usize,
        stage: &DenseStage,
    ) -> bool {
        let DensePlane::Kq {
            w: QuantW::Q8(q),
            in_dim,
            ..
        } = self
        else {
            return false;
        };
        let in_dim = *in_dim;
        (batch > 64 || stage.inv)
            && hc == 4
            && hidden.is_multiple_of(8)
            && q.dims[1] == hc * hidden
            && in_dim.is_multiple_of(32)
            && !stage.row_exact
            && stage.yq.len() >= in_dim.div_ceil(128) * KQ_TILE_ROWS * 144
            && q8_launch_rows(in_dim, stage.yq.len()) >= batch
            && hcup_mix_enabled()
            && hc_rn_enabled()
            && q8_pipe_enabled()
            && e.has_q8_0_gemm_mmq()
            && e.has_q4x_hc_rebuild()
            && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_Q8_TILE").is_none()
    }

    /// [`Self::matmul_hcmix`] over the normalized state REBUILT from the
    /// residual `h` and `aux` = [norm_w | 1/rms] (slot 608), byte-identical to
    /// it over the stored state. `Ok(false)` when [`Self::takes_hcmix_rn`]
    /// declines.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_hcmix_rn(
        &self,
        e: &GpuExecutor,
        x: &CudaSlice<f32>,
        h: crate::gpu::HcPlane<'_>,
        aux: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        bi_q: Option<&mut CudaSlice<u8>>,
        batch: usize,
        hc: usize,
        hidden: usize,
        stage: &mut DenseStage,
    ) -> Result<bool, GpuError> {
        if !self.takes_hcmix_rn(e, batch, hc, hidden, stage) {
            return Ok(false);
        }
        let DensePlane::Kq {
            w: QuantW::Q8(q),
            in_dim,
            ..
        } = self
        else {
            return Ok(false);
        };
        e.quantize_q8_mmq_rows(x, 0, &mut stage.yq, *in_dim, batch)?;
        // the output's mmq rows too, when the sublayer will take them
        stage.bi_q_ready = false;
        if let (Some(bq), crate::gpu::HcPlane::F16(h16)) = (bi_q, &h)
            && e.has_q8_0_gemm_mmq_pipe_hcmix_rn_biq()
            && batch <= HC_PREQ_MAX_ROWS
            && hidden.is_multiple_of(128)
            && bq.len() >= hc_preq_bytes(hidden, batch)
        {
            e.q8_0_gemm_mmq_pipe_hcmix_rn_biq(q, &stage.yq, h16, aux, out, bq, batch, hidden)?;
            stage.bi_q_ready = true;
            return Ok(true);
        }
        e.q8_0_gemm_mmq_pipe_hcmix_rn(q, &stage.yq, h, aux, out, batch, hidden)?;
        Ok(true)
    }

    /// The plane's (in_dim, out_dim).
    pub fn in_out(&self) -> (usize, usize) {
        match self {
            DensePlane::Bf16(w) => (w.dims[0], w.dims[1]),
            DensePlane::Dual {
                in_dim, out_dim, ..
            }
            | DensePlane::F16 {
                in_dim, out_dim, ..
            }
            | DensePlane::F8Row {
                in_dim, out_dim, ..
            }
            | DensePlane::Mxf8 {
                in_dim, out_dim, ..
            }
            | DensePlane::Kq {
                in_dim, out_dim, ..
            } => (*in_dim, *out_dim),
        }
    }

    /// Whether a `batch`-row call reads this plane's image
    /// (`DenseClass::Nvf4`, `DenseClass::B8`): where its rows are the decode
    /// band's ([`DenseStage::band_rows`]). Where it does, [`Self::matmul`] is
    /// the plane's reader and no fused bf16 rung may take its place - a tick
    /// and a verify row would part.
    pub(crate) fn reads_image(&self, stage: &DenseStage, batch: usize) -> bool {
        matches!(
            self,
            DensePlane::Dual { nv4: Some(_), .. } | DensePlane::Dual { b8: Some(_), .. }
        ) && stage.band_rows(batch)
    }

    /// The plane's NVFP4 image, where it has one.
    pub(crate) fn nv4(&self) -> Option<&crate::gpu::Nvf4Plane> {
        match self {
            DensePlane::Dual { nv4, .. } => nv4.as_deref(),
            _ => None,
        }
    }

    /// The image a `batch`-row call streams ([`GpuExecutor::nvf4_gemm_stream`]),
    /// NVFP4 or B8, where it reads one so.
    pub(crate) fn streamed(
        &self,
        e: &GpuExecutor,
        stage: &DenseStage,
        batch: usize,
    ) -> Option<crate::gpu::PlaneWords<'_>> {
        match self {
            _ if !self.reads_image(stage, batch) => None,
            DensePlane::Dual { nv4: Some(p), .. } => {
                nv4_stream_plane(e, p).then(|| p.words()).flatten()
            }
            // (the stream is the format's one reader)
            DensePlane::Dual { b8: Some(p), .. } => Some(p.words()),
            _ => None,
        }
    }

    /// Up to three planes over the same rows `x` in one launch, each into its
    /// own plane: apart, every one costs a launch's start, which for the narrow
    /// ones is most of it. The same bits. `Ok(false)` where the walk does not
    /// stream them all ([`Self::streamed`]), nothing run.
    #[track_caller]
    pub(crate) fn matmul_together(
        e: &GpuExecutor,
        planes: &mut [(&DensePlane, &mut CudaSlice<f32>)],
        x: &CudaSlice<f32>,
        batch: usize,
        stage: &mut DenseStage,
    ) -> Result<bool, GpuError> {
        Self::matmul_behind(e, None, planes, x, batch, stage)
    }

    /// [`Self::matmul_together`] with `lead` the first of the launch: a plane
    /// that is its image and nothing else ([`MoeW::router_b8`]).
    #[track_caller]
    pub(crate) fn matmul_behind(
        e: &GpuExecutor,
        lead: Option<crate::gpu::StreamPlane<'_>>,
        planes: &mut [(&DensePlane, &mut CudaSlice<f32>)],
        x: &CudaSlice<f32>,
        batch: usize,
        stage: &mut DenseStage,
    ) -> Result<bool, GpuError> {
        let site = std::panic::Location::caller();
        let out = planes.iter().map(|p| p.0.in_out().1).sum::<usize>()
            + lead.as_ref().map_or(0, |p| p.rows);
        let mut list = Vec::with_capacity(planes.len() + 1);
        list.extend(lead);
        for (p, y) in planes.iter_mut() {
            match p.streamed(e, stage, batch) {
                Some(words) => {
                    list.push(crate::gpu::StreamPlane::whole(words, y));
                }
                _ => return Ok(false),
            }
        }
        if !e.nvf4_gemm_stream_takes_all(&list) {
            return Ok(false);
        }
        dense_site(
            site,
            x.len() / batch.max(1),
            out,
            batch,
            "gemm_stream, together",
        );
        e.nvf4_gemm_stream(&mut list, x, batch, &mut stage.rooms)?;
        Ok(true)
    }

    /// The room of the plane's [`Self::best`], where it has a copy: what a
    /// stream's `DenseStage::best` holds.
    pub(crate) fn best_room(&self, e: &GpuExecutor) -> Result<Option<CudaSlice<u8>>, GpuError> {
        match self {
            DensePlane::Dual { copy: Some(c), .. } => e.head_pick_room(c).map(Some),
            _ => Ok(None),
        }
    }

    /// The best of each of the rows `x` over the output head's first `vocab`
    /// outputs, a margin a row (`GpuExecutor::head_pick`; an id that the copy
    /// puts under it is missed): the ids and the bits
    /// [`Self::matmul`]'s logits have, with none of the other logits made.
    /// `Ok(false)`, nothing run, for a plane without its copy and where the walk
    /// does not stream it ([`Self::streamed`]).
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn best(
        &self,
        e: &GpuExecutor,
        x: &CudaSlice<f32>,
        vocab: usize,
        margins: &[u8],
        out: &mut CudaSlice<u32>,
        stage: &mut DenseStage,
    ) -> Result<bool, GpuError> {
        let site = std::panic::Location::caller();
        let DensePlane::Dual { copy: Some(c), .. } = self else {
            return Ok(false);
        };
        let Some(words) = self.streamed(e, stage, margins.len()) else {
            return Ok(false);
        };
        let Some(room) = stage.best.as_mut() else {
            return Ok(false);
        };
        dense_site(site, self.in_out().0, vocab, margins.len(), "head_pick");
        e.head_pick(c, words, x, vocab, margins, out, room)?;
        Ok(true)
    }

    pub fn matmul(
        &self,
        e: &GpuExecutor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        batch: usize,
        stage: &mut DenseStage,
    ) -> Result<(), GpuError> {
        let site = std::panic::Location::caller();
        // The planes whose images the band streams, NVFP4 or B8: every row
        // count through the one kernel, whose rows do not depend on the rows
        // beside them.
        if let Some(words) = self.streamed(e, stage, batch) {
            let (k, out) = self.in_out();
            dense_site(site, k, out, batch, "gemm_stream");
            let planes = &mut [crate::gpu::StreamPlane::whole(words, y)];
            return e.nvf4_gemm_stream(planes, x, batch, &mut stage.rooms);
        }
        // An NVFP4 image that no stream takes (`DenseClass::Nvf4`): the band
        // reads it too - the one-row tick, every row of a row-exact walk
        // at any width, and the narrow walks beside them. One kernel family
        // (the multi-row twin is the plain one-row GEMV's K walk and
        // reduction a row), so a verify row is the tick's row and no row
        // count moves a plane between classes inside the band - with the
        // tick on the family's row-exact entry: the one-row GEMV's staged
        // kernel, which owns the K-aligned planes of up to 4096 rows, sums
        // in another order (`GpuExecutor::nvf4_gemv_row_exact`).
        if self.reads_image(stage, batch)
            && let DensePlane::Dual { nv4: Some(p), .. } = self
        {
            return if batch == 1 {
                dense_site(site, p.in_dim, p.out_dim, batch, "nvf4_gemv");
                e.nvf4_gemv_row_exact(p, x, y, None)
            } else {
                dense_site(site, p.in_dim, p.out_dim, batch, "nvf4_gemv_batch");
                e.nvf4_gemv_batch(p, x, y, None, batch)
            };
        }
        // A row-exact walk (the speculative verify): every row where the
        // decode tick's one-row call lands it. The GGUF classes carry their
        // own multi-row exact arms (`kq_matmul_rows_exact`); every other
        // class elects its kernel by row count - the bf16 GEMV / mr / tile
        // rungs reduce in different orders - so it runs its one-row entry row
        // by row. Measured on Qwen4's BF16 QSA indexer plane: past 2051
        // visible tokens the indexer's scores moved, and with them the
        // selection - a verify row 0.53 off the tick in the logits.
        if stage.row_exact && batch > 1 && !matches!(self, DensePlane::Kq { .. }) {
            // bf16 planes: the one-row kernel's multi-row twin, one weight
            // read for every row (the stock GEMV's for narrow outs and row
            // segments, the narrow-K arm's for the wide-out planes - see
            // `bf16_matmul`'s election)
            if let DensePlane::Bf16(w) | DensePlane::Dual { w, .. } = self {
                let (wi, wo) = (w.dims[0], w.dims[1]);
                let twin = if wi <= nk_gemv_max_in() && wo >= nk_gemv_min_out() {
                    // the plane's 12-bit copy where it has one and the rows
                    // are few enough for it to pay: the same rows off fewer
                    // bytes (it declines past 16 and the bf16 plane serves)
                    if let DensePlane::Dual { b12: Some(p), .. } = self
                        && e.b12_gemv_nk_mr(p, x, y, batch)?
                    {
                        dense_site(site, wi, wo, batch, "b12 row-exact twin");
                        return Ok(());
                    }
                    e.bf16_gemv_nk_mr(w, x, y, batch)?
                } else {
                    e.bf16_gemv_rows_exact(w, 0, wo, x, y, batch)?
                };
                if twin {
                    dense_site(site, wi, wo, batch, "bf16 row-exact twin");
                    return Ok(());
                }
            }
            let (in_dim, out_dim) = self.in_out();
            stage.staging_free()?;
            let (Some(mut xr), Some(mut yr)) = (stage.xrow.take(), stage.yrow.take()) else {
                return Err(GpuError::Unsupported(
                    "row-exact matmul without its single-row staging".into(),
                ));
            };
            let mut run = || -> Result<(), GpuError> {
                for r in 0..batch {
                    e.copy_region(x, r * in_dim, &mut xr, 0, in_dim)?;
                    self.matmul(e, &xr, &mut yr, 1, stage)?;
                    e.copy_region(&yr, 0, y, r * out_dim, out_dim)?;
                }
                Ok(())
            };
            let res = run();
            stage.xrow = Some(xr);
            stage.yrow = Some(yr);
            return res;
        }
        // a batch-invariant prompt walk: the bf16 plane on the unsplit MMA
        // tiles at every width (slot 1091) - the GEMV / mr / K-split rungs
        // each sum in their own order
        // (a walk on narrowed activations: slot 1182)
        if let DensePlane::Bf16(w) | DensePlane::Dual { w, .. } = self {
            if stage.other_gemm(e, w, x, y, batch)? {
                dense_site(site, w.dims[0], w.dims[1], batch, "bf16_gemm_inv16");
                return Ok(());
            }
            if stage.inv && e.bf16_gemm_inv(w, 0, w.dims[1], x, y, batch)? {
                dense_site(site, w.dims[0], w.dims[1], batch, "bf16_gemm_inv");
                return Ok(());
            }
        }
        // an MTP head pass: the plane's 12-bit copy, where it has one and the
        // rows are few enough (it declines past 16 and the election below
        // serves)
        if stage.draft_b12
            && let DensePlane::Dual { b12: Some(p), .. } = self
            && e.b12_gemv_nk_mr(p, x, y, batch)?
        {
            dense_site(site, p.in_dim, p.out_dim, batch, "b12 draft");
            return Ok(());
        }
        match self {
            DensePlane::Bf16(w) => bf16_matmul(e, w, x, y, batch),
            DensePlane::Dual {
                w,
                w16,
                in_dim,
                out_dim,
                ..
            } => {
                // low-M cluster arm (slot 543): decode-band widths on the f16
                // twin; declines by shape and falls through to the ladder.
                // Winner shapes only (probe round 4b): sh-down class
                // (in=640) 7.6 vs 10, z class (in=2560, out<=6144) 12.7 vs
                // 13.5; the wide-out and deep-K planes stay on their bands.
                let lowm_win = (*in_dim == 640) || (*in_dim == 2560 && *out_dim <= 6144);
                if (1..=8).contains(&batch)
                    && !stage.exact_band
                    && lowm_on()
                    && stage.f16_ok
                    && stage.lowm_ok
                    && lowm_win
                    && let Some(w16) = w16
                {
                    // round 5: x goes in as f32 - the kernel stages+casts.
                    if e.lowm_gemm(w16, x, y, *in_dim, *out_dim, batch)? {
                        dense_site(site, *in_dim, *out_dim, batch, "lowm_cluster");
                        return Ok(());
                    }
                }
                let f16_band = stage.f16_ok && batch >= f16_min_batch() && batch <= stage.f16_max;
                // selective decode carve-out: winner shapes only (probe
                // 2026-08-30; the wide-out pair stays on the bf16 GEMV band
                // where it is faster).
                let f16_sel = stage.f16_ok
                    && !stage.exact_band
                    && tc5b1_on()
                    && batch <= 8
                    && !(*in_dim == 2560 && *out_dim >= 10240);
                if (f16_band || f16_sel)
                    && let Some(w16) = w16
                {
                    dense_site(site, *in_dim, *out_dim, batch, "f16_gemm(tc5)");
                    e.convert_f32_f16(x, &mut stage.x16, batch * *in_dim)?;
                    return e.f16_gemm(w16, &stage.x16, y, *in_dim, *out_dim, batch, 0.0);
                }
                // below the threshold this must be the bf16 arm exactly -
                // including its narrow-K GEMV election, which a first cut
                // skipped and paid 8.93 -> 10.71 ms/step at batch 1 for
                bf16_matmul(e, w, x, y, batch)
            }
            DensePlane::F16 { w, in_dim, out_dim } => {
                dense_site(site, *in_dim, *out_dim, batch, "f16_gemm(F16 class)");
                // one cast per call: `x` is [batch, in_dim] f32 and the tc5
                // GEMM takes f16 on both sides. At c32 that is 327 KB, against
                // a plane read of tens of MB.
                e.convert_f32_f16(x, &mut stage.x16, batch * *in_dim)?;
                e.f16_gemm(w, &stage.x16, y, *in_dim, *out_dim, batch, 0.0)
            }
            DensePlane::Mxf8 {
                plane,
                in_dim,
                out_dim,
            } => {
                dense_site(
                    site,
                    *in_dim,
                    *out_dim,
                    batch,
                    if batch == 1 {
                        "f8_gemv_at(MXFP8)"
                    } else {
                        "f8_gemm_w8(MXFP8)"
                    },
                );
                // Both arms eat f32 activations directly, so this class adds
                // no staging launch at any width - the same property that got
                // f8row elected first on a launch-sensitive tick.
                //
                // The wide-prefill twin (`f8_gemm_w8*`, the block-scale MMA)
                // is deliberately not wired yet: it wants an e4m3/ue8m0
                // activation pair and a row-offset scale, and electing it
                // without measuring which width it wins at is exactly the
                // mistake the f16 class already paid for here (blanket f16
                // lost the decode rungs). Measure, then elect.
                match batch {
                    _ if stage.inv => {
                        e.quantize_e4m3(x, &mut stage.xq8, &mut stage.xs8, batch * *in_dim)?;
                        e.f8_gemm_w8(
                            plane, 0, &stage.xq8, &stage.xs8, y, *in_dim, *out_dim, batch,
                        )
                    }
                    1 if mxf8_ks_on() => {
                        e.quantize_e4m3(x, &mut stage.xq8, &mut stage.xs8, *in_dim)?;
                        e.f8_gemm_mma_ks(
                            plane,
                            &stage.xq8,
                            &stage.xs8,
                            &mut stage.sk_part,
                            y,
                            *in_dim,
                            *out_dim,
                            1,
                        )
                    }
                    1 => e.f8_gemv_at(plane, x, y, 0, *in_dim, *out_dim),
                    // the batched gemv is a 2..16-row kernel and refuses
                    // above that (cudaErrorInvalidValue) - a prefill wave is
                    // hundreds of rows, so the wide arm is not optional here,
                    // it is the difference between serving and not
                    b if b < mxf8_mma_min() && b <= 16 => {
                        e.f8_gemv_batch(plane, x, y, *in_dim, *out_dim, batch)
                    }
                    _ => {
                        e.quantize_e4m3(x, &mut stage.xq8, &mut stage.xs8, batch * *in_dim)?;
                        e.f8_gemm_w8(
                            plane, 0, &stage.xq8, &stage.xs8, y, *in_dim, *out_dim, batch,
                        )
                    }
                }
            }
            DensePlane::F8Row {
                plane,
                in_dim,
                out_dim,
            } => {
                dense_site(
                    site,
                    *in_dim,
                    *out_dim,
                    batch,
                    if batch == 1 { "f8r_gemv" } else { "f8row_gemm" },
                );
                if batch == 1 && !stage.inv {
                    // f32 activations straight in - no quantize launch, which
                    // is why this class was elected first on a tick whose
                    // profile is launch-sensitive.
                    e.f8r_gemv(plane, x, y, *in_dim, *out_dim)
                } else {
                    // W8A8: the row-scaled activation pair the batched GEMM
                    // wants. One staging launch per call here; the batch arm
                    // is not what this lane's benchmark runs.
                    e.quantize_e4m3_row(x, &mut stage.q, &mut stage.rs, *in_dim, batch)?;
                    e.f8row_gemm(plane, &stage.q, &stage.rs, y, *in_dim, *out_dim, batch)
                }
            }
            DensePlane::Kq { w, in_dim, out_dim } => {
                dense_site(
                    site,
                    *in_dim,
                    *out_dim,
                    batch,
                    if batch == 1 { "kq_gemv" } else { "kq_gemm" },
                );
                if stage.row_exact && batch > 1 {
                    return kq_matmul_rows_exact(e, w, x, y, batch, *in_dim, *out_dim, stage);
                }
                kq_matmul(e, w, x, y, batch, stage)
            }
        }
    }

    /// [`Self::matmul_2seg`] for an exact walk (`stage.exact_rows`): rows
    /// `[0, oq)` to `ya` - through `q4x_scale_silu(silu_inv)` when given -
    /// and `[oq, oq + ob)` to `yb`, in one launch, every row the one-row
    /// GEMV's bits (the two `matmul_rows` calls' and the silu's). `Ok(false)`
    /// when the plane or the pack has no such launch: the caller runs those.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_rows_exact_2seg(
        &self,
        e: &GpuExecutor,
        oq: usize,
        ob: usize,
        x: &CudaSlice<f32>,
        ya: &mut CudaSlice<f32>,
        yb: &mut CudaSlice<f32>,
        batch: usize,
        silu_inv: Option<f32>,
    ) -> Result<bool, GpuError> {
        match self {
            DensePlane::Bf16(w) | DensePlane::Dual { w, .. } => {
                e.bf16_gemv_rows_exact_2seg(w, oq, ob, x, ya, yb, batch, silu_inv)
            }
            _ => Ok(false),
        }
    }

    /// `y = W[first_row .. first_row+out_dim] x` - the batch > 1 arm of a
    /// launch-folded plane, which holds two projections in one residency and
    /// reads them as row segments when the fused single call cannot serve
    /// (a fused output is only contiguous per projection at batch 1).
    #[allow(clippy::too_many_arguments)]
    /// One launch over a plane folding two projections: rows `[0, oq)` to
    /// `ya`, `[oq, oq + ob)` to `yb`. `Ok(false)` means "not taken, do it
    /// yourself" - the 8-bit classes hold no folded planes.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_2seg(
        &self,
        e: &GpuExecutor,
        oq: usize,
        ob: usize,
        x: &CudaSlice<f32>,
        ya: &mut CudaSlice<f32>,
        yb: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<bool, GpuError> {
        match self {
            DensePlane::Bf16(w) | DensePlane::Dual { w, .. } => {
                // narrow-output planes tile to a handful of CTAs in the MMA
                // arm ([in=10240, out=324] is ELEVEN at batch 8, 16.06 us for
                // 6.55 MB); block-per-row with BT accumulators fills the die
                // and reads the weight once. PADDOCK_Q38FN_MROW=0 pins the
                // MMA arm back.
                if batch >= 2
                    && mrow_on()
                    && w.dims[1] <= mrow_max_out()
                    && e.bf16_gemv_mrow(w, x, ya, Some(yb), None, batch, oq, 0, 1.0)?
                {
                    return Ok(true);
                }
                e.bf16_gemm_2seg(w, x, ya, yb, oq, ob, batch)
            }
            // no f16 twin of the segmented store; the caller's two-call
            // fallback is correct and each half still rides the tc5 GEMM.
            // Same for MXFP8: the 2-segment store has no block-scale twin, and
            // the two-call fallback costs one extra launch, not a re-read.
            DensePlane::F16 { .. }
            | DensePlane::F8Row { .. }
            | DensePlane::Mxf8 { .. }
            | DensePlane::Kq { .. } => Ok(false),
        }
    }

    /// `matmul` with the hyper-connection scale+silu folded into the epilogue
    /// over the first `silu_rows` output rows (slot 520). Only the bf16 class
    /// at batch 1 - the 8-bit classes have their own epilogues and the batched
    /// path stages activations. `Ok(false)` means "not taken, do it yourself".
    pub fn matmul_silu(
        &self,
        e: &GpuExecutor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        mirror: Option<&mut CudaSlice<half::bf16>>,
        batch: usize,
        silu_rows: usize,
        inv: f32,
    ) -> Result<bool, GpuError> {
        if batch != 1 || !fuse_silu_enabled() {
            return Ok(false);
        }
        match self {
            // a plane with its image: the band reads that, through `matmul`
            // (`reads_image`)
            DensePlane::Dual { nv4: Some(_), .. } | DensePlane::Dual { b8: Some(_), .. } => {
                Ok(false)
            }
            DensePlane::Bf16(w) | DensePlane::Dual { w, .. } => {
                e.bf16_gemv_silu(w, x, y, mirror, silu_rows, inv)
            }
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_rows(
        &self,
        e: &GpuExecutor,
        first_row: usize,
        out_dim: usize,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        batch: usize,
        stage: &mut DenseStage,
    ) -> Result<(), GpuError> {
        // a row-exact walk: each row as the one-row call lands it (see
        // `matmul`)
        if stage.row_exact
            && batch > 1
            && matches!(self, DensePlane::Bf16(_) | DensePlane::Dual { .. })
        {
            // the one-row GEMV's multi-row twin on the segment
            if let DensePlane::Bf16(w) | DensePlane::Dual { w, .. } = self
                && e.bf16_gemv_rows_exact(w, first_row, out_dim, x, y, batch)?
            {
                return Ok(());
            }
            let (in_dim, _) = self.in_out();
            stage.staging_free()?;
            let (Some(mut xr), Some(mut yr)) = (stage.xrow.take(), stage.yrow.take()) else {
                return Err(GpuError::Unsupported(
                    "row-exact matmul_rows without its single-row staging".into(),
                ));
            };
            let mut run = || -> Result<(), GpuError> {
                for r in 0..batch {
                    e.copy_region(x, r * in_dim, &mut xr, 0, in_dim)?;
                    self.matmul_rows(e, first_row, out_dim, &xr, &mut yr, 1, stage)?;
                    e.copy_region(&yr, 0, y, r * out_dim, out_dim)?;
                }
                Ok(())
            };
            let res = run();
            stage.xrow = Some(xr);
            stage.yrow = Some(yr);
            return res;
        }
        // a batch-invariant prompt walk: the segment on slot 1091 (see
        // `matmul`)
        if stage.inv
            && let DensePlane::Bf16(w) | DensePlane::Dual { w, .. } = self
            && e.bf16_gemm_inv(w, first_row, out_dim, x, y, batch)?
        {
            return Ok(());
        }
        match self {
            // The family's decode-band election (`mr_band_enabled`), which
            // `bf16_matmul` takes for whole planes, for a row segment too -
            // where that was measured (`segment_on_tile`). The GEMV's
            // grid is one block per 8 output rows: the 4-row inject segment
            // of the hyper-connection down, which an exact-band tick reads
            // as two segments, ran as ONE block - 9 to 30 us a layer at 2 to
            // 8 rows for its 64 KB, where the tile takes 7 to 8 (GB10, Qwen4's
            // 8192-wide state).
            DensePlane::Bf16(w) | DensePlane::Dual { w, .. }
                if mr_band_enabled() || !segment_on_tile(e.compute_capability()) =>
            {
                e.bf16_gemm_rows(w, first_row, out_dim, x, y, batch)
            }
            DensePlane::Bf16(w) | DensePlane::Dual { w, .. } => {
                e.bf16_gemm_rows_tile(w, first_row, out_dim, x, y, batch)
            }
            // a row segment of an f16 plane is just the plane at a row offset
            DensePlane::F16 { w, in_dim, .. } => {
                e.convert_f32_f16(x, &mut stage.x16, batch * *in_dim)?;
                e.f16_gemm_rows(w, first_row, *in_dim, out_dim, &stage.x16, y, batch)
            }
            // out-row-major, so a row segment is pointer math on both the
            // payload and the scale plane (data += row_off*in, scale +=
            // row_off*in/32) - `f8_gemv_at_off` is exactly that. Only at
            // batch 1: the batched GEMV takes no row offset, and faking one
            // by slicing would copy the plane.
            DensePlane::Mxf8 { plane, in_dim, .. } if batch == 1 => {
                e.f8_gemv_at_off(plane, first_row, x, y, 0, *in_dim, out_dim)
            }
            DensePlane::F8Row { .. } | DensePlane::Mxf8 { .. } | DensePlane::Kq { .. } => {
                Err(GpuError::Unsupported(
                    "matmul_rows: the 8-bit and k-quant dense classes hold no folded planes".into(),
                ))
            }
        }
    }

    /// Whether this plane takes f16 rows and lands f16 rows ([`Self::land_f16`])
    /// in a prompt walk over the f16 state: a plane with its f16 twin, where
    /// the device elects the tile that lands them. A question to the plane,
    /// never to a walk: a prompt's rows are one class at every width (inv.rs).
    pub(crate) fn lands_f16(&self, e: &GpuExecutor) -> bool {
        matches!(self, DensePlane::Dual { w16: Some(_), in_dim, .. } if in_dim.is_multiple_of(8))
            && e.f16_gemm_h_elected()
    }

    /// The f16 twin over f16 rows `[batch, in_dim]`, landing f16 rows `[batch,
    /// out_dim]`, where [`Self::lands_f16`] holds.
    #[track_caller]
    pub(crate) fn land_f16(
        &self,
        e: &GpuExecutor,
        x16: &CudaSlice<half::f16>,
        y16: &mut CudaSlice<half::f16>,
        batch: usize,
    ) -> Result<(), GpuError> {
        let DensePlane::Dual {
            w16: Some(w16),
            in_dim,
            out_dim,
            ..
        } = self
        else {
            return Err(GpuError::Unsupported(
                "land_f16: a plane without its f16 twin".into(),
            ));
        };
        dense_site(
            std::panic::Location::caller(),
            *in_dim,
            *out_dim,
            batch,
            "f16_gemm_h",
        );
        e.f16_gemm_h(w16, x16, y16, (*in_dim, *out_dim), batch)
    }

    /// The plane in s8 ([`walks_in_s8`]), of its f16 twin; `None` without one.
    fn in_s8(&self, e: &GpuExecutor) -> Result<Option<crate::gpu::S8Plane>, GpuError> {
        match self {
            DensePlane::Dual {
                w16: Some(w16),
                in_dim,
                out_dim,
                ..
            } => e.f16_to_s8_plane(w16, (*out_dim, *in_dim)).map(Some),
            _ => Ok(None),
        }
    }

    /// Gives the f16 twin back, once the plane's prompt walks read its s8. What
    /// else reads it is a [`Self::matmul`] over [`f16_min_batch`] rows or more -
    /// a prompt's span behind decode rows of the same walk, a tick of as many
    /// streams - and the bf16 half serves those.
    fn drop_f16(&mut self) {
        if let DensePlane::Dual { w16, .. } = self {
            *w16 = None;
        }
    }

    /// [`Self::lands_f16`] for [`Self::land_f32`].
    pub(crate) fn lands_f32(&self, e: &GpuExecutor) -> bool {
        self.lands_f16(e) && e.kernels().is_ok_and(|k| k.f16_gemm_inv.is_some())
    }

    /// The f16 twin over f16 rows, landing f32 rows: the narrower planes,
    /// whose readers take those.
    #[track_caller]
    pub(crate) fn land_f32(
        &self,
        e: &GpuExecutor,
        x16: &CudaSlice<half::f16>,
        y: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<(), GpuError> {
        if let DensePlane::Dual {
            w16: Some(w16),
            in_dim,
            out_dim,
            ..
        } = self
        {
            dense_site(
                std::panic::Location::caller(),
                *in_dim,
                *out_dim,
                batch,
                "f16_gemm_inv",
            );
            if e.f16_gemm_inv(w16, 0, x16, y, *in_dim, *out_dim, batch, 0.0)? {
                return Ok(());
            }
        }
        Err(GpuError::Unsupported(
            "land_f32: a plane without its f16 twin".into(),
        ))
    }

    /// The plane's raw device bytes, when it is resident in the checkpoint's
    /// own class. `None` for the lossy classes, which hold a re-encoding -
    /// so a byte-identity oracle cannot silently pass on one.
    pub fn raw_bf16(&self) -> Option<&CudaSlice<u8>> {
        match self {
            // an image's bf16 half is the image's numbers, not the
            // checkpoint's bytes
            DensePlane::Dual { nv4: Some(_), .. } | DensePlane::Dual { b8: Some(_), .. } => None,
            DensePlane::Bf16(w) | DensePlane::Dual { w, .. } => Some(&w.bytes),
            DensePlane::F16 { .. }
            | DensePlane::F8Row { .. }
            | DensePlane::Mxf8 { .. }
            | DensePlane::Kq { .. } => None,
        }
    }

    /// The MXFP8 plane's raw device bytes - the checkpoint's `weight` payload
    /// and its `weight_scale` plane, both uploaded unconverted - while they are
    /// still row-major. `None` for every other class, and once a plane was
    /// repacked tile-linear (a re-encoding, so no byte oracle may pass on it).
    pub fn raw_mxf8(&self) -> Option<(&CudaSlice<u8>, &CudaSlice<u8>)> {
        match self {
            DensePlane::Mxf8 { plane, .. } if !plane.is_lin() => Some((&plane.data, &plane.scale)),
            _ => None,
        }
    }

    /// Device bytes this plane occupies - for the load-time residency ledger.
    pub fn bytes(&self) -> usize {
        match self {
            DensePlane::Bf16(w) => w.dims.iter().product::<usize>() * 2,
            DensePlane::Dual {
                w16,
                in_dim,
                out_dim,
                b12,
                nv4,
                b8,
                copy,
                ..
            } => {
                in_dim * out_dim * if w16.is_some() { 4 } else { 2 }
                    + b12.as_ref().map_or(0, |p| p.bytes())
                    + copy.as_ref().map_or(0, |c| c.bytes())
                    // e2m1 nibbles and one e4m3 scale per 16
                    + nv4.as_ref().map_or(0, |_| in_dim * out_dim * 9 / 16)
                    + b8.as_ref().map_or(0, |p| p.bytes())
            }
            DensePlane::F16 {
                in_dim, out_dim, ..
            } => in_dim * out_dim * 2,
            DensePlane::F8Row {
                in_dim, out_dim, ..
            } => in_dim * out_dim + out_dim * 4,
            // e4m3 payload + one ue8m0 scale byte per 32 values
            DensePlane::Mxf8 {
                in_dim, out_dim, ..
            } => in_dim * out_dim + in_dim * out_dim / 32,
            DensePlane::Kq { w, .. } => w.bytes() as usize,
        }
    }

    /// What to print alongside a result so the class is never implicit.
    pub fn class(&self) -> &'static str {
        match self {
            DensePlane::Bf16(_) => "bf16",
            DensePlane::Dual { nv4: Some(_), .. } => "nvfp4",
            DensePlane::Dual { b8: Some(_), .. } => "b8",
            DensePlane::Dual { .. } => "bf16+f16",
            DensePlane::F16 { .. } => "f16",
            DensePlane::F8Row { .. } => "f8row",
            DensePlane::Mxf8 { .. } => "mxfp8",
            DensePlane::Kq { .. } => "kq",
        }
    }
}

/// `y = W x` over `batch` rows on a GGUF-quantized plane. Batch 1 rides the
/// fused k-quant / Q8_0 GEMV off f32 activations; above it the activations
/// quantize per-32 into `stage.q`/`stage.xs` and the int8 dp4a GEMM runs
/// (the Q4/Q5 min term needs the per-16 sums). Q8_0 planes take the
/// repacked GEMM off f32 rows directly, as qwen35's `mm_q8` does.
/// Rows per launch of the > 64-row W4A8 tile in [`kq_matmul`]: four tile
/// columns, so the mmq scratch stays a few MB at any context length.
pub(crate) const KQ_TILE_ROWS: usize = 512;

/// K-split rung bounds (slot 588). `SK_BLOCKS_PER_SM` is what this die holds
/// of the 128-thread GEMV block (Ada-class SM: 1536 resident threads = 12);
/// a launch with fewer than half that many blocks per SM is the shape the
/// split exists for. `SK_MIN_CHUNK` keeps a chunk deep enough that its own
/// block reduction is not the cost, and the out/batch caps keep the partials
/// plane small enough to live beside the walk.
pub(crate) const SK_BLOCKS_PER_SM: usize = 12;
pub(crate) const SK_MIN_CHUNK: usize = 1024;
pub(crate) const SK_MAX_SPLIT: usize = 16;
pub(crate) const SK_MAX_OUT: usize = 2048;
pub(crate) const SK_MAX_BATCH: usize = 32;
/// Rows per block of the batched row-parallel arm (`pd_q8_0_gemm_repacked_mt`,
/// 8 warps x 2 rows) - the grid it launches is what the split has to beat.
pub(crate) const SK_MT_TILE: usize = 16;
/// Rows the Q8_0 mt tile holds per weight pass (the pack's `PD_MT_ROWS`).
pub(crate) const Q8_MT_ROWS: usize = 16;

/// A repacked Q8_0 plane's K extent (`dims = [in_dim, out_dim]`).
fn in_dim_of(q: &crate::gpu::RepackedQ8) -> usize {
    q.dims[0]
}

/// The K-split rung's election for a Q8_0 plane at `batch` rows (slot 588), or
/// None when a row-parallel arm keeps the plane. One function for the tick
/// and the row-exact verify route, which asks it for the batch-1 answer.
fn q8_sk_split(
    e: &GpuExecutor,
    q: &crate::gpu::RepackedQ8,
    batch: usize,
    stage: &DenseStage,
) -> Option<usize> {
    let (in_dim, out_dim) = (q.dims[0], q.dims[1]);
    // What the row-parallel arm this would replace actually launches:
    // one block per output row at batch 1, one per MT tile above it.
    // A narrow-out plane's tile count does not grow with batch at all
    // ([10240, 320] is TWENTY blocks at every width), so that arm
    // covers a batch at `grid_arm / want` of the die while the split
    // covers it at full fill for `batch` plane reads - which is the
    // comparison this gate makes.
    let grid_arm = if batch == 1 {
        out_dim
    } else {
        out_dim.div_ceil(SK_MT_TILE)
    };
    let blocks = grid_arm * batch;
    let want = e.sm_count() * SK_BLOCKS_PER_SM;
    (batch <= SK_MAX_BATCH
        && out_dim <= SK_MAX_OUT
        && blocks < want
        && in_dim >= SK_MIN_CHUNK * 2
        && in_dim.is_multiple_of(32)
        && e.has_q8_0_gemv_sk()
        && stage.sk_part.len() >= batch * out_dim * 2
        && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_Q8_SK").is_none())
    .then(|| {
        let by_die = want.div_ceil((out_dim * batch).max(1));
        let by_depth = in_dim / SK_MIN_CHUNK;
        let cap = stage.sk_part.len() / (batch * out_dim).max(1);
        by_die.min(by_depth).min(cap).clamp(2, SK_MAX_SPLIT)
    })
}

/// Whether a Q8_0 plane runs the int8 decode class at `batch` rows: int8
/// activations per 32 (`quantize_q8`), and every row reduced as
/// `pd_q8_0_gemm_mt_dp4a_wide` reduces it - its narrow twin (slot 1079) up to
/// 8 rows, the wide kernel past them, bit for bit either way. So a decode
/// tick at any width and a speculative verify of any width (its row-exact
/// walk takes the same call, `kq_matmul_rows_exact`) land every row alike,
/// and the verify reads each plane once for all its rows. The f32 class the
/// lane decoded in before is compute-bound past a handful of rows: at 16 rows
/// a pass cost ~3x the plane's bytes, at 32 the mt tile read it twice (44 of
/// a 140 ms c32 tick on GB10), and the verify's per-row twins made a depth-1
/// round at 8 slots ~1.8 decode ticks. The int8 class is the prefill walk's
/// for these planes and llama.cpp's decode class. Only the planes whose
/// output rows fill the die; the narrow ones take the class's split-K form
/// (`q8_int8_narrow`). A lane flag (`wide_decode_lane`).
fn q8_int8_decode(
    e: &GpuExecutor,
    q: &crate::gpu::RepackedQ8,
    batch: usize,
    stage: &DenseStage,
) -> bool {
    let (in_dim, out_dim) = (q.dims[0], q.dims[1]);
    stage.wide_decode
        && (!stage.prefill || stage.row_exact)
        && batch >= 1
        && out_dim.div_ceil(8) >= e.sm_count() * 4
        && in_dim.is_multiple_of(32)
        && e.has_q8_0_gemm_mt_dp4a_wide()
        && e.has_q8_0_gemv_dp4a_rows()
        && stage.q.len() >= batch * in_dim
        && stage.xs.len() >= batch * in_dim / 32
}

/// The int8 decode class for the planes `q8_int8_decode` leaves out - too
/// few output rows to fill the die (the hyper-connection down [8192 -> 256]
/// and its inject rows, the shared-expert gate / up [2048 -> 512], the QSA k
/// / v): the split-K form (slot 1081), each row's K in spans folded in a
/// fixed order, at the split this returns. Before it these planes ran the
/// batch-1 f32 K-split GEMV and its token twin at every width - 21 + 10 us
/// for the down plane and its f32 inject at one row, ~52 at a 16-row verify,
/// against a ~8 us byte floor - about a tenth of a one-row decode tick.
/// `out_b` counts the rows of a second plane riding the same launch.
fn q8_int8_narrow(
    e: &GpuExecutor,
    q: &crate::gpu::RepackedQ8,
    out_b: usize,
    batch: usize,
    stage: &DenseStage,
) -> Option<usize> {
    let (in_dim, out_dim) = (q.dims[0], q.dims[1]);
    let out = out_dim + out_b;
    // the split is the primary plane's: a rider must not move its bits
    let split = q8_int8_sk_split(e.sm_count(), in_dim, out_dim);
    (stage.wide_decode
        && (!stage.prefill || stage.row_exact)
        && batch >= 1
        && out_dim.div_ceil(8) < e.sm_count() * 4
        && in_dim.is_multiple_of(32)
        && e.has_q8_0_gemv_dp4a_sk()
        && stage.q.len() >= batch * in_dim
        && stage.xs.len() >= batch * in_dim / 32
        && stage.sk_part.len() >= batch * out * split
        && stage.sk_cnt.len() >= out.div_ceil(8) * batch.div_ceil(16)
        && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_INT8_SK").is_none())
    .then_some(split)
}

/// Slot 1081's split for a plane: from its shape and the die alone, never the
/// batch (that is what keeps every width on one set of bits). About four
/// blocks an SM, and spans of at least two 512-column chunks - GB10, 16 rows:
/// the down plane [8192 -> 260] 25 us at 3 spans, 19 at 6, 23 at 9; the
/// shared-expert planes [2048 -> 512] 13 us at 2 spans, 15 at 3.
pub fn q8_int8_sk_split(sms: usize, in_dim: usize, out_rows: usize) -> usize {
    let groups = out_rows.div_ceil(8).max(1);
    let chunks = in_dim.div_ceil(512);
    (4 * sms).div_ceil(groups).clamp(1, (chunks / 2).max(1))
}

/// Slot 1081's call: `b` a second plane of the same K into its own output.
#[allow(clippy::too_many_arguments)]
fn q8_int8_sk_matmul(
    e: &GpuExecutor,
    q: &crate::gpu::RepackedQ8,
    b: Option<(&crate::gpu::RepackedQ8, &mut CudaSlice<f32>)>,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    batch: usize,
    split: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuError> {
    let in_dim = in_dim_of(q);
    e.quantize_q8(x, &mut stage.q, &mut stage.xs, batch * in_dim)?;
    e.q8_0_gemv_dp4a_sk(
        q,
        b,
        &stage.q,
        &stage.xs,
        y,
        &mut stage.sk_part,
        &mut stage.sk_cnt,
        batch,
        split,
    )
}

impl DensePlane {
    /// Whether `matmul` runs this plane in an int8 decode class at `batch`
    /// (`quantize_q8` of its input into the stage, then the dp4a GEMV or its
    /// narrow split off that), so planes sharing one input can quantize it
    /// once (`q8_hold`) and each take `matmul_held`: the same kernels on the
    /// same codes (Inkling 2's q / gate / k / v off one normed row).
    pub(crate) fn takes_int8(&self, e: &GpuExecutor, batch: usize, stage: &DenseStage) -> bool {
        let DensePlane::Kq {
            w: QuantW::Q8(q), ..
        } = self
        else {
            return false;
        };
        !stage.inv
            && (q8_int8_decode(e, q, batch, stage)
                || q8_int8_narrow(e, q, 0, batch, stage).is_some())
    }

    /// `matmul`'s int8 decode call (see `takes_int8`) off the input
    /// `q8_hold` left in the stage.
    pub(crate) fn matmul_held(
        &self,
        e: &GpuExecutor,
        y: &mut CudaSlice<f32>,
        batch: usize,
        stage: &mut DenseStage,
    ) -> Result<(), GpuError> {
        let DensePlane::Kq {
            w: QuantW::Q8(q), ..
        } = self
        else {
            return Err(GpuError::Unsupported(
                "matmul_held: not a Q8_0 plane".into(),
            ));
        };
        if q8_int8_decode(e, q, batch, stage) {
            return if batch <= 8 {
                e.q8_0_gemv_dp4a_rows(q, &stage.q, &stage.xs, y, batch)
            } else {
                e.q8_0_gemm_mt_dp4a_wide(q, &stage.q, &stage.xs, y, batch)
            };
        }
        let Some(split) = q8_int8_narrow(e, q, 0, batch, stage) else {
            return Err(GpuError::Unsupported("matmul_held: no int8 class".into()));
        };
        e.q8_0_gemv_dp4a_sk(
            q,
            None,
            &stage.q,
            &stage.xs,
            y,
            &mut stage.sk_part,
            &mut stage.sk_cnt,
            batch,
            split,
        )
    }
}

/// `batch` rows of `x` ([batch][in_dim]) quantized into the stage for the
/// planes' `matmul_held` calls - `q8_int8_matmul`'s own quantization.
pub(crate) fn q8_hold(
    e: &GpuExecutor,
    x: &CudaSlice<f32>,
    stage: &mut DenseStage,
    in_dim: usize,
    batch: usize,
) -> Result<(), GpuError> {
    e.quantize_q8(x, &mut stage.q, &mut stage.xs, batch * in_dim)
}

/// Two Q8_0 planes of one input in one slot 1081 launch - the
/// hyper-connection down and its inject rows. `Ok(false)` when either is not
/// a Q8_0 plane or the int8 class does not take them; nothing ran.
#[allow(clippy::too_many_arguments)]
pub(crate) fn q8_int8_sk_pair(
    e: &GpuExecutor,
    a: &DensePlane,
    b: &DensePlane,
    x: &CudaSlice<f32>,
    ya: &mut CudaSlice<f32>,
    yb: &mut CudaSlice<f32>,
    batch: usize,
    stage: &mut DenseStage,
) -> Result<bool, GpuError> {
    let (
        DensePlane::Kq {
            w: QuantW::Q8(qa), ..
        },
        DensePlane::Kq {
            w: QuantW::Q8(qb), ..
        },
    ) = (a, b)
    else {
        return Ok(false);
    };
    if qb.dims[0] != qa.dims[0] {
        return Ok(false);
    }
    let Some(split) = q8_int8_narrow(e, qa, qb.dims[1], batch, stage) else {
        return Ok(false);
    };
    q8_int8_sk_matmul(e, qa, Some((qb, yb)), x, ya, batch, split, stage)?;
    Ok(true)
}

/// The int8 decode class's call (`q8_int8_decode`).
fn q8_int8_matmul(
    e: &GpuExecutor,
    q: &crate::gpu::RepackedQ8,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    batch: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuError> {
    let in_dim = in_dim_of(q);
    e.quantize_q8(x, &mut stage.q, &mut stage.xs, batch * in_dim)?;
    if batch <= 8 {
        e.q8_0_gemv_dp4a_rows(q, &stage.q, &stage.xs, y, batch)
    } else {
        e.q8_0_gemm_mt_dp4a_wide(q, &stage.q, &stage.xs, y, batch)
    }
}

/// Whether a lane decodes its wide Q8_0 planes in the int8 class
/// (`DenseStage::wide_decode`): Qwen4. `PADDOCK_Q4X_F32_DECODE` keeps the
/// f32 class (A/B; Qwen4 then caps speculation as before).
pub(crate) fn wide_decode_lane(qwen4: bool) -> bool {
    qwen4 && !f32_decode()
}

/// `PADDOCK_Q4X_F32_DECODE`: see `wide_decode_lane`.
pub(crate) fn f32_decode() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_F32_DECODE").is_some())
}

/// `PADDOCK_Q38FN_VERIFY_PER_ROW=1`: every row-exact dense call takes the
/// per-row fallback (A/B against the multi-row exact arms; same bits).
fn verify_per_row_forced() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PADDOCK_Q38FN_VERIFY_PER_ROW").is_some())
}

/// `kq_matmul` for a verify walk: every row lands exactly where a decode
/// tick's batch-1 call on that row lands, bit for bit - the verify's
/// exactness contract (the batched GEMMs reduce in a different order, and a
/// near-tie token does not survive the difference). Row-exact multi-row
/// kernels take what they can - the batch-1 reduction per row at one weight
/// read (Q6_K through the multi-column W4A8 GEMV, K-split Q8_0 planes at
/// their batch-1 split); the rest runs its batch-1 entry row by row, one
/// plane read per row. That fallback (today the Q8_0 row-parallel GEMV
/// planes: hc up, shared-expert down) is the interim until those get a
/// multi-row twin too.
#[allow(clippy::too_many_arguments)]
fn kq_matmul_rows_exact(
    e: &GpuExecutor,
    w: &QuantW,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuError> {
    if let QuantW::Q8(q) = w
        && q8_int8_decode(e, q, batch, stage)
    {
        return q8_int8_matmul(e, q, x, y, batch, stage);
    }
    if let QuantW::Q8(q) = w
        && let Some(split) = q8_int8_narrow(e, q, 0, batch, stage)
    {
        return q8_int8_sk_matmul(e, q, None, x, y, batch, split, stage);
    }
    if !verify_per_row_forced() {
        match w {
            // Q6_K: the multi-column W4A8 GEMV walks each column exactly as the
            // batch-1 GEMV walks its row - the same TPR at both of the
            // launchers' row elections (64 from out 2048, 128 below), the same
            // chunk order per thread, warp tree and fold - and quantize_q8 is
            // quantize_q8_sums' q/scale bit for bit. So a column group lands
            // where that many batch-1 calls land, at one weight read. Q6_K
            // only: the mu formats fold differently from 4 columns and elect
            // their batch-1 TPR per shape.
            QuantW::Kq(k)
                if k.ty == paddock_models::ggml_type::GgmlType::Q6K
                    && e.has_kquant_gemv_w4a8()
                    && e.has_kquant_gemv_w4a8_nc()
                    && paddock_models::dev_var_os!("PADDOCK_KQ_EXACT_GEMV").is_none()
                    && stage.q.len() >= batch * in_dim
                    && stage.xs.len() >= batch * in_dim / 32 =>
            {
                e.quantize_q8(x, &mut stage.q, &mut stage.xs, batch * in_dim)?;
                // balanced groups of 2..=5 columns (9 rows -> 4 + 5)
                let groups = batch.div_ceil(5);
                let mut off = 0;
                for g in 0..groups {
                    let cols = (batch - off) / (groups - g);
                    e.kquant_gemv_w4a8_nc_at(k, &stage.q, &stage.xs, None, y, off, cols)?;
                    off += cols;
                }
                return Ok(());
            }
            // a plane the batch-1 tick puts on the K-split rung: that kernel's
            // (row, chunk, token) blocks never see the batch, so every row at
            // the batch-1 split is that many batch-1 calls in one launch
            QuantW::Q8(q) => {
                match q8_sk_split(e, q, 1, stage) {
                    Some(split)
                        if batch <= SK_MAX_BATCH
                            && stage.sk_part.len() >= batch * out_dim * split
                            && stage.sk_cnt.len() >= batch * out_dim =>
                    {
                        return e.q8_0_gemv_sk(
                            q,
                            None,
                            x,
                            y,
                            &mut stage.sk_part,
                            &mut stage.sk_cnt,
                            batch,
                            split,
                        );
                    }
                    // the batch-1 tick's row-parallel GEMV (hc up, shared-expert
                    // down): its token-axis twin (slot 598) is that block per
                    // (row, token), so all rows at one launch
                    None if e.q8_0_gemv_repacked_rows(q, None, x, y, batch)? => return Ok(()),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    stage.staging_free()?;
    let (Some(mut xr), Some(mut yr)) = (stage.xrow.take(), stage.yrow.take()) else {
        return Err(GpuError::Unsupported(
            "row-exact matmul without its single-row staging".into(),
        ));
    };
    let mut run = || -> Result<(), GpuError> {
        for r in 0..batch {
            e.copy_region(x, r * in_dim, &mut xr, 0, in_dim)?;
            kq_matmul(e, w, &xr, &mut yr, 1, stage)?;
            e.copy_region(&yr, 0, y, r * out_dim, out_dim)?;
        }
        Ok(())
    };
    let res = run();
    stage.xrow = Some(xr);
    stage.yrow = Some(yr);
    res
}

/// The Q8_0 mmq tile is in the pack and the walk's staging holds a launch.
fn q8_mmq_ok(e: &GpuExecutor, mmq_rows: usize, stage: &DenseStage) -> bool {
    e.has_q8_0_gemm_mmq()
        && stage.yq.len() >= mmq_rows
        && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_Q8_TILE").is_none()
}

/// A Q8_0 plane on the mmq tile (the prefill class): the rows quantized to
/// the tile's records a launch at a time, then the tile.
fn q8_mmq(
    e: &GpuExecutor,
    q: &crate::gpu::RepackedQ8,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    batch: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuError> {
    let in_dim = in_dim_of(q);
    // the pipelined tile is the same tile arithmetic with its K stages
    // streamed two deep - the dense prefill rung qwen35, gemma4 and gpt-oss
    // already take
    let pipe = e.has_q8_0_gemm_mmq_pipe() && q8_pipe_enabled();
    let step = q8_launch_rows(in_dim, stage.yq.len());
    let mut off = 0;
    while off < batch {
        let rows = (batch - off).min(step);
        e.quantize_q8_mmq_rows(x, off, &mut stage.yq, in_dim, rows)?;
        // Split the dense rung in situ. The bench times this tile at 348 us
        // for [2560 -> 6144] x 1024 with its activations staged, and the
        // walk's attn-qmm lap bills 737 for the same call - these two laps
        // say which half carries it.
        forward::pm_lap(e, "dq-quant");
        // no fixup plane: plain tiling, which is the bit-exact class against
        // the mma route
        if pipe {
            e.q8_0_gemm_mmq_pipe_rows(q, &stage.yq, 0, y, off, rows)?;
            forward::pm_lap(e, "dq-gemm");
        } else {
            e.q8_0_gemm_mmq_rows(q, &stage.yq, None, y, off, rows)?;
        }
        off += rows;
    }
    Ok(())
}

fn kq_matmul(
    e: &GpuExecutor,
    w: &QuantW,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    batch: usize,
    stage: &mut DenseStage,
) -> Result<(), GpuError> {
    match w {
        QuantW::Q8(q) => {
            // the qwen35 `mm_q8` ladder: gemv, the small-batch tiled GEMM,
            // the plain per-row GEMM above 12 rows - and above 64 rows the
            // mmq TILE, which is the prefill class.
            //
            // The per-row GEMM reads the whole plane once per TOKEN: the two
            // hyper-connection planes are 3.5 MB each, so a 200-token prefill
            // moved 1.4 GB per mix per layer and the two mixes owned 37% of
            // the walk at ~1 TB/s - the kernel was at its roof doing 200x the
            // necessary traffic. The 128x128 mmq tile reads it once per row
            // tile. Same rung the k-quant planes above take at the same
            // width; the f32 order is the tile's, not the row walk's, which
            // is the prefill-vs-decode class split this lane already carries.
            let mmq_rows = in_dim_of(q).div_ceil(128) * KQ_TILE_ROWS * 144;
            // K-SPLIT rung (slot 588) for planes whose row count cannot fill
            // the die. The hyper-connection down plane is [10240, 320]: the
            // row-per-block GEMV launches 320 blocks on 148 SMs and the mt
            // tile TWENTY, so a 3.5 MB plane ran at ~175 GB/s and the two
            // mixes owned 29% of the decode tick. The split is derived from
            // the shape (rows the launch has vs the blocks the die holds),
            // not chosen: it is the factor that fills the machine, capped so
            // each chunk stays deep enough to amortize its own reduction.
            // a batch-invariant prompt walk: the mmq tile at every width -
            // its K order is the tile's whatever the row count, so a row is
            // the same bits alone or packed (`DenseStage::inv`)
            if stage.inv && q8_mmq_ok(e, mmq_rows, stage) {
                return q8_mmq(e, q, x, y, batch, stage);
            }
            if q8_int8_decode(e, q, batch, stage) {
                return q8_int8_matmul(e, q, x, y, batch, stage);
            }
            if let Some(split) = q8_int8_narrow(e, q, 0, batch, stage) {
                return q8_int8_sk_matmul(e, q, None, x, y, batch, split, stage);
            }
            if let Some(split) = q8_sk_split(e, q, batch, stage) {
                return e.q8_0_gemv_sk(
                    q,
                    None,
                    x,
                    y,
                    &mut stage.sk_part,
                    &mut stage.sk_cnt,
                    batch,
                    split,
                );
            }
            if batch == 1 {
                e.q8_0_gemv_repacked(q, None, x, y)
            } else if batch > 64 && q8_mmq_ok(e, mmq_rows, stage) {
                q8_mmq(e, q, x, y, batch, stage)
            } else if stage.prefill && batch <= Q8_MT_ROWS {
                // Prefill width, 13..=16 rows: the mt tile holds 16 rows per
                // weight pass. The plain per-row GEMM below re-reads each
                // activation row once per output row and the plane once per
                // small row tile, which is what made a checkpoint cut's 16-row
                // walk cost as much as seven decode ticks on the all-Q8_0
                // UD-Q4_K_XL dense planes (227 ms, qwen4exp phase census
                // 2026-09-14).
                e.q8_0_gemm_repacked_mt(q, None, x, y, batch)
            } else if stage.prefill
                && batch <= 64
                && e.has_q8_0_gemm_mt_dp4a_wide()
                && stage.q.len() >= batch * in_dim_of(q)
                && stage.xs.len() >= batch * in_dim_of(q) / 32
            {
                // 17..=64 rows: the wide dp4a GEMM, one weight pass per 32
                // rows off int8 activations (the prefill class; the mmq tile
                // takes over above 64)
                let in_dim = in_dim_of(q);
                e.quantize_q8(x, &mut stage.q, &mut stage.xs, batch * in_dim)?;
                e.q8_0_gemm_mt_dp4a_wide(q, &stage.q, &stage.xs, y, batch)
            } else if batch <= 12 {
                e.q8_0_gemm_repacked_mt(q, None, x, y, batch)
            } else if batch <= 64 {
                // A decode walk of 13..=64 rows (a wide batched tick, a
                // verify off the exact class): the mt tile in 16-row chunks,
                // one weight pass a chunk, in the decode ticks' f32-activation
                // class. The plain per-row GEMM below reads the whole plane
                // once per ROW - at 32 rows every dense projection 32 times.
                let mut off = 0;
                while off < batch {
                    let rows = (batch - off).min(Q8_MT_ROWS);
                    e.q8_0_gemm_repacked_mt_at(q, x, y, off, rows)?;
                    off += rows;
                }
                Ok(())
            } else {
                e.q8_0_gemm_repacked(q, None, x, y, batch)
            }
        }
        QuantW::Kq(k) => {
            let in_dim = k.dims[0];
            let n = batch * in_dim;
            if stage.q.len() < n || stage.xs.len() < n / 32 || stage.ssums.len() < n / 16 {
                return Err(GpuError::Unsupported(format!(
                    "kq_matmul: stage scratch holds {} rows of {in_dim}, launch wants {batch}",
                    stage.q.len() / in_dim.max(1)
                )));
            }
            let needs = crate::gpu::kq_needs_sums(k.ty);
            // > 64 rows: the mmq tiles and the W4A8 tile GEMM - the qwen35
            // prefill rung (`kq_mm_pre`) - read the plane once per 128-column
            // tile where the dp4a walk below reads it once per token, in
            // KQ_TILE_ROWS-row chunks off a fixed scratch. An i-quant plane
            // needs the pack's window-unpack tile (slot 585).
            let iq = crate::gpu::kq_is_iq(k.ty);
            let chunk_rows = in_dim.div_ceil(128) * KQ_TILE_ROWS;
            if (batch > 64 || stage.inv)
                && in_dim.is_multiple_of(256)
                && e.has_kquant_gemm_w4a8_pipe2()
                && (!iq || e.has_kquant_iq_tile())
                && stage.yq.len() >= chunk_rows * 144
                && stage.xsums.len() >= chunk_rows * 4
                && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_KQ_TILE").is_none()
            {
                // Q2_K's per-16 min is built inside the tile; the per-32
                // sums serve the k-quant mu formats only
                let sums = needs && !iq;
                let mut off = 0;
                while off < batch {
                    let rows = (batch - off).min(KQ_TILE_ROWS);
                    e.quantize_q8_mmq_rows(x, off, &mut stage.yq, in_dim, rows)?;
                    if sums {
                        e.mmq_sums(&stage.yq, &mut stage.xsums, in_dim, rows)?;
                    }
                    e.kquant_gemm_w4a8_pipe2_rows(
                        k,
                        &stage.yq,
                        sums.then_some(&stage.xsums),
                        y,
                        off,
                        rows,
                    )?;
                    off += rows;
                }
                return Ok(());
            }
            if batch == 1 {
                // the qwen35 serving class (`kq_w4a8_b1`): int8 activations
                // through the W4A8 GEMV, the exact-f32 GEMV stays the oracle
                // (PADDOCK_KQ_EXACT_GEMV=1 pins it, as there)
                if e.has_kquant_gemv_w4a8()
                    && paddock_models::dev_var_os!("PADDOCK_KQ_EXACT_GEMV").is_none()
                {
                    e.quantize_q8_sums(x, &mut stage.q, &mut stage.xs, &mut stage.ssums, in_dim)?;
                    return e.kquant_gemv_w4a8(
                        k,
                        &stage.q,
                        &stage.xs,
                        needs.then_some(&stage.ssums),
                        y,
                    );
                }
                return e.kquant_gemv(k, x, y);
            }
            e.quantize_q8(x, &mut stage.q, &mut stage.xs, n)?;
            if needs {
                e.q8_sums_strided(&stage.q, &mut stage.ssums, in_dim, batch)?;
            }
            e.kquant_gemm_dp4a(
                k,
                &stage.q,
                &stage.xs,
                needs.then_some(&stage.ssums),
                y,
                batch,
            )
        }
    }
}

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
