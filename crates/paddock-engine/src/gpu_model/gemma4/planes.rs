//! The family's weight-plane classes and the k-quant rungs behind them.
//!
//! gemma4 held every body plane as repacked Q8_0 until the first 4-bit file
//! (unsloth's diffusiongemma-26B-A4B Q4_K_M, 2026-09-24) arrived. That file
//! is mixed, as the quantization strategy says a UD file is: Q4_K on the
//! attention projections, the shared gate/up and the fused expert gate/up,
//! Q6_K on `token_embd` and half the `attn_v` planes, and - on every row a
//! 256-block format cannot encode (the 2112-wide shared down, the 704-wide
//! expert down) - Q5_0 or Q8_0. So the seam is the TENSOR: `Plane` carries
//! the class the file shipped, and every consumer dispatches on it. The Q8
//! and bf16 arms are the ones the family always had; the `Kq` arm rides the
//! W4A8 streams the qwen families serve k-quant files on (`gpu/kquant.rs`):
//!
//! - r == 1: `quantize_q8_sums` once per shared input, then the fused W4A8
//!   GEMV (`kquant_gemv_w4a8`, or `_multi` for q|k|v and gate|up, which read
//!   the staged row once for all segments);
//! - 2..=5 rows: the multi-column GEMV where it wins (`nc_fits`);
//! - 3..=64 rows: the K-split int8 mma (`kquant_gemm_mma_ks`) when the
//!   partials plane holds it, else the batch-invariant dp4a z-tile;
//! - more: the mmq-layout activations + `kquant_gemm_w4a8_pipe2`, the
//!   128x128 int8-mma tile with the cp.async ring.
//!
//! The rungs are qwen35's (`qwen35/ops.rs::mmq_kq_pre` / `kq_mm_pre`), read
//! rather than shared: gemma4 stages into its own `pf_*` planes and its
//! prefill lanes already own the row split, so what this module adds is the
//! dispatch, not a second ladder.
//!
//! The flat 32-weight types (Q5_0 here) reach the same entry points through
//! the pack's i-quant dense lanes; the loader pads their rows to whole
//! super-blocks (2112 -> 2304) so the tile GEMM applies at prefill widths.

use cudarc::driver::CudaSlice;

use super::{ExpertPlanes, Hparams, Plane, Scratch};
use crate::gpu::{GluAct, GpuError, GpuExecutor, QuantTensor, RepackedKQ, RepackedQ8};

/// The int8 staging a k-quant W4A8 launch reads for ONE activation row: the
/// quantized row, its per-32 scales and its per-16 sums (the Q4_K/Q5_K mu
/// operand; unread for the other types).
pub(crate) struct KqStage<'a> {
    pub xq: &'a mut CudaSlice<i8>,
    pub xs: &'a mut CudaSlice<f32>,
    pub ssums: &'a mut CudaSlice<f32>,
    /// a W4A4 NVFP4 plane's activation codes / scales
    pub nvq: &'a mut CudaSlice<i8>,
    pub nvs: &'a mut CudaSlice<u8>,
}

/// The staging the r-row rungs read: the strided int8 pair + per-16 sums
/// (2..=64 rows, the `pf_xq`/`pf_xs` planes), the mmq tile + its per-32
/// sums (> 64 rows), and the K-split partials plane.
pub(crate) struct KqRows<'a> {
    pub xq: &'a mut CudaSlice<i8>,
    pub xs: &'a mut CudaSlice<f32>,
    pub ssums: &'a mut CudaSlice<f32>,
    pub yq: &'a mut CudaSlice<u8>,
    pub xsums: &'a mut CudaSlice<f32>,
    pub part: &'a mut CudaSlice<f32>,
    /// a W4A4 NVFP4 plane's activation codes / scales, r rows
    pub nvq: &'a mut CudaSlice<i8>,
    pub nvs: &'a mut CudaSlice<u8>,
    /// the W4A16 prefill route's staging, armed by [`kq_rows16!`] only
    pub pf16: Option<Pf16<'a>>,
}

/// What the W4A16 prefill route reads (see [`pf16_stage`]): THIS call's
/// input rows already narrowed to bf16, and the scratch a plane decodes
/// into.
pub(crate) struct Pf16<'a> {
    pub x16: &'a CudaSlice<half::bf16>,
    pub w16: &'a mut CudaSlice<half::bf16>,
}

/// The decode-row staging off a `Scratch` - disjoint fields, so it sits next
/// to `&sc.normed` / `&mut sc.q` in the same call without a borrow clash.
macro_rules! kq_stage {
    ($sc:expr) => {
        &mut $crate::gpu_model::gemma4::planes::KqStage {
            xq: &mut $sc.kq_xq,
            xs: &mut $sc.kq_xs,
            ssums: &mut $sc.kq_ssums,
            nvq: &mut $sc.nv_xq,
            nvs: &mut $sc.nv_xs,
        }
    };
}
pub(crate) use kq_stage;

/// The r-row staging off a `Scratch` (same borrow property).
macro_rules! kq_rows {
    ($sc:expr) => {
        &mut $crate::gpu_model::gemma4::planes::KqRows {
            xq: &mut $sc.pf_xq,
            xs: &mut $sc.pf_xs,
            ssums: &mut $sc.pf_ssums,
            yq: &mut $sc.pf_yq,
            xsums: &mut $sc.pf_xsums,
            part: &mut $sc.pf_skfix,
            nvq: &mut $sc.nv_xq,
            nvs: &mut $sc.nv_xs,
            pf16: None,
        }
    };
}
pub(crate) use kq_rows;

/// [`kq_rows!`] with the W4A16 prefill route armed when `$on` - the
/// [`pf16_stage`] verdict for the input this call reads, which the caller
/// staged into `pf_x16`. Never arm it over any other input: the route
/// multiplies whatever `pf_x16` holds.
macro_rules! kq_rows16 {
    ($sc:expr, $on:expr) => {
        &mut $crate::gpu_model::gemma4::planes::KqRows {
            xq: &mut $sc.pf_xq,
            xs: &mut $sc.pf_xs,
            ssums: &mut $sc.pf_ssums,
            yq: &mut $sc.pf_yq,
            xsums: &mut $sc.pf_xsums,
            part: &mut $sc.pf_skfix,
            nvq: &mut $sc.nv_xq,
            nvs: &mut $sc.nv_xs,
            pf16: $on.then_some($crate::gpu_model::gemma4::planes::Pf16 {
                x16: &$sc.pf_x16,
                w16: &mut $sc.pf_w16,
            }),
        }
    };
}
pub(crate) use kq_rows16;

impl Plane {
    pub(crate) fn dims(&self) -> &[usize] {
        match self {
            Plane::Q8(w) => &w.dims,
            Plane::Bf16(w) => &w.dims,
            Plane::Kq(w) => &w.dims,
            Plane::Nvf4(w) => &w.dims,
        }
    }

    /// The Q8 plane, or None when this tensor is not in that class. Arms that
    /// can only consume Q8 must route around on None rather than assume.
    pub(crate) fn q8(&self) -> Option<&RepackedQ8> {
        match self {
            Plane::Q8(w) => Some(w),
            Plane::Bf16(_) | Plane::Kq(_) | Plane::Nvf4(_) => None,
        }
    }

    /// The k-quant plane, or None.
    pub(crate) fn kq(&self) -> Option<&RepackedKQ> {
        match self {
            Plane::Kq(w) => Some(w),
            Plane::Q8(_) | Plane::Bf16(_) | Plane::Nvf4(_) => None,
        }
    }

    /// The ModelOpt NVFP4 plane, or None.
    pub(crate) fn nvf4(&self) -> Option<&super::Nvf4Dense> {
        match self {
            Plane::Nvf4(w) => Some(w),
            Plane::Q8(_) | Plane::Bf16(_) | Plane::Kq(_) => None,
        }
    }

    /// A ModelOpt NVFP4 plane - served as shipped, never the source of a
    /// twin (its bytes are e2m1 codes, not bf16 or Q8).
    pub(crate) fn is_nvf4(&self) -> bool {
        matches!(self, Plane::Nvf4(_))
    }

    /// Has the Q8 plane been stubbed by the reclaim pass (bytes freed, dims
    /// kept)? A bf16 or k-quant plane is never stubbed - nothing else can
    /// serve it.
    pub(crate) fn is_stub(&self) -> bool {
        matches!(self, Plane::Q8(w) if w.data.len() == 48)
    }

    /// The Q8 data stream's length - what the stub tests read (32 bytes =
    /// an F8R/F8A stub, 48 = a reclaim stub). A bf16 or k-quant plane is
    /// never a stub and answers `usize::MAX`, so every `<= N` test stays
    /// false for it.
    pub(crate) fn q8_len(&self) -> usize {
        match self {
            Plane::Q8(w) => w.data.len(),
            Plane::Bf16(_) | Plane::Kq(_) | Plane::Nvf4(_) => usize::MAX,
        }
    }

    /// Resident device bytes of the plane (both streams).
    pub(crate) fn bytes(&self) -> u64 {
        match self {
            Plane::Q8(w) => (w.data.len() + w.scale.len()) as u64,
            Plane::Bf16(w) => w.bytes.len() as u64,
            Plane::Kq(w) => (w.data.len() + w.scales.len()) as u64,
            Plane::Nvf4(w) => (w.w.data.len() + w.w.scale.len()) as u64,
        }
    }

    /// `y = W x`, r == 1. Q8 and bf16 stay exact; a k-quant plane stages the
    /// row into `st` and takes the W4A8 GEMV.
    pub(crate) fn gemv(
        &self,
        exec: &GpuExecutor,
        st: &mut KqStage<'_>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        match self {
            Plane::Q8(w) => exec.q8_0_gemv_repacked(w, None, x, y),
            Plane::Bf16(w) => exec.bf16_gemv(w, None, x, y),
            Plane::Kq(w) => {
                kq_stage_x(exec, st, x, w.dims[0])?;
                kq_gemv(exec, w, st, y)
            }
            Plane::Nvf4(w) => nvf4_mm_q(exec, w, (st.nvq, st.nvs), x, y, 1),
        }
    }

    /// `y = W x` landing at output-row offset `off` - the fused `[q|k|v]`
    /// decode row's writer.
    pub(crate) fn gemv_at(
        &self,
        exec: &GpuExecutor,
        st: &mut KqStage<'_>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        off: usize,
    ) -> Result<(), GpuError> {
        match self {
            Plane::Q8(w) => exec.q8_0_gemv_repacked_at(w, x, y, off),
            Plane::Bf16(w) => exec.bf16_gemv_at(w, x, y, off),
            Plane::Kq(w) => {
                kq_stage_x(exec, st, x, w.dims[0])?;
                kq_gemv_at(exec, w, st, y, off)
            }
            Plane::Nvf4(w) => nvf4_gemv_at(exec, w, x, y, off),
        }
    }

    /// [`Plane::gemv_at`] over a stage the caller already filled for this
    /// input: the k-quant arm reads `st` without re-quantizing, the others
    /// ignore it. The q|k|v concat row at r == 1 stages once and lands all
    /// three segments through this.
    pub(crate) fn gemv_at_pre(
        &self,
        exec: &GpuExecutor,
        st: &KqStage<'_>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        off: usize,
    ) -> Result<(), GpuError> {
        match self {
            Plane::Q8(w) => exec.q8_0_gemv_repacked_at(w, x, y, off),
            Plane::Bf16(w) => exec.bf16_gemv_at(w, x, y, off),
            Plane::Kq(w) => kq_gemv_at(exec, w, st, y, off),
            Plane::Nvf4(w) => nvf4_gemv_at(exec, w, x, y, off),
        }
    }

    /// The exact-class GEMV for a family that never loads a k-quant plane
    /// (PaddleOCR-VL borrows this enum for its Q8_0 / bf16 file and stages no
    /// int8 row): Q8 and bf16 as [`Plane::gemv`], a k-quant plane refused
    /// by name rather than served through staging the caller does not own.
    pub(crate) fn gemv_exact(
        &self,
        exec: &GpuExecutor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        match self {
            Plane::Q8(w) => exec.q8_0_gemv_repacked(w, None, x, y),
            Plane::Bf16(w) => exec.bf16_gemv(w, None, x, y),
            Plane::Kq(_) => Err(GpuError::Unsupported(
                "k-quant plane on a lane without W4A8 staging".into(),
            )),
            Plane::Nvf4(_) => Err(GpuError::Unsupported(
                "NVFP4 plane on a lane without its staging".into(),
            )),
        }
    }

    /// The exact-class GEMM twin of [`Plane::gemv_exact`].
    pub(crate) fn gemm_exact(
        &self,
        exec: &GpuExecutor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        r: usize,
    ) -> Result<(), GpuError> {
        match self {
            Plane::Q8(w) => exec.q8_0_gemm_repacked(w, None, x, y, r),
            Plane::Bf16(w) => exec.bf16_gemm(w, None, x, y, r),
            Plane::Kq(_) => Err(GpuError::Unsupported(
                "k-quant plane on a lane without W4A8 staging".into(),
            )),
            Plane::Nvf4(_) => Err(GpuError::Unsupported(
                "NVFP4 plane on a lane without its staging".into(),
            )),
        }
    }

    /// `y = W x` over `r` activation rows (`x` `[r, in]`, `y` `[r, out]`).
    /// The Q8 arm is the plain repacked GEMM - the callers' tuned Q8 ladders
    /// sit at the call sites; this is the class-generic form.
    pub(crate) fn gemm(
        &self,
        exec: &GpuExecutor,
        rows: &mut KqRows<'_>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        r: usize,
    ) -> Result<(), GpuError> {
        match self {
            Plane::Q8(w) => exec.q8_0_gemm_repacked(w, None, x, y, r),
            Plane::Bf16(w) => exec.bf16_gemm(w, None, x, y, r),
            Plane::Kq(w) => kq_mm_rows(exec, w, rows, x, y, r),
            Plane::Nvf4(w) => nvf4_mm(exec, w, rows, x, y, r),
        }
    }
}

/// Rows from which a W4A16 plane takes the prefill route: its bf16 decode
/// is a fixed cost per call (one plane read, a 4x wider plane written) that
/// the bf16 tile's rate pays back only on wide walks. Below it a fragment
/// plane rides its own tile over staged bf16 activations (slot 1107, the
/// decode in its k loop) - GB10, Muse's planes, cold, route -> tile: q 4096
/// x 6656 at 1024 / 2048 rows 998 -> 774 / 1720 -> 1429 us, o 1083 -> 774 /
/// 1682 -> 1508; even at 3072 (q 2027 vs 2072, o 2253 vs 2168); the route
/// from 4096 (q 2729 vs 2859) and at 8192 (5156 vs 5607). A narrow plane (k
/// / v, 256 wide) fills too few of the route's tiles to win before 4096.
/// On GB10 (cc 12.1) slot 1107's weights-as-B tile now beats the route at
/// every width (q 4096 rows 2329 us; served, one binary: 8K TTFT 2.86 ->
/// 2.72 s, 32K 12.30 -> 11.82, 100K 46.55 -> 45.59), so the route is off
/// there; 3072 elsewhere, the last width measured. PADDOCK_G4_PF16_ROWS
/// moves it for A/B.
pub(crate) fn pf16_rows(exec: &GpuExecutor) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let pin = *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_G4_PF16_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
    });
    pin.unwrap_or(if exec.compute_capability() == (12, 1) {
        usize::MAX
    } else {
        3072
    })
}

/// Does `w` take the W4A16 prefill route at `r` rows?
fn pf16_takes(exec: &GpuExecutor, w: &super::Nvf4Dense, r: usize) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    w.act.is_none()
        && r >= if w.dims[1] >= 1024 {
            pf16_rows(exec)
        } else {
            pf16_rows(exec).max(4096)
        }
        && exec.has_nvf4_dequant_bf16(w.w.layout)
        && exec.has_nvf4_pf16()
        && !*OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_NO_NVF4_PF16").is_some())
}

/// Rows from which a fragment plane reads its activations as a staged bf16
/// copy (slot 1107) instead of converting f32 out of L2 in every K-stage of
/// the tile: the copy is one small pass per input, shared by every plane
/// that reads it; the tile's activation bytes per stage halve and leave its
/// k loop. PADDOCK_G4_TC16_ROWS moves it for A/B (0 = off).
pub(crate) fn tc16_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_G4_TC16_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(17, |n: usize| if n == 0 { usize::MAX } else { n })
    })
}

/// Does `w` read a staged bf16 copy of its input at `r` rows (slot 1107)?
/// Fragment W4A16 planes below the prefill route's widths.
pub(crate) fn tc16_takes(exec: &GpuExecutor, w: &super::Nvf4Dense, r: usize) -> bool {
    w.act.is_none()
        && w.w.layout == crate::gpu::Nvf4Layout::Frag
        && r >= tc16_rows()
        && exec.has_nvf4_gemm_tc16()
}

/// Does `w` read a staged bf16 copy of its input at `r` rows - the W4A16
/// prefill route or the bf16-activation tile ([`pf16_stage`]'s verdict
/// without the conversion)?
pub(crate) fn x16_stages(exec: &GpuExecutor, w: &Plane, r: usize) -> bool {
    w.nvf4()
        .is_some_and(|p| pf16_takes(exec, p, r) || tc16_takes(exec, p, r))
}

/// Stage `x` (`r` rows of `w`'s input) as bf16 into `x16` when `w` takes
/// the W4A16 prefill route or the bf16-activation tile ([`tc16_takes`]),
/// and say whether it did: the verdict arms [`kq_rows16!`] for every plane
/// that reads this same `x` (q, k, v and the output gate share one staging;
/// o stages its own).
pub(crate) fn pf16_stage(
    exec: &GpuExecutor,
    w: &Plane,
    x: &CudaSlice<f32>,
    x16: &mut CudaSlice<half::bf16>,
    r: usize,
) -> Result<bool, GpuError> {
    let n = r * w.dims()[0];
    let on = x16_stages(exec, w, r) && x16.len() >= n;
    if on {
        exec.convert_f32_bf16(x, x16, n)?;
    }
    Ok(on)
}

/// The attention output projection under the bf16 residual: where the plane
/// takes the bf16-activation tile, it lands as bf16 in `pf_p16` (slot 1115 -
/// the f32 landing rounded to nearest, which the residual's norm rounds to
/// anyway) and `sc.p16` says so; elsewhere the plane's own f32 landing in
/// `pf_proj`. `staged`: the output gate landed the input in `pf_x16` already.
pub(crate) fn wo_bres(
    exec: &GpuExecutor,
    lw: &super::LayerWeights,
    sc: &mut Scratch,
    r: usize,
    staged: bool,
) -> Result<(), GpuError> {
    let pf16 = staged || pf16_stage(exec, &lw.wo, &sc.pf_attn, &mut sc.pf_x16, r)?;
    sc.p16 = false;
    if let (true, Plane::Nvf4(w)) = (pf16, &lw.wo)
        && !pf16_takes(exec, w, r)
        && tc16_takes(exec, w, r)
        && sc.pf_p16.len() >= r * w.dims[1]
    {
        sc.p16 = exec.nvf4_gemm_tc16_o16(&w.w, &sc.pf_x16, &mut sc.pf_p16, r)?;
        if sc.p16 {
            return Ok(());
        }
    }
    lw.wo
        .gemm(exec, kq_rows16!(sc, pf16), &sc.pf_attn, &mut sc.pf_proj, r)
}

/// A [`Plane::Nvf4`] over `r` rows in its declared class. W4A16: the
/// f32-activation GEMVs (one row, or the row-batched twin to 8 rows - bit-
/// exact per row against the one-row kernel), the tensor-core GEMM past
/// that (bf16 activations: the reference's own class for these planes) -
/// and at prefill widths, when the caller staged the input ([`pf16_stage`]),
/// the plane decoded exactly to bf16 (slot 1100) under the bf16 prefill tile
/// with the global scale on its landing (slot 1101): the same class, the
/// same exact weights, only the sums' order moves.
/// W4A4: the rows quantized to NVFP4 against the static input scale
/// (`quantize_nvf4_gs` at `1 / s`) and the f4 x f4 GEMM carrying `s` back -
/// the ModelOpt recipe the MLP was trained (QAD) and calibrated in.
fn nvf4_mm(
    exec: &GpuExecutor,
    w: &super::Nvf4Dense,
    rows: &mut KqRows<'_>,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    r: usize,
) -> Result<(), GpuError> {
    match rows.pf16.as_mut() {
        Some(p) if pf16_takes(exec, w, r) && p.w16.len() >= w.dims[0] * w.dims[1] => {
            exec.nvf4_dequant_bf16(&w.w, p.w16)?;
            exec.bf16_gemm_pf_sc(p.w16, (w.dims[0], w.dims[1]), w.w.scale2, p.x16, y, r)
        }
        Some(p) if tc16_takes(exec, w, r) => exec.nvf4_gemm_tc16(&w.w, p.x16, y, r),
        _ => nvf4_mm_q(exec, w, (rows.nvq, rows.nvs), x, y, r),
    }
}

/// `pf_gate = G pf_normed`, `pf_up = U pf_normed` over `r` rows. Two W4A4
/// NVFP4 planes calibrated with the same input scale (every Muse Glimmer 1.5
/// layer) read ONE quantize of the shared input - the second was the first's
/// bytes again. Otherwise each plane on its own class.
///
/// When the down plane takes the glu fused into its quantize ([`glu_fuses`])
/// and the two planes share their global scale too, slot 1105 goes further:
/// one GEMM over both planes lands the down's codes in `nv_xq` / `nv_xs`
/// (the codes the two GEMMs + slot 1102 make) and `sc.swq` tells
/// [`glu_down`] they are there - `pf_gate` / `pf_up` are never written.
/// `sc.ffn_in`: the input's codes already sit where [`ffn_in_codes`] says
/// (the post-attention sandwich landed them) and `pf_normed` may not hold
/// the rows.
pub(crate) fn gate_up(
    exec: &GpuExecutor,
    lw: &super::LayerWeights,
    sc: &mut Scratch,
    (r, act): (usize, GluAct),
) -> Result<(), GpuError> {
    let (g, u) = (&lw.ffn_gate, &lw.ffn_up);
    sc.swq = false;
    let landed = std::mem::take(&mut sc.ffn_in);
    if let (Plane::Nvf4(gw), Plane::Nvf4(uw)) = (g, u)
        && let Some((swq, s)) = ffn_in_codes(exec, lw, sc, (r, act))
    {
        let n = r * gw.dims[0];
        let (q, qs) = if swq {
            (&mut sc.nv_gq, &mut sc.nv_gs)
        } else {
            (&mut sc.nv_xq, &mut sc.nv_xs)
        };
        if !landed {
            exec.quantize_nvf4_gs(&sc.pf_normed, q, qs, n, 1.0 / s)?;
        }
        if let (true, Plane::Nvf4(d)) = (swq, &lw.ffn_down) {
            let sd = d.act.expect("ffn_in_codes checked the down's static scale");
            let codes = (&mut sc.nv_xq, &mut sc.nv_xs);
            let gu = (&gw.w, &uw.w);
            sc.swq =
                exec.nvf4_gemm_f4t_swq2_gs(gu, s, (&sc.nv_gq, &sc.nv_gs), codes, 1.0 / sd, r)?;
            if sc.swq {
                return Ok(());
            }
        }
        let (q, qs) = if swq {
            (&sc.nv_gq, &sc.nv_gs)
        } else {
            (&sc.nv_xq, &sc.nv_xs)
        };
        exec.nvf4_gemm_f4_scaled(&gw.w, s, q, qs, &mut sc.pf_gate, None, r, None)?;
        return exec.nvf4_gemm_f4_scaled(&uw.w, s, q, qs, &mut sc.pf_up, None, r, None);
    }
    debug_assert!(!landed, "FFN codes landed for a pair that reads f32 rows");
    g.gemm(exec, kq_rows!(sc), &sc.pf_normed, &mut sc.pf_gate, r)?;
    u.gemm(exec, kq_rows!(sc), &sc.pf_normed, &mut sc.pf_up, r)
}

/// Where [`gate_up`] quantizes the FFN input at `r` rows: `Some((true, s))`
/// = slot 1105's input plane (`nv_gq` / `nv_gs`), `Some((false, s))` = the
/// two planes' shared one (`nv_xq` / `nv_xs`), `s` the planes' static input
/// scale (the codes are against `1.0 / s`) - so the post-attention sandwich
/// can land them in its pass. None = the pair reads f32 rows.
pub(crate) fn ffn_in_codes(
    exec: &GpuExecutor,
    lw: &super::LayerWeights,
    sc: &Scratch,
    (r, act): (usize, GluAct),
) -> Option<(bool, f32)> {
    let (Plane::Nvf4(gw), Plane::Nvf4(uw)) = (&lw.ffn_gate, &lw.ffn_up) else {
        return None;
    };
    // an e4m3 twin of the pair would outrank gate_up in the prefill walk
    if lw.f8_gu.is_some() || lw.f8_gate.is_some() || lw.f8r_gate.is_some() || lw.f8t_gu.is_some() {
        return None;
    }
    let (Some(s), Some(su)) = (gw.act, uw.act) else {
        return None;
    };
    if s.to_bits() != su.to_bits() || gw.dims[0] != uw.dims[0] {
        return None;
    }
    let swq = matches!(&lw.ffn_down, Plane::Nvf4(d) if d.act.is_some())
        && swq_takes(exec, (gw, uw), r)
        && glu_fuses(exec, &lw.ffn_down, act)
        && sc.nv_gq.len() >= r * gw.dims[0] / 2
        && sc.nv_xq.len() >= r * gw.dims[1] / 2;
    Some((swq, s))
}

/// Does slot 1105 take the gate / up pair at `r` rows? From 33 rows - past
/// the 32-column decode tile: at verify widths the pair's one launch with the
/// weight-box prefetch beats two planes plus slot 1102 (GB10, Muse, cold: 64
/// rows 775 vs ~811 us, 96 rows 797 vs ~1020 on f4c) - row layout, one
/// global scale, the tile's shape gates.
fn swq_takes(exec: &GpuExecutor, (g, u): (&super::Nvf4Dense, &super::Nvf4Dense), r: usize) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    r > 32
        && exec.has_nvf4_gemm_f4t_swq2_gs()
        && matches!(
            g.w.layout,
            crate::gpu::Nvf4Layout::Row | crate::gpu::Nvf4Layout::Blocked
        )
        && g.w.layout == u.w.layout
        && g.dims == u.dims
        && g.w.scale2.to_bits() == u.w.scale2.to_bits()
        && g.dims[0].is_multiple_of(256)
        && g.dims[1].is_multiple_of(64)
        && !*OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_NO_NVF4_SWQ2").is_some())
}

/// Does the FFN down plane `w` take its activations straight from the gate
/// and up planes (slot 1102)? A W4A4 NVFP4 plane on SiLU: the codes its own
/// quantize would make of the swiglu plane, without that f32 plane written.
pub(crate) fn glu_fuses(exec: &GpuExecutor, w: &Plane, act: GluAct) -> bool {
    matches!((w, act), (Plane::Nvf4(d), GluAct::Silu) if d.act.is_some())
        && exec.has_swiglu_quantize_nvf4_gs()
        && !*NO_GLU_Q.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_NO_GLU_NVF4").is_some())
}

/// `pf_proj = W glu(pf_gate, pf_up)` over `r` rows - the FFN's last step:
/// fused where [`glu_fuses`] (bit-identical to the two passes), else the glu
/// in place into `pf_gate`, then the plane's own class.
pub(crate) fn glu_down(
    exec: &GpuExecutor,
    w: &Plane,
    sc: &mut Scratch,
    (n_ff, r): (usize, usize),
    act: GluAct,
) -> Result<(), GpuError> {
    if let (true, Plane::Nvf4(d)) = (glu_fuses(exec, w, act), w) {
        let s = d.act.expect("glu_fuses checked the static scale");
        // slot 1105 already landed these codes ([`gate_up`])
        if !std::mem::take(&mut sc.swq) {
            exec.swiglu_quantize_nvf4_gs(
                &sc.pf_gate,
                &sc.pf_up,
                &mut sc.nv_xq,
                &mut sc.nv_xs,
                r * n_ff,
                1.0 / s,
            )?;
        }
        // the bf16 residual's tail reads the landing as bf16 (slot 1116)
        if sc.bres && sc.pf_p16.len() >= r * d.dims[1] {
            sc.p16 = exec.nvf4_gemm_f4_o16(&d.w, s, (&sc.nv_xq, &sc.nv_xs), &mut sc.pf_p16, r)?;
            if sc.p16 {
                return Ok(());
            }
        }
        return exec.nvf4_gemm_f4_scaled(
            &d.w,
            s,
            &sc.nv_xq,
            &sc.nv_xs,
            &mut sc.pf_proj,
            None,
            r,
            None,
        );
    }
    exec.glu(&mut sc.pf_gate, &sc.pf_up, r * n_ff, act)?;
    w.gemm(exec, kq_rows!(sc), &sc.pf_gate, &mut sc.pf_proj, r)
}

static NO_GLU_Q: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// [`nvf4_mm`]'s declared-class lanes without the prefill route - the one-row
/// callers hold a `KqStage`, not `KqRows`.
fn nvf4_mm_q(
    exec: &GpuExecutor,
    w: &super::Nvf4Dense,
    (nvq, nvs): (&mut CudaSlice<i8>, &mut CudaSlice<u8>),
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    r: usize,
) -> Result<(), GpuError> {
    match w.act {
        None => nvf4_a16(exec, w, x, y, r),
        Some(s) => {
            exec.quantize_nvf4_gs(x, nvq, nvs, r * w.dims[0], 1.0 / s)?;
            exec.nvf4_gemm_f4_scaled(&w.w, s, nvq, nvs, y, None, r, None)
        }
    }
}

/// A W4A16 [`Plane::Nvf4`] over `r` f32 rows - no activation staging, so the
/// sites that hold none (the attention output gate) call it directly. A W4A4
/// plane is refused: its declared class needs the static-scale quantize.
pub(crate) fn nvf4_a16(
    exec: &GpuExecutor,
    w: &super::Nvf4Dense,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    r: usize,
) -> Result<(), GpuError> {
    if w.act.is_some() {
        return Err(GpuError::Unsupported(
            "W4A4 NVFP4 plane on a W4A16 site".into(),
        ));
    }
    if w.w.layout == crate::gpu::Nvf4Layout::Frag {
        // a fragment plane's tile beats every GEMV from one row on (GB10:
        // the head 3.73 -> 3.29 ms, o 85 -> 77 us) and reads the activations
        // in bf16, the checkpoint's own class for these planes - so a decode
        // row and a verify row walk the same class
        exec.nvf4_gemm_tc(&w.w, x, y, None, r)
    } else if r == 1 {
        exec.nvf4_gemv(&w.w, x, y, None)
    } else if r <= 8 || !exec.has_nvf4_gemm_tc() {
        exec.nvf4_gemv_batch(&w.w, x, y, None, r)
    } else {
        exec.nvf4_gemm_tc(&w.w, x, y, None, r)
    }
}

/// [`Plane::Nvf4`] at an output offset (one row): the W4A16 GEMV moved; a
/// W4A4 plane has no offset writer (the fused rows that ask are attention's,
/// all W4A16).
fn nvf4_gemv_at(
    exec: &GpuExecutor,
    w: &super::Nvf4Dense,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    off: usize,
) -> Result<(), GpuError> {
    if w.act.is_some() {
        return Err(GpuError::Unsupported(
            "W4A4 NVFP4 plane at an output offset".into(),
        ));
    }
    exec.nvf4_gemv_at(&w.w, x, y, off)
}

/// Quantize one f32 row of `n` into the stage (int8 + per-32 scales + per-16
/// sums, one launch). Callers stage once per shared input and run every
/// plane that reads it off the same stage (the quantize-dedupe rule).
pub(crate) fn kq_stage_x(
    exec: &GpuExecutor,
    st: &mut KqStage<'_>,
    x: &CudaSlice<f32>,
    n: usize,
) -> Result<(), GpuError> {
    exec.quantize_q8_sums(x, st.xq, st.xs, st.ssums, n)
}

/// The staged W4A8 GEMV: `y = W x` off `st`.
pub(crate) fn kq_gemv(
    exec: &GpuExecutor,
    w: &RepackedKQ,
    st: &KqStage<'_>,
    y: &mut CudaSlice<f32>,
) -> Result<(), GpuError> {
    let needs = crate::gpu::kq_needs_sums(w.ty);
    exec.kquant_gemv_w4a8(w, st.xq, st.xs, needs.then_some(&*st.ssums), y)
}

/// The staged W4A8 GEMV writing from `y[off]` - the whole plane at an
/// output offset (the k-quant family only: a flat 32-weight plane has no
/// row-offset form, and the loader never puts one on a q/k/v seat, whose
/// width is the 256-aligned n_embd).
pub(crate) fn kq_gemv_at(
    exec: &GpuExecutor,
    w: &RepackedKQ,
    st: &KqStage<'_>,
    y: &mut CudaSlice<f32>,
    off: usize,
) -> Result<(), GpuError> {
    let needs = crate::gpu::kq_needs_sums(w.ty);
    exec.kquant_gemv_w4a8_rows(
        w,
        0,
        w.dims[1],
        st.xq,
        st.xs,
        needs.then_some(&*st.ssums),
        y,
        off,
    )
}

/// One launch over 2-3 same-input k-quant planes off one stage (the decode
/// q|k|v and gate|up merges); segments may mix types (Q4_K q/k beside a
/// Q6_K v is exactly the Q4_K_M pairing).
pub(crate) fn kq_gemv_multi(
    exec: &GpuExecutor,
    segs: &mut [(&RepackedKQ, &mut CudaSlice<f32>)],
    st: &KqStage<'_>,
) -> Result<(), GpuError> {
    if exec.has_kquant_gemv_w4a8_multi() {
        return exec.kquant_gemv_w4a8_multi(segs, st.xq, st.xs, st.ssums);
    }
    for (w, y) in segs.iter_mut() {
        kq_gemv(exec, w, st, y)?;
    }
    Ok(())
}

/// The r-row W4A8 ladder over one k-quant plane: `y [r, out] = W x [r, in]`.
/// See the module note for the rungs. `r == 1` stages into the same planes
/// (the strided pair is the single row's layout too).
pub(crate) fn kq_mm_rows(
    exec: &GpuExecutor,
    w: &RepackedKQ,
    rows: &mut KqRows<'_>,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    r: usize,
) -> Result<(), GpuError> {
    let needs = crate::gpu::kq_needs_sums(w.ty);
    let (in_dim, out_dim) = (w.dims[0], w.dims[1]);
    if r == 1 {
        exec.quantize_q8_sums(x, rows.xq, rows.xs, rows.ssums, in_dim)?;
        return exec.kquant_gemv_w4a8(w, rows.xq, rows.xs, needs.then_some(&*rows.ssums), y);
    }
    if r > 64 {
        // The tile walks whole super-blocks: the loader pads every k-quant
        // plane's in dim to 256 (the flat types' rows included), so a
        // width that is not is a loader defect, said so rather than served
        // through a per-token dp4a walk the strided planes cannot even hold
        // (they are 192 rows deep).
        if !in_dim.is_multiple_of(256) {
            return Err(GpuError::Unsupported(format!(
                "k-quant plane [{in_dim} x {out_dim}] at {r} rows: in dim not tile-aligned"
            )));
        }
        exec.quantize_q8_mmq(x, rows.yq, in_dim, r)?;
        if needs {
            exec.mmq_sums(rows.yq, rows.xsums, in_dim, r)?;
        }
        let xs = needs.then_some(&*rows.xsums);
        return exec.kquant_gemm_w4a8_tile(w, rows.yq, xs, y, r);
    }
    exec.quantize_q8(x, rows.xq, rows.xs, r * in_dim)?;
    if needs {
        exec.q8_sums_strided(rows.xq, rows.ssums, in_dim, r)?;
    }
    let ss = needs.then_some(&*rows.ssums);
    if exec.has_kquant_gemv_w4a8_nc() && GpuExecutor::kquant_gemv_w4a8_nc_fits(w, r) {
        return exec.kquant_gemv_w4a8_nc(w, rows.xq, rows.xs, ss, y, r);
    }
    // the ks fixup plane holds the K-split partials for every layer shape;
    // the vocab head does not fit it (8 x 262144 x 64 f32) and takes the
    // z-tile, which needs no partials
    if r >= 3 && exec.has_kquant_mma_ks() && rows.part.len() >= 8 * 64 * out_dim {
        exec.kquant_gemm_decode(w, rows.xq, rows.xs, ss, rows.part, y, r)
    } else {
        exec.kquant_gemm_dp4a(w, rows.xq, rows.xs, ss, y, r)
    }
}

/// Where the family's embedding rows come from. A tied head IS the table
/// and nothing else is resident: a k-quant head on its repacked streams, a
/// Q8_0 head through slot 832's gather out of its repacked plane (bit-
/// identical to the raw gather), a bf16 head as the file's own bytes. The
/// raw table stays only beside an untied head (muse-glimmer) or on a pack
/// without slot 832.
pub(crate) enum EmbdTable<'a> {
    Raw(&'a QuantTensor),
    Q8r(&'a RepackedQ8),
    Kq(&'a RepackedKQ),
    /// a ModelOpt NVFP4 table (Muse Glimmer 1.5's W4A16 embedding), rows
    /// decoded exactly (slot 1096)
    Nvf4(&'a crate::gpu::Nvf4Plane),
}

impl<'a> EmbdTable<'a> {
    /// Off the model's fields (not a method on the model: the callers hold
    /// `&mut self.scratch` at the same time).
    pub(crate) fn of(
        raw: &'a Option<QuantTensor>,
        nvf4: &'a Option<crate::gpu::Nvf4Plane>,
        head: &'a Plane,
    ) -> Self {
        if let Some(w) = nvf4 {
            return EmbdTable::Nvf4(w);
        }
        match (raw, head) {
            (Some(t), _) => EmbdTable::Raw(t),
            (None, Plane::Q8(w)) => EmbdTable::Q8r(w),
            (None, Plane::Bf16(t)) => EmbdTable::Raw(t),
            (None, Plane::Kq(w)) => EmbdTable::Kq(w),
            (None, Plane::Nvf4(w)) => EmbdTable::Nvf4(&w.w),
        }
    }

    /// Device-selected rows -> `out [n, embd]`, times `scale`.
    pub(crate) fn gather(
        &self,
        exec: &GpuExecutor,
        ids: &CudaSlice<u32>,
        out: &mut CudaSlice<f32>,
        embd: usize,
        n: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        match self {
            EmbdTable::Raw(t) => exec.embed_gather_plane(t, ids, out, embd, n, scale),
            EmbdTable::Q8r(w) => exec.embed_gather_q8r(w, ids, out, embd, n, scale),
            EmbdTable::Kq(w) => {
                exec.kquant_gather(w, ids, out, embd, n)?;
                if scale != 1.0 {
                    exec.scale(out, scale, n * embd)?;
                }
                Ok(())
            }
            EmbdTable::Nvf4(w) => exec.nvf4_embed_gather(w, ids, out, n, scale),
        }
    }

    /// One host-side id -> `out [embd]`, unscaled. `id_dev` is the one-slot
    /// device buffer the k-quant gather reads the id from.
    pub(crate) fn row(
        &self,
        exec: &GpuExecutor,
        id: u32,
        id_dev: &mut CudaSlice<u32>,
        out: &mut CudaSlice<f32>,
        embd: usize,
    ) -> Result<(), GpuError> {
        match self {
            EmbdTable::Raw(t) => exec.dequant_slice(t, id as usize * t.row_bytes(embd), out),
            EmbdTable::Q8r(w) => {
                exec.stream
                    .memcpy_htod(&[id], id_dev)
                    .map_err(|e| GpuError::Driver(e.to_string()))?;
                exec.embed_gather_q8r(w, id_dev, out, embd, 1, 1.0)
            }
            EmbdTable::Kq(w) => {
                exec.stream
                    .memcpy_htod(&[id], id_dev)
                    .map_err(|e| GpuError::Driver(e.to_string()))?;
                exec.kquant_gather(w, id_dev, out, embd, 1)
            }
            EmbdTable::Nvf4(w) => {
                exec.stream
                    .memcpy_htod(&[id], id_dev)
                    .map_err(|e| GpuError::Driver(e.to_string()))?;
                exec.nvf4_embed_gather(w, id_dev, out, 1, 1.0)
            }
        }
    }
}

impl ExpertPlanes {
    /// The Q8 expert trio, or None when the layer's experts are k-quant.
    pub(crate) fn q8(&self) -> Option<(&RepackedQ8, &RepackedQ8, &RepackedQ8)> {
        match self {
            ExpertPlanes::Q8 { gate, up, down } => Some((gate, up, down)),
            ExpertPlanes::Kq { .. } => None,
        }
    }

    pub(crate) fn kq(&self) -> Option<(&RepackedKQ, &RepackedKQ, &RepackedKQ)> {
        match self {
            ExpertPlanes::Kq { gate, up, down } => Some((gate, up, down)),
            ExpertPlanes::Q8 { .. } => None,
        }
    }
}

/// The routed experts on k-quant seats: `moe_xn [r, n_embd] = sum_slot w *
/// down_e(geglu(gate_e x, up_e x))` off the router's `moe_idx` / `moe_w`
/// and the int8 expert input in `moe_xq` / `moe_xs`. Two classes, the
/// boundary the shape sets (rows >= experts, as `qwen4exp` elects it):
///
/// - decode: the token-batched pair (one block per routed pair per output
///   row - fills the die from r = 1, re-reads a routed row per token);
/// - prefill: gate+up on the sorted TENSOR-CORE pair over a `moe_align`
///   BM=32 CSR (slot 660 - int8 mma straight off the raw k-quant strips,
///   its fused per-32 quantize writing the sorted rows), moved to pair-
///   major rows by the unsort (slot 601); the register-tiled or grouped
///   pair when the tensor-core pair cannot take the planes (mixed types,
///   an i-quant seat, an unaligned width); then the expert-grouped CSR
///   (`moe_align_bm` at the group the routing density wants) and the
///   grouped down over one full-width column chunk (the partials plane is
///   `[pairs, n_embd]` exactly), folded per token in ascending slot order.
///   Measured on the 4-slot batched tick (3 x 256-row canvases + a read,
///   pairs 6272): the tiled pair took the tick to 12.25 s where the Q8
///   sorted pair had it at 9.2; the tensor-core pair is the same class
///   the Q8 seats ride.
///
/// The gate+up epilogue is the family's GEGLU (slots 657-660). The down is
/// a flat 32-weight plane at the expert's own width (704 on the A4B), and
/// behind the tensor-core pair it rides the expert-major TENSOR-CORE down
/// (slot 603): one block per (64-row strip, expert) walks all of the
/// expert's pairs straight off the pair's sorted rows, so the unsort, the
/// grouped CSR and the grouped down drop out of the walk. A width that is
/// not a whole number of 128-weight stages (704 = 5.5) needs the pack's
/// tail marker (slot 668); without it, or without the tensor-core pair,
/// the grouped down over the CSR is the prefill down. Same numeric class
/// as the Q8 pair: exact int8 dots, f32 block scales, the Q4_K mu term on
/// per-16 activation sums.
pub(super) fn g4_moe_experts_kq(
    exec: &GpuExecutor,
    sc: &mut Scratch,
    hp: &Hparams,
    gate: &RepackedKQ,
    up: &RepackedKQ,
    down: &RepackedKQ,
    r: usize,
) -> Result<(), GpuError> {
    let (k, ff, embd, n_expert) = (hp.n_expert_used, hp.ff_exp, hp.n_embd, hp.n_expert);
    let pairs = r * k;
    let act = hp.glu_act();
    if act == GluAct::Gelu && !exec.has_kquant_moe_geglu() {
        return Err(GpuError::MissingOp("kquant MoE GEGLU pair (slots 657-660)"));
    }
    let needs = crate::gpu::kq_needs_sums;
    let ng = needs(gate.ty) || needs(up.ty);
    let nd = needs(down.ty);
    if ng {
        exec.q8_sums_strided(&sc.moe_xq, &mut sc.moe_ssums, embd, r)?;
    }
    let grp = (pairs >= n_expert
        && exec.has_kquant_moe_grp()
        && exec.has_kquant_moe_down_grp()
        && paddock_models::dev_var_os!("PADDOCK_NO_KQMOE_GRP").is_none())
    .then(|| GpuExecutor::kq_moe_group_for(pairs, n_expert));
    // a block per group with every expert's tail padded, and never more
    // blocks than routed pairs (an expert with no row needs no block)
    let blocks_for = |bm: usize| (pairs + n_expert * (bm - 1)).div_ceil(bm).min(pairs).max(1);
    // the tensor-core pair: one k-quant type for gate and up, whole
    // super-blocks in, a 32-aligned ff, and the unsort to feed the grouped
    // down from its sorted rows
    let mma = grp.is_some()
        && gate.ty == up.ty
        && !crate::gpu::kq_is_iq(gate.ty)
        && embd.is_multiple_of(256)
        && ff.is_multiple_of(32)
        && exec.has_kquant_moe_mma()
        && exec.has_moe_q8_rows_unsort()
        && paddock_models::dev_var_os!("PADDOCK_NO_KQMOE_MMA").is_none();
    // the expert-major tensor-core down behind it (slot 603): reads the
    // pair's sorted rows in place, so the unsort and the bm CSR are not
    // built when it runs. One scale per 32 weights = the flat seats (Q5_0 /
    // Q8_0 on the A4B's 704-wide rows); a width that is not whole 128-weight
    // stages needs the tail marker (slot 668)
    let dmma = mma
        && crate::gpu::kq_flat32(down.ty)
        && (ff.is_multiple_of(128) || exec.has_kquant_moe_down_mma_e_tail())
        && exec.has_kquant_moe_down_mma_e()
        && paddock_models::dev_var_os!("PADDOCK_NO_KQMOE_DMMA").is_none();
    let mb32 = blocks_for(32);
    match grp {
        Some(bm) => {
            let blocks = blocks_for(bm);
            if !dmma {
                exec.moe_align_bm(
                    &sc.moe_idx,
                    &mut sc.kq_srow,
                    &mut sc.kq_sslot,
                    &mut sc.kq_bexp,
                    r,
                    k,
                    n_expert,
                    bm,
                    blocks,
                )?;
            }
            if mma {
                exec.moe_align(
                    &sc.moe_idx,
                    &mut sc.moe_srow,
                    &mut sc.moe_sslot,
                    &mut sc.moe_bexp,
                    r,
                    k,
                    n_expert,
                    mb32,
                )?;
                exec.kquant_moe_gate_up_mma_act(
                    act,
                    gate,
                    up,
                    &sc.moe_srow,
                    &sc.moe_bexp,
                    &sc.moe_xq,
                    &sc.moe_xs,
                    ng.then_some(&sc.moe_ssums),
                    &mut sc.kq_sfq,
                    &mut sc.kq_sfs,
                    mb32,
                )?;
                if !dmma {
                    exec.moe_q8_rows_unsort(
                        &sc.kq_sfq,
                        &sc.kq_sfs,
                        &sc.moe_srow,
                        &sc.moe_sslot,
                        &sc.moe_bexp,
                        &mut sc.moe_fq,
                        &mut sc.moe_fs,
                        ff,
                        k,
                        mb32,
                    )?;
                }
            } else if bm == GpuExecutor::KQ_MOE_TILE_BM
                && embd.is_multiple_of(128)
                && exec.has_kquant_moe_gate_up_tile()
            {
                exec.kquant_moe_gate_up_tile_act(
                    act,
                    gate,
                    up,
                    &sc.kq_srow,
                    &sc.kq_sslot,
                    &sc.kq_bexp,
                    &sc.moe_xq,
                    &sc.moe_xs,
                    ng.then_some(&sc.moe_ssums),
                    &mut sc.moe_fused,
                    k,
                    r,
                    blocks,
                )?;
            } else {
                exec.kquant_moe_gate_up_grp_act(
                    act,
                    gate,
                    up,
                    &sc.kq_srow,
                    &sc.kq_sslot,
                    &sc.kq_bexp,
                    &sc.moe_xq,
                    &sc.moe_xs,
                    ng.then_some(&sc.moe_ssums),
                    &mut sc.moe_fused,
                    k,
                    r,
                    blocks,
                    bm,
                )?;
            }
        }
        None => exec.kquant_moe_gate_up_act(
            act,
            gate,
            up,
            &sc.moe_idx,
            &sc.moe_xq,
            &sc.moe_xs,
            ng.then_some(&sc.moe_ssums),
            &mut sc.moe_fused,
            k,
            r,
        )?,
    }
    // the tensor-core pair quantized its rows in registers; every other
    // form left f32 rows in moe_fused
    if !mma {
        exec.quantize_q8(&sc.moe_fused, &mut sc.moe_fq, &mut sc.moe_fs, pairs * ff)?;
    }
    // (the tensor-core down sums its per-16 bytes in-kernel off the sorted
    // rows; the pair-major sums plane is for the grouped and pair downs)
    if nd && !dmma {
        exec.q8_sums_strided(&sc.moe_fq, &mut sc.moe_ssums, ff, pairs)?;
    }
    if dmma {
        // one full-width chunk: the partials plane is [pairs, n_embd] exactly,
        // and a strip's block walks every pair of its expert once
        exec.kquant_moe_down_mma_e(
            down,
            &sc.moe_srow,
            &sc.moe_sslot,
            &sc.moe_bexp,
            &sc.moe_w,
            &sc.kq_sfq,
            &sc.kq_sfs,
            &mut sc.moe_emap,
            &mut sc.moe_part,
            0,
            embd,
            k,
            r,
            n_expert,
            mb32,
        )?;
        exec.moe_part_fold_at(&sc.moe_part, &mut sc.moe_xn, embd, 0, embd, k, r)?;
        return Ok(());
    }
    match grp {
        Some(bm) => {
            let blocks = blocks_for(bm);
            exec.kquant_moe_down_grp(
                down,
                &sc.kq_srow,
                &sc.kq_sslot,
                &sc.kq_bexp,
                &sc.moe_w,
                &sc.moe_fq,
                &sc.moe_fs,
                nd.then_some(&sc.moe_ssums),
                &mut sc.moe_part,
                0,
                embd,
                k,
                r,
                blocks,
                bm,
            )?;
            exec.moe_part_fold_at(&sc.moe_part, &mut sc.moe_xn, embd, 0, embd, k, r)?;
        }
        None => {
            // the column-tiled down keeps the die full once there are a few
            // tokens' worth of blocks; below that the plain kernel's
            // one-float blocks already outnumber the SMs
            if r >= 16 && exec.has_kquant_moe_down_cols() {
                exec.kquant_moe_down_cols(
                    down,
                    &sc.moe_idx,
                    &sc.moe_w,
                    &sc.moe_fq,
                    &sc.moe_fs,
                    nd.then_some(&sc.moe_ssums),
                    &mut sc.moe_xn,
                    k,
                    r,
                    4,
                )?;
            } else {
                exec.kquant_moe_down(
                    down,
                    &sc.moe_idx,
                    &sc.moe_w,
                    &sc.moe_fq,
                    &sc.moe_fs,
                    nd.then_some(&sc.moe_ssums),
                    &mut sc.moe_xn,
                    k,
                    r,
                )?;
            }
        }
    }
    Ok(())
}
