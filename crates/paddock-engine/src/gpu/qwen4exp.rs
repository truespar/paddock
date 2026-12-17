//! Qwen3.8-Flash-Next (`qwen4_exp`) op wrappers - pack slots 506-516.
//!
//! The family's genuinely new math: the 4-stream hyper-connection residual
//! (grouped (1+w) norm, low-rank mix, gated combine), the PLE n-gram gate,
//! a causal conv with a DILATION, and the two GDN bits whose existing pack
//! twins are subtly the wrong shape for this checkpoint class - a gated norm
//! that gates with silu instead of sigmoid, and a key-head widening that maps
//! `vh % n_k_heads` (the GGUF lane's load-permuted order) instead of the raw
//! safetensors `repeat_interleave`. Plus the MoE pair this family needs and
//! the pack did not have: a gate+up NVFP4 expert GEMV with a fused swiglu
//! (every other nvf4 expert consumer is nemotron's gate-matrix-free relu2),
//! and the shared expert's per-token SCALAR sigmoid gate.
//!
//! Every entry point is parity-gated against `paddock_kernels::reference::
//! qwen4exp` in `tests/gpu_qwen4exp_ops.rs`.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, SyncOnDrop};
use paddock_kernels::abi::{GDN_BLK_TOKENS, gdn_blk_scratch};

use super::error::check;
use super::types::{Nvf4MoeLayout, Nvf4MoePlane, QuantTensor};
use super::{GpuError, GpuExecutor};

/// A hyper-connection state plane: f32, or f16 - a prompt walk keeps its
/// 4-stream state in f16 (the passes over it are most of its traffic; the
/// math stays f32, stores saturate). The hc wrappers take one and pick the
/// matching kernel.
pub enum HcPlane<'a> {
    F32(&'a CudaSlice<f32>),
    F16(&'a CudaSlice<half::f16>),
}

/// [`HcPlane`], written.
pub enum HcPlaneMut<'a> {
    F32(&'a mut CudaSlice<f32>),
    F16(&'a mut CudaSlice<half::f16>),
}

/// The router plane a routing front reads ([`GpuExecutor::q4x_route_front`]):
/// the f32 plane, or the bf16 plane it widens - only where every f32 weight
/// is a bf16 value, so both give each product the same value.
#[derive(Clone, Copy)]
pub enum RouterPlane<'a> {
    F32(&'a CudaSlice<f32>),
    Bf16(&'a CudaSlice<u16>),
}

/// The most rows the routing front serves; past them it declines. The pack
/// has the number too (PD_ROUTE_FRONT_ROWS), and what holds the two together
/// is `route_front_is_the_three_launches` (tests/gpu_qwen4exp_ops.rs), which
/// asks for 64 rows and for 65.
pub const ROUTE_FRONT_ROWS: usize = 64;

/// The routing front's ticket words a stream holds: one for the columns and
/// one a 4-row token group up to `ROUTE_FRONT_ROWS`.
pub const ROUTE_FRONT_TICKETS: usize = 1 + ROUTE_FRONT_ROWS / 4;

impl HcPlane<'_> {
    pub fn is_h16(&self) -> bool {
        matches!(self, HcPlane::F16(_))
    }
    pub fn len(&self) -> usize {
        match self {
            HcPlane::F32(p) => p.len(),
            HcPlane::F16(p) => p.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub(crate) fn ptr<'s>(
        &'s self,
        stream: &'s std::sync::Arc<cudarc::driver::CudaStream>,
    ) -> (u64, SyncOnDrop<'s>) {
        match self {
            HcPlane::F32(p) => p.device_ptr(stream),
            HcPlane::F16(p) => p.device_ptr(stream),
        }
    }
}

impl HcPlaneMut<'_> {
    pub fn is_h16(&self) -> bool {
        matches!(self, HcPlaneMut::F16(_))
    }
    pub(crate) fn ptr<'s>(
        &'s mut self,
        stream: &'s std::sync::Arc<cudarc::driver::CudaStream>,
    ) -> (u64, SyncOnDrop<'s>) {
        match self {
            HcPlaneMut::F32(p) => p.device_ptr_mut(stream),
            HcPlaneMut::F16(p) => p.device_ptr_mut(stream),
        }
    }
}

/// What a call of the block recurrence (slot 1183) launches: the chunks'
/// coefficients, the walk off them, or both. One launch of the first over rows
/// `0..n` serves walks over pieces of them that start on a page of 16.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GdnBlkPart {
    Coef,
    Walk,
    Both,
}

/// The rows a block recurrence (slot 1183) walks.
pub enum GdnRuns<'a> {
    /// `len` rows from row `from`, against one state.
    One { from: usize, len: usize },
    /// `runs` runs over the first `rows` rows, the longest `longest`:
    /// `tables` = (row offset, length, slot) a run.
    Many {
        tables: (&'a CudaSlice<u32>, &'a CudaSlice<u32>, &'a CudaSlice<u32>),
        runs: usize,
        rows: usize,
        longest: usize,
    },
}

impl GpuExecutor {
    /// True when the pack carries the whole qwen4_exp family. The lane elects
    /// on this once at load, so an older pack is a loud refusal at model-load
    /// rather than a `MissingOp` mid-forward.
    pub fn has_qwen4exp_ops(&self) -> bool {
        self.kernels.q4x_group_norm_1p.is_some()
            && self.kernels.q4x_hc_mix.is_some()
            && self.kernels.q4x_hc_combine.is_some()
            && self.kernels.q4x_scale_silu.is_some()
            && self.kernels.q4x_ple_gate.is_some()
            && self.kernels.q4x_conv_dil.is_some()
            && self.kernels.q4x_conv_dil_step.is_some()
            && self.kernels.q4x_gdn_gated_norm.is_some()
            && self.kernels.q4x_gdn_split_widen.is_some()
            && self.kernels.q4x_add_gated_row.is_some()
            && self.kernels.q4x_moe_gu_swiglu.is_some()
            && self.kernels.q4x_combine_norm.is_some()
    }

    /// `y[r,:] += x[r,:] * sigmoid(s[r])` - the MoE shared expert's per-token
    /// SCALAR gate. Not [`Self::mul_sigmoid`], which gates elementwise against
    /// a full-width plane.
    pub fn q4x_add_gated_row(
        &self,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        s: &CudaSlice<f32>,
        rows: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_add_gated_row
            .ok_or(GpuError::MissingOp("q4x_add_gated_row"))?;
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (sp, _g3) = s.device_ptr(&self.stream);
        let (yp, _g1) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract
        check(unsafe {
            f(
                yp as *mut _,
                xp as *const _,
                sp as *const _,
                rows as u32,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::q4x_hc_combine`] reading the inject vector at an ELEMENT offset
    /// inside `inj`. The launch-folded hyper-connection writes its inject
    /// logits as the tail rows of the low-rank projection's own output, so the
    /// combine reads them in place instead of paying a copy that would give
    /// back the launch the fold just saved. Pure base-pointer arithmetic - the
    /// kernel is slot 508 unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_hc_combine_at(
        &self,
        mut h: HcPlaneMut<'_>,
        block_out: &CudaSlice<f32>,
        inj: &CudaSlice<f32>,
        inj_off: usize,
        rows: usize,
        hc: usize,
        hidden: usize,
    ) -> Result<(), GpuError> {
        let f = if h.is_h16() {
            self.kernels.q4x_hc_combine_h16
        } else {
            self.kernels.q4x_hc_combine
        }
        .ok_or(GpuError::MissingOp("q4x_hc_combine"))?;
        let (bp, _g2) = block_out.device_ptr(&self.stream);
        let (ip, _g3) = inj.device_ptr(&self.stream);
        let (hp, _g1) = h.ptr(&self.stream);
        // SAFETY: ABI contract; the offset stays inside `inj` by construction
        // (the caller owns the fused layout that put it there)
        check(unsafe {
            f(
                hp as *mut _,
                bp as *const _,
                (ip + (inj_off * 4) as u64) as *const _,
                rows as u32,
                hc as u32,
                hidden as u32,
                self.stream_ptr(),
            )
        })
    }

    /// The hyper-connection combine FUSED with the grouped (1+w) norm that
    /// follows it: `h[s,:] += block_out * 2*sigmoid(inj[s]/hc)`, then the
    /// normalized `(1+w)` image of the UPDATED state into `xn`. One launch and
    /// one pass over the 4-stream state instead of two of each. `inj_off` is
    /// the element offset of the inject vector (non-zero when it rides the
    /// tail of a folded low-rank output); `norm_w` is the FOLLOWING norm's
    /// full-width weight.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_combine_norm(
        &self,
        mut h: HcPlaneMut<'_>,
        block_out: &CudaSlice<f32>,
        inj: &CudaSlice<f32>,
        inj_off: usize,
        norm_w: &CudaSlice<f32>,
        xn: &mut CudaSlice<f32>,
        xn16: Option<&mut CudaSlice<half::bf16>>,
        rows: usize,
        hc: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = if h.is_h16() {
            self.kernels.q4x_combine_norm_h16
        } else {
            self.kernels.q4x_combine_norm
        }
        .ok_or(GpuError::MissingOp("q4x_combine_norm"))?;
        let (bp, _g2) = block_out.device_ptr(&self.stream);
        let (ip, _g3) = inj.device_ptr(&self.stream);
        let (wp, _g4) = norm_w.device_ptr(&self.stream);
        let (hp, _g1) = h.ptr(&self.stream);
        let (op, _g5) = xn.device_ptr_mut(&self.stream);
        let mp = match xn16 {
            Some(m) => {
                let (p, _g) = m.device_ptr_mut(&self.stream);
                p as *mut core::ffi::c_void
            }
            None => core::ptr::null_mut(),
        };
        // SAFETY: ABI contract; the inject offset is inside `inj` by
        // construction (the caller owns the fused layout that put it there)
        check(unsafe {
            f(
                hp as *mut _,
                bp as *const _,
                (ip + (inj_off * 4) as u64) as *const _,
                wp as *const _,
                op as *mut _,
                rows as u32,
                hc as u32,
                hidden as u32,
                eps,
                mp,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries the quantizing combine_norm (slot 602).
    pub fn has_q4x_combine_norm_q8mmq(&self) -> bool {
        self.kernels.q4x_combine_norm_q8mmq.is_some()
    }

    /// [`Self::q4x_combine_norm`] that also writes the normalized state's mmq
    /// activations for the next hyper-connection down (slot 602) into `yq`,
    /// laid in `group_rows`-row groups of `ceil(hc * hidden / 128) x group_rows
    /// x 144` bytes - what one `q8_0_gemm_mmq_pipe` launch reads per group.
    /// The bytes are `quantize_q8_mmq_rows`' on the same `xn`, group by group.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_combine_norm_q8mmq(
        &self,
        mut h: HcPlaneMut<'_>,
        block_out: &CudaSlice<f32>,
        inj: &CudaSlice<f32>,
        inj_off: usize,
        norm_w: &CudaSlice<f32>,
        xn: &mut CudaSlice<f32>,
        yq: &mut CudaSlice<u8>,
        rows: usize,
        hc: usize,
        hidden: usize,
        eps: f32,
        group_rows: usize,
    ) -> Result<(), GpuError> {
        let f = if h.is_h16() {
            self.kernels.q4x_combine_norm_q8mmq_h16
        } else {
            self.kernels.q4x_combine_norm_q8mmq
        }
        .ok_or(GpuError::MissingOp("q4x_combine_norm_q8mmq"))?;
        debug_assert!(
            yq.len() >= rows.div_ceil(group_rows) * (hc * hidden).div_ceil(128) * group_rows * 144
        );
        let (bp, _g2) = block_out.device_ptr(&self.stream);
        let (ip, _g3) = inj.device_ptr(&self.stream);
        let (wp, _g4) = norm_w.device_ptr(&self.stream);
        let (hp, _g1) = h.ptr(&self.stream);
        let (op, _g5) = xn.device_ptr_mut(&self.stream);
        let (qp, _g6) = yq.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 602); the inject offset is inside `inj` by
        // construction and `yq` holds every group the rows reach (asserted)
        check(unsafe {
            f(
                hp as *mut _,
                bp as *const _,
                (ip + (inj_off * 4) as u64) as *const _,
                wp as *const _,
                op as *mut _,
                core::ptr::null_mut(),
                qp as *mut _,
                rows as u32,
                hc as u32,
                hidden as u32,
                eps,
                group_rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries the combine without a stored normalized
    /// state and both of its rebuild consumers (slots 606 - 608).
    pub fn has_q4x_hc_rebuild(&self) -> bool {
        self.kernels.q4x_combine_norm_q8mmq_ns.is_some()
            && self.kernels.q4x_hc_inject_rn.is_some()
            && self.kernels.q8_0_gemm_mmq_pipe_hcmix_rn.is_some()
    }

    /// [`Self::q4x_combine_norm_q8mmq`] without the normalized state (slot
    /// 606): writes `h`, the mmq rows and the per-(row, stream) 1/rms into
    /// `aux[aux_off..aux_off + rows * hc]` - the tail of the next mix's
    /// [norm_w | 1/rms] plane, which [`Self::q4x_hc_inject_rn`] and
    /// `q8_0_gemm_mmq_pipe_hcmix_rn` rebuild every normalized value from,
    /// byte for byte.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_combine_norm_q8mmq_ns(
        &self,
        mut h: HcPlaneMut<'_>,
        block_out: &CudaSlice<f32>,
        inj: &CudaSlice<f32>,
        inj_off: usize,
        norm_w: &CudaSlice<f32>,
        aux: &mut CudaSlice<f32>,
        aux_off: usize,
        yq: &mut CudaSlice<u8>,
        rows: usize,
        hc: usize,
        hidden: usize,
        eps: f32,
        group_rows: usize,
    ) -> Result<(), GpuError> {
        let f = if h.is_h16() {
            self.kernels.q4x_combine_norm_q8mmq_ns_h16
        } else {
            self.kernels.q4x_combine_norm_q8mmq_ns
        }
        .ok_or(GpuError::MissingOp("q4x_combine_norm_q8mmq_ns"))?;
        debug_assert!(
            yq.len() >= rows.div_ceil(group_rows) * (hc * hidden).div_ceil(128) * group_rows * 144
        );
        debug_assert!(aux.len() >= aux_off + rows * hc);
        let (bp, _g2) = block_out.device_ptr(&self.stream);
        let (ip, _g3) = inj.device_ptr(&self.stream);
        let (wp, _g4) = norm_w.device_ptr(&self.stream);
        let (hp, _g1) = h.ptr(&self.stream);
        let (ap, _g5) = aux.device_ptr_mut(&self.stream);
        let (qp, _g6) = yq.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 606); the inject and aux offsets are inside
        // their planes (asserted / by construction), pointers + stream live
        // across the call
        check(unsafe {
            f(
                hp as *mut _,
                bp as *const _,
                (ip + (inj_off * 4) as u64) as *const _,
                wp as *const _,
                (ap + (aux_off * 4) as u64) as *mut _,
                qp as *mut _,
                rows as u32,
                hc as u32,
                hidden as u32,
                eps,
                group_rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// The hc inject (`matvec_f32_batch` of `w` [out_dim][hc * hidden]) over
    /// the normalized state rebuilt from `h` and `aux` = [norm_w (hc * hidden)
    /// | 1/rms (batch * hc)] (slot 607): byte-identical to the matvec over the
    /// stored state.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_hc_inject_rn(
        &self,
        w: &CudaSlice<f32>,
        h: HcPlane<'_>,
        aux: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        hidden: usize,
        hc: usize,
        out_dim: usize,
        batch: usize,
    ) -> Result<(), GpuError> {
        let f = if h.is_h16() {
            self.kernels.q4x_hc_inject_rn_h16
        } else {
            self.kernels.q4x_hc_inject_rn
        }
        .ok_or(GpuError::MissingOp("q4x_hc_inject_rn"))?;
        debug_assert!(w.len() >= out_dim * hc * hidden && h.len() >= batch * hc * hidden);
        debug_assert!(aux.len() >= hc * hidden + batch * hc && out.len() >= batch * out_dim);
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (hp, _g2) = h.ptr(&self.stream);
        let (ap, _g3) = aux.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 607); planes sized as asserted, pointers +
        // stream live across the call
        check(unsafe {
            f(
                wp as *const _,
                hp as *const _,
                ap as *const _,
                op as *mut _,
                hidden as u32,
                hc as u32,
                out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries slot 606 with the inject fold (slot 609).
    pub fn has_q4x_combine_norm_q8mmq_nsi(&self) -> bool {
        self.kernels.q4x_combine_norm_q8mmq_nsi.is_some()
    }

    /// [`Self::q4x_combine_norm_q8mmq_ns`] that also produces the next mix's
    /// inject logits from its norm pass (slot 609): `w_inj` [4][hc * hidden]
    /// f32, `ip` [rows][hc][hc] scratch, the logits into `inj_out` [rows][hc].
    /// This combine's own inject logits come from `inj_in` at an element
    /// offset, or - `None` - from `inj_out` itself at 0 (the fold launches
    /// after the combine has read them). hc 4; the dot re-associates against
    /// the matvec.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_combine_norm_q8mmq_nsi(
        &self,
        mut h: HcPlaneMut<'_>,
        block_out: &CudaSlice<f32>,
        inj_in: Option<(&CudaSlice<f32>, usize)>,
        norm_w: &CudaSlice<f32>,
        aux: &mut CudaSlice<f32>,
        aux_off: usize,
        yq: &mut CudaSlice<u8>,
        w_inj: &CudaSlice<f32>,
        ip: &mut CudaSlice<f32>,
        inj_out: &mut CudaSlice<f32>,
        rows: usize,
        hc: usize,
        hidden: usize,
        eps: f32,
        group_rows: usize,
    ) -> Result<(), GpuError> {
        let f = if h.is_h16() {
            self.kernels.q4x_combine_norm_q8mmq_nsi_h16
        } else {
            self.kernels.q4x_combine_norm_q8mmq_nsi
        }
        .ok_or(GpuError::MissingOp("q4x_combine_norm_q8mmq_nsi"))?;
        debug_assert!(
            yq.len() >= rows.div_ceil(group_rows) * (hc * hidden).div_ceil(128) * group_rows * 144
        );
        debug_assert!(aux.len() >= aux_off + rows * hc);
        debug_assert!(w_inj.len() >= hc * hc * hidden && ip.len() >= rows * hc * hc);
        debug_assert!(inj_out.len() >= rows * hc);
        let (bp, _g2) = block_out.device_ptr(&self.stream);
        let (wp, _g4) = norm_w.device_ptr(&self.stream);
        let (hp, _g1) = h.ptr(&self.stream);
        let (ap, _g5) = aux.device_ptr_mut(&self.stream);
        let (qp, _g6) = yq.device_ptr_mut(&self.stream);
        let (wip, _g7) = w_inj.device_ptr(&self.stream);
        let (ipp, _g8) = ip.device_ptr_mut(&self.stream);
        let (op, _g9) = inj_out.device_ptr_mut(&self.stream);
        let (inp, _g3);
        let in_ptr: u64 = match inj_in {
            Some((x, off)) => {
                (inp, _g3) = x.device_ptr(&self.stream);
                inp + (off * 4) as u64
            }
            None => op,
        };
        // SAFETY: ABI contract (slot 609); every offset is inside its plane
        // (asserted / by construction), the aliasing inject read precedes the
        // fold's write on the stream, pointers + stream live across the call
        check(unsafe {
            f(
                hp as *mut _,
                bp as *const _,
                in_ptr as *const _,
                wp as *const _,
                (ap + (aux_off * 4) as u64) as *mut _,
                qp as *mut _,
                wip as *const _,
                ipp as *mut _,
                op as *mut _,
                rows as u32,
                hc as u32,
                hidden as u32,
                eps,
                group_rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the pack carries [`Self::moe_topk_batch_s`].
    pub fn has_moe_topk_batch_s(&self) -> bool {
        self.kernels.moe_topk_batch_s.is_some()
    }

    /// [`Self::q4x_add_gated_row`] reading the per-row gate at an ELEMENT
    /// offset inside `s` - the folded MoE router writes the shared expert's
    /// scalar gate as row `n_expert` of its own logits.
    #[allow(clippy::too_many_arguments)]
    /// One-launch batched router + shared-gate: topk over a [n, ne+1] logits
    /// plane (row stride ne+1), selection bit-identical to the packed form.
    /// Returns false when the pack lacks the strided slots.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_batch_s(
        &self,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        n_expert: usize,
        row_stride: usize,
        k: usize,
        idx: &mut CudaSlice<u32>,
        w: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.moe_topk_batch_s else {
            return Ok(false);
        };
        let (lp, _g1) = logits.device_ptr(&self.stream);
        let (bp, _g2) = bias.device_ptr(&self.stream);
        let (ip, _g3) = idx.device_ptr_mut(&self.stream);
        let (wp, _g4) = w.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract
        check(unsafe {
            f(
                lp as *const _,
                bp as *const _,
                n_expert as u32,
                row_stride as u32,
                k as u32,
                ip as *mut _,
                wp as *mut _,
                batch as u32,
                self.stream_ptr(),
            )
        })?;
        Ok(true)
    }

    /// Strided twin of [`Self::q4x_add_gated_row_at`]: gate for row r read at
    /// `s[s_off + r*rs]` - the fused router plane's own layout.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_add_gated_row_s(
        &self,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        s: &CudaSlice<f32>,
        s_off: usize,
        rs: usize,
        rows: usize,
        n: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.q4x_add_gated_row_s else {
            return Ok(false);
        };
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (sp, _g3) = s.device_ptr(&self.stream);
        let (yp, _g1) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; offset inside `s` by construction
        check(unsafe {
            f(
                yp as *mut _,
                xp as *const _,
                (sp + (s_off * 4) as u64) as *const _,
                rs as u32,
                rows as u32,
                n as u32,
                self.stream_ptr(),
            )
        })?;
        Ok(true)
    }

    /// Does this pack carry the low-M cluster arm (slots 543/544) for this
    /// die? The pack nulls both on anything but sm_100 (the kernel is
    /// tcgen05/TMEM), so presence is the honest per-device answer and the
    /// load-time warm-up keys off it instead of discovering absence by
    /// launching.
    pub fn has_lowm(&self) -> bool {
        self.kernels.lowm_gemm.is_some() && self.kernels.lowm_warmup.is_some()
    }

    /// slot 543: low-M cluster GEMM over a Dual plane's f16 twin. Returns
    /// false when the pack lacks the slot or the launcher declines.
    pub fn lowm_gemm(
        &self,
        w16: &CudaSlice<half::f16>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        in_dim: usize,
        out_dim: usize,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.lowm_gemm else {
            return Ok(false);
        };
        let (wp, _g1) = w16.device_ptr(&self.stream);
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 543)
        let rc = unsafe {
            f(
                wp as *const _,
                xp as *const _,
                yp as *mut _,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        };
        // cudaErrorInvalidValue = 1: launcher declined the shape
        if rc == 1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// slot 544: run the low-M kernel's cluster warmup on a quiet context.
    pub fn lowm_warmup(
        &self,
        w_dummy: &CudaSlice<half::f16>,
        x_dummy: &CudaSlice<f32>,
        y_dummy: &mut CudaSlice<f32>,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.lowm_warmup else {
            return Ok(false);
        };
        let (wp, _g1) = w_dummy.device_ptr(&self.stream);
        let (xp, _g2) = x_dummy.device_ptr(&self.stream);
        let (yp, _g3) = y_dummy.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 544)
        check(unsafe {
            f(
                wp as *const _,
                xp as *const _,
                yp as *mut _,
                self.stream_ptr(),
            )
        })?;
        Ok(true)
    }

    /// EXPERIMENT (slot 542): cuBLASLt route for a bf16 plane. Returns false
    /// when the pack carries the stub. Never elected outside the
    /// PADDOCK_EXP_CUBLASLT probe legs.
    pub fn exp_lt_gemm(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        in_dim: usize,
        out_dim: usize,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.exp_lt_gemm else {
            return Ok(false);
        };
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 542)
        let rc = unsafe {
            f(
                wp as *const _,
                xp as *const _,
                yp as *mut _,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        };
        // cudaErrorNotSupported = 801: the stub pack (no PD_EXP_LT build)
        if rc == 801 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    pub fn q4x_add_gated_row_at(
        &self,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        s: &CudaSlice<f32>,
        s_off: usize,
        rows: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_add_gated_row
            .ok_or(GpuError::MissingOp("q4x_add_gated_row"))?;
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (sp, _g3) = s.device_ptr(&self.stream);
        let (yp, _g1) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; offset inside `s` by construction
        check(unsafe {
            f(
                yp as *mut _,
                xp as *const _,
                (sp + (s_off * 4) as u64) as *const _,
                rows as u32,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// `matvec_f32_raw` over a ROW SEGMENT of an f32 plane - the batch > 1 arm
    /// of the folded planes, which read one concatenated residency as two
    /// projections instead of holding two.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_f32_rows(
        &self,
        w: &CudaSlice<f32>,
        first_row: usize,
        in_dim: usize,
        out_dim: usize,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .matvec_f32_batch
            .ok_or(GpuError::MissingOp("matvec_f32_batch"))?;
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; the plane is [out, in] row-major, so a row
        // segment is a contiguous byte range
        check(unsafe {
            f(
                (wp + (first_row * in_dim * 4) as u64) as *const _,
                xp as *const _,
                yp as *mut _,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries the exact walk's one-launch f32 matvec
    /// (slot 1176).
    pub fn has_matvec_f32_rows_exact(&self) -> bool {
        self.kernels.matvec_f32_rows_exact.is_some()
    }

    /// [`Self::matvec_f32_rows`] with every row on the bits a one-row call
    /// gives it: `pd_matvec_f32_batch` runs its block-reduce kernel below 16
    /// rows - row-invariant, and the kernel a decode tick's single row takes -
    /// and a warp-per-row tile from 16, which sums K in another order. A
    /// row-exact walk (the speculative verify) takes slot 1176, every row in
    /// one launch: that kernel to 8 rows, past them its multi-row twin (the
    /// same walk, its x loads shared by a few output rows). On a pack without
    /// the slot it runs its rows in chunks of 15.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_f32_rows_exact(
        &self,
        w: &CudaSlice<f32>,
        first_row: usize,
        in_dim: usize,
        out_dim: usize,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<(), GpuError> {
        const CHUNK: usize = 15;
        if w.len() < (first_row + out_dim) * in_dim
            || x.len() < batch * in_dim
            || y.len() < batch * out_dim
        {
            return Err(GpuError::Unsupported(format!(
                "matvec_f32_rows_exact: rows {first_row}..{} of a plane of {} / x {} / y {} for \
                 {batch} rows over {in_dim}",
                first_row + out_dim,
                w.len(),
                x.len(),
                y.len()
            )));
        }
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        if let Some(f) = self.kernels.matvec_f32_rows_exact
            && f32_rows_x_on()
        {
            // SAFETY: ABI contract (slot 1176); x [batch, in_dim] and y
            // [batch, out_dim] row-major, the plane's rows from first_row,
            // all three held to their lengths above
            return check(unsafe {
                f(
                    (wp + (first_row * in_dim * 4) as u64) as *const _,
                    xp as *const _,
                    yp as *mut _,
                    in_dim as u32,
                    out_dim as u32,
                    batch as u32,
                    self.stream_ptr(),
                )
            });
        }
        let f = self
            .kernels
            .matvec_f32_batch
            .ok_or(GpuError::MissingOp("matvec_f32_batch"))?;
        let mut r0 = 0;
        while r0 < batch {
            let rows = (batch - r0).min(CHUNK);
            // SAFETY: ABI contract; x [batch, in_dim] and y [batch, out_dim]
            // row-major (lengths checked above), so a row range is a pointer
            // offset on each
            check(unsafe {
                f(
                    (wp + (first_row * in_dim * 4) as u64) as *const _,
                    (xp + (r0 * in_dim * 4) as u64) as *const _,
                    (yp + (r0 * out_dim * 4) as u64) as *mut _,
                    in_dim as u32,
                    out_dim as u32,
                    rows as u32,
                    self.stream_ptr(),
                )
            })?;
            r0 += rows;
        }
        Ok(())
    }

    pub fn bf16_gemv2_swiglu(
        &self,
        wg: &CudaSlice<u8>,
        wu: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        in_dim: usize,
        out_dim: usize,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.bf16_gemv2_swiglu else {
            return Ok(false);
        };
        let (gp, _g1) = wg.device_ptr(&self.stream);
        let (up, _g2) = wu.device_ptr(&self.stream);
        let (xp, _g3) = x.device_ptr(&self.stream);
        let (yp, _g4) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 546)
        let rc = unsafe {
            f(
                gp as *const _,
                up as *const _,
                xp as *const _,
                yp as *mut _,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        };
        if rc == 1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// The W4A16 SwiGLU NVFP4 MoE pair (gate|up GEMV + the down that
    /// accumulates) - the floor a SwiGLU NVFP4 MoE build serves on.
    pub fn has_q4x_moe_gu_swiglu(&self) -> bool {
        self.kernels.q4x_moe_gu_swiglu.is_some() && self.kernels.nvf4_moe_down_acc.is_some()
    }

    /// Whether the pack carries the expert-grouped gate|up (slot 1177,
    /// [`Self::q4x_moe_gu_swiglu_grp`]).
    pub fn has_q4x_moe_gu_swiglu_grp(&self) -> bool {
        self.kernels.q4x_moe_gu_swiglu_grp.is_some()
    }

    pub fn q4x_moe_gu_swiglu(
        &self,
        gate: &Nvf4MoePlane,
        up: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        k: usize,
        batch: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_moe_gu_swiglu
            .ok_or(GpuError::MissingOp("q4x_moe_gu_swiglu"))?;
        q4x_gu_planes_ok("q4x_moe_gu_swiglu", gate, up)?;
        let (gd, _a1) = gate.data.device_ptr(&self.stream);
        let gate_sc = gate.row_scale.as_ref().unwrap_or(&gate.scale);
        let (gs, _a2) = gate_sc.device_ptr(&self.stream);
        let (g2, _a3) = gate.scale2.device_ptr(&self.stream);
        let (ud, _a4) = up.data.device_ptr(&self.stream);
        let up_sc = up.row_scale.as_ref().unwrap_or(&up.scale);
        let (us, _a5) = up_sc.device_ptr(&self.stream);
        let (u2, _a6) = up.scale2.device_ptr(&self.stream);
        let (ip, _a7) = idx.device_ptr(&self.stream);
        let (xp, _a8) = x.device_ptr(&self.stream);
        let (yp, _a9) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; shapes come from the planes themselves
        check(unsafe {
            f(
                gd as *const _,
                gs as *const _,
                g2 as *const _,
                ud as *const _,
                us as *const _,
                u2 as *const _,
                ip as *const _,
                xp as *const _,
                yp as *mut _,
                gate.in_dim as u32,
                gate.ff as u32,
                k as u32,
                batch as u32,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::q4x_moe_gu_swiglu`] with an expert's slots walked by one CTA
    /// column off its rows staged once (slot 1177): where several rows pick
    /// one expert, its gate|up streams once instead of once a pick. Every
    /// (slot, row) is the pair launcher's staged kernel's, bit for bit.
    /// `cols` is the launch's scratch for the routing's columns, at least
    /// `2 * (1 + batch * k)` long. `Ok(false)` where the pack lacks the slot
    /// or the launcher declines (no staged walk for this shape, or `batch * k
    /// > 256`): the caller runs the pair launcher.
    pub fn q4x_moe_gu_swiglu_grp(
        &self,
        gate: &Nvf4MoePlane,
        up: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        cols: &mut CudaSlice<u32>,
        k: usize,
        batch: usize,
    ) -> Result<bool, GpuError> {
        self.gu_swiglu_grp(gate, up, Some(idx), x, y, cols, k, batch)
    }

    /// [`Self::q4x_moe_gu_swiglu_grp`] over the columns the routing front
    /// already laid out in `cols` ([`Self::q4x_route_front`]).
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_moe_gu_swiglu_grp_cols(
        &self,
        gate: &Nvf4MoePlane,
        up: &Nvf4MoePlane,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        cols: &mut CudaSlice<u32>,
        k: usize,
        batch: usize,
    ) -> Result<bool, GpuError> {
        self.gu_swiglu_grp(gate, up, None, x, y, cols, k, batch)
    }

    #[allow(clippy::too_many_arguments)]
    fn gu_swiglu_grp(
        &self,
        gate: &Nvf4MoePlane,
        up: &Nvf4MoePlane,
        idx: Option<&CudaSlice<u32>>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        cols: &mut CudaSlice<u32>,
        k: usize,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.q4x_moe_gu_swiglu_grp else {
            return Ok(false);
        };
        // a null routing asks the slot to take `cols` as given: only a pack
        // with the routing front (slot 1210) knows to
        if idx.is_none() && self.kernels.q4x_route_front.is_none() {
            return Ok(false);
        }
        q4x_gu_planes_ok("q4x_moe_gu_swiglu_grp", gate, up)?;
        if cols.len() < 2 * (1 + batch * k) {
            return Err(GpuError::Unsupported(format!(
                "q4x_moe_gu_swiglu_grp: {} column words for {batch} rows of {k}",
                cols.len()
            )));
        }
        let (gd, _a1) = gate.data.device_ptr(&self.stream);
        let gate_sc = gate.row_scale.as_ref().unwrap_or(&gate.scale);
        let (gs, _a2) = gate_sc.device_ptr(&self.stream);
        let (g2, _a3) = gate.scale2.device_ptr(&self.stream);
        let (ud, _a4) = up.data.device_ptr(&self.stream);
        let up_sc = up.row_scale.as_ref().unwrap_or(&up.scale);
        let (us, _a5) = up_sc.device_ptr(&self.stream);
        let (u2, _a6) = up.scale2.device_ptr(&self.stream);
        let idx = idx.map(|i| i.device_ptr(&self.stream));
        let ip = idx.as_ref().map_or(0, |(p, _)| *p);
        let (xp, _a8) = x.device_ptr(&self.stream);
        let (yp, _a9) = y.device_ptr_mut(&self.stream);
        let (cp, _a10) = cols.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1177); shapes come from the planes
        // themselves, and cols was checked against the routing above (a null
        // idx: the routing front's columns, which this pack's slot takes)
        let rc = unsafe {
            f(
                gd as *const _,
                gs as *const _,
                g2 as *const _,
                ud as *const _,
                us as *const _,
                u2 as *const _,
                ip as *const _,
                xp as *const _,
                yp as *mut _,
                cp as *mut _,
                gate.in_dim as u32,
                gate.ff as u32,
                k as u32,
                batch as u32,
                self.stream_ptr(),
            )
        };
        // 801 = cudaErrorNotSupported: the launcher declined
        if rc == 801 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// Whether the pack carries the verify walk's routing front (slot 1210,
    /// [`Self::q4x_route_front`]).
    pub fn has_q4x_route_front(&self) -> bool {
        self.kernels.q4x_route_front.is_some()
    }

    /// Whether the routing front serves a router of `n_expert` experts and
    /// `k` picks a row: the pack carries it, and its launcher takes at most
    /// 256 experts and 16 picks (past them it declines every launch).
    pub fn q4x_route_front_takes(&self, n_expert: usize, k: usize) -> bool {
        self.has_q4x_route_front() && n_expert <= 256 && (1..=16).contains(&k) && k <= n_expert
    }

    /// Whether the routing front lays the grouped gate|up's columns out for
    /// `batch` rows of `k` picks: its launcher's law for them, which is the
    /// grouped launch's own (256 slots).
    pub fn q4x_route_front_cols(&self, k: usize, batch: usize) -> bool {
        batch * k <= 256
    }

    /// A verify walk's MoE routing in one launch (slot 1210): the router's
    /// logits over `batch` rows of `x` into `logits` (`matvec_f32_rows_exact`'s
    /// bits, off `w`), each row's top-`k` picks and weights into `idx` and
    /// `topw` (`moe_topk_batch`'s over `bias`), and - with `cols` - the
    /// grouped gate|up's columns ([`Self::q4x_moe_gu_swiglu_grp_cols`]).
    /// `tickets` is this stream's, [`ROUTE_FRONT_TICKETS`] long and zeroed
    /// when allocated; the launch leaves it zero. `Ok(false)` where the pack
    /// lacks the slot or the launcher declines the shape: the caller runs the
    /// three launches it stands for.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_route_front(
        &self,
        w: RouterPlane<'_>,
        x: &CudaSlice<f32>,
        logits: &mut CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        (in_dim, n_expert, k, batch): (usize, usize, usize, usize),
        idx: &mut CudaSlice<u32>,
        topw: &mut CudaSlice<f32>,
        cols: Option<&mut CudaSlice<u32>>,
        tickets: &mut CudaSlice<u32>,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.q4x_route_front else {
            return Ok(false);
        };
        // declined before the planes are sized against it: past these rows
        // `tickets` is short by design
        if batch > ROUTE_FRONT_ROWS {
            return Ok(false);
        }
        let w_len = match w {
            RouterPlane::F32(p) => p.len(),
            RouterPlane::Bf16(p) => p.len(),
        };
        let short = |what: &str, have: usize, need: usize| {
            Err(GpuError::Unsupported(format!(
                "q4x_route_front: {what} holds {have}, {batch} rows of {n_expert} experts \
                 (k {k}, in {in_dim}) need {need}"
            )))
        };
        if w_len < n_expert * in_dim {
            return short("the router plane", w_len, n_expert * in_dim);
        }
        if x.len() < batch * in_dim {
            return short("x", x.len(), batch * in_dim);
        }
        if logits.len() < batch * n_expert {
            return short("logits", logits.len(), batch * n_expert);
        }
        if bias.len() < n_expert {
            return short("bias", bias.len(), n_expert);
        }
        if idx.len() < batch * k || topw.len() < batch * k {
            return short("idx / topw", idx.len().min(topw.len()), batch * k);
        }
        if let Some(c) = cols.as_ref()
            && c.len() < 2 * (1 + batch * k)
        {
            return short("cols", c.len(), 2 * (1 + batch * k));
        }
        if tickets.len() < 1 + batch.div_ceil(4) {
            return short("tickets", tickets.len(), 1 + batch.div_ceil(4));
        }
        let (wp, w_bf16, _a1) = match w {
            RouterPlane::F32(p) => {
                let (q, g) = p.device_ptr(&self.stream);
                (q, 0, g)
            }
            RouterPlane::Bf16(p) => {
                let (q, g) = p.device_ptr(&self.stream);
                (q, 1, g)
            }
        };
        let (xp, _a2) = x.device_ptr(&self.stream);
        let (lp, _a3) = logits.device_ptr_mut(&self.stream);
        let (bp, _a4) = bias.device_ptr(&self.stream);
        let (ip, _a5) = idx.device_ptr_mut(&self.stream);
        let (tp, _a6) = topw.device_ptr_mut(&self.stream);
        let cols = cols.map(|c| c.device_ptr_mut(&self.stream));
        let cp = cols.as_ref().map_or(0, |(p, _)| *p);
        let (kp, _a8) = tickets.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1210); every plane was checked against
        // the shape above
        let rc = unsafe {
            f(
                wp as *const _,
                w_bf16,
                xp as *const _,
                lp as *mut _,
                bp as *const _,
                in_dim as u32,
                n_expert as u32,
                k as u32,
                batch as u32,
                ip as *mut _,
                tp as *mut _,
                cp as *mut _,
                kp as *mut _,
                self.stream_ptr(),
            )
        };
        // 801 = cudaErrorNotSupported: the launcher declined the shape
        if rc == 801 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// Grouped Gemma RMSNorm with the (1+w) FMA affine: `rows` rows of
    /// `groups * gd`, each group normalized by its own RMS, `w` spanning the
    /// full row width. `x` and `out` may alias (the kernel reads each element
    /// once before writing it).
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_group_norm_1p(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        mirror: Option<&mut CudaSlice<half::bf16>>,
        rows: usize,
        groups: usize,
        gd: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_group_norm_1p
            .ok_or(GpuError::MissingOp("q4x_group_norm_1p"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        let m_guard = mirror.map(|m| m.device_ptr_mut(&self.stream));
        let mp = match &m_guard {
            Some((p, _)) => *p as *mut core::ffi::c_void,
            None => std::ptr::null_mut(),
        };
        // SAFETY: ABI contract; shapes are the caller's, buffers sized by it
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                op as *mut _,
                mp,
                rows as u32,
                groups as u32,
                gd as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::q4x_group_norm_1p`] over the hyper-connection state, f32 or
    /// f16 (slot 1062).
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_group_norm_1p_hc(
        &self,
        x: HcPlane<'_>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        mirror: Option<&mut CudaSlice<half::bf16>>,
        rows: usize,
        groups: usize,
        gd: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let x = match x {
            HcPlane::F32(x) => {
                return self.q4x_group_norm_1p(x, w, out, mirror, rows, groups, gd, eps);
            }
            HcPlane::F16(x) => x,
        };
        let f = self
            .kernels
            .q4x_group_norm_1p_h16
            .ok_or(GpuError::MissingOp("q4x_group_norm_1p_h16"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        let m_guard = mirror.map(|m| m.device_ptr_mut(&self.stream));
        let mp = match &m_guard {
            Some((p, _)) => *p as *mut core::ffi::c_void,
            None => std::ptr::null_mut(),
        };
        // SAFETY: ABI contract (slot 1062); shapes are the caller's
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                op as *mut _,
                mp,
                rows as u32,
                groups as u32,
                gd as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries every hc-state pass over an f16 state
    /// (slots 1062-1072).
    pub fn has_hc_h16(&self) -> bool {
        let k = &self.kernels;
        k.q4x_group_norm_1p_h16.is_some()
            && k.q4x_hc_inject_rn_h16.is_some()
            && k.q4x_hc_combine_h16.is_some()
            && k.q4x_hc_bcast_h16.is_some()
            && k.q4x_hc_add_h16.is_some()
            && k.q4x_combine_norm_h16.is_some()
            && k.q4x_combine_norm_q8mmq_h16.is_some()
            && k.q4x_combine_norm_q8mmq_ns_h16.is_some()
            && k.q4x_combine_norm_q8mmq_nsi_h16.is_some()
            && k.q8_0_gemm_mmq_pipe_hcmix_rn_h16.is_some()
            && k.q4x_hc_widen_h16.is_some()
    }

    /// Slot 1065: `x [rows][hidden]` f32 into every stream of an f16 hc state.
    pub fn q4x_hc_bcast_h16(
        &self,
        x: &CudaSlice<f32>,
        h: &mut CudaSlice<half::f16>,
        rows: usize,
        hc: usize,
        hidden: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_hc_bcast_h16
            .ok_or(GpuError::MissingOp("q4x_hc_bcast_h16"))?;
        if x.len() < rows * hidden || h.len() < rows * hc * hidden {
            return Err(GpuError::Unsupported(format!(
                "q4x_hc_bcast_h16: {rows} rows against undersized planes"
            )));
        }
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (hp, _g2) = h.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1065); sizes checked above
        check(unsafe {
            f(
                xp as *const _,
                hp as *mut _,
                rows as u32,
                hc as u32,
                hidden as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1066: `h[i] += x[i]` over `n` elements, f32 into an f16 hc state.
    pub fn q4x_hc_add_h16(
        &self,
        h: &mut CudaSlice<half::f16>,
        x: &CudaSlice<f32>,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_hc_add_h16
            .ok_or(GpuError::MissingOp("q4x_hc_add_h16"))?;
        if x.len() < n || h.len() < n {
            return Err(GpuError::Unsupported(format!(
                "q4x_hc_add_h16: {n} elements against undersized planes"
            )));
        }
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (hp, _g2) = h.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1066); sizes checked above
        check(unsafe { f(hp as *mut _, xp as *const _, n as u64, self.stream_ptr()) })
    }

    /// Slot 1072: `n` values of an f16 hc state from `src_off` widened into
    /// `dst[dst_off..]` (exact).
    pub fn q4x_hc_widen_h16(
        &self,
        h: &CudaSlice<half::f16>,
        src_off: usize,
        dst: &mut CudaSlice<f32>,
        dst_off: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_hc_widen_h16
            .ok_or(GpuError::MissingOp("q4x_hc_widen_h16"))?;
        if h.len() < src_off + n || dst.len() < dst_off + n {
            return Err(GpuError::Unsupported(format!(
                "q4x_hc_widen_h16: {n} values past a plane's end"
            )));
        }
        let (hp, _g1) = h.device_ptr(&self.stream);
        let (dp, _g2) = dst.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1072); the ranges are checked above
        check(unsafe {
            f(
                (hp + (src_off * 2) as u64) as *const _,
                (dp + (dst_off * 4) as u64) as *mut _,
                n as u64,
                self.stream_ptr(),
            )
        })
    }

    /// Hyper-connection mix reduce: `out[r,d] = Σ_s sigmoid(gate[r,s,d]) *
    /// xn[r,s,d] / hc`. `xn`/`gate` are `[rows, hc*hidden]`, `out` is
    /// `[rows, hidden]`.
    pub fn q4x_hc_mix(
        &self,
        xn: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        mirror: Option<&mut CudaSlice<half::bf16>>,
        rows: usize,
        hc: usize,
        hidden: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_hc_mix
            .ok_or(GpuError::MissingOp("q4x_hc_mix"))?;
        let (xp, _g1) = xn.device_ptr(&self.stream);
        let (gp, _g2) = gate.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        let m_guard = mirror.map(|m| m.device_ptr_mut(&self.stream));
        let mp = match &m_guard {
            Some((p, _)) => *p as *mut core::ffi::c_void,
            None => std::ptr::null_mut(),
        };
        // SAFETY: ABI contract
        check(unsafe {
            f(
                xp as *const _,
                gp as *const _,
                op as *mut _,
                mp,
                rows as u32,
                hc as u32,
                hidden as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Hyper-connection combine: `h[r,s,:] += block_out[r,:] *
    /// 2*sigmoid(inj[r,s]/hc)`, in place on the 4-stream state.
    pub fn q4x_hc_combine(
        &self,
        mut h: HcPlaneMut<'_>,
        block_out: &CudaSlice<f32>,
        inj: &CudaSlice<f32>,
        rows: usize,
        hc: usize,
        hidden: usize,
    ) -> Result<(), GpuError> {
        let f = if h.is_h16() {
            self.kernels.q4x_hc_combine_h16
        } else {
            self.kernels.q4x_hc_combine
        }
        .ok_or(GpuError::MissingOp("q4x_hc_combine"))?;
        let (bp, _g2) = block_out.device_ptr(&self.stream);
        let (ip, _g3) = inj.device_ptr(&self.stream);
        let (hp, _g1) = h.ptr(&self.stream);
        // SAFETY: ABI contract
        check(unsafe {
            f(
                hp as *mut _,
                bp as *const _,
                ip as *const _,
                rows as u32,
                hc as u32,
                hidden as u32,
                self.stream_ptr(),
            )
        })
    }

    /// `m = silu(m * inv)` in place - the low-rank mix's `/hc` then silu.
    pub fn q4x_scale_silu(
        &self,
        m: &mut CudaSlice<f32>,
        n: usize,
        inv: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_scale_silu
            .ok_or(GpuError::MissingOp("q4x_scale_silu"))?;
        let (mp, _g) = m.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract
        check(unsafe { f(mp as *mut _, n as u32, inv, self.stream_ptr()) })
    }

    /// PLE per-stream gate: `gv[r,s,:] = sigmoid(signed_sqrt(K_s·Q_s /
    /// sqrt(hidden))) * value[r,:]`. `kn`/`qn` must already be group-normalized
    /// (`q4x_group_norm_1p` with the key/query norm weights).
    #[allow(clippy::too_many_arguments)]
    /// True when the pack carries the ring-window conv step (slot 533).
    pub fn has_q4x_conv_dil_step_ring(&self) -> bool {
        self.kernels.q4x_conv_dil_step_ring.is_some()
    }

    /// Per-slot dilated conv step over a POSITION-indexed ring window, window
    /// advance fused in (slot 533). `pos[r]` is the position of row r's token;
    /// the pre-conv row for position `q` lives at ring row `q % ((k-1)*dil)`.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_conv_dil_step_ring(
        &self,
        x: &CudaSlice<f32>,
        win: &mut CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        pos: &CudaSlice<u32>,
        dim: usize,
        k: usize,
        dil: usize,
        // the walk's rows `[at, at + rows)`
        at: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_conv_dil_step_ring
            .ok_or(GpuError::MissingOp("q4x_conv_dil_step_ring"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (sp, _g3) = slots.device_ptr(&self.stream);
        let (pp, _g4) = pos.device_ptr(&self.stream);
        let (np, _g5) = win.device_ptr_mut(&self.stream);
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        let (xp, op) = (xp + (at * dim * 4) as u64, op + (at * dim * 4) as u64);
        let (sp, pp) = (sp + (at * 4) as u64, pp + (at * 4) as u64);
        // SAFETY: ABI contract (slot 533)
        check(unsafe {
            f(
                xp as *const _,
                np as *mut _,
                wp as *const _,
                op as *mut _,
                sp as *const _,
                pp as *const _,
                dim as u32,
                k as u32,
                dil as u32,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries the device PLE gather (slot 532).
    pub fn has_q4x_ple_gather(&self) -> bool {
        self.kernels.q4x_ple_gather.is_some()
    }

    /// PLE n-gram row gather off the DEVICE-RESIDENT fp8 table (slot 532).
    ///
    /// `ids` is `[rows, heads]` GLOBAL row ids; `out` is `[rows,
    /// heads*width]` f32, the same layout the host gather produced. The whole
    /// point is that the 51.2 GB table is read on the device: the host twin
    /// is a uniform random read over a 51.2 GB mmap at 160 useful bytes per
    /// 4 KB page, which is what put 0.9-48 s prefill ticks on the ladder.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_ple_gather(
        &self,
        table: &CudaSlice<u8>,
        ids: &CudaSlice<u32>,
        out: &mut CudaSlice<f32>,
        scale: f32,
        rows: usize,
        heads: usize,
        width: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_ple_gather
            .ok_or(GpuError::MissingOp("q4x_ple_gather"))?;
        let (tp, _g1) = table.device_ptr(&self.stream);
        let (ip, _g2) = ids.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 532)
        check(unsafe {
            f(
                tp as *const _,
                ip as *const _,
                op as *mut _,
                scale,
                rows as u32,
                heads as u32,
                width as u32,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack decodes host-staged n-gram rows (slot 697).
    pub fn has_q4x_ple_rows(&self) -> bool {
        self.kernels.q4x_ple_rows.is_some()
    }

    /// Decode `rows` n-gram rows the host copied raw off the table's mapping
    /// (`raw` `[rows, row_bytes]`, one per (token, head) in the ids' order)
    /// into `out` `[rows, width]` f32 - slot 697. `fmt` is the pack's row
    /// format code (qwen4exp.cuh); `scale` the table's tensor scale where the
    /// format has one.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_ple_rows(
        &self,
        raw: &CudaSlice<u8>,
        out: &mut CudaSlice<f32>,
        fmt: u32,
        scale: f32,
        rows: usize,
        width: usize,
        row_bytes: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_ple_rows
            .ok_or(GpuError::MissingOp("q4x_ple_rows"))?;
        let (rp, _g1) = raw.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 697)
        check(unsafe {
            f(
                rp as *const _,
                op as *mut _,
                fmt,
                scale,
                rows as u32,
                width as u32,
                row_bytes as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn q4x_ple_gate(
        &self,
        kn: &CudaSlice<f32>,
        qn: &CudaSlice<f32>,
        value: &CudaSlice<f32>,
        gv: &mut CudaSlice<f32>,
        rows: usize,
        hc: usize,
        hidden: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_ple_gate
            .ok_or(GpuError::MissingOp("q4x_ple_gate"))?;
        let (kp, _g1) = kn.device_ptr(&self.stream);
        let (qp, _g2) = qn.device_ptr(&self.stream);
        let (vp, _g3) = value.device_ptr(&self.stream);
        let (op, _g4) = gv.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract
        check(unsafe {
            f(
                kp as *const _,
                qp as *const _,
                vp as *const _,
                op as *mut _,
                rows as u32,
                hc as u32,
                hidden as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the pack runs a prompt walk's PLE layer over the f16 state
    /// (slots 1232 - 1234), for a conv of `k` taps over streams of `hidden`.
    pub fn has_q4x_ple_walk(&self, k: usize, hidden: usize) -> bool {
        let t = &self.kernels;
        t.q4x_ple_weigh.is_some()
            && t.q4x_ple_add.is_some()
            && t.q4x_ple_source.is_some()
            && k == 4
            && hidden.is_multiple_of(8)
    }

    /// Slot 1232, the first of them: each (row, stream)'s gate `g`
    /// ([`Self::q4x_ple_gate`]'s) and `c = g / rms(g * V)`, `[rows, hc]`, off
    /// the keys `[rows, hc * hidden]`, the state and the values `[rows,
    /// hidden]`. `norms`: the keys' and the state's.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_ple_weigh(
        &self,
        key: &CudaSlice<half::f16>,
        h: &CudaSlice<half::f16>,
        value: &CudaSlice<half::f16>,
        norms: (&CudaSlice<f32>, &CudaSlice<f32>),
        (g, c): (&mut CudaSlice<f32>, &mut CudaSlice<f32>),
        rows: usize,
        (hc, hidden): (usize, usize),
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_ple_weigh
            .ok_or(GpuError::MissingOp("q4x_ple_weigh"))?;
        let hw = hc * hidden;
        if key.len() < rows * hw
            || h.len() < rows * hw
            || value.len() < rows * hidden
            || norms.0.len() < hw
            || norms.1.len() < hw
            || g.len() < rows * hc
            || c.len() < rows * hc
        {
            return Err(GpuError::Unsupported(format!(
                "q4x_ple_weigh: {rows} rows of {hc} x {hidden} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (kp, _g1) = key.device_ptr(st);
        let (hp, _g2) = h.device_ptr(st);
        let (vp, _g3) = value.device_ptr(st);
        let (nk, _g4) = norms.0.device_ptr(st);
        let (nq, _g5) = norms.1.device_ptr(st);
        let (gp, _g6) = g.device_ptr_mut(st);
        let (cp, _g7) = c.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1232); sizes checked above
        check(unsafe {
            f(
                kp as *const _,
                hp as *const _,
                vp as *const _,
                nk as *const _,
                nq as *const _,
                gp as *mut _,
                cp as *mut _,
                rows as u32,
                hc as u32,
                hidden as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1233, the second, over `rows` of the walk, all of one sequence: the
    /// state takes `g * V` and the conv (`conv`: its taps `[hc * hidden, k]`
    /// and its source's norm) of `g * V` over its own rms. `before`: the `(k -
    /// 1) * dil` rows of that source before the first, in order; None: zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_ple_add(
        &self,
        h: &mut CudaSlice<half::f16>,
        value: &CudaSlice<half::f16>,
        (g, c): (&CudaSlice<f32>, &CudaSlice<f32>),
        conv: (&CudaSlice<f32>, &CudaSlice<f32>),
        before: Option<&CudaSlice<f32>>,
        rows: std::ops::Range<usize>,
        (hc, hidden): (usize, usize),
        (k, dil): (usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_ple_add
            .ok_or(GpuError::MissingOp("q4x_ple_add"))?;
        let hw = hc * hidden;
        if h.len() < rows.end * hw
            || value.len() < rows.end * hidden
            || g.len() < rows.end * hc
            || c.len() < rows.end * hc
            || conv.0.len() < hw * k
            || conv.1.len() < hw
            || before.is_some_and(|b| b.len() < (k - 1) * dil * hw)
        {
            return Err(GpuError::Unsupported(format!(
                "q4x_ple_add: rows {rows:?} of {hc} x {hidden} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (hp, _g1) = h.device_ptr_mut(st);
        let (vp, _g2) = value.device_ptr(st);
        let (gp, _g3) = g.device_ptr(st);
        let (cp, _g4) = c.device_ptr(st);
        let (wp, _g5) = conv.0.device_ptr(st);
        let (np, _g6) = conv.1.device_ptr(st);
        let before = before.map(|b| b.device_ptr(st));
        let at = |values: usize, bytes: usize| (rows.start * values * bytes) as u64;
        // SAFETY: ABI contract (slot 1233); sizes checked above
        check(unsafe {
            f(
                (hp + at(hw, 2)) as *mut _,
                (vp + at(hidden, 2)) as *const _,
                (gp + at(hc, 4)) as *const _,
                (cp + at(hc, 4)) as *const _,
                wp as *const _,
                np as *const _,
                before.as_ref().map_or(0, |b| b.0) as *const _,
                rows.len() as u32,
                hc as u32,
                hidden as u32,
                k as u32,
                dil as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1234: `rows` of the conv's source `c * V * (1 + norm_conv)` in f32,
    /// at their own places in `out`.
    pub fn q4x_ple_source(
        &self,
        value: &CudaSlice<half::f16>,
        c: &CudaSlice<f32>,
        norm_conv: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: std::ops::Range<usize>,
        (hc, hidden): (usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_ple_source
            .ok_or(GpuError::MissingOp("q4x_ple_source"))?;
        let hw = hc * hidden;
        if value.len() < rows.end * hidden
            || c.len() < rows.end * hc
            || norm_conv.len() < hw
            || out.len() < rows.end * hw
        {
            return Err(GpuError::Unsupported(format!(
                "q4x_ple_source: rows {rows:?} of {hc} x {hidden} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (vp, _g1) = value.device_ptr(st);
        let (cp, _g2) = c.device_ptr(st);
        let (np, _g3) = norm_conv.device_ptr(st);
        let (op, _g4) = out.device_ptr_mut(st);
        let at = |values: usize, bytes: usize| (rows.start * values * bytes) as u64;
        // SAFETY: ABI contract (slot 1234); sizes checked above
        check(unsafe {
            f(
                (vp + at(hidden, 2)) as *const _,
                (cp + at(hc, 4)) as *const _,
                np as *const _,
                (op + at(hw, 4)) as *mut _,
                rows.len() as u32,
                hc as u32,
                hidden as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Dilated causal depthwise conv1d + silu over a token sequence, fresh
    /// state. `w` is `[dim, k]`; `src` and `out` must be distinct buffers
    /// (every output row reads earlier input rows).
    #[allow(clippy::too_many_arguments)]
    /// Offset-aware dilated conv (the `causal_conv1d_silu_at` contract): the
    /// span starts at row `row_off` of both `src` and `out`, and the kernel's
    /// own left-pad guard is relative to that base, so rows before it are
    /// never read. That is exactly a fresh sequence's zero left-pad, which is
    /// what makes a batched-runs prefill legal without a runs table here.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_conv_dil_at(
        &self,
        src: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        row_off: usize,
        n: usize,
        dim: usize,
        k: usize,
        dil: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_conv_dil
            .ok_or(GpuError::MissingOp("q4x_conv_dil"))?;
        let (sp, _g1) = src.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        let byte_off = (row_off * dim * std::mem::size_of::<f32>()) as u64;
        // SAFETY: ABI contract
        check(unsafe {
            f(
                (sp + byte_off) as *const _,
                wp as *const _,
                (op + byte_off) as *mut _,
                n as u32,
                dim as u32,
                k as u32,
                dil as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn q4x_conv_dil(
        &self,
        src: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_tokens: usize,
        dim: usize,
        k: usize,
        dil: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_conv_dil
            .ok_or(GpuError::MissingOp("q4x_conv_dil"))?;
        let (sp, _g1) = src.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract
        check(unsafe {
            f(
                sp as *const _,
                wp as *const _,
                op as *mut _,
                n_tokens as u32,
                dim as u32,
                k as u32,
                dil as u32,
                self.stream_ptr(),
            )
        })
    }

    /// One-token twin of [`Self::q4x_conv_dil`] off a carried window.
    /// `win` is `[(k-1)*dil, dim]` OLDEST-FIRST, holding pre-conv rows; the
    /// caller advances it (a device row shift), so this stays graph-safe.
    #[allow(clippy::too_many_arguments)]
    /// Per-slot dilated conv window step (slot 521): `rows` sequences, row `r`
    /// against the window at `slots[r]`. Same expression and order as the
    /// single-row form.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_conv_dil_step_slots(
        &self,
        x: &CudaSlice<f32>,
        win: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        dim: usize,
        k: usize,
        dil: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_conv_dil_step_slots
            .ok_or(GpuError::MissingOp("q4x_conv_dil_step_slots"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = win.device_ptr(&self.stream);
        let (cp, _g3) = w.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        let (sp, _g5) = slots.device_ptr(&self.stream);
        // SAFETY: ABI contract; `win` is slots * (k-1)*dil * dim
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                cp as *const _,
                op as *mut _,
                sp as *const _,
                dim as u32,
                k as u32,
                dil as u32,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn q4x_conv_dil_step(
        &self,
        x: &CudaSlice<f32>,
        win: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        dim: usize,
        k: usize,
        dil: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_conv_dil_step
            .ok_or(GpuError::MissingOp("q4x_conv_dil_step"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (np, _g2) = win.device_ptr(&self.stream);
        let (wp, _g3) = w.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract
        check(unsafe {
            f(
                xp as *const _,
                np as *const _,
                wp as *const _,
                op as *mut _,
                dim as u32,
                k as u32,
                dil as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1075: [`Self::q4x_gdn_gated_norm`] (d = 128) written as the out
    /// projection's mmq rows into `yq` - `quantize_q8_mmq` of its f32 output,
    /// byte for byte - for `n_tok` tokens of `hv` heads. False when the pack
    /// lacks it.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_gdn_gated_norm_q8mmq(
        &self,
        x: &CudaSlice<f32>,
        z: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        yq: &mut CudaSlice<u8>,
        n_tok: usize,
        hv: usize,
        d: usize,
        eps: f32,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.q4x_gdn_gated_norm_q8mmq else {
            return Ok(false);
        };
        if d != 128 || yq.len() < hv * n_tok.next_multiple_of(128) * 144 {
            return Ok(false);
        }
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (zp, _g2) = z.device_ptr(&self.stream);
        let (wp, _g3) = w.device_ptr(&self.stream);
        let (yp, _g4) = yq.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1075); yq holds every padded row
        check(unsafe {
            f(
                xp as *const _,
                zp as *const _,
                wp as *const _,
                yp as *mut _,
                n_tok as u32,
                hv as u32,
                d as u32,
                eps,
                self.stream_ptr(),
            )
        })?;
        Ok(true)
    }

    /// Slot 1076: `x * sigmoid(gate)` (`mul_sigmoid`'s expression) written as
    /// mmq rows into `yq` - `quantize_q8_mmq` of the gated plane, byte for
    /// byte. False when the pack lacks it.
    pub fn q4x_mul_sigmoid_q8mmq(
        &self,
        x: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        yq: &mut CudaSlice<u8>,
        in_dim: usize,
        batch: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.q4x_mul_sigmoid_q8mmq else {
            return Ok(false);
        };
        if yq.len() < in_dim.div_ceil(128) * batch.next_multiple_of(128) * 144 {
            return Ok(false);
        }
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (gp, _g2) = gate.device_ptr(&self.stream);
        let (yp, _g3) = yq.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1076); yq holds every padded row
        check(unsafe {
            f(
                xp as *const _,
                gp as *const _,
                yp as *mut _,
                in_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        })?;
        Ok(true)
    }

    /// GDN output gated norm: per `d`-wide row, `y = w · rms_norm(x) ·
    /// sigmoid(z)` - plain `w`, SIGMOID gate. Not interchangeable with
    /// [`Self::gated_rmsnorm`], which gates with silu.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_gdn_gated_norm(
        &self,
        x: &CudaSlice<f32>,
        z: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        mirror: Option<&mut CudaSlice<half::bf16>>,
        n_rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_gdn_gated_norm
            .ok_or(GpuError::MissingOp("q4x_gdn_gated_norm"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (zp, _g2) = z.device_ptr(&self.stream);
        let (wp, _g3) = w.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        let m_guard = mirror.map(|mm| mm.device_ptr_mut(&self.stream));
        let mp = match &m_guard {
            Some((p, _)) => *p as *mut core::ffi::c_void,
            None => std::ptr::null_mut(),
        };
        // SAFETY: ABI contract
        check(unsafe {
            f(
                xp as *const _,
                zp as *const _,
                wp as *const _,
                op as *mut _,
                mp,
                n_rows as u32,
                d as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_q4x_hc_turn(&self) -> bool {
        self.kernels.q4x_hc_turn_h16.is_some()
    }

    /// A hyper-connection pass over the f16 state (slot 1188): `mix [rows,
    /// hidden]` into `state [rows, 4, hidden]` by the logits `inj`, then the
    /// next mix of the state in `out` and its logits in `inj` - the bits of
    /// the launches it stands for. `out16` is `out` in bf16; with `wire` that
    /// is `out` in f16, and `out` is rounded to it. `Ok(false)`, with nothing
    /// written, when the pack lacks the slot or declines the shape.
    pub fn q4x_hc_turn(
        &self,
        w: Q4xHcPlanes<'_>,
        state: &mut CudaSlice<half::f16>,
        mix: &CudaSlice<f32>,
        inj: &mut CudaSlice<f32>,
        scratch: &mut CudaSlice<f32>,
        out: Q4xHcOut<'_>,
        (rows, hidden, eps): (usize, usize, f32),
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.q4x_hc_turn_h16 else {
            return Ok(false);
        };
        let (hw, lr) = (4 * hidden, w.down.dims[1] - 4);
        let need = paddock_kernels::abi::hc_turn_scratch(rows, hidden, lr);
        assert!(w.down.dims[0] == hw && w.norm.len() >= hw && w.up.len() >= 2 * hw * lr);
        assert!(state.len() >= rows * hw && inj.len() >= rows * 4 && 4 * scratch.len() >= need);
        assert!(mix.len() >= rows * hidden && out.y.len() >= rows * hidden);
        let down = self.bf16_plane(w.down, "q4x_hc_turn")?;
        let (hp, _g1) = state.device_ptr_mut(&self.stream);
        let (bp, _g2) = mix.device_ptr(&self.stream);
        let (ip, _g3) = inj.device_ptr_mut(&self.stream);
        let (np, _g4) = w.norm.device_ptr(&self.stream);
        let (dp, _g5) = down.bytes.device_ptr(&self.stream);
        let (up, _g6) = w.up.device_ptr(&self.stream);
        let (sp, _g7) = scratch.device_ptr_mut(&self.stream);
        let (yp, _g8) = out.y.device_ptr_mut(&self.stream);
        let y16 = out.y16.map(|p| {
            assert!(p.len() >= rows * hidden, "q4x_hc_turn");
            p.device_ptr_mut(&self.stream)
        });
        let wire = out.wire.map(|p| {
            assert!(p.len() >= rows * hidden, "q4x_hc_turn");
            p.device_ptr_mut(&self.stream)
        });
        // SAFETY: ABI contract (slot 1188); every plane holds `rows` rows,
        // checked above
        let rc = unsafe {
            f(
                hp as *mut _,
                bp as *const _,
                ip as *mut _,
                np as *const _,
                dp as *const _,
                up as *const _,
                sp as *mut _,
                yp as *mut _,
                y16.as_ref().map_or(0, |(p, _)| *p) as *mut _,
                wire.as_ref().map_or(0, |(p, _)| *p) as *mut _,
                rows as u32,
                hidden as u32,
                lr as u32,
                eps,
                self.stream_ptr(),
            )
        };
        if rc == -2 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// Split the GDN conv output `[rows, 2*hk*kd + hv*vd]` into q, k (widened
    /// hk -> hv heads by REPEAT_INTERLEAVE) and v, RAW - `gated_delta_recurrent`
    /// applies the L2 norm and the 1/sqrt(D) scale itself.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_gdn_split_widen(
        &self,
        conv: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        rows: usize,
        k_heads: usize,
        v_heads: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_gdn_split_widen
            .ok_or(GpuError::MissingOp("q4x_gdn_split_widen"))?;
        let (cp, _g1) = conv.device_ptr(&self.stream);
        let (qp, _g2) = q.device_ptr_mut(&self.stream);
        let (kp, _g3) = k.device_ptr_mut(&self.stream);
        let (vp, _g4) = v.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract
        check(unsafe {
            f(
                cp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                rows as u32,
                k_heads as u32,
                v_heads as u32,
                k_dim as u32,
                v_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries the GDN prefill input pass and its walk
    /// (slots 1060 / 1061).
    pub fn has_q4x_gdn_inpass(&self) -> bool {
        self.kernels.q4x_gdn_inpass.is_some() && self.kernels.gated_delta_recurrent_seg_gp.is_some()
    }

    /// Slot 1060: `rows` walk rows of `qkv` (pre-conv, `[rows][2 hk kd + hv
    /// vd]`) through the conv + SiLU (`win`: the k-1 pre-conv rows before a
    /// continued span, at that element offset; None for a fresh one), split
    /// into q / k widened to the value heads and v, and `gp` = the segment
    /// walk's `{exp(g), beta, rn_q / sqrt(D), rn_k}` record a (row, value
    /// head) - bit for bit the conv, split-widen and prep chain. `Ok(false)`
    /// where the pack declines the shape (kd / vd other than 128).
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_gdn_inpass(
        &self,
        qkv: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        win: Option<(&CudaSlice<f32>, usize)>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        gp: &mut CudaSlice<f32>,
        rows: usize,
        taps: usize,
        (k_heads, v_heads, k_dim, v_dim): (usize, usize, usize, usize),
        tiled: bool,
    ) -> Result<bool, GpuError> {
        let f = self
            .kernels
            .q4x_gdn_inpass
            .ok_or(GpuError::MissingOp("q4x_gdn_inpass"))?;
        let r = 2 * k_heads * k_dim + v_heads * v_dim;
        if qkv.len() < rows * r
            || q.len() < rows * v_heads * k_dim
            || k.len() < rows * v_heads * k_dim
            || v.len() < rows * v_heads * v_dim
            || gp.len() < rows * v_heads * 4
            || g.len() < rows * v_heads
            || beta.len() < rows * v_heads
            || w.len() < r * taps
            || win.is_some_and(|(p, off)| p.len() < off + (taps - 1) * r)
        {
            return Err(GpuError::Unsupported(format!(
                "q4x_gdn_inpass: {rows} rows of {r} against undersized planes"
            )));
        }
        let (xp, _g1) = qkv.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (gp_, _g3) = g.device_ptr(&self.stream);
        let (bp, _g4) = beta.device_ptr(&self.stream);
        let (qp, _g5) = q.device_ptr_mut(&self.stream);
        let (kp, _g6) = k.device_ptr_mut(&self.stream);
        let (vp, _g7) = v.device_ptr_mut(&self.stream);
        let (op, _g8) = gp.device_ptr_mut(&self.stream);
        let win_guard = win.map(|(p, off)| (p.device_ptr(&self.stream), off));
        let winp = win_guard.as_ref().map_or(0, |((p, _), off)| {
            *p + (*off * std::mem::size_of::<f32>()) as u64
        });
        // SAFETY: ABI contract (slot 1060); sizes checked above
        let rc = unsafe {
            f(
                xp as *const _,
                wp as *const _,
                winp as *const _,
                gp_ as *const _,
                bp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                op as *mut _,
                rows as u32,
                taps as u32,
                k_heads as u32,
                v_heads as u32,
                k_dim as u32,
                v_dim as u32,
                u32::from(tiled),
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc).map(|()| true)
    }

    /// Slot 1061: the segment walk (slot 604's kernel) over rows `[row0,
    /// row0 + n)` of records slot 1060 wrote - no prep pass.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_seg_gp_rows(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        gp: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        row0: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_seg_gp
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_seg_gp"))?;
        let kdim = n_heads * head_dim;
        let end = row0 + n_tokens;
        if q.len() < end * kdim
            || k.len() < end * kdim
            || v.len() < end * kdim
            || out.len() < end * kdim
            || gp.len() < end * n_heads * 4
            || state.len() * 4
                < (state_elem_off + n_heads * head_dim * head_dim) * Self::dn_state_esz() as usize
        {
            return Err(GpuError::Unsupported(format!(
                "gated_delta_recurrent_seg_gp: rows {row0}..{end} against undersized planes"
            )));
        }
        let at = |p: u64, per_row: usize| p + (row0 * per_row * 4) as u64;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (xp, _g4) = gp.device_ptr(&self.stream);
        let (sp, _g5) = state.device_ptr_mut(&self.stream);
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        // the offset counts state elements, stored at the state class
        let sp = sp + state_elem_off as u64 * Self::dn_state_esz();
        // SAFETY: ABI contract (slot 1061); row ranges checked above
        check(unsafe {
            f(
                at(qp, kdim) as *const _,
                at(kp, kdim) as *const _,
                at(vp, kdim) as *const _,
                at(xp, n_heads * 4) as *const _,
                sp as *mut _,
                at(op, kdim) as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries the runs walk's GDN input pass and walk
    /// (slots 1077 / 1078).
    pub fn has_q4x_gdn_runs(&self) -> bool {
        self.kernels.q4x_gdn_inpass_runs.is_some()
            && self.kernels.gated_delta_recurrent_seg_gp_runs.is_some()
    }

    /// Slot 1077: [`Self::q4x_gdn_inpass`] over a runs walk's `rows` rows -
    /// `runs` = (run_off, run_slot, run_cont, n_runs) on the device, runs
    /// contiguous from row 0; a continuing run's taps read its slot's window
    /// in `win` (`[slots][k-1][qkv row]`). Bit for bit slot 1060 over each run
    /// alone. `Ok(false)` where the pack declines the shape.
    #[allow(clippy::too_many_arguments)]
    pub fn q4x_gdn_inpass_runs(
        &self,
        qkv: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        win: &CudaSlice<f32>,
        (run_off, run_slot, run_cont, n_runs): (
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            usize,
        ),
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        (q, k, v, gp): (
            &mut CudaSlice<f32>,
            &mut CudaSlice<f32>,
            &mut CudaSlice<f32>,
            &mut CudaSlice<f32>,
        ),
        rows: usize,
        taps: usize,
        (k_heads, v_heads, k_dim, v_dim): (usize, usize, usize, usize),
        tiled: bool,
    ) -> Result<bool, GpuError> {
        let f = self
            .kernels
            .q4x_gdn_inpass_runs
            .ok_or(GpuError::MissingOp("q4x_gdn_inpass_runs"))?;
        let r = 2 * k_heads * k_dim + v_heads * v_dim;
        if qkv.len() < rows * r
            || q.len() < rows * v_heads * k_dim
            || k.len() < rows * v_heads * k_dim
            || v.len() < rows * v_heads * v_dim
            || gp.len() < rows * v_heads * 4
            || g.len() < rows * v_heads
            || beta.len() < rows * v_heads
            || w.len() < r * taps
            || run_off.len() < n_runs
            || run_slot.len() < n_runs
            || run_cont.len() < n_runs
        {
            return Err(GpuError::Unsupported(format!(
                "q4x_gdn_inpass_runs: {rows} rows of {r} in {n_runs} runs against undersized \
                 planes"
            )));
        }
        let (xp, _g1) = qkv.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (np, _g3) = win.device_ptr(&self.stream);
        let (rop, _g4) = run_off.device_ptr(&self.stream);
        let (rsp, _g5) = run_slot.device_ptr(&self.stream);
        let (rcp, _g6) = run_cont.device_ptr(&self.stream);
        let (gp_, _g7) = g.device_ptr(&self.stream);
        let (bp, _g8) = beta.device_ptr(&self.stream);
        let (qp, _g9) = q.device_ptr_mut(&self.stream);
        let (kp, _g10) = k.device_ptr_mut(&self.stream);
        let (vp, _g11) = v.device_ptr_mut(&self.stream);
        let (op, _g12) = gp.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1077); sizes checked above, the run
        // table is the walk's (contiguous from row 0, `rows` in all)
        let rc = unsafe {
            f(
                xp as *const _,
                wp as *const _,
                np as *const _,
                rop as *const _,
                rsp as *const _,
                rcp as *const _,
                n_runs as u32,
                gp_ as *const _,
                bp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                op as *mut _,
                rows as u32,
                taps as u32,
                k_heads as u32,
                v_heads as u32,
                k_dim as u32,
                v_dim as u32,
                u32::from(tiled),
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc).map(|()| true)
    }

    pub fn has_gated_delta_recurrent_blk(&self) -> bool {
        self.kernels.gated_delta_recurrent_blk.is_some() && Self::dn_state_f16()
    }

    /// Slot 1183: the recurrence over prompt rows in blocks of 16 tokens
    /// (f16 state, 128-wide heads), `runs` against `state` from its element
    /// `st_off`. A run's bits are the same in any walk. `cuts` as slot
    /// 1078's; a cut row is a multiple of 16 or its run's end. The rows of
    /// `q` are consumed; `cf` holds [`gdn_blk_scratch`] floats.
    #[allow(clippy::type_complexity)]
    pub fn gated_delta_recurrent_blk(
        &self,
        (q, k, v, gp): (
            &mut CudaSlice<f32>,
            &CudaSlice<f32>,
            &CudaSlice<f32>,
            &CudaSlice<f32>,
        ),
        (state, st_off): (&mut CudaSlice<f32>, usize),
        out: &mut CudaSlice<f32>,
        runs: GdnRuns<'_>,
        n_heads: usize,
        cuts: Option<(
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &mut CudaSlice<f32>,
            usize,
            usize,
        )>,
        cf: &mut CudaSlice<f32>,
        part: GdnBlkPart,
    ) -> Result<(), GpuError> {
        const D: usize = 128;
        let f = self
            .kernels
            .gated_delta_recurrent_blk
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_blk"))?;
        let (row0, rows, longest, n_runs, tables) = match runs {
            GdnRuns::One { from, len } => (from, len, len, 1, None),
            GdnRuns::Many {
                tables,
                runs,
                rows,
                longest,
            } => (0, rows, longest, runs, Some(tables)),
        };
        let (kdim, end) = (n_heads * D, row0 + rows);
        // a piece of a span finds its chunks where the span's launch put them
        let (page, split) = (row0 % GDN_BLK_TOKENS == 0, part != GdnBlkPart::Both);
        let cf0 = if split {
            gdn_blk_scratch(row0, 0, n_heads)
        } else {
            0
        };
        let short = [q.len(), k.len(), v.len(), out.len()]
            .iter()
            .any(|&l| l < end * kdim);
        if short
            || gp.len() < end * n_heads * 4
            || (split && !page)
            || cf.len() < cf0 + gdn_blk_scratch(rows, n_runs, n_heads)
            || state.len() * 4 < (st_off + kdim * D) * Self::dn_state_esz() as usize
            || tables.is_some_and(|(o, l, s)| o.len().min(l.len()).min(s.len()) < n_runs)
            || cuts
                .as_ref()
                .is_some_and(|(r, b, ..)| r.len().min(b.len()) < 3 * n_runs)
        {
            return Err(GpuError::Unsupported(format!(
                "gated_delta_recurrent_blk: rows {row0}..{end} in {n_runs} runs against undersized \
                 planes"
            )));
        }
        let at = |p: u64, per_row: usize| p + (row0 * per_row * 4) as u64;
        let (qp, _g1) = q.device_ptr_mut(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (xp, _g4) = gp.device_ptr(&self.stream);
        let (sp, _g5) = state.device_ptr_mut(&self.stream);
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        let table = tables.map(|(o, l, s)| [o, l, s].map(|t| t.device_ptr(&self.stream)));
        let [rop, rlp, rsp] = table.as_ref().map_or([0; 3], |t| [t[0].0, t[1].0, t[2].0]);
        let cf_len = cf.len() - cf0;
        let (cp, _g7) = cf.device_ptr_mut(&self.stream);
        let cut_guards = cuts.map(|(r, b, snap, stride, off)| {
            (
                r.device_ptr(&self.stream),
                b.device_ptr(&self.stream),
                snap.device_ptr_mut(&self.stream),
                stride,
                off,
            )
        });
        let (crp, cbp, snp, stride, off) = cut_guards
            .as_ref()
            .map_or((0, 0, 0, 0, 0), |((r, _), (b, _), (n, _), st, of)| {
                (*r, *b, *n, *st, *of)
            });
        // SAFETY: ABI contract (slot 1183); the planes hold rows `row0..end`,
        // the run table is the walk's and its slots lie inside the state, the
        // cut blobs inside `snap` (the caller's staging)
        check(unsafe {
            f(
                at(qp, kdim) as *mut _,
                at(kp, kdim) as *const _,
                at(vp, kdim) as *const _,
                match part {
                    GdnBlkPart::Walk => std::ptr::null(),
                    _ => at(xp, n_heads * 4) as *const _,
                },
                (sp + st_off as u64 * Self::dn_state_esz()) as *mut _,
                match part {
                    GdnBlkPart::Coef => std::ptr::null_mut(),
                    _ => at(op, kdim) as *mut _,
                },
                rop as *const _,
                rlp as *const _,
                rsp as *const _,
                n_runs as u32,
                rows as u32,
                longest as u32,
                n_heads as u32,
                D as u32,
                crp as *const _,
                cbp as *const _,
                snp as *mut _,
                stride as u64,
                off as u64,
                (cp + 4 * cf0 as u64) as *mut _,
                cf_len as u64,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1078: the segment walk (slot 1061) over a runs walk, run r from
    /// slot `run_slot[r]`'s state - bit for bit slot 1061 over each run
    /// alone. `cuts` = (cut_row `[runs][3]`, cut_blob `[runs][3]`, snap,
    /// stride, offset): each run's state is also stored after its local cut
    /// rows at `snap + blob * stride + offset` (floats).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_seg_gp_runs(
        &self,
        (q, k, v, gp): (
            &CudaSlice<f32>,
            &CudaSlice<f32>,
            &CudaSlice<f32>,
            &CudaSlice<f32>,
        ),
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        (run_off, run_len, run_slot, n_runs): (
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            usize,
        ),
        n_heads: usize,
        head_dim: usize,
        cuts: Option<(
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &mut CudaSlice<f32>,
            usize,
            usize,
        )>,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_seg_gp_runs
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_seg_gp_runs"))?;
        if run_off.len() < n_runs
            || run_len.len() < n_runs
            || run_slot.len() < n_runs
            || cuts
                .as_ref()
                .is_some_and(|(r, b, _, _, _)| r.len() < 3 * n_runs || b.len() < 3 * n_runs)
        {
            return Err(GpuError::Unsupported(format!(
                "gated_delta_recurrent_seg_gp_runs: {n_runs} runs against undersized tables"
            )));
        }
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (xp, _g4) = gp.device_ptr(&self.stream);
        let (sp, _g5) = state.device_ptr_mut(&self.stream);
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        let (rop, _g7) = run_off.device_ptr(&self.stream);
        let (rlp, _g8) = run_len.device_ptr(&self.stream);
        let (rsp, _g9) = run_slot.device_ptr(&self.stream);
        let cut_guards = cuts.map(|(r, b, snap, stride, off)| {
            (
                r.device_ptr(&self.stream),
                b.device_ptr(&self.stream),
                snap.device_ptr_mut(&self.stream),
                stride,
                off,
            )
        });
        let (crp, cbp, snp, stride, off) = cut_guards
            .as_ref()
            .map_or((0, 0, 0, 0, 0), |((r, _), (b, _), (n, _), st, of)| {
                (*r, *b, *n, *st, *of)
            });
        // SAFETY: ABI contract (slot 1078); the run table is the walk's, each
        // run's rows inside the planes and its slot inside the state; the
        // cut blobs inside `snap` (the caller's staging)
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                xp as *const _,
                sp as *mut _,
                op as *mut _,
                rop as *const _,
                rlp as *const _,
                rsp as *const _,
                n_runs as u32,
                n_heads as u32,
                head_dim as u32,
                crp as *const _,
                cbp as *const _,
                snp as *mut _,
                stride as u64,
                off as u64,
                self.stream_ptr(),
            )
        })
    }

    /// The GGUF lane's twin of `q4x_gdn_split_widen`: tiled value-head order.
    pub fn q4x_gdn_split_widen_tiled(
        &self,
        conv: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        rows: usize,
        k_heads: usize,
        v_heads: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .q4x_gdn_split_widen_tiled
            .ok_or(GpuError::MissingOp("q4x_gdn_split_widen_tiled"))?;
        let (cp, _g1) = conv.device_ptr(&self.stream);
        let (qp, _g2) = q.device_ptr_mut(&self.stream);
        let (kp, _g3) = k.device_ptr_mut(&self.stream);
        let (vp, _g4) = v.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract
        check(unsafe {
            f(
                cp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                rows as u32,
                k_heads as u32,
                v_heads as u32,
                k_dim as u32,
                v_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_q4x_gdn_split_widen_tiled(&self) -> bool {
        self.kernels.q4x_gdn_split_widen_tiled.is_some()
    }
}

/// Whether [`GpuExecutor::matvec_f32_rows_exact`] takes slot 1176's one
/// launch (the same bits) instead of its chunks of 15. Default on; in a
/// development build PADDOCK_F32_ROWS_X=0 is the A/B arm.
fn f32_rows_x_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            paddock_models::dev_var!("PADDOCK_F32_ROWS_X").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// The gate|up launchers' plane contract: both planes Row-readable - a
/// CutBlk plane still serves through its retained row_scale copy (the n=1
/// election's dual-resident layouts) - and of one shape.
fn q4x_gu_planes_ok(who: &str, gate: &Nvf4MoePlane, up: &Nvf4MoePlane) -> Result<(), GpuError> {
    for (w, plane) in [(gate, "gate"), (up, "up")] {
        if w.layout != Nvf4MoeLayout::Row
            && !(w.layout == Nvf4MoeLayout::CutBlk && w.row_scale.is_some())
        {
            return Err(GpuError::Unsupported(format!(
                "{who}: {plane} plane is {:?}, this kernel reads Row",
                w.layout
            )));
        }
    }
    if (gate.ff, gate.in_dim) != (up.ff, up.in_dim) {
        return Err(GpuError::Unsupported(format!(
            "{who}: gate and up planes disagree on shape"
        )));
    }
    Ok(())
}

/// The planes of the mix [`GpuExecutor::q4x_hc_turn`] ends in: its norm's
/// weight, the low-rank down plane with the four inject rows behind it, and
/// the up plane in `bf16_hcmix_permute`'s row order.
#[derive(Clone, Copy)]
pub struct Q4xHcPlanes<'a> {
    pub norm: &'a CudaSlice<f32>,
    pub down: &'a QuantTensor,
    pub up: &'a CudaSlice<u8>,
}

/// Where [`GpuExecutor::q4x_hc_turn`] leaves the block input.
pub struct Q4xHcOut<'a> {
    pub y: &'a mut CudaSlice<f32>,
    pub y16: Option<&'a mut CudaSlice<half::bf16>>,
    pub wire: Option<&'a mut CudaSlice<half::f16>>,
}
