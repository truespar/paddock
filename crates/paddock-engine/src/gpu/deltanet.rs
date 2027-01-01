//! DeltaNet recurrent / conv1d / gating family.

use super::error::*;
use super::*;
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

impl GpuExecutor {
    /// Qwen3.5 Gated DeltaNet recurrence over `n_tokens` for all `n_heads`.
    /// `q`/`k`/`v` are `[n_tokens, n_heads, head_dim]`, `g`/`beta` are
    /// `[n_tokens, n_heads]`, `state` is `[n_heads, head_dim, head_dim]`
    /// (read-modify-write; pass zeros to start), `out` is `[n_tokens, n_heads,
    /// head_dim]`. L2-norm of q,k and the 1/sqrt(head_dim) q-scale happen inside.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent
            .ok_or(GpuError::MissingOp("gated_delta_recurrent"))?;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = state.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; buffers are sized per the doc above.
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp as *mut _,
                op as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Depthwise causal conv1d (kernel `k`) + SiLU over `x` [n_tokens, conv_dim]
    /// with `w` [conv_dim, k]; writes `out` [n_tokens, conv_dim]. DeltaNet input conv.
    pub fn causal_conv1d_silu(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_tokens: usize,
        conv_dim: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .causal_conv1d_silu
            .ok_or(GpuError::MissingOp("causal_conv1d_silu"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                op as *mut _,
                n_tokens as u32,
                conv_dim as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Offset-aware causal conv: exactly `causal_conv1d_silu` but reads the input
    /// span starting at row `in_row_off` of `x` and writes to `out` starting at row
    /// `out_row_off` - both `[*, conv_dim]` row-major. The kernel's `ti >= 0` guard
    /// is relative to the offset base, so rows before `in_row_off` are never read
    /// (they contribute 0), which is identical to a zero-padded left window. That's
    /// why this is bit-identical to the "build [zero-window ++ span] ext, conv,
    /// keep the real rows" dance for a FRESH prompt (window pre-zeroed) - with none
    /// of the base-0 staging copies. Only valid when the slot's persistent conv
    /// window is zero at `in_row_off` (fresh-prompt batched prefill); the caller
    /// commits the trailing `k-1` rows into the window separately.
    pub fn causal_conv1d_silu_at(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        in_row_off: usize,
        out_row_off: usize,
        n_tokens: usize,
        conv_dim: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .causal_conv1d_silu
            .ok_or(GpuError::MissingOp("causal_conv1d_silu"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        let xp = xp + (in_row_off * conv_dim * std::mem::size_of::<f32>()) as u64;
        let op = op + (out_row_off * conv_dim * std::mem::size_of::<f32>()) as u64;
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                op as *mut _,
                n_tokens as u32,
                conv_dim as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Fused conv1d+SiLU+split+GQA+q/k-norm at a span offset: replaces the
    /// `causal_conv1d_silu_at` + `deltanet_split_gqa_norm` pair for the
    /// fresh-prompt in-place path - bit-exact composition, the d_conv
    /// intermediate never materializes. Same _at semantics: rows before
    /// `in_row_off` contribute zero.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_silu_qkv_at(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        in_row_off: usize,
        out_row_off: usize,
        n_tokens: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
        conv_k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .causal_conv1d_silu_qkv
            .ok_or(GpuError::MissingOp("causal_conv1d_silu_qkv"))?;
        let conv_dim = (2 * n_k_heads + n_v_heads) * s;
        let vd = n_v_heads * s;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (qp, _g3) = q.device_ptr_mut(&self.stream);
        let (kp, _g4) = k.device_ptr_mut(&self.stream);
        let (vp, _g5) = v.device_ptr_mut(&self.stream);
        let xp = xp + (in_row_off * conv_dim * std::mem::size_of::<f32>()) as u64;
        let off = (out_row_off * vd * std::mem::size_of::<f32>()) as u64;
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                (qp + off) as *mut _,
                (kp + off) as *mut _,
                (vp + off) as *mut _,
                n_tokens as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                conv_k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Offset-aware `deltanet_split_gqa_norm`: reads conv rows starting at
    /// `in_row_off`, writes q/k/v rows starting at `out_row_off` - pure
    /// pointer offsets on the same kernel (rows are the outer dim).
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_split_gqa_norm_at(
        &self,
        conv: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        in_row_off: usize,
        out_row_off: usize,
        n_rows: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .deltanet_split_gqa_norm
            .ok_or(GpuError::MissingOp("deltanet_split_gqa_norm"))?;
        let conv_dim = (2 * n_k_heads + n_v_heads) * s;
        let vd = n_v_heads * s;
        let (cp, _g1) = conv.device_ptr(&self.stream);
        let (qp, _g2) = q.device_ptr_mut(&self.stream);
        let (kp, _g3) = k.device_ptr_mut(&self.stream);
        let (vp, _g4) = v.device_ptr_mut(&self.stream);
        let cp = cp + (in_row_off * conv_dim * std::mem::size_of::<f32>()) as u64;
        let off = (out_row_off * vd * std::mem::size_of::<f32>()) as u64;
        check(unsafe {
            f(
                cp as *const _,
                (qp + off) as *mut _,
                (kp + off) as *mut _,
                (vp + off) as *mut _,
                n_rows as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                self.stream_ptr(),
            )
        })
    }

    /// v-bf16 twin of `causal_conv1d_silu_qkv_at`: q/k written f32, v
    /// written bf16 into the same buffer capacity (offsets are elem-sized).
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_silu_qkv_b16_at(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        in_row_off: usize,
        out_row_off: usize,
        n_tokens: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
        conv_k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .causal_conv1d_silu_qkv_b16
            .ok_or(GpuError::MissingOp("causal_conv1d_silu_qkv_b16"))?;
        let conv_dim = (2 * n_k_heads + n_v_heads) * s;
        let vd = n_v_heads * s;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (qp, _g3) = q.device_ptr_mut(&self.stream);
        let (kp, _g4) = k.device_ptr_mut(&self.stream);
        let (vp, _g5) = v.device_ptr_mut(&self.stream);
        let xp = xp + (in_row_off * conv_dim * 4) as u64;
        let qoff = (out_row_off * vd * 4) as u64;
        let voff = (out_row_off * vd * 2) as u64; // bf16 elems
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                (qp + qoff) as *mut _,
                (kp + qoff) as *mut _,
                (vp + voff) as *mut _,
                n_tokens as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                conv_k as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_dn_vb16(&self) -> bool {
        self.kernels.causal_conv1d_silu_qkv_b16.is_some()
            && self.kernels.gated_delta_chunked_vb16.is_some()
    }

    pub fn has_conv_silu_qkv(&self) -> bool {
        self.kernels.causal_conv1d_silu_qkv.is_some()
    }

    pub fn has_conv_silu_qkv_vl(&self) -> bool {
        self.kernels.causal_conv1d_silu_qkv_vl.is_some()
    }

    /// P73 VL twin of [`Self::causal_conv1d_silu_qkv_at`]: every fresh span
    /// of a wave pass in one launch; `row0s` holds each row's span start
    /// (per-row u32). Bit-identical to the per-span offset launches.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_silu_qkv_vl(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        row0s: &CudaSlice<u32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        n_rows: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
        conv_k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .causal_conv1d_silu_qkv_vl
            .ok_or(GpuError::MissingOp("causal_conv1d_silu_qkv_vl"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (rp, _g3) = row0s.device_ptr(&self.stream);
        let (qp, _g4) = q.device_ptr_mut(&self.stream);
        let (kp, _g5) = k.device_ptr_mut(&self.stream);
        let (vp, _g6) = v.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                rp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                n_rows as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                conv_k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// QKC twin of [`Self::causal_conv1d_silu_qkv_vl`] (slot 446): q/k land
    /// as COMPACT bf16 `[rows, n_k_heads, s]` planes in the f32-sized
    /// buffers (one bf16 round of the same f32 values the consumer used to
    /// round itself - pipeline bit-identical); v stays f32 expanded. Must
    /// be paired with [`Self::gated_delta_chunked_rs_vl_qkc`].
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_silu_qkv_vl_qkc(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        row0s: &CudaSlice<u32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        n_rows: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
        conv_k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .causal_conv1d_silu_qkv_vl_qkc
            .ok_or(GpuError::MissingOp("causal_conv1d_silu_qkv_vl_qkc"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (rp, _g3) = row0s.device_ptr(&self.stream);
        let (qp, _g4) = q.device_ptr_mut(&self.stream);
        let (kp, _g5) = k.device_ptr_mut(&self.stream);
        let (vp, _g6) = v.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                rp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                n_rows as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                conv_k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// `causal_conv1d_silu_qkv_vl_qkc` on one fresh span at a row offset
    /// (the unified tick's per-span conv form, GB10 2026-09-08): the kernel
    /// indexes rows relative to the pointers it gets and reads `row0s[row]`
    /// for the zero-pad edge, so a fresh span is the same launch at offset
    /// pointers with an all-zero row0s plane (>= `n_tokens` entries). q/k
    /// land COMPACT bf16 [rows, HK, s] at `out_row_off` in the compact
    /// planes; v lands expanded f32 as always.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_silu_qkv_vl_qkc_at(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        row0s_zero: &CudaSlice<u32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        in_row_off: usize,
        out_row_off: usize,
        n_tokens: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
        conv_k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .causal_conv1d_silu_qkv_vl_qkc
            .ok_or(GpuError::MissingOp("causal_conv1d_silu_qkv_vl_qkc"))?;
        if row0s_zero.len() < n_tokens {
            return Err(GpuError::Unsupported(format!(
                "conv qkc at: row0s zero plane holds {} rows, {n_tokens} asked",
                row0s_zero.len()
            )));
        }
        let conv_dim = (2 * n_k_heads + n_v_heads) * s;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (rp, _g3) = row0s_zero.device_ptr(&self.stream);
        let (qp, _g4) = q.device_ptr_mut(&self.stream);
        let (kp, _g5) = k.device_ptr_mut(&self.stream);
        let (vp, _g6) = v.device_ptr_mut(&self.stream);
        let xp = xp + (in_row_off * conv_dim * std::mem::size_of::<f32>()) as u64;
        // compact bf16 rows: n_k_heads * s * 2 bytes per row
        let qk_off = (out_row_off * n_k_heads * s * 2) as u64;
        let v_off = (out_row_off * n_v_heads * s * std::mem::size_of::<f32>()) as u64;
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                rp as *const _,
                (qp + qk_off) as *mut _,
                (kp + qk_off) as *mut _,
                (vp + v_off) as *mut _,
                n_tokens as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                conv_k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 873: [`Self::causal_conv1d_silu_qkv_vl_qkc_at`] for one RESUMED
    /// span - the k-1 taps before row `in_row_off` come from the slot's conv
    /// window (`win` at element `win_off`, `[k-1][conv_dim]` oldest first)
    /// instead of the ext build's staging copies. q/k land compact bf16 at
    /// `out_row_off`, v f32 expanded. The caller commits the new window after.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_silu_qkv_win_qkc_at(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        win: &CudaSlice<f32>,
        win_off: usize,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        in_row_off: usize,
        out_row_off: usize,
        n_tokens: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
        conv_k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .causal_conv1d_silu_qkv_win_qkc
            .ok_or(GpuError::MissingOp("causal_conv1d_silu_qkv_win_qkc"))?;
        let conv_dim = (2 * n_k_heads + n_v_heads) * s;
        if win_off + conv_k.saturating_sub(1) * conv_dim > win.len() {
            return Err(GpuError::Unsupported(format!(
                "conv win qkc: window {} elements, {} asked",
                win.len(),
                win_off + conv_k.saturating_sub(1) * conv_dim
            )));
        }
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (winp, _g3) = win.device_ptr(&self.stream);
        let (qp, _g4) = q.device_ptr_mut(&self.stream);
        let (kp, _g5) = k.device_ptr_mut(&self.stream);
        let (vp, _g6) = v.device_ptr_mut(&self.stream);
        let f32b = std::mem::size_of::<f32>();
        let xp = xp + (in_row_off * conv_dim * f32b) as u64;
        let winp = winp + (win_off * f32b) as u64;
        // compact bf16 rows: n_k_heads * s * 2 bytes per row
        let qk_off = (out_row_off * n_k_heads * s * 2) as u64;
        let v_off = (out_row_off * n_v_heads * s * f32b) as u64;
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                winp as *const _,
                (qp + qk_off) as *mut _,
                (kp + qk_off) as *mut _,
                (vp + v_off) as *mut _,
                n_tokens as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                conv_k as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_conv_silu_qkv_win_qkc(&self) -> bool {
        self.kernels.causal_conv1d_silu_qkv_win_qkc.is_some()
    }

    /// DeltaNet gate math: `beta = sigmoid(b)`, `g = ssm_a·softplus(a+dt_bias)`.
    /// `a`/`b` are [n_tokens, n_heads]; `ssm_a`/`dt_bias` are [n_heads].
    #[allow(clippy::too_many_arguments)]
    /// Fused-layout decay gate (x2-v3): `ab` = [n_tokens, 2*n_heads]
    /// (alpha||beta per row) from the one-call f32-plane GEMM.
    pub fn delta_gate_ab(
        &self,
        ab: &CudaSlice<f32>,
        ssm_a: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        g: &mut CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .delta_gate_ab
            .ok_or(GpuError::MissingOp("delta_gate_ab"))?;
        let (abp, _g1) = ab.device_ptr(&self.stream);
        let (sp, _g2) = ssm_a.device_ptr(&self.stream);
        let (dp, _g3) = dt_bias.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr_mut(&self.stream);
        let (betap, _g5) = beta.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                abp as *const _,
                sp as *const _,
                dp as *const _,
                gp as *mut _,
                betap as *mut _,
                n_tokens as u32,
                n_heads as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_delta_gate_ab(&self) -> bool {
        self.kernels.delta_gate_ab.is_some()
    }

    pub fn has_matvec_ab_gate(&self) -> bool {
        self.kernels.matvec_ab_gate.is_some()
    }

    /// Fused ab matvec + delta gate - one launch for the
    /// `matvec_f32_batch(ab)` + `delta_gate_ab` pair, bit-identical outputs
    /// (per-element summation schedule preserved, epilogue verbatim). `ab` is
    /// the [in_dim, 2·n_heads]-dims DeviceTensor plane the pair consumes.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_ab_gate(
        &self,
        ab: &DeviceTensor,
        x: &CudaSlice<f32>,
        ssm_a: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        g: &mut CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .matvec_ab_gate
            .ok_or(GpuError::MissingOp("matvec_ab_gate"))?;
        debug_assert_eq!(ab.dims[1], 2 * n_heads);
        let (wp, _g0) = ab.buf.device_ptr(&self.stream);
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (sp, _g2) = ssm_a.device_ptr(&self.stream);
        let (dp, _g3) = dt_bias.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr_mut(&self.stream);
        let (betap, _g5) = beta.device_ptr_mut(&self.stream);
        // SAFETY: pack ABI v1 contract; pointers + stream live across the call
        check(unsafe {
            f(
                wp as *const _,
                xp as *const _,
                sp as *const _,
                dp as *const _,
                gp as *mut _,
                betap as *mut _,
                ab.dims[0] as u32,
                n_heads as u32,
                n_tokens as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn delta_gate(
        &self,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        ssm_a: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        g: &mut CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .delta_gate
            .ok_or(GpuError::MissingOp("delta_gate"))?;
        let (ap, _g1) = a.device_ptr(&self.stream);
        let (bp, _g2) = b.device_ptr(&self.stream);
        let (sp, _g3) = ssm_a.device_ptr(&self.stream);
        let (dp, _g4) = dt_bias.device_ptr(&self.stream);
        let (gp, _g5) = g.device_ptr_mut(&self.stream);
        let (betap, _g6) = beta.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                ap as *const _,
                bp as *const _,
                sp as *const _,
                dp as *const _,
                gp as *mut _,
                betap as *mut _,
                n_tokens as u32,
                n_heads as u32,
                self.stream_ptr(),
            )
        })
    }

    /// DN split + delta gate in one launch: copies (mixed, z) out
    /// of the fused landing exactly as `row_slice4` and computes g/beta from
    /// the `2*n_heads` ab columns at `ab_off` - bit-identical to
    /// `row_slice4` + `delta_gate`, minus one launch and the d_a/d_b copies.
    #[allow(clippy::too_many_arguments)]
    pub fn row_slice2_gate(
        &self,
        src: &CudaSlice<f32>,
        src_stride: usize,
        rows: usize,
        d0: &mut CudaSlice<f32>,
        o0: usize,
        w0: usize,
        d1: &mut CudaSlice<f32>,
        o1: usize,
        w1: usize,
        ab_off: usize,
        n_heads: usize,
        ssm_a: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        g: &mut CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .row_slice2_gate
            .ok_or(GpuError::MissingOp("row_slice2_gate"))?;
        let (sp, _g1) = src.device_ptr(&self.stream);
        let (d0p, _g2) = d0.device_ptr_mut(&self.stream);
        let (d1p, _g3) = d1.device_ptr_mut(&self.stream);
        let (ap, _g4) = ssm_a.device_ptr(&self.stream);
        let (dp, _g5) = dt_bias.device_ptr(&self.stream);
        let (gp, _g6) = g.device_ptr_mut(&self.stream);
        let (betap, _g7) = beta.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                sp as *const _,
                src_stride as u32,
                rows as u32,
                d0p as *mut _,
                o0 as u32,
                w0 as u32,
                d1p as *mut _,
                o1 as u32,
                w1 as u32,
                ab_off as u32,
                n_heads as u32,
                ap as *const _,
                dp as *const _,
                gp as *mut _,
                betap as *mut _,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_row_slice2_gate(&self) -> bool {
        self.kernels.row_slice2_gate.is_some()
    }

    /// Conv-window VL store: each span's last `km1` pre-conv rows of `src`
    /// into its slot's window region of `win`, span `(row0, take, slot, _)`
    /// quads read from device contents. One launch replaces the
    /// per-share `copy_region` pair per Linear layer.
    pub fn conv_win_store_vl(
        &self,
        src: &CudaSlice<f32>,
        spans: &CudaSlice<u32>,
        win: &mut CudaSlice<f32>,
        n_spans: usize,
        km1: usize,
        conv_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .conv_win_store_vl
            .ok_or(GpuError::MissingOp("conv_win_store_vl"))?;
        let (sp, _g1) = src.device_ptr(&self.stream);
        let (ip, _g2) = spans.device_ptr(&self.stream);
        let (wp, _g3) = win.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                sp as *const _,
                ip as *const _,
                wp as *mut _,
                n_spans as u32,
                km1 as u32,
                conv_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_conv_win_store_vl(&self) -> bool {
        self.kernels.conv_win_store_vl.is_some()
    }

    /// Gated RMSNorm over `d` per row: `out = (x·rsqrt(mean(x²)+eps))·weight·silu(z)`.
    /// `x`/`z`/`out` are [n_rows, d]; `weight` is [d].
    #[allow(clippy::too_many_arguments)]
    pub fn gated_rmsnorm(
        &self,
        x: &CudaSlice<f32>,
        z: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_rmsnorm
            .ok_or(GpuError::MissingOp("gated_rmsnorm"))?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (zp, _g2) = z.device_ptr(&self.stream);
        let (wp, _g3) = weight.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                xp as *const _,
                zp as *const _,
                wp as *const _,
                op as *mut _,
                n_rows as u32,
                d as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// Split the DeltaNet conv output [n_tokens, 2·key_dim+value_dim] into q,k
    /// (GQA-repeated to n_v_heads) and v; each output is [n_tokens, n_v_heads, s].
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_split_gqa(
        &self,
        conv: &CudaSlice<f32>,
        q_out: &mut CudaSlice<f32>,
        k_out: &mut CudaSlice<f32>,
        v_out: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .deltanet_split_gqa
            .ok_or(GpuError::MissingOp("deltanet_split_gqa"))?;
        let (cp, _g1) = conv.device_ptr(&self.stream);
        let (qp, _g2) = q_out.device_ptr_mut(&self.stream);
        let (kp, _g3) = k_out.device_ptr_mut(&self.stream);
        let (vp, _g4) = v_out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                cp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                n_tokens as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                self.stream_ptr(),
            )
        })
    }

    /// DeltaNet split+GQA with fused q/k L2-normalization (q pre-scaled by
    /// 1/sqrt(s)) - the v2-recurrence front end. Same layouts as
    /// `deltanet_split_gqa`; `s` must be a multiple of 32, at most 128.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_split_gqa_norm(
        &self,
        conv: &CudaSlice<f32>,
        q_out: &mut CudaSlice<f32>,
        k_out: &mut CudaSlice<f32>,
        v_out: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .deltanet_split_gqa_norm
            .ok_or(GpuError::MissingOp("deltanet_split_gqa_norm"))?;
        let (cp, _g1) = conv.device_ptr(&self.stream);
        let (qp, _g2) = q_out.device_ptr_mut(&self.stream);
        let (kp, _g3) = k_out.device_ptr_mut(&self.stream);
        let (vp, _g4) = v_out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                cp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                n_tokens as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Gated delta recurrence v2 (warp-per-state-column; llama shape). One call
    /// covers every variant: `slots` None => seq b advances state slot b (from
    /// `state_elem_off`, which must then be used with batch == 1 or slot-0
    /// semantics); `snap` Some => per-token t-major snapshots for speculative
    /// rollback; `n_tokens` > 1 => in-register chunk loop. q/k/v/out are
    /// [batch, n_tokens, n_heads, D] with q,k PRE-normalized
    /// (`deltanet_split_gqa_norm`); g/beta [batch, n_tokens, n_heads]. State and
    /// snapshot [D, D] tiles are TRANSPOSED vs the v1 kernels
    /// (column-contiguous). head_dim must be 128.
    #[allow(clippy::too_many_arguments)]
    /// True when the pack ships the P70 fused decode recurrence (slot 436).
    pub fn has_gated_delta_recurrent_v2f(&self) -> bool {
        self.kernels.gated_delta_recurrent_v2f.is_some()
    }

    /// P70 fused DECODE recurrence: split + qk-L2-norm folded into the v2
    /// body - reads the conv plane directly, byte-identical outputs to
    /// `deltanet_split_gqa_norm` + `gated_delta_recurrent_v2` at
    /// n_tokens = 1 / no snap. `out` is [batch, n_heads, head_dim].
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_v2f(
        &self,
        conv: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        slots: Option<&CudaSlice<u32>>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        n_k_heads: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_v2f
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_v2f"))?;
        let (cp, _g1) = conv.device_ptr(&self.stream);
        let (gp, _g2) = g.device_ptr(&self.stream);
        let (bp, _g3) = beta.device_ptr(&self.stream);
        let slp = match slots {
            Some(sl) => sl.device_ptr(&self.stream).0,
            None => 0,
        };
        let (sp, _g4) = states.device_ptr_mut(&self.stream);
        let (op, _g5) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                cp as *const _,
                gp as *const _,
                bp as *const _,
                slp as *const _,
                sp as *mut _,
                op as *mut _,
                batch as u32,
                n_k_heads as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack ships all three P71-R2 fused-plane strided ops
    /// (slots 438-440) - the DN split launch can then disappear at decode.
    /// Slot 875: the decode DeltaNet front in one launch - `conv_step_slots_s`
    /// (x_new rows `x_stride` floats apart from element `x_off`) fused with
    /// `deltanet_split_gqa_norm` into the expanded q / k / v planes;
    /// bit-identical to that pair. conv_k 4 only.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_step_slots_qkvn(
        &self,
        wins: &mut CudaSlice<f32>,
        x_new: &CudaSlice<f32>,
        x_off: usize,
        x_stride: usize,
        w: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        batch: usize,
        n_k_heads: usize,
        n_v_heads: usize,
        s: usize,
        conv_k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .conv_step_slots_qkvn
            .ok_or(GpuError::MissingOp("conv_step_slots_qkvn"))?;
        let rows = batch * n_v_heads * s;
        if x_off + batch.saturating_sub(1) * x_stride + (2 * n_k_heads + n_v_heads) * s
            > x_new.len()
            || q.len() < rows
            || k.len() < rows
            || v.len() < rows
        {
            return Err(GpuError::Unsupported(format!(
                "conv_step_slots_qkvn: {batch} rows overrun x ({}) or the q/k/v planes",
                x_new.len()
            )));
        }
        let (wp, _g1) = wins.device_ptr_mut(&self.stream);
        let (xp, _g2) = x_new.device_ptr(&self.stream);
        let (cwp, _g3) = w.device_ptr(&self.stream);
        let (qp, _g4) = q.device_ptr_mut(&self.stream);
        let (kp, _g5) = k.device_ptr_mut(&self.stream);
        let (vp, _g6) = v.device_ptr_mut(&self.stream);
        let (slp, _g7) = slots.device_ptr(&self.stream);
        let xp = xp + (x_off * std::mem::size_of::<f32>()) as u64;
        check(unsafe {
            f(
                wp as *mut _,
                xp as *const _,
                cwp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                slp as *const _,
                batch as u32,
                x_stride as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                s as u32,
                conv_k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 878: [`Self::gated_rmsnorm_e4m3`] (no f32 landing) with z read
    /// strided - row r's z at `(r / heads) * z_bstride + (r % heads) * d`
    /// floats from `z_off` into `z`: the decode tick's fused in-proj plane, so
    /// the z half never lands split. d == 128 only; `Ok(false)` when the pack
    /// has no slot or declines (nothing launched). `sw` (slot 885): the scales
    /// in the out-proj GEMM's swizzled atom layout (its rows = `heads` rows
    /// here; `scale` holds ceil(n_rows / heads / 128) * 128 of them).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_rmsnorm_e4m3_zs(
        &self,
        x: &CudaSlice<f32>,
        z: &CudaSlice<f32>,
        z_off: usize,
        z_bstride: usize,
        heads: usize,
        w: &CudaSlice<f32>,
        q: &mut CudaSlice<i8>,
        (scale, sw): (&mut CudaSlice<u8>, bool),
        n_rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<bool, GpuError> {
        let (plain, swz) = (
            self.kernels.gated_rmsnorm_e4m3_zs,
            self.kernels.gated_rmsnorm_e4m3_zs_sw,
        );
        // the swizzled plane holds whole 128-row groups of the GEMM's rows (`heads` rows here each)
        let s_rows = match sw {
            true if heads > 0 => n_rows.div_ceil(heads).next_multiple_of(128) * heads,
            _ => n_rows,
        };
        if (if sw { swz.is_none() } else { plain.is_none() })
            || heads == 0
            || x.len() < n_rows * d
            || q.len() < n_rows * d
            || scale.len() < s_rows * d / 32
            || z.len() < z_off + n_rows.div_ceil(heads).saturating_sub(1) * z_bstride + heads * d
        {
            return Ok(false);
        }
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (zp, _g2) = z.device_ptr(&self.stream);
        let (wp, _g3) = w.device_ptr(&self.stream);
        let (qp, _g4) = q.device_ptr_mut(&self.stream);
        let (sp, _g5) = scale.device_ptr_mut(&self.stream);
        let (xp, wp, qp, sp) = (xp as *const _, wp as *const _, qp as *mut _, sp as *mut _);
        // SAFETY: z offset within the strided extent checked above
        let zp = unsafe { (zp as *const f32).add(z_off) } as *const _;
        let (zb, hd, nr, dd, st) = (
            z_bstride as u32,
            heads as u32,
            n_rows as u32,
            d as u32,
            self.stream_ptr(),
        );
        let out = core::ptr::null_mut();
        // SAFETY: ABI contract (slots 878 / 885); x / q / scale / the strided z extent checked above
        let rc = unsafe {
            match (plain, swz) {
                (_, Some(f)) if sw => f(xp, zp, zb, hd, wp, out, qp, sp, nr, dd, eps, hd, st),
                (Some(f), _) => f(xp, zp, zb, hd, wp, out, qp, sp, nr, dd, eps, st),
                _ => return Ok(false),
            }
        };
        const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;
        if rc == CUDA_ERROR_NOT_SUPPORTED {
            return Ok(false);
        }
        check(rc).map(|()| true)
    }

    pub fn has_gated_rmsnorm_e4m3_zs(&self) -> bool {
        self.kernels.gated_rmsnorm_e4m3_zs.is_some()
    }

    pub fn has_conv_step_slots_qkvn(&self) -> bool {
        self.kernels.conv_step_slots_qkvn.is_some()
    }

    pub fn has_conv_step_slots_s(&self) -> bool {
        self.kernels.conv_step_slots_s.is_some()
    }

    pub fn has_gated_rmsnorm_s(&self) -> bool {
        self.kernels.gated_rmsnorm_s.is_some()
    }

    pub fn has_dn_fused_strided(&self) -> bool {
        self.kernels.conv_step_slots_s.is_some()
            && self.kernels.gated_rmsnorm_s.is_some()
            && self.kernels.gated_delta_recurrent_v2f_g.is_some()
    }

    /// `conv_step_slots` with `x_new` read strided out of the fused plane
    /// (`x_off` element offset, `x_stride` row stride). Bit-identical to
    /// slice-then-conv.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_step_slots_s(
        &self,
        wins: &mut CudaSlice<f32>,
        x_new: &CudaSlice<f32>,
        x_off: usize,
        x_stride: usize,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        batch: usize,
        conv_dim: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .conv_step_slots_s
            .ok_or(GpuError::MissingOp("conv_step_slots_s"))?;
        debug_assert!(x_off + conv_dim <= x_stride);
        let es = std::mem::size_of::<f32>() as u64;
        let (wp, _g1) = wins.device_ptr_mut(&self.stream);
        let (xp, _g2) = x_new.device_ptr(&self.stream);
        let (cp, _g3) = w.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        let (sp, _g5) = slots.device_ptr(&self.stream);
        check(unsafe {
            f(
                wp as *mut _,
                (xp + x_off as u64 * es) as *const _,
                cp as *const _,
                op as *mut _,
                sp as *const _,
                batch as u32,
                conv_dim as u32,
                k as u32,
                x_stride as u32,
                self.stream_ptr(),
            )
        })
    }

    /// `gated_rmsnorm` with z read strided out of the fused plane: z rows
    /// are (batch, head) pairs; element (r, j) lives at
    /// `(r / rpb) * z_stride + (r % rpb) * d + j` from `z_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_rmsnorm_s(
        &self,
        x: &CudaSlice<f32>,
        z: &CudaSlice<f32>,
        z_off: usize,
        z_stride: usize,
        z_rows_per_b: usize,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_rmsnorm_s
            .ok_or(GpuError::MissingOp("gated_rmsnorm_s"))?;
        let es = std::mem::size_of::<f32>() as u64;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (zp, _g2) = z.device_ptr(&self.stream);
        let (wp, _g3) = weight.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                xp as *const _,
                (zp + z_off as u64 * es) as *const _,
                wp as *const _,
                op as *mut _,
                n_rows as u32,
                d as u32,
                eps,
                z_stride as u32,
                z_rows_per_b as u32,
                self.stream_ptr(),
            )
        })
    }

    /// The v2f recurrence with g/beta computed in-kernel from the fused
    /// plane's alpha/beta columns (`ab_off` element offset within a row of
    /// stride `fused_stride`) - `row_slice2_gate`'s expressions verbatim,
    /// so values are bit-identical while the slice launch disappears.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_v2f_g(
        &self,
        conv: &CudaSlice<f32>,
        fused: &CudaSlice<f32>,
        ab_off: usize,
        fused_stride: usize,
        ssm_a: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        slots: Option<&CudaSlice<u32>>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        n_k_heads: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_v2f_g
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_v2f_g"))?;
        let (cp, _g1) = conv.device_ptr(&self.stream);
        let (fp, _g2) = fused.device_ptr(&self.stream);
        let (ap, _g3) = ssm_a.device_ptr(&self.stream);
        let (dp, _g4) = dt_bias.device_ptr(&self.stream);
        let slp = match slots {
            Some(sl) => sl.device_ptr(&self.stream).0,
            None => 0,
        };
        let (sp, _g5) = states.device_ptr_mut(&self.stream);
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                cp as *const _,
                fp as *const _,
                ab_off as u32,
                fused_stride as u32,
                ap as *const _,
                dp as *const _,
                slp as *const _,
                sp as *mut _,
                op as *mut _,
                batch as u32,
                n_k_heads as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    // A kernel launcher: the parameter list is the kernel's.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_v2(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        slots: Option<&CudaSlice<u32>>,
        states: &mut CudaSlice<f32>,
        state_elem_off: usize,
        snap: Option<&mut CudaSlice<f32>>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_v2
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_v2"))?;
        debug_assert!(slots.is_none() || state_elem_off == 0);
        debug_assert!(
            slots.is_some()
                || state_elem_off + batch * n_heads * head_dim * head_dim <= states.len()
        );
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let slp = match slots {
            Some(sl) => sl.device_ptr(&self.stream).0,
            None => 0,
        };
        let (sp, _g6) = states.device_ptr_mut(&self.stream);
        let sp_off = sp + state_elem_off as u64 * Self::dn_state_esz();
        let snp = match snap {
            Some(sn) => sn.device_ptr_mut(&self.stream).0,
            None => 0,
        };
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                slp as *const _,
                sp_off as *mut _,
                snp as *mut _,
                op as *mut _,
                batch as u32,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Snapshot-free pair present? Both slots ship together (0.20.0), so one
    /// probe gates the whole spec-verify seam.
    pub fn has_gated_delta_commit_walk(&self) -> bool {
        self.kernels.gated_delta_verify_hold.is_some()
            && self.kernels.gated_delta_commit_walk.is_some()
    }

    /// Spec-verify twin of `gated_delta_recurrent_v2`: identical `out[]`
    /// values, no snapshots, no final state writeback - the live state stays
    /// at round-start so `gated_delta_commit_walk` can recompute forward
    /// over just the accepted prefix at commit (dflash).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_verify_hold(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        slots: Option<&CudaSlice<u32>>,
        states: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_verify_hold
            .ok_or(GpuError::MissingOp("gated_delta_verify_hold"))?;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let slp = match slots {
            Some(sl) => sl.device_ptr(&self.stream).0,
            None => 0,
        };
        let (sp, _g6) = states.device_ptr(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                slp as *const _,
                sp as *const _,
                op as *mut _,
                batch as u32,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Commit-time accepted-prefix recompute: re-run the recurrence from the
    /// round-start state over `committed[b]` stashed tokens per row (device-
    /// staged, capture-safe), one state writeback. Bit-exact vs the snapshot
    /// the old `state_restore_slots` path restored. `committed[b] == 0`
    /// leaves the state untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_commit_walk(
        &self,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        slots: Option<&CudaSlice<u32>>,
        committed: &CudaSlice<u32>,
        states: &mut CudaSlice<f32>,
        batch: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_commit_walk
            .ok_or(GpuError::MissingOp("gated_delta_commit_walk"))?;
        let (kp, _g1) = k.device_ptr(&self.stream);
        let (vp, _g2) = v.device_ptr(&self.stream);
        let (gp, _g3) = g.device_ptr(&self.stream);
        let (bp, _g4) = beta.device_ptr(&self.stream);
        let slp = match slots {
            Some(sl) => sl.device_ptr(&self.stream).0,
            None => 0,
        };
        let (cp, _g5) = committed.device_ptr(&self.stream);
        let (sp, _g6) = states.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                slp as *const _,
                cp as *const _,
                sp as *mut _,
                batch as u32,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// dflash async round: device-side copy of the block-draft picks from the
    /// draft graph's row-major `d_out` into the MTP chain's i-major `d_draft`
    /// layout (see `KernelTableV1::dflash_chain_picks`).
    pub fn has_dflash_chain_picks(&self) -> bool {
        self.kernels.dflash_chain_picks.is_some()
    }

    pub fn dflash_chain_picks(
        &self,
        out: &CudaSlice<u32>,
        draft: &mut CudaSlice<u32>,
        n: usize,
        rows: usize,
        k_use: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .dflash_chain_picks
            .ok_or(GpuError::MissingOp("dflash_chain_picks"))?;
        let (op, _g1) = out.device_ptr(&self.stream);
        let (dp, _g2) = draft.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                op as *const _,
                dp as *mut _,
                n as u32,
                rows as u32,
                k_use as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Packed multi-span serial recurrence: decode rows (as len-1 items),
    /// independent short span walks, and same-slot fused-ckpt tail CHAINS
    /// (one item per chain - the shares' rows are contiguous) in one launch.
    /// `items` holds u32 descriptors of STRIDE 8 `(row0, len, slot, snapA_t,
    /// snapA_sel, snapB_t, snapB_sel, pad)`; rows address q/k/v/out
    /// ABSOLUTELY (no `_at` pointer offsetting) and each item's state sits
    /// at its slot's stride exactly like the slots-mode call. Internal chain
    /// seams write in-kernel state snapshots into the stage blobs passed as
    /// `snap0`/`snap1` (each `(blob, f32-elem offset)` - the layer's state
    /// region; `sel` picks the blob, `t == 0` means none) - bit-exact
    /// replacements for the between-share `copy_region` staging. Must be
    /// launched after the chunked span calls so chain leaders have advanced
    /// the state. Items must touch DISTINCT slots; no per-token snap array
    /// (spec stays on v2).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_v2_packed(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        items: &CudaSlice<u32>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        snap0: Option<(&mut CudaSlice<f32>, usize)>,
        snap1: Option<(&mut CudaSlice<f32>, usize)>,
        n_items: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_v2_packed
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_v2_packed"))?;
        debug_assert!(items.len() >= 8 * n_items);
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (ip, _g6) = items.device_ptr(&self.stream);
        let (sp, _g7) = states.device_ptr_mut(&self.stream);
        let (op, _g8) = out.device_ptr_mut(&self.stream);
        // snap offsets are f32-elem positions of the layer's state region in
        // the stage blob (the copy_region convention); the kernel casts to
        // its state dtype at the same byte address.
        let mut snp = [0u64; 2];
        let mut _sng = Vec::new();
        for (i, s) in [snap0, snap1].into_iter().enumerate() {
            if let Some((blob, off)) = s {
                let (p, gg) = blob.device_ptr_mut(&self.stream);
                snp[i] = p + (off * 4) as u64;
                _sng.push(gg);
            }
        }
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                ip as *const _,
                sp as *mut _,
                op as *mut _,
                snp[0] as *mut _,
                snp[1] as *mut _,
                n_items as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_dn_recurrent_packed(&self) -> bool {
        self.kernels.gated_delta_recurrent_v2_packed.is_some()
    }

    /// Chunked gated delta rule for prefill spans - the v2 recurrence with only
    /// `ceil(n_tokens/64)` sequential state hops (two launches: chunk-local
    /// solve, then a column-sliced state walk that also assembles the
    /// outputs). Same layouts as `gated_delta_recurrent_v2` with batch fixed
    /// at 1; not bit-identical to v2 (different accumulation structure -
    /// decode/spec must stay on v2). Scratch sizes for `nc =
    /// ceil(n_tokens/64)` chunks: dw/du `nc*n_heads*64*128` f32, aqk
    /// `nc*n_heads*64*64` f32, cg `nc*n_heads*64` f64. head_dim must be 128.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_chunked(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        dw: &mut CudaSlice<f32>,
        du: &mut CudaSlice<f32>,
        aqk: &mut CudaSlice<f32>,
        cg: &mut CudaSlice<f64>,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_chunked
            .ok_or(GpuError::MissingOp("gated_delta_chunked"))?;
        let nc = n_tokens.div_ceil(64);
        debug_assert!(state_elem_off + n_heads * head_dim * head_dim <= states.len());
        debug_assert!(dw.len() >= nc * n_heads * 64 * head_dim);
        debug_assert!(du.len() >= nc * n_heads * 64 * head_dim);
        debug_assert!(aqk.len() >= nc * n_heads * 64 * 64);
        debug_assert!(cg.len() >= nc * n_heads * 64);
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = states.device_ptr_mut(&self.stream);
        let sp_off = sp + state_elem_off as u64 * Self::dn_state_esz();
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (dwp, _g8) = dw.device_ptr_mut(&self.stream);
        let (dup, _g9) = du.device_ptr_mut(&self.stream);
        let (aqp, _g10) = aqk.device_ptr_mut(&self.stream);
        let (cgp, _g11) = cg.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp_off as *mut _,
                op as *mut _,
                dwp as *mut _,
                dup as *mut _,
                aqp as *mut _,
                cgp as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Offset-aware `gated_delta_recurrent_v2` (batch=1, no slots): reads the span
    /// q/k/v/g/beta starting at row `row_off` and writes `out` from the same row -
    /// all packed row-major (`[*, n_heads*head_dim]` for q/k/v/out, `[*, n_heads]`
    /// for g/beta). State is a single slot at `state_elem_off`. The kernel does the
    /// identical arithmetic on the identical bytes, so this is bit-identical to
    /// copying the span to base-0 temps and calling the base-0 wrapper - it just
    /// skips the copies. Used by batched prefill to avoid the per-span copy storm.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_chunked_vb16(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        dw: &mut CudaSlice<f32>,
        du: &mut CudaSlice<f32>,
        aqk: &mut CudaSlice<f32>,
        cg: &mut CudaSlice<f64>,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_chunked_vb16
            .ok_or(GpuError::MissingOp("gated_delta_chunked_vb16"))?;
        let nc = n_tokens.div_ceil(64);
        debug_assert!(state_elem_off + n_heads * head_dim * head_dim <= states.len());
        debug_assert!(dw.len() >= nc * n_heads * 64 * head_dim);
        debug_assert!(du.len() >= nc * n_heads * 64 * head_dim);
        debug_assert!(aqk.len() >= nc * n_heads * 64 * 64);
        debug_assert!(cg.len() >= nc * n_heads * 64);
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = states.device_ptr_mut(&self.stream);
        let sp_off = sp + state_elem_off as u64 * Self::dn_state_esz();
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (dwp, _g8) = dw.device_ptr_mut(&self.stream);
        let (dup, _g9) = du.device_ptr_mut(&self.stream);
        let (aqp, _g10) = aqk.device_ptr_mut(&self.stream);
        let (cgp, _g11) = cg.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp_off as *mut _,
                op as *mut _,
                dwp as *mut _,
                dup as *mut _,
                aqp as *mut _,
                cgp as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Offset-aware `gated_delta_recurrent_v2` (batch=1, no slots): reads the span
    /// q/k/v/g/beta starting at row `row_off` and writes `out` from the same row -
    /// all packed row-major (`[*, n_heads*head_dim]` for q/k/v/out, `[*, n_heads]`
    /// for g/beta). State is a single slot at `state_elem_off`. The kernel does the
    /// identical arithmetic on the identical bytes, so this is bit-identical to
    /// copying the span to base-0 temps and calling the base-0 wrapper - it just
    /// skips the copies. Used by batched prefill to avoid the per-span copy storm.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_v2_at(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        row_off: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_v2
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_v2"))?;
        debug_assert!(state_elem_off + n_heads * head_dim * head_dim <= states.len());
        let hd = n_heads * head_dim; // q/k/v/out row stride
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = states.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let fsz = std::mem::size_of::<f32>() as u64;
        let qp = qp + (row_off * hd) as u64 * fsz;
        let kp = kp + (row_off * hd) as u64 * fsz;
        let vp = vp + (row_off * hd) as u64 * fsz;
        let gp = gp + (row_off * n_heads) as u64 * fsz;
        let bp = bp + (row_off * n_heads) as u64 * fsz;
        let op = op + (row_off * hd) as u64 * fsz;
        let sp = sp + state_elem_off as u64 * Self::dn_state_esz();
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                std::ptr::null(),
                sp as *mut _,
                std::ptr::null_mut(),
                op as *mut _,
                1u32,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Offset-aware `gated_delta_chunked`: reads the span q/k/v/g/beta from row
    /// `row_off`, writes `out` from `row_off`; state a single slot at
    /// `state_elem_off`; scratch base-0 (sized for one span, reused per span).
    /// Same bit-identity argument as `gated_delta_recurrent_v2_at`.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_chunked_at(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        row_off: usize,
        dw: &mut CudaSlice<f32>,
        du: &mut CudaSlice<f32>,
        aqk: &mut CudaSlice<f32>,
        cg: &mut CudaSlice<f64>,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_chunked
            .ok_or(GpuError::MissingOp("gated_delta_chunked"))?;
        let nc = n_tokens.div_ceil(64);
        debug_assert!(state_elem_off + n_heads * head_dim * head_dim <= states.len());
        debug_assert!(dw.len() >= nc * n_heads * 64 * head_dim);
        debug_assert!(du.len() >= nc * n_heads * 64 * head_dim);
        debug_assert!(aqk.len() >= nc * n_heads * 64 * 64);
        debug_assert!(cg.len() >= nc * n_heads * 64);
        let hd = n_heads * head_dim;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = states.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (dwp, _g8) = dw.device_ptr_mut(&self.stream);
        let (dup, _g9) = du.device_ptr_mut(&self.stream);
        let (aqp, _g10) = aqk.device_ptr_mut(&self.stream);
        let (cgp, _g11) = cg.device_ptr_mut(&self.stream);
        let fsz = std::mem::size_of::<f32>() as u64;
        let qp = qp + (row_off * hd) as u64 * fsz;
        let kp = kp + (row_off * hd) as u64 * fsz;
        let vp = vp + (row_off * hd) as u64 * fsz;
        let gp = gp + (row_off * n_heads) as u64 * fsz;
        let bp = bp + (row_off * n_heads) as u64 * fsz;
        let op = op + (row_off * hd) as u64 * fsz;
        let sp = sp + state_elem_off as u64 * Self::dn_state_esz();
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp as *mut _,
                op as *mut _,
                dwp as *mut _,
                dup as *mut _,
                aqp as *mut _,
                cgp as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Varlen chunked-GDN (ABI 323, GDN formulation band): one
    /// stage1 + register-state-walk launch pair covers every eligible span
    /// of the tick. `items` holds the chunk pairs (stride-2 u32: global
    /// row0, chunk len) followed at u32 offset `span_off` by the span quads
    /// (stride-4 u32: first launch chunk, span rows, state f32 offset, out
    /// row0). Per-span results are bit-identical to the per-span RS
    /// dispatch - only the grid packing changes. The pack mirrors the
    /// RS-route env gates and returns an error when another arm is elected,
    /// so callers must keep the per-span dispatch as the fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_chunked_rs_vl(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        dw: &mut CudaSlice<f32>,
        du: &mut CudaSlice<f32>,
        aqk: &mut CudaSlice<f32>,
        cg: &mut CudaSlice<f64>,
        items: &CudaSlice<u32>,
        n_chunks: usize,
        span_off: usize,
        n_spans: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_chunked_rs_vl
            .ok_or(GpuError::MissingOp("gated_delta_chunked_rs_vl"))?;
        debug_assert!(dw.len() >= n_chunks * n_heads * 64 * head_dim);
        debug_assert!(du.len() >= n_chunks * n_heads * 64 * head_dim);
        debug_assert!(aqk.len() >= n_chunks * n_heads * 64 * 64);
        debug_assert!(cg.len() >= n_chunks * n_heads * 64);
        debug_assert!(items.len() >= span_off + n_spans * 4);
        debug_assert!(span_off >= n_chunks * 2);
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = states.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (dwp, _g8) = dw.device_ptr_mut(&self.stream);
        let (dup, _g9) = du.device_ptr_mut(&self.stream);
        let (aqp, _g10) = aqk.device_ptr_mut(&self.stream);
        let (cgp, _g11) = cg.device_ptr_mut(&self.stream);
        let (ip, _g12) = items.device_ptr(&self.stream);
        let spanp = ip + (span_off * std::mem::size_of::<u32>()) as u64;
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp as *mut _,
                op as *mut _,
                dwp as *mut _,
                dup as *mut _,
                aqp as *mut _,
                cgp as *mut _,
                ip as *const _,
                n_chunks as u32,
                spanp as *const _,
                n_spans as u32,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_gated_delta_chunked_rs_vl(&self) -> bool {
        self.kernels.gated_delta_chunked_rs_vl.is_some()
    }

    /// QKC twin of [`Self::gated_delta_chunked_rs_vl`] (slot 447): q/k are
    /// the conv qkc twin's COMPACT bf16 planes; extra `n_k_heads`. Fails
    /// loud (NotSupported) if the stage1-rs route is not live - the caller
    /// owns the pairing.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_chunked_rs_vl_qkc(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        dw: &mut CudaSlice<f32>,
        du: &mut CudaSlice<f32>,
        aqk: &mut CudaSlice<f32>,
        cg: &mut CudaSlice<f64>,
        items: &CudaSlice<u32>,
        n_chunks: usize,
        span_off: usize,
        n_spans: usize,
        n_tokens: usize,
        n_heads: usize,
        n_k_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_chunked_rs_vl_qkc
            .ok_or(GpuError::MissingOp("gated_delta_chunked_rs_vl_qkc"))?;
        debug_assert!(dw.len() >= n_chunks * n_heads * 64 * head_dim);
        debug_assert!(du.len() >= n_chunks * n_heads * 64 * head_dim);
        debug_assert!(aqk.len() >= n_chunks * n_heads * 64 * 64);
        debug_assert!(cg.len() >= n_chunks * n_heads * 64);
        debug_assert!(items.len() >= span_off + n_spans * 4);
        debug_assert!(span_off >= n_chunks * 2);
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = states.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (dwp, _g8) = dw.device_ptr_mut(&self.stream);
        let (dup, _g9) = du.device_ptr_mut(&self.stream);
        let (aqp, _g10) = aqk.device_ptr_mut(&self.stream);
        let (cgp, _g11) = cg.device_ptr_mut(&self.stream);
        let (ip, _g12) = items.device_ptr(&self.stream);
        let spanp = ip + (span_off * std::mem::size_of::<u32>()) as u64;
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp as *mut _,
                op as *mut _,
                dwp as *mut _,
                dup as *mut _,
                aqp as *mut _,
                cgp as *mut _,
                ip as *const _,
                n_chunks as u32,
                spanp as *const _,
                n_spans as u32,
                n_tokens as u32,
                n_heads as u32,
                n_k_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn has_gated_delta_chunked_rs_vl_qkc(&self) -> bool {
        self.kernels.gated_delta_chunked_rs_vl_qkc.is_some()
            && self.kernels.causal_conv1d_silu_qkv_vl_qkc.is_some()
    }

    /// Row-wise argmax on device: `out[row]` = index of the max logit in row
    /// (lowest index on ties - matches the host `argmax` scan).
    pub fn argmax_rows(
        &self,
        logits: &CudaSlice<f32>,
        out: &mut CudaSlice<u32>,
        rows: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .argmax_rows
            .ok_or(GpuError::MissingOp("argmax_rows"))?;
        let (lp, _g1) = logits.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                lp as *const _,
                op as *mut _,
                rows as u32,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// `argmax_rows` plus everything a transcript needs to say how sure the
    /// model was, out of the one log-sum-exp the pick already costs:
    ///
    /// - `alt[row]` - the RUNNER-UP's token id, or `n` when the row had none.
    /// - `stats[row*4 + 0]` = log p(top1)
    /// - `stats[row*4 + 1]` = p(probe); `probe >= n` means "no probe", writes 0
    /// - `stats[row*4 + 2]` = log p(top2), or 0 with no runner-up
    /// - `stats[row*4 + 3]` = Renyi-2 (collision) entropy in nats
    ///
    /// The pick is bit-identical to `argmax_rows` - same tie rule, same walk -
    /// so a lane that turns confidence on cannot get a different transcript
    /// than one that leaves it off.
    ///
    /// `suppress` names up to 8 token ids the pick never returns and the
    /// normaliser leaves out - the reference decoder's `SuppressTokens`. The
    /// probe's probability is still read over the full distribution.
    pub fn argmax_top2_rows(
        &self,
        logits: &CudaSlice<f32>,
        out: &mut CudaSlice<u32>,
        alt: &mut CudaSlice<u32>,
        stats: &mut CudaSlice<f32>,
        probe: u32,
        suppress: Option<&CudaSlice<u32>>,
        rows: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .argmax_top2_rows
            .ok_or(GpuError::MissingOp("argmax_top2_rows"))?;
        let n_mask = suppress.map_or(0, |m| m.len());
        if n_mask > 8 {
            return Err(GpuError::Driver(format!(
                "argmax_top2_rows: {n_mask} suppressed ids, the kernel takes at most 8"
            )));
        }
        let (lp, _g1) = logits.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        let (ap, _g3) = alt.device_ptr_mut(&self.stream);
        let (sp, _g4) = stats.device_ptr_mut(&self.stream);
        let (mp, _g5) = match suppress.filter(|m| !m.is_empty()) {
            Some(m) => {
                let (p, g) = m.device_ptr(&self.stream);
                (p, Some(g))
            }
            None => (0, None),
        };
        check(unsafe {
            f(
                lp as *const _,
                op as *mut _,
                ap as *mut _,
                sp as *mut _,
                probe,
                mp as *const _,
                n_mask as u32,
                rows as u32,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Fused DeltaNet alpha+beta projection + gate: `a=alpha·x`, `b=beta·x`, then
    /// `g[o]=ssm_a[o]*softplus(a+dt_bias[o])`, `beta[o]=sigmoid(b)`. One launch for
    /// the two skinny latency-bound projections + the gate. `alpha`/`beta` share x.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_alpha_beta_gate(
        &self,
        alpha: &RepackedQ8,
        beta_w: &RepackedQ8,
        x: &CudaSlice<f32>,
        ssm_a: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        g: &mut CudaSlice<f32>,
        beta_out: &mut CudaSlice<f32>,
        n_heads: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .deltanet_alpha_beta_gate
            .ok_or(GpuError::MissingOp("deltanet_alpha_beta_gate"))?;
        let in_dim = alpha.dims[0];
        let (adp, _g1) = alpha.data.device_ptr(&self.stream);
        let (asp, _g2) = alpha.scale.device_ptr(&self.stream);
        let (bdp, _g3) = beta_w.data.device_ptr(&self.stream);
        let (bsp, _g4) = beta_w.scale.device_ptr(&self.stream);
        let (xp, _g5) = x.device_ptr(&self.stream);
        let (sap, _g6) = ssm_a.device_ptr(&self.stream);
        let (dtp, _g7) = dt_bias.device_ptr(&self.stream);
        let (gp, _g8) = g.device_ptr_mut(&self.stream);
        let (bp, _g9) = beta_out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                adp as *const _,
                asp as *const _,
                bdp as *const _,
                bsp as *const _,
                xp as *const _,
                sap as *const _,
                dtp as *const _,
                gp as *mut _,
                bp as *mut _,
                in_dim as u32,
                n_heads as u32,
                self.stream_ptr(),
            )
        })
    }

    /// `gated_delta_recurrent` with per-token state snapshots (`snap` [n_tokens,
    /// n_heads, D, D]) - the speculative-decode verify recurrence; rollback to
    /// position t = one memcpy of snap[t] into `state`.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_snap(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        snap: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_snap
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_snap"))?;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = state.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (snp, _g8) = snap.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp as *mut _,
                op as *mut _,
                snp as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// `gated_delta_recurrent` with the state taken at an element offset into a
    /// larger (multi-slot) buffer - the batched-serving prefill writes slot k's
    /// region of the [n_slots, n_heads, D, D] state without a separate allocation.
    #[allow(clippy::too_many_arguments)]
    /// True when the pack carries the batched-runs recurrence (slot 534).
    pub fn has_gated_delta_recurrent_runs(&self) -> bool {
        self.kernels.gated_delta_recurrent_runs.is_some()
    }

    /// `n_runs` INDEPENDENT sequences through the gated-delta recurrence in one
    /// launch (slot 534): run `r` walks rows `run_off[r] .. +run_len[r]` of
    /// q/k/v/g/beta against slot `run_slot[r]`'s state. grid (n_heads, n_runs).
    ///
    /// The single-run entry grids `n_heads` = 48 blocks at 255 registers, so a
    /// serially-prefilled admission wave runs a 32%-occupied 195.9 us launch
    /// per layer per prompt - 7.05 ms of a 33.9 ms 128-token prefill, times 32
    /// prompts. Same arithmetic per run: each block still walks its own
    /// sequence in order.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_runs(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        run_off: &CudaSlice<u32>,
        run_len: &CudaSlice<u32>,
        run_slot: &CudaSlice<u32>,
        n_runs: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_runs
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_runs"))?;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (rop, _g6) = run_off.device_ptr(&self.stream);
        let (rlp, _g7) = run_len.device_ptr(&self.stream);
        let (rsp, _g8) = run_slot.device_ptr(&self.stream);
        let (sp, _g9) = state.device_ptr_mut(&self.stream);
        let (op, _g10) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 534)
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp as *mut _,
                op as *mut _,
                rop as *const _,
                rlp as *const _,
                rsp as *const _,
                n_runs as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Pre-normed runs walk (slot 541): companion kernel computes every
    /// token's q/k rnorm scalars in parallel with the identical tree, the
    /// walk skips both in-loop reductions. Returns false when the pack lacks
    /// the slot. `rn` must hold n_tokens*n_heads*2 f32, address-stable.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_runs_pn(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        run_off: &CudaSlice<u32>,
        run_len: &CudaSlice<u32>,
        run_slot: &CudaSlice<u32>,
        n_runs: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rn: &mut CudaSlice<f32>,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.gated_delta_recurrent_runs_pn else {
            return Ok(false);
        };
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (rop, _g6) = run_off.device_ptr(&self.stream);
        let (rlp, _g7) = run_len.device_ptr(&self.stream);
        let (rsp, _g8) = run_slot.device_ptr(&self.stream);
        let (sp, _g9) = state.device_ptr_mut(&self.stream);
        let (op, _g10) = out.device_ptr_mut(&self.stream);
        let (rp, _g11) = rn.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 541)
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp as *mut _,
                op as *mut _,
                rop as *const _,
                rlp as *const _,
                rsp as *const _,
                n_runs as u32,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                rp as *mut _,
                self.stream_ptr(),
            )
        })?;
        Ok(true)
    }

    /// True when the pack carries the pre-normed, P-split single-sequence
    /// walk (slot 596) - the wave-prefill class of `gated_delta_recurrent_at`.
    pub fn has_gated_delta_recurrent_pn(&self) -> bool {
        self.kernels.gated_delta_recurrent_pn.is_some()
    }

    /// [`Self::gated_delta_recurrent_at`] on slot 596: `rn` is caller-owned
    /// scratch of `n_tokens * n_heads * 2` floats (the plane the runs_pn
    /// entry already sizes). Its norms are the tree's bits; the two dots
    /// re-associate across the split lanes.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_pn_at(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        rn: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_pn
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_pn"))?;
        debug_assert!(state_elem_off + n_heads * head_dim * head_dim <= state.len());
        debug_assert!(rn.len() >= n_tokens * n_heads * 2);
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = state.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (rp, _g8) = rn.device_ptr_mut(&self.stream);
        let sp_off = sp + state_elem_off as u64 * Self::dn_state_esz();
        // SAFETY: pack ABI v1 contract (slot 596); pointers + stream live across the call
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp_off as *mut _,
                op as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                rp as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::gated_delta_recurrent_pn_at`] over rows `row0..row0 + n_tokens`
    /// of the walk's planes, the row offsets riding the pointers: a prefill
    /// walk stops the recurrence at a prefix-cache checkpoint row, copies the
    /// state out and goes on. The pn walk is a sequential token loop, so the
    /// rows land as one call over the whole span would put them.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_pn_rows(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        rn: &mut CudaSlice<f32>,
        row0: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        v_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_pn
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_pn"))?;
        let (kdim, vdim) = (n_heads * head_dim, n_heads * v_dim);
        let end = row0 + n_tokens;
        debug_assert!(state_elem_off + n_heads * head_dim * head_dim <= state.len());
        debug_assert!(q.len() >= end * kdim && k.len() >= end * kdim && v.len() >= end * vdim);
        debug_assert!(g.len() >= end * n_heads && beta.len() >= end * n_heads);
        debug_assert!(out.len() >= end * vdim && rn.len() >= end * n_heads * 2);
        let at = |p: u64, per_row: usize| p + (row0 * per_row * 4) as u64;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = state.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (rp, _g8) = rn.device_ptr_mut(&self.stream);
        let sp_off = sp + state_elem_off as u64 * Self::dn_state_esz();
        // SAFETY: pack ABI v1 contract (slot 596); every offset row range is
        // inside its plane (asserted above), pointers + stream live across the call
        check(unsafe {
            f(
                at(qp, kdim) as *const _,
                at(kp, kdim) as *const _,
                at(vp, vdim) as *const _,
                at(gp, n_heads) as *const _,
                at(bp, n_heads) as *const _,
                sp_off as *mut _,
                at(op, vdim) as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                at(rp, n_heads * 2) as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// True when the pack carries the segment-tiled single-sequence walk
    /// (slot 604) - slot 596's class for a 128-wide head.
    pub fn has_gated_delta_recurrent_seg(&self) -> bool {
        self.kernels.gated_delta_recurrent_seg.is_some()
    }

    /// Slot 604 over rows `row0..row0 + n_tokens` of the walk's planes, the
    /// row offsets riding the pointers as in
    /// [`Self::gated_delta_recurrent_pn_rows`]. `gates` is caller scratch of
    /// `n_tokens * n_heads * 4` floats a row ({exp(g), beta, q norm, k norm},
    /// the pack's pre-pass fills it). 128-wide heads whose v columns are the
    /// state's (`v_dim == head_dim`).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_seg_rows(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        gates: &mut CudaSlice<f32>,
        row0: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_seg
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_seg"))?;
        let kdim = n_heads * head_dim;
        let end = row0 + n_tokens;
        debug_assert!(state_elem_off + n_heads * head_dim * head_dim <= state.len());
        debug_assert!(q.len() >= end * kdim && k.len() >= end * kdim && v.len() >= end * kdim);
        debug_assert!(g.len() >= end * n_heads && beta.len() >= end * n_heads);
        debug_assert!(out.len() >= end * kdim && gates.len() >= end * n_heads * 4);
        let at = |p: u64, per_row: usize| p + (row0 * per_row * 4) as u64;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = state.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (xp, _g8) = gates.device_ptr_mut(&self.stream);
        let sp_off = sp + state_elem_off as u64 * Self::dn_state_esz();
        // SAFETY: pack ABI v1 contract (slot 604); every offset row range is
        // inside its plane (asserted above), pointers + stream live across the call
        check(unsafe {
            f(
                at(qp, kdim) as *const _,
                at(kp, kdim) as *const _,
                at(vp, kdim) as *const _,
                at(gp, n_heads) as *const _,
                at(bp, n_heads) as *const _,
                sp_off as *mut _,
                at(op, kdim) as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                at(xp, n_heads * 4) as *mut _,
                self.stream_ptr(),
            )
        })
    }

    pub fn gated_delta_recurrent_at(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        state_elem_off: usize,
        out: &mut CudaSlice<f32>,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent
            .ok_or(GpuError::MissingOp("gated_delta_recurrent"))?;
        debug_assert!(state_elem_off + n_heads * head_dim * head_dim <= state.len());
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = state.device_ptr_mut(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let sp_off = sp + state_elem_off as u64 * Self::dn_state_esz();
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp_off as *mut _,
                op as *mut _,
                n_tokens as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot-indexed gated delta recurrence: B sequences each advance their own
    /// state one token. q/k/v [B, n_heads, D], states [n_slots, n_heads, D, D].
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_slots(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gated_delta_recurrent_slots
            .ok_or(GpuError::MissingOp("gated_delta_recurrent_slots"))?;
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (slp, _g6) = slots.device_ptr(&self.stream);
        let (sp, _g7) = states.device_ptr_mut(&self.stream);
        let (op, _g8) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                slp as *const _,
                sp as *mut _,
                op as *mut _,
                batch as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot-indexed single-token conv+silu: B sequences advance their own window.
    /// `wins` [n_slots, k-1, conv_dim]; `x_new`/`out` [B, conv_dim].
    #[allow(clippy::too_many_arguments)]
    /// slot 564: `gated_delta_recurrent_slots` with qwen4_exp's gated norm
    /// fused into the epilogue - `out` receives the NORMED rows, so the
    /// caller skips its own gated-norm launch. `Ok(false)` = declined.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_slots_gn(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        gn_z: &CudaSlice<f32>,
        gn_w: &CudaSlice<f32>,
        gn_out16: Option<&mut CudaSlice<half::bf16>>,
        gn_eps: f32,
        batch: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.gated_delta_recurrent_slots_gn else {
            return Ok(false);
        };
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (sp, _g6) = slots.device_ptr(&self.stream);
        let (zp, _g7) = gn_z.device_ptr(&self.stream);
        let (wp, _g8) = gn_w.device_ptr(&self.stream);
        let (stp, _g9) = states.device_ptr_mut(&self.stream);
        let (op, _g10) = out.device_ptr_mut(&self.stream);
        let mp = match gn_out16 {
            Some(m) => {
                let (p, _g) = m.device_ptr_mut(&self.stream);
                p as *mut core::ffi::c_void
            }
            None => core::ptr::null_mut(),
        };
        // SAFETY: ABI contract (slot 564); the pack declines unsupported
        // geometries with -1, carried back as Ok(false).
        let rc = unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                sp as *const _,
                stp as *mut _,
                op as *mut _,
                zp as *const _,
                wp as *const _,
                mp,
                gn_eps,
                batch as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// Slot 1052: a verify walk's GDN conv + SiLU over its runs in one launch.
    /// Each run continues its slot: its first k-1 rows' taps come from the
    /// slot's window in `wins` (`[slots][k-1][conv_dim]`, oldest first) and
    /// the window is shifted in place, every row bit-identical to
    /// `causal_conv1d_silu` over [window ; run]. Run tables as
    /// [`Self::gated_delta_recurrent_runs_slots`]; runs must name distinct
    /// slots. `Ok(false)` when the pack predates the slot or declines `k`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_runs_silu(
        &self,
        wins: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        run_off: &CudaSlice<u32>,
        run_len: &CudaSlice<u32>,
        run_slot: &CudaSlice<u32>,
        n_runs: usize,
        conv_dim: usize,
        k: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.conv_runs_silu else {
            return Ok(false);
        };
        let (wnp, _g1) = wins.device_ptr_mut(&self.stream);
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (wp, _g3) = w.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        let (rop, _g5) = run_off.device_ptr(&self.stream);
        let (rlp, _g6) = run_len.device_ptr(&self.stream);
        let (rsp, _g7) = run_slot.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1052); -1 (unsupported k) is Ok(false).
        let rc = unsafe {
            f(
                wnp as *mut _,
                xp as *const _,
                wp as *const _,
                op as *mut _,
                rop as *const _,
                rlp as *const _,
                rsp as *const _,
                n_runs as u32,
                conv_dim as u32,
                k as u32,
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// Slot 599: the decode GDN body (slot 564's per-token state load/store
    /// and, with `gn`, its fused gated norm) walked over each run's rows in
    /// one launch - every row lands where the decode tick lands on that token,
    /// which is the row-exact spec verify's contract. `gn = None` writes the
    /// plain recurrence output (the rollback replay, where only the state
    /// matters). Runs index the staged `[rows, ...]` planes by `run_off` /
    /// `run_len` and the state arena by `run_slot`; runs must name distinct
    /// slots. `Ok(false)` when the pack predates the slot or declines the
    /// geometry (non-f32 state, runtime-D, the generic pin, slot 564's kill
    /// switch) - the caller keeps its per-row calls.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_runs_slots(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        run_off: &CudaSlice<u32>,
        run_len: &CudaSlice<u32>,
        run_slot: &CudaSlice<u32>,
        gn: Option<(&CudaSlice<f32>, &CudaSlice<f32>, f32)>,
        n_runs: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.gated_delta_recurrent_runs_slots else {
            return Ok(false);
        };
        self.runs_slots_go(
            f, q, k, v, g, beta, states, out, run_off, run_len, run_slot, gn, n_runs, n_heads,
            head_dim,
        )
    }

    /// True when the pack carries slot 1080 and a held walk of this geometry
    /// (with the gated norm when `gn`) would run - slot 1080's zero-run probe,
    /// which answers its declines without launching anything.
    pub fn runs_slots_hold_ok(&self, gn: bool, n_heads: usize, head_dim: usize) -> bool {
        let Some(f) = self.kernels.gated_delta_recurrent_runs_slots_hold else {
            return false;
        };
        let nul = core::ptr::null::<core::ffi::c_void>();
        let nulm = core::ptr::null_mut::<core::ffi::c_void>();
        // the norm's weight pointer is only tested against null by the probe
        let w = if gn {
            core::ptr::NonNull::<f32>::dangling().as_ptr() as *const core::ffi::c_void
        } else {
            nul
        };
        // SAFETY: ABI contract (slot 1080): a zero-run call checks its
        // declines and returns without reading any pointer.
        let rc = unsafe {
            f(
                nul,
                nul,
                nul,
                nul,
                nul,
                nulm,
                nulm,
                nul,
                nul,
                nul,
                w,
                w,
                0.0,
                0,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        };
        rc == 0
    }

    /// Slot 1080: [`Self::gated_delta_recurrent_runs_slots`] with the state
    /// held - the same rows bit for bit, `states` read and never written (each
    /// thread carries its column in registers from token to token). The verify
    /// walk's form when the commit advances the state itself. `Ok(false)` as
    /// slot 599 (old pack, declined geometry).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_runs_slots_hold(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        run_off: &CudaSlice<u32>,
        run_len: &CudaSlice<u32>,
        run_slot: &CudaSlice<u32>,
        gn: Option<(&CudaSlice<f32>, &CudaSlice<f32>, f32)>,
        n_runs: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.gated_delta_recurrent_runs_slots_hold else {
            return Ok(false);
        };
        self.runs_slots_go(
            f, q, k, v, g, beta, states, out, run_off, run_len, run_slot, gn, n_runs, n_heads,
            head_dim,
        )
    }

    /// True when the pack carries slot 1087 and its held walk of this
    /// geometry would run (the zero-run probe, nothing launched).
    pub fn runs_slots_carry_ok(&self, n_heads: usize, head_dim: usize) -> bool {
        let Some(f) = self.kernels.gated_delta_recurrent_runs_slots_hold_carry else {
            return false;
        };
        let nul = core::ptr::null::<core::ffi::c_void>();
        let nulm = core::ptr::null_mut::<core::ffi::c_void>();
        // SAFETY: ABI contract (slot 1087): a zero-run call checks its declines
        // and returns without reading any pointer.
        let rc = unsafe {
            f(
                nul,
                nul,
                nul,
                nul,
                nul,
                nul,
                nul,
                nul,
                nul,
                nul,
                nulm,
                nulm,
                nul,
                nul,
                nul,
                nul,
                nul,
                nul,
                nul,
                0.0,
                0,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        };
        rc == 0
    }

    /// True when the pack carries slot 1189 and its commit of this geometry
    /// would run (the zero-job probe, nothing launched).
    pub fn gdn_commit_jobs_ok(&self, n_heads: usize, head_dim: usize) -> bool {
        // SAFETY: ABI contract (slot 1189): a zero-job call checks its declines
        // and returns without reading the table.
        self.kernels.gdn_commit_jobs.is_some_and(|f| unsafe {
            f(
                core::ptr::null(),
                0,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            ) == 0
        })
    }

    /// Slot 1189: slot 1087's commit alone, `jobs` = six words a (layer, slot)
    /// (the k, v, g and beta planes at the job's first row, the slot's state,
    /// the rows), staged in `table` and run as one launch. No two jobs may
    /// name one state. An error when the pack declines: the caller probed it
    /// (`gdn_commit_jobs_ok`).
    pub fn gdn_commit_jobs(
        &self,
        table: &mut CudaSlice<u64>,
        jobs: &[u64],
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .gdn_commit_jobs
            .ok_or(GpuError::MissingOp("gdn_commit_jobs"))?;
        assert!(jobs.len().is_multiple_of(6) && jobs.len() <= table.len());
        {
            let mut v = table.slice_mut(0..jobs.len());
            self.htod(jobs, &mut v)?;
        }
        let (tp, _g) = table.device_ptr(&self.stream);
        // SAFETY: ABI contract; the caller's planes outlive the launch
        check(unsafe {
            f(
                tp as *const _,
                (jobs.len() / 6) as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1087: slot 1080's held walk with the previous round's commit
    /// folded in. Run r replays `c_len[r]` kept rows of the `carry` planes
    /// (q, k, v, g, beta) from row `c_off[r]` - the state after them is the
    /// store-form commit's bit for bit - stores it once, then walks its own
    /// `run_len[r]` rows held (0 rows: the commit alone, `gn` unused).
    /// `Ok(false)` as slot 1080 (old pack, declined geometry).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_recurrent_runs_slots_hold_carry(
        &self,
        walk: [&CudaSlice<f32>; 5],
        carry: [&CudaSlice<f32>; 5],
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        runs: (&CudaSlice<u32>, &CudaSlice<u32>, &CudaSlice<u32>),
        c_off: &CudaSlice<u32>,
        c_len: &CudaSlice<u32>,
        gn: Option<(&CudaSlice<f32>, &CudaSlice<f32>, f32)>,
        n_runs: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.gated_delta_recurrent_runs_slots_hold_carry else {
            return Ok(false);
        };
        let s = &self.stream;
        let w: Vec<_> = walk.iter().map(|p| p.device_ptr(s)).collect();
        let c: Vec<_> = carry.iter().map(|p| p.device_ptr(s)).collect();
        let (rop, _g1) = runs.0.device_ptr(s);
        let (rlp, _g2) = runs.1.device_ptr(s);
        let (rsp, _g3) = runs.2.device_ptr(s);
        let (cop, _g4) = c_off.device_ptr(s);
        let (clp, _g5) = c_len.device_ptr(s);
        let (stp, _g6) = states.device_ptr_mut(s);
        let (op, _g7) = out.device_ptr_mut(s);
        let (zp, _gz, wp, _gw, eps);
        let (zptr, wptr): (*const core::ffi::c_void, *const core::ffi::c_void) = match gn {
            Some((z, wt, e)) => {
                (zp, _gz) = z.device_ptr(s);
                (wp, _gw) = wt.device_ptr(s);
                eps = e;
                (zp as *const _, wp as *const _)
            }
            None => {
                eps = 0.0;
                (core::ptr::null(), core::ptr::null())
            }
        };
        // SAFETY: ABI contract (slot 1087); the pack declines unsupported
        // geometries with -1, carried back as Ok(false).
        let rc = unsafe {
            f(
                w[0].0 as *const _,
                w[1].0 as *const _,
                w[2].0 as *const _,
                w[3].0 as *const _,
                w[4].0 as *const _,
                c[0].0 as *const _,
                c[1].0 as *const _,
                c[2].0 as *const _,
                c[3].0 as *const _,
                c[4].0 as *const _,
                stp as *mut _,
                op as *mut _,
                rop as *const _,
                rlp as *const _,
                rsp as *const _,
                cop as *const _,
                clp as *const _,
                zptr,
                wptr,
                eps,
                n_runs as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// Slots 599 / 1080's one call shape.
    #[allow(clippy::too_many_arguments)]
    fn runs_slots_go(
        &self,
        f: paddock_kernels::abi::GatedDeltaRunsSlotsFn,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        states: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        run_off: &CudaSlice<u32>,
        run_len: &CudaSlice<u32>,
        run_slot: &CudaSlice<u32>,
        gn: Option<(&CudaSlice<f32>, &CudaSlice<f32>, f32)>,
        n_runs: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<bool, GpuError> {
        let (qp, _g1) = q.device_ptr(&self.stream);
        let (kp, _g2) = k.device_ptr(&self.stream);
        let (vp, _g3) = v.device_ptr(&self.stream);
        let (gp, _g4) = g.device_ptr(&self.stream);
        let (bp, _g5) = beta.device_ptr(&self.stream);
        let (rop, _g6) = run_off.device_ptr(&self.stream);
        let (rlp, _g7) = run_len.device_ptr(&self.stream);
        let (rsp, _g8) = run_slot.device_ptr(&self.stream);
        let (stp, _g9) = states.device_ptr_mut(&self.stream);
        let (op, _g10) = out.device_ptr_mut(&self.stream);
        let (zp, _gz, wp, _gw, eps);
        let (zptr, wptr): (*const core::ffi::c_void, *const core::ffi::c_void) = match gn {
            Some((z, w, e)) => {
                (zp, _gz) = z.device_ptr(&self.stream);
                (wp, _gw) = w.device_ptr(&self.stream);
                eps = e;
                (zp as *const _, wp as *const _)
            }
            None => {
                eps = 0.0;
                (core::ptr::null(), core::ptr::null())
            }
        };
        // SAFETY: ABI contract (slots 599 / 1080, one shape); the pack
        // declines unsupported geometries with -1, carried back as Ok(false).
        let rc = unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                gp as *const _,
                bp as *const _,
                stp as *mut _,
                op as *mut _,
                rop as *const _,
                rlp as *const _,
                rsp as *const _,
                zptr,
                wptr,
                eps,
                n_runs as u32,
                n_heads as u32,
                head_dim as u32,
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    /// slot 563: `conv_step_slots` with the GDN q/k/v split+widen fused into
    /// its epilogue. `Ok(false)` = geometry not supported, run the pair.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_step_slots_split(
        &self,
        wins: &mut CudaSlice<f32>,
        x_new: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k_out: &mut CudaSlice<f32>,
        v_out: &mut CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        batch: usize,
        conv_dim: usize,
        kconv: usize,
        heads: (usize, usize, usize, usize),
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.conv_step_slots_split else {
            return Ok(false);
        };
        let (hk, hv, kd, vd) = heads;
        let (wp, _g1) = wins.device_ptr_mut(&self.stream);
        let (xp, _g2) = x_new.device_ptr(&self.stream);
        let (cp, _g3) = w.device_ptr(&self.stream);
        let (qp, _g4) = q.device_ptr_mut(&self.stream);
        let (kp, _g5) = k_out.device_ptr_mut(&self.stream);
        let (vp, _g6) = v_out.device_ptr_mut(&self.stream);
        let (sp, _g7) = slots.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 563); the pack re-checks the geometry and
        // declines with -1, which is what the bool return carries back.
        let rc = unsafe {
            f(
                wp as *mut _,
                xp as *const _,
                cp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                sp as *const _,
                batch as u32,
                conv_dim as u32,
                kconv as u32,
                conv_dim as u32,
                hk as u32,
                hv as u32,
                kd as u32,
                vd as u32,
                self.stream_ptr(),
            )
        };
        if rc == -1 {
            return Ok(false);
        }
        check(rc)?;
        Ok(true)
    }

    pub fn conv_step_slots(
        &self,
        wins: &mut CudaSlice<f32>,
        x_new: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        batch: usize,
        conv_dim: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .conv_step_slots
            .ok_or(GpuError::MissingOp("conv_step_slots"))?;
        let (wp, _g1) = wins.device_ptr_mut(&self.stream);
        let (xp, _g2) = x_new.device_ptr(&self.stream);
        let (cwp, _g3) = w.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        let (slp, _g5) = slots.device_ptr(&self.stream);
        check(unsafe {
            f(
                wp as *mut _,
                xp as *const _,
                cwp as *const _,
                op as *mut _,
                slp as *const _,
                batch as u32,
                conv_dim as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Single-token DeltaNet causal conv+silu with a persistent window (decode).
    /// `win` [(k-1)*conv_dim] is read-modify-write; `x_new` [conv_dim] this token;
    /// `out` [conv_dim] the conv+silu output.
    pub fn conv_step(
        &self,
        win: &mut CudaSlice<f32>,
        x_new: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        conv_dim: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .conv_step
            .ok_or(GpuError::MissingOp("conv_step"))?;
        let (wp, _g1) = win.device_ptr_mut(&self.stream);
        let (xp, _g2) = x_new.device_ptr(&self.stream);
        let (cwp, _g3) = w.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        check(unsafe {
            f(
                wp as *mut _,
                xp as *const _,
                cwp as *const _,
                op as *mut _,
                conv_dim as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }
}
