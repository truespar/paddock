//! muse-glimmer's attention output gate armed into the paged prefill
//! attention (pack slots 1118 / 1121). The walk arms it for a layer whose
//! gate projection already landed; while armed, every
//! [`GpuExecutor::attn_prefill_f16_rows_paged`] call lands its rows as wo's
//! bf16 input, `x16 = bf16(o * sigmoid(gate))`, straight from the attention
//! store - slot 1109's bits without the f32 output plane and the gate pass.
//! A call slot 1118 declines runs the plain entry into `out` and slot 1109
//! over its own rows, so an armed layer always ends with every prefill row
//! gated in `x16` whichever kernel attended it. Armed over an f16 q (slot
//! 1122 wrote it already scaled) every call takes slot 1121, and a declined
//! one is an error - there is no f32 q to fall back on.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use paddock_kernels::abi::AttnPrefillPagedGate16Fn;

use super::error::check;
use super::{GpuError, GpuExecutor, KvDtype};

/// Disarms the gated store when dropped ([`GpuExecutor::attn_gate16_scope`]):
/// an early return out of an armed layer cannot leave the next layer's
/// attention landing into this one's planes.
pub struct Gate16Scope<'a>(&'a GpuExecutor);

impl Drop for Gate16Scope<'_> {
    fn drop(&mut self) {
        self.0.attn_gate16_arm(None, None);
    }
}

/// One armed call's planes at the call's offset: the gate's f32 rows, wo's
/// bf16 input rows, and the f16 q rows when q is f16 (slot 1121).
pub(super) struct Gate16Rows {
    pub gate: u64,
    pub x16: u64,
    pub q16: Option<u64>,
}

/// One paged prefill attention call, as device addresses at the call's rows.
struct Gate16Call {
    pub q: u64,
    pub pools: (u64, u64),
    pub sinks: u64,
    pub positions: u64,
    pub win_pos: u64,
    pub slots: u64,
    pub block_tables: u64,
    pub blocks_per_slot: usize,
    pub heads: (usize, usize, usize),
    pub kv_dim: usize,
    pub swa_window: usize,
    pub rows: usize,
    pub scale: f32,
    pub kv_dtype: KvDtype,
}

impl GpuExecutor {
    /// [`Self::attn_gate16_arm`] for the guard's lifetime. `q16`: the plane
    /// the walk wrote q in as f16 already scaled (slot 1122; f16 bits in a
    /// 16-bit plane, q's row layout) - the calls read q there.
    pub fn attn_gate16_scope(
        &self,
        gate: &CudaSlice<f32>,
        x16: &CudaSlice<half::bf16>,
        q16: Option<&CudaSlice<half::bf16>>,
    ) -> Gate16Scope<'_> {
        self.attn_gate16_arm(Some((gate, x16)), q16);
        Gate16Scope(self)
    }

    /// Slots 1118 and 1109 are both in the pack.
    pub fn has_attn_gate16(&self) -> bool {
        self.kernels.attn_prefill_paged_gate16.is_some() && self.kernels.mul_sigmoid_bf16.is_some()
    }

    /// Slots 1121 and 1122 (the gated store's f16-q twins) are in the pack.
    pub fn has_attn_gate16q(&self) -> bool {
        self.kernels.attn_prefill_paged_gate16q.is_some()
            && self.kernels.qkv_norm_rope_batch_q16i.is_some()
    }

    /// Arm the gated store over `gate` (the projection's f32 rows) into
    /// `x16` (wo's bf16 input), both in q's row layout - or disarm (None).
    pub fn attn_gate16_arm(
        &self,
        armed: Option<(&CudaSlice<f32>, &CudaSlice<half::bf16>)>,
        q16: Option<&CudaSlice<half::bf16>>,
    ) {
        let v = armed.map(|(g, x)| {
            let (gp, _g1) = g.device_ptr(&self.stream);
            let (xp, _g2) = x.device_ptr(&self.stream);
            (gp, xp, q16.map(|q| q.device_ptr(&self.stream).0))
        });
        *self.attn_gate16.lock().unwrap_or_else(|e| e.into_inner()) = v;
    }

    /// The armed planes' rows for a call starting at `row_off`, `q_dim` wide.
    pub(super) fn attn_gate16_rows(&self, row_off: usize, q_dim: usize) -> Option<Gate16Rows> {
        let armed = *self.attn_gate16.lock().unwrap_or_else(|e| e.into_inner());
        armed.map(|(g, x, q16)| Gate16Rows {
            gate: g + (row_off * q_dim * 4) as u64,
            x16: x + (row_off * q_dim * 2) as u64,
            q16: q16.map(|q| q + (row_off * q_dim * 2) as u64),
        })
    }

    /// [`Self::attn_prefill_gate16`] over one
    /// [`Self::attn_prefill_f16_rows_paged`] call's planes at `row_off` (q
    /// f32, or the f16 halves slot 1122 wrote in its storage).
    #[allow(clippy::type_complexity)]
    pub(super) fn attn_gate16_try(
        &self,
        a: &Gate16Rows,
        (q, pool_k, pool_v, sinks): (
            &CudaSlice<f32>,
            &CudaSlice<u8>,
            &CudaSlice<u8>,
            &CudaSlice<f32>,
        ),
        (positions, win_pos, slots, block_tables): (
            &CudaSlice<u32>,
            Option<&CudaSlice<u32>>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
        ),
        (blocks_per_slot, heads, kv_dim, swa_window): (usize, (usize, usize, usize), usize, usize),
        (row_off, rows, scale, kv_dtype): (usize, usize, f32, KvDtype),
    ) -> Result<bool, GpuError> {
        let st = &self.stream;
        let (qp, _g1) = q.device_ptr(st);
        let (kp, _g2) = pool_k.device_ptr(st);
        let (vp, _g3) = pool_v.device_ptr(st);
        let (sp, _g4) = sinks.device_ptr(st);
        let (pp, _g5) = positions.device_ptr(st);
        let (slp, _g6) = slots.device_ptr(st);
        let (btp, _g7) = block_tables.device_ptr(st);
        let u = (row_off * 4) as u64;
        let q_dim = heads.0 * heads.2;
        let call = Gate16Call {
            q: a.q16.unwrap_or(qp + (row_off * q_dim * 4) as u64),
            pools: (kp, vp),
            sinks: sp,
            positions: pp + u,
            win_pos: win_pos.map_or(0, |w| w.device_ptr(st).0 + u),
            slots: slp + u,
            block_tables: btp,
            blocks_per_slot,
            heads,
            kv_dim,
            swa_window,
            rows,
            scale,
            kv_dtype,
        };
        self.attn_prefill_gate16(a, &call)
    }

    /// The armed store over one call (`c.q` at the call's rows: f32, or f16
    /// under `q16`). Ok(false): slot 1118 declined an f32-q call - the
    /// caller runs the plain entry and [`Self::attn_gate16_pass`]. An f16-q
    /// call slot 1121 declines is an error.
    fn attn_prefill_gate16(&self, a: &Gate16Rows, c: &Gate16Call) -> Result<bool, GpuError> {
        let f = if a.q16.is_some() {
            self.kernels.attn_prefill_paged_gate16q
        } else {
            self.kernels.attn_prefill_paged_gate16
        };
        let landed = match f {
            Some(f) => self.attn_gate16_call(f, a, c)?,
            None => false,
        };
        if !landed && a.q16.is_some() {
            return Err(GpuError::Unsupported(format!(
                "attention gate: slot 1121 declined {} f16-q rows",
                c.rows
            )));
        }
        Ok(landed)
    }

    fn attn_gate16_call(
        &self,
        f: AttnPrefillPagedGate16Fn,
        a: &Gate16Rows,
        c: &Gate16Call,
    ) -> Result<bool, GpuError> {
        let (n_heads, n_kv_heads, head_dim) = c.heads;
        // SAFETY: ABI contract (slots 1118 / 1121); the caller's planes hold
        // the rows at these addresses
        let rc = unsafe {
            f(
                c.q as *const _,
                c.pools.0 as *const _,
                c.pools.1 as *const _,
                c.sinks as *const _,
                a.x16 as *mut _,
                c.positions as *const _,
                c.win_pos as *const _,
                c.slots as *const _,
                c.block_tables as *const _,
                c.blocks_per_slot as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                c.kv_dim as u32,
                c.swa_window as u32,
                c.rows as u32,
                c.scale,
                c.kv_dtype as u32,
                a.gate as *const _,
                self.stream_ptr(),
            )
        };
        if rc == -2 {
            return Ok(false);
        }
        check(rc).map(|_| true)
    }

    /// Slot 1109 over one declined call's rows: `out`'s f32 rows at
    /// `row_off` gated into the armed `x16` rows.
    pub(super) fn attn_gate16_pass(
        &self,
        out: &mut CudaSlice<f32>,
        a: &Gate16Rows,
        (row_off, rows, q_dim): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .mul_sigmoid_bf16
            .ok_or(GpuError::MissingOp("mul_sigmoid_bf16"))?;
        let (op, _g) = out.device_ptr_mut(&self.stream);
        let n = rows * q_dim;
        // SAFETY: ABI contract (slot 1109); the armed planes and `out` hold
        // these rows (q's layout)
        let rc = unsafe {
            f(
                (op + (row_off * q_dim * 4) as u64) as *mut _,
                a.gate as *const _,
                a.x16 as *mut _,
                n as u32,
                0,
                self.stream_ptr(),
            )
        };
        if rc == -2 {
            return Err(GpuError::Unsupported(format!(
                "attention gate: slot 1109 declined {n} values"
            )));
        }
        check(rc)
    }

    /// Slot 1122: the q norm / rope (q only - `n_kv` 0, the fused appends
    /// own K / V) over rows `row_off ..` of bf16 q (the i16 launcher's input,
    /// in the f32-typed plane) into `q16` - the f16 rows `f16(q * qscale)`,
    /// the halves the wide rung's Q stage forms, so the gated store's bits.
    /// `Ok(false)`: nothing launched (the caller keeps the i16 entry).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_q16i(
        &self,
        q: &CudaSlice<f32>,
        qw: &CudaSlice<f32>,
        q16: &mut CudaSlice<half::bf16>,
        positions: &CudaSlice<u32>,
        factors: Option<&CudaSlice<f32>>,
        (n_head, head_dim, eps): (usize, usize, f32),
        params: (f32, f32, f32, f32, f32, f32),
        (row_off, rows, qscale): (usize, usize, f32),
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.qkv_norm_rope_batch_q16i else {
            return Ok(false);
        };
        let (theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale) = params;
        let st = &self.stream;
        let q_dim = n_head * head_dim;
        if q.len() * 2 < (row_off + rows) * q_dim || q16.len() < (row_off + rows) * q_dim {
            return Ok(false);
        }
        let (qp, _g1) = q.device_ptr(st);
        let (qwp, _g2) = qw.device_ptr(st);
        let (q16p, _g3) = q16.device_ptr_mut(st);
        let (pp, _g4) = positions.device_ptr(st);
        let fac = factors.map(|s| s.device_ptr(st));
        let fp = fac.as_ref().map_or(0, |(p, _)| *p);
        let qb = (row_off * q_dim * 2) as u64;
        // SAFETY: ABI contract (slot 1122); q holds bf16 rows in the
        // f32-typed plane, q16 takes f16 rows in its 16-bit storage; no k / v
        // rows (n_kv 0)
        let rc = unsafe {
            f(
                (qp + qb) as *const _,
                core::ptr::null(),
                core::ptr::null(),
                qwp as *const _,
                qwp as *const _,
                (q16p + qb) as *mut _,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                (pp + (row_off * 4) as u64) as *const _,
                fp as *const _,
                n_head as u32,
                0,
                head_dim as u32,
                eps,
                theta_scale,
                freq_scale,
                corr_low,
                corr_high,
                ext_factor,
                mscale,
                rows as u32,
                qscale,
                self.stream_ptr(),
            )
        };
        if rc == -2 {
            return Ok(false);
        }
        check(rc).map(|_| true)
    }
}
