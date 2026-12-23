//! Muse Glimmer's picture tower on the half interface: the q / k / v landing
//! (slot 1097, or slot 1099's GEMM with that landing in its epilogue) and the
//! half attention (slot 620) over a run of equal windows at a row offset.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::f16;

use super::error::check;
use super::{GpuError, GpuExecutor, HalfTensor};

fn oob(what: &str) -> GpuError {
    GpuError::Unsupported(what.into())
}

/// Slot 1103's table: the tower's 2D rope sin / cos for every (position,
/// pair) at one theta step, `[n_pos][hd / 4]` float2.
pub struct Rope2dTable {
    buf: CudaSlice<f32>,
    n_pos: usize,
    head_dim: usize,
    theta_scale: f32,
}

impl GpuExecutor {
    /// Slot 1097 is in the pack.
    pub fn has_rope2d_qkv_h(&self) -> bool {
        self.kernels.rope2d_qkv_h.is_some()
    }

    /// The tower's q / k / v planes (f32 `[n][heads][hd]`, unbiased GEMM
    /// output) as the half attention's operands: bias, the 2D NORM-pair rope
    /// on q and k (`pos_x` / `pos_y` per row), q times `q_mul`, one round.
    #[allow(clippy::too_many_arguments)]
    pub fn rope2d_qkv_h(
        &self,
        (q, k, v): (&CudaSlice<f32>, &CudaSlice<f32>, &CudaSlice<f32>),
        (bq, bk, bv): (&CudaSlice<f32>, &CudaSlice<f32>, &CudaSlice<f32>),
        (pos_x, pos_y): (&CudaSlice<u32>, &CudaSlice<u32>),
        (q16, k16, v16): (
            &mut CudaSlice<f16>,
            &mut CudaSlice<f16>,
            &mut CudaSlice<f16>,
        ),
        n: usize,
        (n_heads, head_dim): (usize, usize),
        theta_scale: f32,
        q_mul: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .rope2d_qkv_h
            .ok_or(GpuError::MissingOp("rope2d_qkv_h"))?;
        let w = n_heads * head_dim;
        if q.len() < n * w
            || k.len() < n * w
            || v.len() < n * w
            || q16.len() < n * w
            || k16.len() < n * w
            || v16.len() < n * w
            || bq.len() < w
            || bk.len() < w
            || bv.len() < w
            || pos_x.len() < n
            || pos_y.len() < n
        {
            return Err(oob("rope2d_qkv_h: buffers under the tower geometry"));
        }
        let st = &self.stream;
        let (qp, _g1) = q.device_ptr(st);
        let (kp, _g2) = k.device_ptr(st);
        let (vp, _g3) = v.device_ptr(st);
        let (bqp, _g4) = bq.device_ptr(st);
        let (bkp, _g5) = bk.device_ptr(st);
        let (bvp, _g6) = bv.device_ptr(st);
        let (xp, _g7) = pos_x.device_ptr(st);
        let (yp, _g8) = pos_y.device_ptr(st);
        let (q16p, _g9) = q16.device_ptr_mut(st);
        let (k16p, _g10) = k16.device_ptr_mut(st);
        let (v16p, _g11) = v16.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1097); bounds checked above
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                bqp as *const _,
                bkp as *const _,
                bvp as *const _,
                xp as *const _,
                yp as *const _,
                q16p as *mut _,
                k16p as *mut _,
                v16p as *mut _,
                n as u32,
                n_heads as u32,
                head_dim as u32,
                theta_scale,
                q_mul,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1099 is in the pack.
    pub fn has_qkv_rope2d(&self) -> bool {
        self.kernels.f16_gemm_qkv_rope2d.is_some()
    }

    /// Slots 1103 + 1104 are in the pack (the rotation read from a table).
    pub fn has_rope2d_table(&self) -> bool {
        self.kernels.rope2d_table.is_some() && self.kernels.f16_gemm_qkv_rope2d_t.is_some()
    }

    /// Slot 1103: the 2D rope's sin / cos for positions `0..n_pos` at
    /// `theta_scale` - the numbers slot 1099 would form per element, built
    /// once a tower pass (every layer's positions are the same).
    pub fn rope2d_table(
        &self,
        n_pos: usize,
        head_dim: usize,
        theta_scale: f32,
    ) -> Result<Rope2dTable, GpuError> {
        let f = self
            .kernels
            .rope2d_table
            .ok_or(GpuError::MissingOp("rope2d_table"))?;
        if n_pos == 0 || head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(oob("rope2d_table: no positions, or hd not a 4-multiple"));
        }
        let mut buf = self.alloc(n_pos * head_dim / 2)?;
        {
            let (tp, _g) = buf.device_ptr_mut(&self.stream);
            // SAFETY: ABI contract (slot 1103); n_pos * hd / 4 float2 allocated
            check(unsafe {
                f(
                    tp as *mut _,
                    n_pos as u32,
                    head_dim as u32,
                    theta_scale,
                    self.stream_ptr(),
                )
            })?;
        }
        Ok(Rope2dTable {
            buf,
            n_pos,
            head_dim,
            theta_scale,
        })
    }

    /// The tower's q | k | v projection as one GEMM (`w` the stacked
    /// `[in_dim, 3 d]` plane, `x16` the LN'd rows as halves) landed straight
    /// into the half attention's operands: biases, the 2D NORM-pair rope on q
    /// and k, q times `q_mul` - slot 1097's bits, without the three f32 planes.
    /// With `tab` (built at this `theta_scale` and head width, covering every
    /// position) the rotation is read from it (slot 1104): the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_rope2d_h(
        &self,
        w: &HalfTensor,
        x16: &CudaSlice<f16>,
        bias: &CudaSlice<f32>,
        (pos_x, pos_y): (&CudaSlice<u32>, &CudaSlice<u32>),
        tab: Option<&Rope2dTable>,
        (q16, k16, v16): (
            &mut CudaSlice<f16>,
            &mut CudaSlice<f16>,
            &mut CudaSlice<f16>,
        ),
        n: usize,
        (n_heads, head_dim): (usize, usize),
        theta_scale: f32,
        q_mul: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .f16_gemm_qkv_rope2d
            .ok_or(GpuError::MissingOp("f16_gemm_qkv_rope2d"))?;
        let d = n_heads * head_dim;
        let in_dim = w.dims[0];
        if w.dims.len() != 2
            || w.dims[1] != 3 * d
            || x16.len() < n * in_dim
            || bias.len() < 3 * d
            || pos_x.len() < n
            || pos_y.len() < n
            || q16.len() < n * d
            || k16.len() < n * d
            || v16.len() < n * d
        {
            return Err(oob("qkv_rope2d_h: buffers under the tower geometry"));
        }
        let st = &self.stream;
        let (wp, _g1) = w.buf.device_ptr(st);
        let (xp, _g2) = x16.device_ptr(st);
        let (bp, _g3) = bias.device_ptr(st);
        let (pxp, _g4) = pos_x.device_ptr(st);
        let (pyp, _g5) = pos_y.device_ptr(st);
        let (qp, _g6) = q16.device_ptr_mut(st);
        let (kp, _g7) = k16.device_ptr_mut(st);
        let (vp, _g8) = v16.device_ptr_mut(st);
        if let Some(t) = tab {
            let f = self
                .kernels
                .f16_gemm_qkv_rope2d_t
                .ok_or(GpuError::MissingOp("f16_gemm_qkv_rope2d_t"))?;
            if t.head_dim != head_dim || t.theta_scale.to_bits() != theta_scale.to_bits() {
                return Err(oob(
                    "qkv_rope2d_h: the rope table is another theta step or head",
                ));
            }
            let (tp, _g9) = t.buf.device_ptr(st);
            // SAFETY: ABI contract (slot 1104); bounds checked above, the
            // kernel clamps a position past the table to its last row
            return check(unsafe {
                f(
                    wp as *const _,
                    xp as *const _,
                    qp as *mut _,
                    kp as *mut _,
                    vp as *mut _,
                    bp as *const _,
                    pxp as *const _,
                    pyp as *const _,
                    tp as *const _,
                    t.n_pos as u32,
                    in_dim as u32,
                    d as u32,
                    head_dim as u32,
                    n as u32,
                    q_mul,
                    self.stream_ptr(),
                )
            });
        }
        // SAFETY: ABI contract (slot 1099); bounds checked above
        check(unsafe {
            f(
                wp as *const _,
                xp as *const _,
                qp as *mut _,
                kp as *mut _,
                vp as *mut _,
                bp as *const _,
                pxp as *const _,
                pyp as *const _,
                in_dim as u32,
                d as u32,
                head_dim as u32,
                n as u32,
                theta_scale,
                q_mul,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 620 over `n_batch` consecutive groups of `n` rows starting at
    /// `row0` of packed `[row][head][dim]` half planes - a run of equal
    /// windows, or one whole picture (`n_batch` 1). `q` arrives pre-scaled.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_attn_h_at(
        &self,
        (q, k, v): (&CudaSlice<f16>, &CudaSlice<f16>, &CudaSlice<f16>),
        out: &mut CudaSlice<f16>,
        row0: usize,
        n: usize,
        n_batch: usize,
        (n_heads, head_dim): (usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .vision_attn_h
            .ok_or(GpuError::MissingOp("vision_attn_h"))?;
        let row = n_heads * head_dim;
        let end = (row0 + n * n_batch) * row;
        if q.len() < end || k.len() < end || v.len() < end || out.len() < end {
            return Err(oob("vision_attn_h_at: buffers under the run's rows"));
        }
        let off = (row0 * row * 2) as u64;
        let st = &self.stream;
        let (qp, _g1) = q.device_ptr(st);
        let (kp, _g2) = k.device_ptr(st);
        let (vp, _g3) = v.device_ptr(st);
        let (op, _g4) = out.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 620) on groups whose planes start at
        // row0; bounds checked above
        check(unsafe {
            f(
                (qp + off) as *const _,
                (kp + off) as *const _,
                (vp + off) as *const _,
                (op + off) as *mut _,
                n as u32,
                n as u32,
                n_heads as u32,
                head_dim as u32,
                n_batch as u32,
                self.stream_ptr(),
            )
        })
    }
}
