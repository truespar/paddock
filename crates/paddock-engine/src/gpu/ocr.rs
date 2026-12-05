//! The MRZ read's op wrappers (PP-OCRv6): slot 1045's NHWC layout ops -
//! pooling, nearest upsampling into a channel slice, 2 x 2 depth-to-space,
//! the whole-plane channel mean - and slot 1046's CTC log-probabilities over a class subset. The convs are
//! the faces lane's (`face.rs`, slots 1043 / 1044 for the column stride).

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use paddock_kernels::abi::PdFaceLayout;

use super::error::check;
use super::face::{FPlane, FPlaneMut, Nhwc, bad, ptr};
use super::{GpuError, GpuExecutor};

/// What slot 1045 does with a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutOp {
    /// a pool of kh x kw at strides (sh, sw) after padding (top, left) -
    /// `zero_pad`: past the plane reads 0 (an F.pad before the pool), else
    /// it is left out (PyTorch's own pool padding)
    MaxPool {
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pad_t: usize,
        pad_l: usize,
        zero_pad: bool,
    },
    /// the average over the whole window
    AvgPool {
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
    },
    /// nearest, the output a whole multiple of the input
    Nearest,
    /// 2 x 2 depth-to-space: output channel c of pixel (2y + dy, 2x + dx)
    /// from channel (dy * 2 + dx) * c + c of input pixel (y, x)
    Shuffle2,
    /// each channel's mean over the whole plane (a 1 x 1 output)
    Mean,
}

impl GpuExecutor {
    /// Whether the pack carries the MRZ read's ops (slots 1043-1047).
    pub fn has_ocr(&self) -> bool {
        let k = &self.kernels;
        k.face_conv_xs.is_some()
            && k.face_dwconv_xs.is_some()
            && k.face_layout.is_some()
            && k.ctc_subset.is_some()
            && k.vision_attn_x_f32.is_some()
    }

    /// Slot 1047: [`Self::vision_attn_x`] on its exact f32 kernel, whatever
    /// the head size (q, k, v, out [batch][rows][heads][dim] f32).
    #[allow(clippy::too_many_arguments)]
    pub fn vision_attn_x_f32(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        (nq, nkv): (usize, usize),
        (n_heads, head_dim): (usize, usize),
        n_batch: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .vision_attn_x_f32
            .ok_or(GpuError::MissingOp("vision_attn_x_f32"))?;
        let w = n_heads * head_dim;
        if q.len() < n_batch * nq * w
            || out.len() < n_batch * nq * w
            || k.len() < n_batch * nkv * w
            || v.len() < n_batch * nkv * w
        {
            return Err(bad("attention planes"));
        }
        let st = &self.stream;
        let (qp, _g1) = q.device_ptr(st);
        let (kp, _g2) = k.device_ptr(st);
        let (vp, _g3) = v.device_ptr(st);
        let (op, _g4) = out.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1047), extents checked above
        check(unsafe {
            f(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                op as *mut _,
                nq as u32,
                nkv as u32,
                n_heads as u32,
                head_dim as u32,
                n_batch as u32,
                scale,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1045: `op` over `c` channels from `input` (its geometry's
    /// `coff`) into `out` (its `coff`), both of the same storage.
    pub fn face_layout(
        &self,
        op: LayoutOp,
        c: usize,
        input: (FPlane<'_>, Nhwc),
        out: (FPlaneMut<'_>, Nhwc),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_layout
            .ok_or(GpuError::MissingOp("face_layout"))?;
        let (ib, ig) = input;
        let (mut ob, og) = out;
        let wide = match (&ib, &ob) {
            (FPlane::F32(_), FPlaneMut::F32(_)) => true,
            (FPlane::F16(_), FPlaneMut::F16(_)) => false,
            _ => return Err(bad("layout planes of two storages")),
        };
        let in_c = if op == LayoutOp::Shuffle2 { 4 * c } else { c };
        let in_len = match &ib {
            FPlane::F16(b) => b.len(),
            FPlane::F32(b) => b.len(),
        };
        let out_len = match &ob {
            FPlaneMut::F16(b) => b.len(),
            FPlaneMut::F32(b) => b.len(),
        };
        if c == 0
            || ig.n != og.n
            || ig.coff + in_c > ig.cstride
            || og.coff + c > og.cstride
            || in_len < ig.elems()
            || out_len < og.elems()
        {
            return Err(bad("layout geometry"));
        }
        let (code, kh, kw, sh, sw, pad_t, pad_l, zero) = match op {
            LayoutOp::MaxPool {
                kh,
                kw,
                sh,
                sw,
                pad_t,
                pad_l,
                zero_pad,
            } => (0, kh, kw, sh, sw, pad_t, pad_l, zero_pad),
            LayoutOp::AvgPool { kh, kw, sh, sw } => (1, kh, kw, sh, sw, 0, 0, false),
            LayoutOp::Nearest => (2, 1, 1, 1, 1, 0, 0, false),
            LayoutOp::Shuffle2 => (3, 1, 1, 1, 1, 0, 0, false),
            LayoutOp::Mean => (4, 1, 1, 1, 1, 0, 0, false),
        };
        let st = &self.stream;
        let (ip, _gi) = ptr(st, ib, ig.base);
        let (op_p, _go) = match &mut ob {
            FPlaneMut::F16(b) => {
                let (p, g) = b.device_ptr_mut(st);
                (p + (og.base * 2) as u64, g)
            }
            FPlaneMut::F32(b) => {
                let (p, g) = b.device_ptr_mut(st);
                (p + (og.base * 4) as u64, g)
            }
        };
        let args = PdFaceLayout {
            input: ip as *const _,
            out: op_p as *mut _,
            n: ig.n as u32,
            c: c as u32,
            ih: ig.h as u32,
            iw: ig.w as u32,
            in_cstride: ig.cstride as u32,
            in_coff: ig.coff as u32,
            oh: og.h as u32,
            ow: og.w as u32,
            out_cstride: og.cstride as u32,
            out_coff: og.coff as u32,
            op: code,
            kh: kh as u32,
            kw: kw as u32,
            sh: sh as u32,
            sw: sw as u32,
            pad_t: pad_t as u32,
            pad_l: pad_l as u32,
            pad_zero: zero as u32,
            f32io: wide as u32,
        };
        // SAFETY: ABI contract (slot 1045); both planes' extents checked above,
        // the kernel checks the op's own shape rules
        check(unsafe { f(&args, self.stream_ptr()) })
    }

    /// Slot 1046: out [frames][k] = logits[t][idx[j]] - log-sum-exp over the
    /// first `classes` of each row (logits f32 [frames][cstride]).
    pub fn ctc_subset(
        &self,
        logits: &CudaSlice<f32>,
        (frames, cstride, classes): (usize, usize, usize),
        idx: &CudaSlice<u32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ctc_subset
            .ok_or(GpuError::MissingOp("ctc_subset"))?;
        let k = idx.len();
        if classes > cstride || logits.len() < frames * cstride || out.len() < frames * k || k == 0
        {
            return Err(bad("ctc planes"));
        }
        let st = &self.stream;
        let (lp, _g1) = logits.device_ptr(st);
        let (ip, _g2) = idx.device_ptr(st);
        let (op, _g3) = out.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1046), extents checked above; the class
        // indices are the caller's (below `classes`, checked at load)
        check(unsafe {
            f(
                lp as *const f32,
                frames as u32,
                cstride as u32,
                classes as u32,
                ip as *const u32,
                k as u32,
                op as *mut f32,
                self.stream_ptr(),
            )
        })
    }
}
