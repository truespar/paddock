//! The faces lane's op wrappers - pack slots 1024-1032: the letterbox resize,
//! the similarity fit and the aligned-crop warp (OpenCV's own arithmetic),
//! the NHWC f16 implicit-GEMM conv with its fused epilogue, depthwise convs,
//! u8 stems, RetinaFace's anchor decode, sort + NMS, unit vectors.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, SyncOnDrop};
use half::f16;
use paddock_kernels::abi::PdFaceConv;
pub use paddock_kernels::abi::PdFaceStem;

use super::error::check;
use super::{GpuError, GpuExecutor};

/// An NHWC plane's geometry: `n` images of `h` x `w` pixels, `cstride`
/// values a pixel, the op's channels starting at `coff`, the plane itself
/// `base` elements into its buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nhwc {
    pub n: usize,
    pub h: usize,
    pub w: usize,
    pub cstride: usize,
    pub coff: usize,
    pub base: usize,
}

impl Nhwc {
    /// A plane that is all one op's channels.
    pub fn dense(n: usize, h: usize, w: usize, c: usize) -> Self {
        Self {
            n,
            h,
            w,
            cstride: c,
            coff: 0,
            base: 0,
        }
    }

    /// The same plane `base` elements into its buffer.
    pub fn offset(self, base: usize) -> Self {
        Self { base, ..self }
    }

    /// The same plane, the op's window `c` channels wide from `coff`.
    pub fn at(self, coff: usize) -> Self {
        Self { coff, ..self }
    }

    /// Where the plane ends in its buffer (elements).
    pub fn elems(&self) -> usize {
        self.base + self.n * self.h * self.w * self.cstride
    }
}

/// The activation a conv's epilogue applies (before and after its residual).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FaceAct {
    None,
    Relu,
    Relu6,
    Leaky(f32),
    /// per-channel slopes from the op's `alpha`
    Prelu,
    /// the exact (erf) GELU
    Gelu,
    /// torch's Hardswish, x * relu6(x + 3) / 6
    Hardswish,
    /// torch's Hardsigmoid, relu6(x + 3) / 6
    Hardsigmoid,
    Sigmoid,
    /// x * sigmoid(x) (slots 1043 / 1044: PP-OCRv6's recognizer)
    Silu,
}

impl FaceAct {
    fn code(self) -> (u32, f32) {
        match self {
            FaceAct::None => (0, 0.0),
            FaceAct::Relu => (1, 0.0),
            FaceAct::Relu6 => (2, 0.0),
            FaceAct::Leaky(s) => (3, s),
            FaceAct::Prelu => (4, 0.0),
            FaceAct::Gelu => (5, 0.0),
            FaceAct::Hardswish => (6, 0.0),
            FaceAct::Hardsigmoid => (7, 0.0),
            FaceAct::Sigmoid => (8, 0.0),
            FaceAct::Silu => (9, 0.0),
        }
    }
}

/// A conv's geometry per axis, over the op's square `k` / `stride` / `pad`
/// when set: kernel rows x columns, row and column strides, the padding on
/// each side (the kernels zero-fill any read past the plane, so the bottom /
/// right padding only sizes the output). Anything but square and equal
/// strides runs on slots 1043 / 1044.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvGeom {
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub pad_t: usize,
    pub pad_l: usize,
    pub pad_b: usize,
    pub pad_r: usize,
}

impl ConvGeom {
    /// PyTorch's `padding=(kh // 2, kw // 2)` at strides (sh, sw).
    pub fn centered(kh: usize, kw: usize, sh: usize, sw: usize) -> Self {
        Self {
            kh,
            kw,
            sh,
            sw,
            pad_t: kh / 2,
            pad_l: kw / 2,
            pad_b: kh / 2,
            pad_r: kw / 2,
        }
    }
}

/// Where a conv's residual reads its pixel from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceRes {
    /// (oy * s, ox * s): the same size at 1, a MaxPool(1, s) shortcut at s
    Strided(usize),
    /// (oy * rh / oh, ox * rw / ow): a nearest upsample of a coarser plane
    Nearest,
}

/// A plane reference of either storage class.
#[derive(Clone, Copy)]
pub enum FPlane<'a> {
    F16(&'a CudaSlice<f16>),
    F32(&'a CudaSlice<f32>),
}

/// A writable plane of either storage class.
pub enum FPlaneMut<'a> {
    F16(&'a mut CudaSlice<f16>),
    F32(&'a mut CudaSlice<f32>),
}

impl FPlane<'_> {
    fn len(&self) -> usize {
        match self {
            FPlane::F16(b) => b.len(),
            FPlane::F32(b) => b.len(),
        }
    }
    fn is_f32(&self) -> bool {
        matches!(self, FPlane::F32(_))
    }
}

impl FPlaneMut<'_> {
    fn len(&self) -> usize {
        match self {
            FPlaneMut::F16(b) => b.len(),
            FPlaneMut::F32(b) => b.len(),
        }
    }
    fn is_f32(&self) -> bool {
        matches!(self, FPlaneMut::F32(_))
    }
}

/// A conv's arithmetic class: f16 planes and weights on the f16 MMA, or f32
/// planes and weights on TF32 / 3xTF32 (the F32 class: f32-grade products).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceClass {
    F16,
    Tf32,
    F32,
}

impl FaceClass {
    fn code(self) -> u32 {
        match self {
            FaceClass::F16 => 0,
            FaceClass::Tf32 => 1,
            FaceClass::F32 => 2,
        }
    }
    /// Whether the class's planes are f32.
    pub fn wide(self) -> bool {
        self != FaceClass::F16
    }
}

/// A conv's input plane.
pub enum FaceIn<'a> {
    Plane(FPlane<'a>, Nhwc),
    /// u8 pixels [n][h][w][3], `pitch` bytes a row (stems only)
    U8 {
        data: &'a CudaSlice<u8>,
        n: usize,
        h: usize,
        w: usize,
        pitch: usize,
    },
}

/// One conv: the input, the weights (`k` x `k`, square in every network
/// here: [cout][k][k][cin] in the class's storage for the implicit GEMM, f32
/// [c][k * k] depthwise, f32 [cout][k][k][3] stems), the epilogue, the
/// output(s). Every plane is in the class's storage, except that an f16
/// class conv may land its main output in f32.
pub struct FaceConvOp<'a> {
    pub class: FaceClass,
    pub input: FaceIn<'a>,
    pub cin: usize,
    pub w: FPlane<'a>,
    pub cout: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    /// the bottom / right padding when it differs from the top / left
    /// (TF's "same" at stride 2 pads only the far edges); the kernels
    /// zero-fill any read past the plane, so this only sizes the output
    pub pad_end: Option<usize>,
    /// per-axis geometry over `k` / `stride` / `pad` / `pad_end` (see
    /// [`ConvGeom`])
    pub geom: Option<ConvGeom>,
    pub scale: Option<&'a CudaSlice<f32>>,
    pub bias: Option<&'a CudaSlice<f32>>,
    pub alpha: Option<&'a CudaSlice<f32>>,
    pub act1: FaceAct,
    pub act2: FaceAct,
    pub res: Option<(FPlane<'a>, Nhwc, FaceRes)>,
    pub out: (FPlaneMut<'a>, Nhwc),
    /// columns from the first value on land in this second plane
    pub split: Option<(usize, FPlaneMut<'a>, Nhwc)>,
    /// a second output, scale[c] * v + bias[c] (the next block's BatchNorm),
    /// into a dense plane `cout` wide
    pub out2: Option<(FPlaneMut<'a>, &'a CudaSlice<f32>, &'a CudaSlice<f32>)>,
}

impl<'a> FaceConvOp<'a> {
    /// A plain conv: no epilogue beyond `bias` and `act1`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        class: FaceClass,
        input: FaceIn<'a>,
        cin: usize,
        w: FPlane<'a>,
        cout: usize,
        k: usize,
        stride: usize,
        bias: Option<&'a CudaSlice<f32>>,
        act1: FaceAct,
        out: (FPlaneMut<'a>, Nhwc),
    ) -> Self {
        Self {
            class,
            input,
            cin,
            w,
            cout,
            k,
            stride,
            pad: k / 2,
            pad_end: None,
            geom: None,
            scale: None,
            bias,
            alpha: None,
            act1,
            act2: FaceAct::None,
            res: None,
            out,
            split: None,
            out2: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConvKind {
    Gemm,
    Depthwise,
    Stem,
}

pub(super) fn bad(what: &str) -> GpuError {
    GpuError::Unsupported(format!("face op: {what}"))
}

pub(super) fn ptr<'a>(
    st: &'a cudarc::driver::CudaStream,
    p: FPlane<'a>,
    base: usize,
) -> (u64, SyncOnDrop<'a>) {
    match p {
        FPlane::F16(b) => {
            let (q, g) = b.device_ptr(st);
            (q + (base * 2) as u64, g)
        }
        FPlane::F32(b) => {
            let (q, g) = b.device_ptr(st);
            (q + (base * 4) as u64, g)
        }
    }
}

impl GpuExecutor {
    /// Whether the pack carries the faces lane (slots 1024-1033).
    pub fn has_faces(&self) -> bool {
        let k = &self.kernels;
        k.face_resize.is_some()
            && k.face_warp.is_some()
            && k.face_similarity.is_some()
            && k.face_conv.is_some()
            && k.face_dwconv.is_some()
            && k.face_stem.is_some()
            && k.face_retina_decode.is_some()
            && k.face_nms.is_some()
            && k.face_l2norm.is_some()
            && k.face_quality.is_some()
    }

    /// Whether the pack carries FaceAttribNet's ops: the placed letterbox
    /// (slot 1037) and the grouped conv (slot 1038).
    pub fn has_face_attributes(&self) -> bool {
        self.kernels.face_resize_at.is_some() && self.kernels.face_conv_groups.is_some()
    }

    /// A device copy of `src` into `dst` (same storage, `dst` at least as long).
    pub fn face_copy(&self, src: FPlane<'_>, dst: FPlaneMut<'_>) -> Result<(), GpuError> {
        let drv = |e: cudarc::driver::DriverError| GpuError::Driver(e.to_string());
        match (src, dst) {
            (FPlane::F16(s), FPlaneMut::F16(d)) if d.len() >= s.len() => {
                let mut v = d.slice_mut(0..s.len());
                self.stream.memcpy_dtod(s, &mut v).map_err(drv)
            }
            (FPlane::F32(s), FPlaneMut::F32(d)) if d.len() >= s.len() => {
                let mut v = d.slice_mut(0..s.len());
                self.stream.memcpy_dtod(s, &mut v).map_err(drv)
            }
            _ => Err(bad("copy planes")),
        }
    }

    /// Slot 1027: the implicit-GEMM conv.
    pub fn face_conv(&self, op: FaceConvOp<'_>) -> Result<(), GpuError> {
        self.face_conv_run(op, ConvKind::Gemm, None, 1)
    }

    /// Slot 1038: a grouped conv in one launch - `op.cin` / `op.cout` are
    /// one group's, the input window `groups * cin` channels from its
    /// `coff`, the weights [groups * cout][k][k][cin], the output and the
    /// per-channel vectors `groups * cout` wide. No split output.
    pub fn face_conv_groups(&self, op: FaceConvOp<'_>, groups: usize) -> Result<(), GpuError> {
        if groups == 0 || (groups > 1 && op.split.is_some()) {
            return Err(bad("groups"));
        }
        self.face_conv_run(op, ConvKind::Gemm, None, groups)
    }

    /// Slot 1028: depthwise k x k (f32 weights [c][k * k], cin = cout).
    pub fn face_dwconv(&self, op: FaceConvOp<'_>) -> Result<(), GpuError> {
        self.face_conv_run(op, ConvKind::Depthwise, None, 1)
    }

    /// Slot 1029: a stem off u8 pixels (f32 weights [cout][k][k][3]).
    pub fn face_stem(&self, op: FaceConvOp<'_>, stem: &PdFaceStem) -> Result<(), GpuError> {
        self.face_conv_run(op, ConvKind::Stem, Some(stem), 1)
    }

    fn face_conv_run(
        &self,
        op: FaceConvOp<'_>,
        kind: ConvKind,
        stem: Option<&PdFaceStem>,
        groups: usize,
    ) -> Result<(), GpuError> {
        let wide = op.class.wide();
        let (n, ih, iw) = match &op.input {
            FaceIn::Plane(_, g) => (g.n, g.h, g.w),
            FaceIn::U8 { n, h, w, .. } => (*n, *h, *w),
        };
        let og = op.out.1;
        let pe = op.pad_end.unwrap_or(op.pad);
        let g = op.geom.unwrap_or(ConvGeom {
            kh: op.k,
            kw: op.k,
            sh: op.stride,
            sw: op.stride,
            pad_t: op.pad,
            pad_l: op.pad,
            pad_b: pe,
            pad_r: pe,
        });
        if g.kh == 0
            || g.kw == 0
            || g.sh == 0
            || g.sw == 0
            || ih + g.pad_t + g.pad_b < g.kh
            || iw + g.pad_l + g.pad_r < g.kw
        {
            return Err(bad("kernel geometry"));
        }
        let oh = (ih + g.pad_t + g.pad_b - g.kh) / g.sh + 1;
        let ow = (iw + g.pad_l + g.pad_r - g.kw) / g.sw + 1;
        // the column stride and SiLU are slots 1043 / 1044's
        let xs = g.sw != g.sh || op.act1 == FaceAct::Silu || op.act2 == FaceAct::Silu;
        if og.n != n || og.h != oh || og.w != ow {
            return Err(bad("output shape"));
        }
        let split_at = op.split.as_ref().map_or(op.cout, |s| s.0);
        // every group's channels, a grouped conv's whole width
        let (cin_all, cout_all) = (op.cin * groups, op.cout * groups);
        if split_at > op.cout || og.coff + split_at * groups > og.cstride {
            return Err(bad("output channels"));
        }
        if op.out.0.len() < og.elems() || (wide && !op.out.0.is_f32()) {
            return Err(bad("output plane"));
        }
        match (&op.input, kind) {
            (FaceIn::Plane(b, g), ConvKind::Gemm | ConvKind::Depthwise) => {
                if b.len() < g.elems() || g.coff + cin_all > g.cstride || b.is_f32() != wide {
                    return Err(bad("input plane"));
                }
            }
            (
                FaceIn::U8 {
                    data,
                    n,
                    h,
                    pitch,
                    w,
                },
                ConvKind::Stem,
            ) => {
                if op.cin != 3 || *pitch < w * 3 || data.len() < n * h * pitch {
                    return Err(bad("stem input"));
                }
            }
            _ => return Err(bad("input kind")),
        }
        let w_need = match kind {
            ConvKind::Gemm => cout_all * g.kh * g.kw * op.cin,
            ConvKind::Depthwise => op.cin * g.kh * g.kw,
            ConvKind::Stem => op.cout * g.kh * g.kw * 3,
        };
        if kind == ConvKind::Stem && xs {
            return Err(bad("a stem steps both axes alike"));
        }
        // a depthwise residual is slot 1044's same-size add
        if kind == ConvKind::Depthwise
            && let Some((_, rg, m)) = &op.res
            && (*m != FaceRes::Strided(1) || rg.h != oh || rg.w != ow)
        {
            return Err(bad("depthwise residual"));
        }
        let w_f32 = kind != ConvKind::Gemm || wide;
        if op.w.len() < w_need || op.w.is_f32() != w_f32 {
            return Err(bad("weights"));
        }
        for v in [op.scale, op.bias, op.alpha].into_iter().flatten() {
            if v.len() < cout_all {
                return Err(bad("per-channel vector"));
            }
        }
        if op.alpha.is_none() && (op.act1 == FaceAct::Prelu || op.act2 == FaceAct::Prelu) {
            return Err(bad("PReLU without slopes"));
        }
        if let Some((b, g, _)) = &op.res
            && (b.len() < g.elems() || g.n != n || g.coff != 0 || b.is_f32() != wide)
        {
            return Err(bad("residual plane"));
        }
        if let Some((_, b, g)) = &op.split
            && (b.len() < g.elems() || g.n != n || g.h != oh || g.w != ow || b.is_f32() != wide)
        {
            return Err(bad("split plane"));
        }
        if let Some((b, s, t)) = &op.out2
            && (b.len() < n * oh * ow * cout_all
                || s.len() < cout_all
                || t.len() < cout_all
                || b.is_f32() != wide)
        {
            return Err(bad("second output"));
        }

        let st = &self.stream;
        let (in_p, _gi) = match &op.input {
            FaceIn::Plane(b, g) => {
                let (p, gd) = ptr(st, *b, g.base);
                (p, Some(gd))
            }
            FaceIn::U8 { data, .. } => {
                let (p, gd) = data.device_ptr(st);
                (p, Some(gd))
            }
        };
        let (w_p, _gw) = ptr(st, op.w, 0);
        let sc = op.scale.map(|b| b.device_ptr(st));
        let bi = op.bias.map(|b| b.device_ptr(st));
        let al = op.alpha.map(|b| b.device_ptr(st));
        let rs = op
            .res
            .as_ref()
            .map(|(b, g, m)| (ptr(st, *b, g.base), *g, *m));
        let out_f32 = op.out.0.is_f32();
        let mut out = op.out;
        let (out_p, _go) = match &mut out.0 {
            FPlaneMut::F16(b) => {
                let (p, gd) = b.device_ptr_mut(st);
                (p + (og.base * 2) as u64, gd)
            }
            FPlaneMut::F32(b) => {
                let (p, gd) = b.device_ptr_mut(st);
                (p + (og.base * 4) as u64, gd)
            }
        };
        let mut split = op.split;
        let sp = split.as_mut().map(|(c, b, g)| {
            let (p, gd) = match b {
                FPlaneMut::F16(b) => {
                    let (p, gd) = b.device_ptr_mut(st);
                    (p + (g.base * 2) as u64, gd)
                }
                FPlaneMut::F32(b) => {
                    let (p, gd) = b.device_ptr_mut(st);
                    (p + (g.base * 4) as u64, gd)
                }
            };
            (*c, (p, gd), *g)
        });
        let mut out2 = op.out2;
        let o2 = out2.as_mut().map(|(b, s, t)| {
            let pb = match b {
                FPlaneMut::F16(b) => {
                    let (p, gd) = b.device_ptr_mut(st);
                    (p, gd)
                }
                FPlaneMut::F32(b) => {
                    let (p, gd) = b.device_ptr_mut(st);
                    (p, gd)
                }
            };
            (pb, s.device_ptr(st), t.device_ptr(st))
        });

        let (a1, slope) = op.act1.code();
        let (a2, slope2) = op.act2.code();
        let slope = if a1 == 3 { slope } else { slope2 };
        let (in_cstride, in_coff) = match &op.input {
            FaceIn::Plane(_, g) => (g.cstride, g.coff),
            FaceIn::U8 { pitch, .. } => (*pitch, 0),
        };
        let null = core::ptr::null::<f32>();
        let args = PdFaceConv {
            input: in_p as *const _,
            w: w_p as *const _,
            scale: sc.as_ref().map_or(null, |(p, _)| *p as *const f32),
            bias: bi.as_ref().map_or(null, |(p, _)| *p as *const f32),
            alpha: al.as_ref().map_or(null, |(p, _)| *p as *const f32),
            res: rs
                .as_ref()
                .map_or(core::ptr::null(), |((p, _), _, _)| *p as *const _),
            out: out_p as *mut _,
            out_b: sp
                .as_ref()
                .map_or(core::ptr::null_mut(), |(_, (p, _), _)| *p as *mut _),
            out2: o2
                .as_ref()
                .map_or(core::ptr::null_mut(), |((p, _), _, _)| *p as *mut _),
            out2_scale: o2.as_ref().map_or(null, |(_, (p, _), _)| *p as *const f32),
            out2_bias: o2.as_ref().map_or(null, |(_, _, (p, _))| *p as *const f32),
            n: n as u32,
            ih: ih as u32,
            iw: iw as u32,
            cin: op.cin as u32,
            in_cstride: in_cstride as u32,
            in_coff: in_coff as u32,
            oh: oh as u32,
            ow: ow as u32,
            cout: op.cout as u32,
            kh: g.kh as u32,
            kw: g.kw as u32,
            stride: g.sh as u32,
            pad_t: g.pad_t as u32,
            pad_l: g.pad_l as u32,
            out_cstride: og.cstride as u32,
            out_coff: og.coff as u32,
            out_f32: out_f32 as u32,
            outb_cstride: sp.as_ref().map_or(0, |(_, _, g)| g.cstride as u32),
            outb_coff: sp.as_ref().map_or(0, |(_, _, g)| g.coff as u32),
            split: split_at as u32,
            out2_cstride: cout_all as u32,
            act1: a1,
            act2: a2,
            slope,
            res_mode: rs.as_ref().map_or(0, |(_, _, m)| match m {
                FaceRes::Strided(_) => 1,
                FaceRes::Nearest => 2,
            }),
            rh: rs.as_ref().map_or(0, |(_, g, _)| g.h as u32),
            rw: rs.as_ref().map_or(0, |(_, g, _)| g.w as u32),
            r_cstride: rs.as_ref().map_or(0, |(_, g, _)| g.cstride as u32),
            r_stride: rs.as_ref().map_or(1, |(_, _, m)| match m {
                FaceRes::Strided(s) => *s as u32,
                FaceRes::Nearest => 1,
            }),
            f32io: op.class.code(),
        };
        let k = &self.kernels;
        // a depthwise residual or f16 class -> f32 landing is slot 1044's
        let dw_x = kind == ConvKind::Depthwise && (op.res.is_some() || (out_f32 && !wide));
        // SAFETY: ABI contract (slots 1027-1029, 1043, 1044); every plane's
        // extent and storage class was checked above and the guards outlive
        // the call
        check(unsafe {
            match kind {
                ConvKind::Gemm if xs => {
                    k.face_conv_xs.ok_or(GpuError::MissingOp("face_conv_xs"))?(
                        &args,
                        groups as u32,
                        g.sw as u32,
                        self.stream_ptr(),
                    )
                }
                ConvKind::Depthwise if xs || dw_x => k
                    .face_dwconv_xs
                    .ok_or(GpuError::MissingOp("face_dwconv_xs"))?(
                    &args,
                    g.sw as u32,
                    self.stream_ptr(),
                ),
                ConvKind::Gemm if groups > 1 => k
                    .face_conv_groups
                    .ok_or(GpuError::MissingOp("face_conv_groups"))?(
                    &args,
                    groups as u32,
                    self.stream_ptr(),
                ),
                ConvKind::Gemm => {
                    k.face_conv.ok_or(GpuError::MissingOp("face_conv"))?(&args, self.stream_ptr())
                }
                ConvKind::Depthwise => k.face_dwconv.ok_or(GpuError::MissingOp("face_dwconv"))?(
                    &args,
                    self.stream_ptr(),
                ),
                ConvKind::Stem => k.face_stem.ok_or(GpuError::MissingOp("face_stem"))?(
                    &args,
                    stem.expect("a stem's normalization"),
                    self.stream_ptr(),
                ),
            }
        })
    }

    /// Slot 1024: `n` images [sh][sw][3] (`spitch` bytes a row) resized onto
    /// the top-left dw x dh of zeroed cw x ch canvases, OpenCV INTER_LINEAR,
    /// the first into canvas `first` of `dst`.
    #[allow(clippy::too_many_arguments)]
    pub fn face_resize(
        &self,
        src: &CudaSlice<u8>,
        (sw, sh, spitch, src_bgr): (usize, usize, usize, bool),
        dst: &mut CudaSlice<u8>,
        (dw, dh, cw, ch, dst_bgr): (usize, usize, usize, usize, bool),
        (first, n): (usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_resize
            .ok_or(GpuError::MissingOp("face_resize"))?;
        let per = cw * ch * 3;
        if src.len() < n * sh * spitch || dst.len() < (first + n) * per || dw > cw || dh > ch {
            return Err(bad("resize planes"));
        }
        let (sp, _g1) = src.device_ptr(&self.stream);
        let (dp, _g2) = dst.device_ptr_mut(&self.stream);
        let dp = dp + (first * per) as u64;
        // SAFETY: ABI contract (slot 1024), extents checked above
        check(unsafe {
            f(
                sp as *const _,
                sw as u32,
                sh as u32,
                spitch as u32,
                src_bgr as u32,
                dp as *mut _,
                dw as u32,
                dh as u32,
                cw as u32,
                ch as u32,
                dst_bgr as u32,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1025: `n` aligned crops (ow x oh) cut from the image plane by the
    /// forward matrices `m` f64 [n][6], face f from image `img_of[f]`.
    #[allow(clippy::too_many_arguments)]
    pub fn face_warp(
        &self,
        src: &CudaSlice<u8>,
        (sw, sh, spitch, src_bgr): (usize, usize, usize, bool),
        images: usize,
        m: &CudaSlice<f64>,
        img_of: &CudaSlice<u32>,
        n: usize,
        dst: &mut CudaSlice<u8>,
        (ow, oh, dst_bgr): (usize, usize, bool),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_warp
            .ok_or(GpuError::MissingOp("face_warp"))?;
        if src.len() < images * sh * spitch
            || m.len() < n * 6
            || img_of.len() < n
            || dst.len() < n * ow * oh * 3
        {
            return Err(bad("warp planes"));
        }
        let (sp, _g1) = src.device_ptr(&self.stream);
        let (mp, _g2) = m.device_ptr(&self.stream);
        let (ip, _g3) = img_of.device_ptr(&self.stream);
        let (dp, _g4) = dst.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1025), extents checked above (img_of
        // entries are the caller's face -> image map, each < images)
        check(unsafe {
            f(
                sp as *const _,
                sw as u32,
                sh as u32,
                spitch as u32,
                src_bgr as u32,
                mp as *const _,
                ip as *const _,
                n as u32,
                dp as *mut _,
                ow as u32,
                oh as u32,
                dst_bgr as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1026: similarity fits from each face's 5 landmarks (`lm`, a face
    /// every `lm_stride` floats) to `tpl` [5][2], into `m` f64 [n][6].
    pub fn face_similarity(
        &self,
        (lm, lm_stride): (&CudaSlice<f32>, usize),
        tpl: &CudaSlice<f32>,
        m: &mut CudaSlice<f64>,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_similarity
            .ok_or(GpuError::MissingOp("face_similarity"))?;
        if n > 0 && (lm.len() < (n - 1) * lm_stride + 10 || tpl.len() < 10 || m.len() < n * 6) {
            return Err(bad("similarity planes"));
        }
        let (lp, _g1) = lm.device_ptr(&self.stream);
        let (tp, _g2) = tpl.device_ptr(&self.stream);
        let (mp, _g3) = m.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1026), extents checked above
        check(unsafe {
            f(
                lp as *const _,
                lm_stride as u32,
                tp as *const _,
                mp as *mut _,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1030: RetinaFace's anchor decode over `n` images' level-major
    /// heads (`priors` anchors a cw x ch canvas) into candidates
    /// cand [n][cap][16] above `conf`, counted in `count`.
    #[allow(clippy::too_many_arguments)]
    pub fn face_retina_decode(
        &self,
        head: &CudaSlice<f32>,
        priors: usize,
        (cw, ch): (usize, usize),
        factor: &CudaSlice<f64>,
        conf: f32,
        (cand, cap): (&mut CudaSlice<f32>, usize),
        count: &mut CudaSlice<u32>,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_retina_decode
            .ok_or(GpuError::MissingOp("face_retina_decode"))?;
        if head.len() < n * priors / 2 * 32
            || factor.len() < n
            || cand.len() < n * cap * 16
            || count.len() < n
        {
            return Err(bad("decode planes"));
        }
        let (hp, _g1) = head.device_ptr(&self.stream);
        let (fp, _g2) = factor.device_ptr(&self.stream);
        let (cp, _g3) = cand.device_ptr_mut(&self.stream);
        let (np, _g4) = count.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1030), extents checked above
        check(unsafe {
            f(
                hp as *const _,
                priors as u32,
                cw as u32,
                ch as u32,
                fp as *const _,
                conf,
                cp as *mut _,
                cap as u32,
                np as *mut _,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1031: per image, the candidates sorted by score, the first
    /// `pre_k` suppressed at IoU > `iou`, the first `post_k` survivors into
    /// faces [n][post_k][15], their number in `nfaces`.
    #[allow(clippy::too_many_arguments)]
    pub fn face_nms(
        &self,
        (cand, cap, count): (&CudaSlice<f32>, usize, &CudaSlice<u32>),
        (keys, kcap, dead): (&mut CudaSlice<u64>, usize, &mut CudaSlice<u8>),
        (pre_k, post_k, iou): (usize, usize, f32),
        faces: &mut CudaSlice<f32>,
        nfaces: &mut CudaSlice<u32>,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_nms
            .ok_or(GpuError::MissingOp("face_nms"))?;
        if cand.len() < n * cap * 16
            || count.len() < n
            || keys.len() < n * kcap
            || dead.len() < n * cap
            || faces.len() < n * post_k * 15
            || nfaces.len() < n
        {
            return Err(bad("nms planes"));
        }
        let (cp, _g1) = cand.device_ptr(&self.stream);
        let (np, _g2) = count.device_ptr(&self.stream);
        let (kp, _g3) = keys.device_ptr_mut(&self.stream);
        let (fp, _g4) = faces.device_ptr_mut(&self.stream);
        let (op, _g5) = nfaces.device_ptr_mut(&self.stream);
        let (dp, _g6) = dead.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1031), extents checked above
        check(unsafe {
            f(
                cp as *const _,
                cap as u32,
                np as *const _,
                kp as *mut _,
                kcap as u32,
                pre_k as u32,
                post_k as u32,
                iou,
                fp as *mut _,
                op as *mut _,
                dp as *mut _,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1033: each face's box-crop statistics (boxes x1 y1 x2 y2 a face
    /// every `box_stride` floats) of the picture [sh][sw][3]: `out` i64
    /// [n][4] = pixels, sum gray, sum Laplacian, sum Laplacian^2.
    #[allow(clippy::too_many_arguments)]
    pub fn face_quality(
        &self,
        src: &CudaSlice<u8>,
        (sw, sh, spitch, src_bgr): (usize, usize, usize, bool),
        (boxes, box_stride): (&CudaSlice<f32>, usize),
        out: &mut CudaSlice<i64>,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_quality
            .ok_or(GpuError::MissingOp("face_quality"))?;
        if src.len() < sh * spitch
            || (n > 0 && boxes.len() < (n - 1) * box_stride + 4)
            || out.len() < n * 4
        {
            return Err(bad("quality planes"));
        }
        let (sp, _g1) = src.device_ptr(&self.stream);
        let (bp, _g2) = boxes.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1033), extents checked above
        check(unsafe {
            f(
                sp as *const _,
                sw as u32,
                sh as u32,
                spitch as u32,
                src_bgr as u32,
                bp as *const _,
                box_stride as u32,
                op as *mut _,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1032: the first `rows` rows of `x` [rows][dim] to unit length.
    pub fn face_l2norm(
        &self,
        x: &mut CudaSlice<f32>,
        rows: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_l2norm
            .ok_or(GpuError::MissingOp("face_l2norm"))?;
        if x.len() < rows * dim {
            return Err(bad("l2norm plane"));
        }
        let (xp, _g) = x.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1032), extent checked above
        check(unsafe { f(xp as *mut _, rows as u32, dim as u32, self.stream_ptr()) })
    }

    /// Whether the pack carries the liveness networks' extra op (slot 1035).
    pub fn has_face_se(&self) -> bool {
        self.kernels.face_se_gate.is_some()
    }

    /// Slot 1035: out = x * sigmoid(g) + res over dense NHWC planes of
    /// [n][hw][c], the gate f32 [n][c]. All three planes share a storage.
    #[allow(clippy::too_many_arguments)]
    pub fn face_se_gate(
        &self,
        x: FPlane<'_>,
        g: &CudaSlice<f32>,
        res: FPlane<'_>,
        out: FPlaneMut<'_>,
        (n, hw, c): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_se_gate
            .ok_or(GpuError::MissingOp("face_se_gate"))?;
        let elems = n * hw * c;
        let wide = matches!(x, FPlane::F32(_));
        let len = |p: &FPlane<'_>| match p {
            FPlane::F16(b) => (b.len(), false),
            FPlane::F32(b) => (b.len(), true),
        };
        let (ol, ow) = match &out {
            FPlaneMut::F16(b) => (b.len(), false),
            FPlaneMut::F32(b) => (b.len(), true),
        };
        let ((xl, xw), (rl, rw)) = (len(&x), len(&res));
        if xl < elems
            || rl < elems
            || ol < elems
            || g.len() < n * c
            || xw != wide
            || rw != wide
            || ow != wide
        {
            return Err(bad("se gate planes"));
        }
        let (xp, _g1) = ptr(&self.stream, x, 0);
        let (rp, _g2) = ptr(&self.stream, res, 0);
        let (gp, _g3) = g.device_ptr(&self.stream);
        let (op, _g4) = match out {
            FPlaneMut::F16(b) => b.device_ptr_mut(&self.stream),
            FPlaneMut::F32(b) => b.device_ptr_mut(&self.stream),
        };
        // SAFETY: ABI contract (slot 1035), extents checked above
        check(unsafe {
            f(
                xp as *const _,
                gp as *const _,
                rp as *const _,
                op as *mut _,
                n as u32,
                hw as u32,
                c as u32,
                wide as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the pack carries the segmentation ops (slots 1041, 1042).
    pub fn has_face_segmentation(&self) -> bool {
        self.kernels.face_upsample.is_some() && self.kernels.face_seg_argmax.is_some()
    }

    /// Slot 1041: `x` [n][ih][iw][c] resampled into `out` [n][oh][ow][c] at
    /// torch's interpolate arithmetic - mode 0 nearest, 1 bilinear
    /// align_corners, 2 bilinear half-pixel - then x sigmoid(`gate`[n][c])
    /// and + `add`[n][c] when given. Both planes share a storage.
    pub fn face_upsample(
        &self,
        x: FPlane<'_>,
        out: FPlaneMut<'_>,
        (n, ih, iw, oh, ow, c): (usize, usize, usize, usize, usize, usize),
        gate: Option<&CudaSlice<f32>>,
        add: Option<&CudaSlice<f32>>,
        mode: u32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_upsample
            .ok_or(GpuError::MissingOp("face_upsample"))?;
        let (xl, wide) = match &x {
            FPlane::F16(b) => (b.len(), false),
            FPlane::F32(b) => (b.len(), true),
        };
        let (ol, ow_) = match &out {
            FPlaneMut::F16(b) => (b.len(), false),
            FPlaneMut::F32(b) => (b.len(), true),
        };
        if xl < n * ih * iw * c
            || ol < n * oh * ow * c
            || ow_ != wide
            || gate.is_some_and(|g| g.len() < n * c)
            || add.is_some_and(|a| a.len() < n * c)
        {
            return Err(bad("upsample planes"));
        }
        let (xp, _g1) = ptr(&self.stream, x, 0);
        let gp = gate.map(|g| g.device_ptr(&self.stream));
        let ap = add.map(|a| a.device_ptr(&self.stream));
        let (op, _g2) = match out {
            FPlaneMut::F16(b) => b.device_ptr_mut(&self.stream),
            FPlaneMut::F32(b) => b.device_ptr_mut(&self.stream),
        };
        let null = core::ptr::null::<core::ffi::c_void>();
        // SAFETY: ABI contract (slot 1041), extents checked above
        check(unsafe {
            f(
                xp as *const _,
                op as *mut _,
                n as u32,
                ih as u32,
                iw as u32,
                oh as u32,
                ow as u32,
                c as u32,
                gp.as_ref().map_or(null, |(p, _)| *p as *const _),
                ap.as_ref().map_or(null, |(p, _)| *p as *const _),
                mode,
                wide as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1042: logits f32 [n][ih][iw][cstride] resampled to oh x ow
    /// (slot 1041's modes) and argmaxed over the first `classes` channels
    /// into the u8 class mask `out` [n][oh][ow].
    #[allow(clippy::too_many_arguments)]
    pub fn face_seg_argmax(
        &self,
        logits: &CudaSlice<f32>,
        (n, ih, iw, cstride, classes): (usize, usize, usize, usize, usize),
        (oh, ow): (usize, usize),
        mode: u32,
        out: &mut CudaSlice<u8>,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_seg_argmax
            .ok_or(GpuError::MissingOp("face_seg_argmax"))?;
        if logits.len() < n * ih * iw * cstride || cstride < classes || out.len() < n * oh * ow {
            return Err(bad("seg planes"));
        }
        let (lp, _g1) = logits.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1042), extents checked above
        check(unsafe {
            f(
                lp as *const _,
                n as u32,
                ih as u32,
                iw as u32,
                cstride as u32,
                classes as u32,
                oh as u32,
                ow as u32,
                mode,
                op as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the pack carries PIPNet's decode (slot 1040).
    pub fn has_face_pipnet(&self) -> bool {
        self.kernels.face_pipnet.is_some()
    }

    /// Slot 1040: PIPNet's landmark decode of `n` faces' maps f32
    /// [n][hw][cstride] (a `gw`-wide grid; cls, x, y, neighbour x, neighbour
    /// y channels) through the reverse-neighbour table int32
    /// [lms][max_len][2], into `out` [n][lms][2] in the crop's unit square.
    #[allow(clippy::too_many_arguments)]
    pub fn face_pipnet(
        &self,
        maps: &CudaSlice<f32>,
        (n, hw, gw, cstride): (usize, usize, usize, usize),
        (lms, nb): (usize, usize),
        rev: &CudaSlice<i32>,
        max_len: usize,
        inv_scale: f32,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_pipnet
            .ok_or(GpuError::MissingOp("face_pipnet"))?;
        if maps.len() < n * hw * cstride
            || cstride < 3 * lms + 2 * nb * lms
            || rev.len() < lms * max_len * 2
            || out.len() < n * lms * 2
        {
            return Err(bad("pipnet planes"));
        }
        let (mp, _g1) = maps.device_ptr(&self.stream);
        let (rp, _g2) = rev.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1040), extents checked above
        check(unsafe {
            f(
                mp as *const _,
                n as u32,
                hw as u32,
                gw as u32,
                cstride as u32,
                lms as u32,
                nb as u32,
                rp as *const _,
                max_len as u32,
                inv_scale,
                op as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the pack carries MobileNetV3's gate (slot 1039).
    pub fn has_face_scale(&self) -> bool {
        self.kernels.face_scale.is_some()
    }

    /// Slot 1039: out = x * g over dense NHWC planes of [n][hw][c], the gate
    /// f32 [n][c] as given. Both planes share a storage.
    pub fn face_scale(
        &self,
        x: FPlane<'_>,
        g: &CudaSlice<f32>,
        out: FPlaneMut<'_>,
        (n, hw, c): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_scale
            .ok_or(GpuError::MissingOp("face_scale"))?;
        let elems = n * hw * c;
        let (xl, wide) = match &x {
            FPlane::F16(b) => (b.len(), false),
            FPlane::F32(b) => (b.len(), true),
        };
        let (ol, ow) = match &out {
            FPlaneMut::F16(b) => (b.len(), false),
            FPlaneMut::F32(b) => (b.len(), true),
        };
        if xl < elems || ol < elems || g.len() < n * c || ow != wide {
            return Err(bad("scale planes"));
        }
        let (xp, _g1) = ptr(&self.stream, x, 0);
        let (gp, _g2) = g.device_ptr(&self.stream);
        let (op, _g3) = match out {
            FPlaneMut::F16(b) => b.device_ptr_mut(&self.stream),
            FPlaneMut::F32(b) => b.device_ptr_mut(&self.stream),
        };
        // SAFETY: ABI contract (slot 1039), extents checked above
        check(unsafe {
            f(
                xp as *const _,
                gp as *const _,
                op as *mut _,
                n as u32,
                hw as u32,
                c as u32,
                wide as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1037: the crop at (x0, y0) of `cw` x `ch` pixels resized to
    /// dw x dh and placed at (ox, oy) of a `canvas` x `canvas` slot of `dst`,
    /// zero elsewhere - a centered letterbox.
    #[allow(clippy::too_many_arguments)]
    pub fn face_resize_crop_at(
        &self,
        src: &CudaSlice<u8>,
        (x0, y0, cw, ch, spitch, src_bgr): (usize, usize, usize, usize, usize, bool),
        dst: &mut CudaSlice<u8>,
        (dw, dh, ox, oy, canvas, dst_bgr): (usize, usize, usize, usize, usize, bool),
        slot: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_resize_at
            .ok_or(GpuError::MissingOp("face_resize_at"))?;
        let per = canvas * canvas * 3;
        if cw == 0
            || ch == 0
            || x0 * 3 + cw * 3 > spitch
            || src.len() < (y0 + ch - 1) * spitch + (x0 + cw) * 3
            || dst.len() < (slot + 1) * per
            || ox + dw > canvas
            || oy + dh > canvas
        {
            return Err(bad("crop planes"));
        }
        let (sp, _g1) = src.device_ptr(&self.stream);
        let sp = sp + (y0 * spitch + x0 * 3) as u64;
        let (dp, _g2) = dst.device_ptr_mut(&self.stream);
        let dp = dp + (slot * per) as u64;
        // SAFETY: ABI contract (slot 1037), extents checked above
        check(unsafe {
            f(
                sp as *const _,
                cw as u32,
                ch as u32,
                spitch as u32,
                src_bgr as u32,
                dp as *mut _,
                dw as u32,
                dh as u32,
                canvas as u32,
                canvas as u32,
                ox as u32,
                oy as u32,
                dst_bgr as u32,
                1,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1036: k x k max pooling (padding never chosen) over a dense
    /// NHWC plane [n][ih][iw][c] into [n][oh][ow][c].
    #[allow(clippy::too_many_arguments)]
    pub fn face_maxpool(
        &self,
        input: FPlane<'_>,
        out: FPlaneMut<'_>,
        (n, ih, iw, c): (usize, usize, usize, usize),
        (k, stride, pad): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_maxpool
            .ok_or(GpuError::MissingOp("face_maxpool"))?;
        if k == 0 || stride == 0 || ih + 2 * pad < k || iw + 2 * pad < k {
            return Err(bad("pool geometry"));
        }
        let (oh, ow) = (
            (ih + 2 * pad - k) / stride + 1,
            (iw + 2 * pad - k) / stride + 1,
        );
        let wide = matches!(input, FPlane::F32(_));
        let (il, ol, ow_wide) = match (&input, &out) {
            (FPlane::F16(a), FPlaneMut::F16(b)) => (a.len(), b.len(), false),
            (FPlane::F32(a), FPlaneMut::F32(b)) => (a.len(), b.len(), true),
            _ => return Err(bad("pool planes of two storages")),
        };
        if il < n * ih * iw * c || ol < n * oh * ow * c || ow_wide != wide {
            return Err(bad("pool planes"));
        }
        let (ip, _g1) = ptr(&self.stream, input, 0);
        let (op, _g2) = match out {
            FPlaneMut::F16(b) => b.device_ptr_mut(&self.stream),
            FPlaneMut::F32(b) => b.device_ptr_mut(&self.stream),
        };
        // SAFETY: ABI contract (slot 1036), extents checked above
        check(unsafe {
            f(
                ip as *const _,
                op as *mut _,
                n as u32,
                ih as u32,
                iw as u32,
                c as u32,
                k as u32,
                stride as u32,
                pad as u32,
                wide as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1024 over one sub-rectangle of a picture: the crop at (x0, y0)
    /// of `cw` x `ch` pixels (read as an image of its own, OpenCV's ROI
    /// semantics) resized into canvas slot `slot` of `dst` (dw x dh).
    #[allow(clippy::too_many_arguments)]
    pub fn face_resize_crop(
        &self,
        src: &CudaSlice<u8>,
        (x0, y0, cw, ch, spitch, src_bgr): (usize, usize, usize, usize, usize, bool),
        dst: &mut CudaSlice<u8>,
        (dw, dh, dst_bgr): (usize, usize, bool),
        slot: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .face_resize
            .ok_or(GpuError::MissingOp("face_resize"))?;
        let per = dw * dh * 3;
        if cw == 0
            || ch == 0
            || x0 * 3 + cw * 3 > spitch
            || src.len() < (y0 + ch - 1) * spitch + (x0 + cw) * 3
            || dst.len() < (slot + 1) * per
        {
            return Err(bad("crop planes"));
        }
        let (sp, _g1) = src.device_ptr(&self.stream);
        let sp = sp + (y0 * spitch + x0 * 3) as u64;
        let (dp, _g2) = dst.device_ptr_mut(&self.stream);
        let dp = dp + (slot * per) as u64;
        // SAFETY: ABI contract (slot 1024): one image of ch rows `spitch`
        // apart starting at the crop's corner, extents checked above
        check(unsafe {
            f(
                sp as *const _,
                cw as u32,
                ch as u32,
                spitch as u32,
                src_bgr as u32,
                dp as *mut _,
                dw as u32,
                dh as u32,
                dw as u32,
                dh as u32,
                dst_bgr as u32,
                1,
                self.stream_ptr(),
            )
        })
    }
}
