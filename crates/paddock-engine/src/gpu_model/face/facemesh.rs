//! MediaPipe's dense face meshes as yakhyo's PyTorch ports lay them out:
//! Face Mesh (468 points, 192 x 192) and Face Landmarker (478 points with
//! the irises, 256 x 256). Both are plain residual stacks with per-channel
//! PReLU: Face Mesh's blocks a depthwise 3 x 3 and a 1 x 1, its stride-2
//! transitions a depthwise 3 x 3 / 2 with TF's "same" padding (bottom and
//! right only) beside a 2 x 2 max-pool skip; Face Landmarker's blocks a
//! halving 1 x 1, a depthwise 3 x 3 and a widening 1 x 1, its transitions a
//! 2 x 2 / 2 conv. A skip that is narrower than its block is zero-padded
//! along the channels upstream; here the block's last 1 x 1 runs in two
//! launches - the skip's channels with the residual, the rest without.
//!
//! The crop is MediaPipe's ROI as UniFace builds it: a square 1.5 x the
//! box's long side around its centre, rotated so the eye line is level,
//! sampled straight to the net's side by warpAffine (zero outside); points
//! come back through the inverse affine, z scaled by side / input.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::{Conv, ConvF32, Detection, DevPicture, GpuModelError, Plane, Pool, REC_BATCH, load};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, Nhwc,
    PdFaceStem,
};

/// A conv with its own bias and, when it has one, a per-channel PReLU.
struct Cv {
    conv: Conv,
    cin: usize,
    k: usize,
    pad: usize,
    pad_end: Option<usize>,
    alpha: Option<CudaSlice<f32>>,
}

enum Layer {
    Conv(Cv),
    /// a depthwise 3 x 3 (bias, no activation)
    Depth {
        cv: ConvF32,
        pad: usize,
        pad_end: Option<usize>,
    },
    /// a residual block: `pre`, then the last 1 x 1 split at the skip's
    /// channels (`lo` takes the skip, `hi` the widened rest), PReLU after
    Res(Box<Res>),
}

struct Res {
    pre: Vec<Layer>,
    lo: Cv,
    lo_alpha: CudaSlice<f32>,
    hi: Option<Cv>,
    /// the skip is a 2 x 2 max pool (a stride-2 transition)
    pool: bool,
}

/// One output branch: its layers, the last one writing f32.
struct Branch {
    layers: Vec<Layer>,
}

pub(super) struct MeshNet {
    class: FaceClass,
    side: usize,
    pub(super) points: usize,
    /// ZeroPad2d((0, 1, 0, 1)) + 3 x 3 / 2 + PReLU, off the u8 crop
    stem: ConvF32,
    stem_alpha: CudaSlice<f32>,
    trunk: Vec<Layer>,
    /// Face Mesh: the landmark branch and the score branch; Face
    /// Landmarker: one 2 x 2 conv with the landmarks and the score side by side
    branches: Vec<Branch>,
}

/// `<p>.weight` + `<p>.bias` as an implicit-GEMM conv of `cin` -> `cout`.
fn conv(
    rd: &mut Reader<'_>,
    class: FaceClass,
    p: &str,
    (cin, cout, k, stride): (usize, usize, usize, usize),
) -> Result<Conv, GpuModelError> {
    rd.conv(
        class,
        &format!("{p}.weight"),
        None,
        Some(&format!("{p}.bias")),
        (cin, cout, k, stride),
    )
}

fn shape(rd: &Reader<'_>, name: &str) -> Vec<usize> {
    rd.st
        .tensor(name)
        .map(|(t, _)| t.shape.clone())
        .unwrap_or_default()
}

/// The block's last 1 x 1 (`<p>.weight` [cout][cin]) split at `at` rows,
/// with the block's PReLU `<alpha>` [cout] split alike.
fn split_last(
    rd: &mut Reader<'_>,
    class: FaceClass,
    p: &str,
    alpha: &str,
    (cin, cout, at): (usize, usize, usize),
) -> Result<(Cv, CudaSlice<f32>, Option<Cv>), GpuModelError> {
    let (w, b) = rd.conv_host(
        &format!("{p}.weight"),
        None,
        Some(&format!("{p}.bias")),
        (cin, cout, 1),
    )?;
    let a = rd.f32s(&format!("{alpha}.weight"), &[cout])?;
    let mk = |rd: &mut Reader<'_>, r: std::ops::Range<usize>| -> Result<Cv, GpuModelError> {
        Ok(Cv {
            conv: Conv {
                w: rd.wdev(&w[r.start * cin..r.end * cin], class, p)?,
                b: rd.dev(&b[r.clone()])?,
                cout: r.len(),
                stride: 1,
            },
            cin,
            k: 1,
            pad: 0,
            pad_end: None,
            alpha: None,
        })
    };
    let lo = mk(rd, 0..at)?;
    let lo_alpha = rd.dev(&a[..at])?;
    let hi = if cout > at {
        let mut h = mk(rd, at..cout)?;
        h.alpha = Some(rd.dev(&a[at..])?);
        Some(h)
    } else {
        None
    };
    Ok((lo, lo_alpha, hi))
}

fn prelu(rd: &mut Reader<'_>, p: &str, c: usize) -> Result<CudaSlice<f32>, GpuModelError> {
    let a = rd.f32s(&format!("{p}.weight"), &[c])?;
    rd.dev(&a)
}

fn depth(
    rd: &mut Reader<'_>,
    p: &str,
    c: usize,
    stride: usize,
    tf_same: bool,
) -> Result<Layer, GpuModelError> {
    Ok(Layer::Depth {
        cv: rd.dwconv_bias(&format!("{p}.weight"), &format!("{p}.bias"), (c, 3, stride))?,
        pad: if tf_same { 0 } else { 1 },
        pad_end: tf_same.then_some(1),
    })
}

impl MeshNet {
    pub(super) fn load(rd: &mut Reader<'_>, class: FaceClass) -> Result<Self, GpuModelError> {
        let landmarker = rd.has("conv_landmarks.weight");
        let (side, points) = if landmarker { (256, 478) } else { (192, 468) };
        let stem = rd.stem_with(
            "features.1.weight",
            None,
            Some("features.1.bias"),
            (16, 3, 2),
        )?;
        let stem_alpha = prelu(rd, "features.2", 16)?;
        let mut trunk = Vec::new();
        let mut c = 16;
        let mut i = 3;
        while rd.has(&format!("features.{i}.act.weight")) {
            let p = format!("features.{i}");
            let co = shape(rd, &format!("{p}.act.weight"))
                .first()
                .copied()
                .unwrap_or(0);
            trunk.push(if landmarker {
                Self::landmarker_block(rd, class, &p, c, co)?
            } else {
                Self::mesh_block(rd, class, &p, c, co)?
            });
            c = co;
            i += 1;
        }
        let branches = if landmarker {
            // the landmarks and the score as one 2 x 2 conv, side by side
            let (wl, bl) = rd.conv_host(
                "conv_landmarks.weight",
                None,
                Some("conv_landmarks.bias"),
                (c, 3 * points, 2),
            )?;
            let (ws, bs) = rd.conv_host(
                "conv_score.weight",
                None,
                Some("conv_score.bias"),
                (c, 1, 2),
            )?;
            let cols = 3 * points + 1;
            let cp = cols.div_ceil(8) * 8;
            let mut w = [wl, ws].concat();
            w.resize(cp * 4 * c, 0.0);
            let mut b = [bl, bs].concat();
            b.resize(cp, 0.0);
            vec![Branch {
                layers: vec![Layer::Conv(Cv {
                    conv: Conv {
                        w: rd.wdev(&w, class, "conv_landmarks")?,
                        b: rd.dev(&b)?,
                        cout: cp,
                        stride: 1,
                    },
                    cin: c,
                    k: 2,
                    pad: 0,
                    pad_end: None,
                    alpha: None,
                })],
            }]
        } else {
            let mut out = Vec::new();
            for (name, cols) in [("landmark_head", 3 * points), ("score_head", 1)] {
                let mut layers = Vec::new();
                let mut j = 0;
                let mut bc = c;
                while rd.has(&format!("{name}.{j}.act.weight"))
                    || rd.has(&format!("{name}.{j}.weight"))
                {
                    let p = format!("{name}.{j}");
                    if rd.has(&format!("{p}.act.weight")) {
                        let co = shape(rd, &format!("{p}.act.weight"))
                            .first()
                            .copied()
                            .unwrap_or(0);
                        layers.push(Self::mesh_block(rd, class, &p, bc, co)?);
                        bc = co;
                        j += 1;
                    } else if shape(rd, &format!("{p}.weight")).len() == 4 {
                        let s = shape(rd, &format!("{p}.weight"));
                        let (co, k) = (s[0], s[2]);
                        if co == cols {
                            // the branch's output conv (k 3, stride 3 over 3 x 3), f32, padded to 8
                            let (w, b) = rd.conv_host(
                                &format!("{p}.weight"),
                                None,
                                Some(&format!("{p}.bias")),
                                (bc, co, k),
                            )?;
                            let cp = co.div_ceil(8) * 8;
                            let mut w = w;
                            w.resize(cp * k * k * bc, 0.0);
                            let mut b = b;
                            b.resize(cp, 0.0);
                            layers.push(Layer::Conv(Cv {
                                conv: Conv {
                                    w: rd.wdev(&w, class, name)?,
                                    b: rd.dev(&b)?,
                                    cout: cp,
                                    stride: k,
                                },
                                cin: bc,
                                k,
                                pad: 0,
                                pad_end: None,
                                alpha: None,
                            }));
                            j += 1;
                        } else {
                            // a 1 x 1 + the PReLU after it
                            let cv = conv(rd, class, &p, (bc, co, 1, 1))?;
                            let alpha = Some(prelu(rd, &format!("{name}.{}", j + 1), co)?);
                            layers.push(Layer::Conv(Cv {
                                conv: cv,
                                cin: bc,
                                k: 1,
                                pad: 0,
                                pad_end: None,
                                alpha,
                            }));
                            bc = co;
                            j += 2;
                        }
                    } else {
                        return Err(GpuModelError::Unsupported(format!("face mesh: {p}")));
                    }
                }
                out.push(Branch { layers });
            }
            out
        };
        Ok(Self {
            class,
            side,
            points,
            stem,
            stem_alpha,
            trunk,
            branches,
        })
    }

    /// Face Mesh's block (`conv.0` depthwise, `conv.1` 1 x 1) or transition
    /// (`conv.1` depthwise / 2, `conv.2` 1 x 1, the skip pooled).
    fn mesh_block(
        rd: &mut Reader<'_>,
        class: FaceClass,
        p: &str,
        cin: usize,
        cout: usize,
    ) -> Result<Layer, GpuModelError> {
        let down = rd.has(&format!("{p}.conv.2.weight"));
        let (pre, last) = if down {
            (
                vec![depth(rd, &format!("{p}.conv.1"), cin, 2, true)?],
                format!("{p}.conv.2"),
            )
        } else {
            (
                vec![depth(rd, &format!("{p}.conv.0"), cin, 1, false)?],
                format!("{p}.conv.1"),
            )
        };
        let (lo, lo_alpha, hi) =
            split_last(rd, class, &last, &format!("{p}.act"), (cin, cout, cin))?;
        Ok(Layer::Res(Box::new(Res {
            pre,
            lo,
            lo_alpha,
            hi,
            pool: down,
        })))
    }

    /// Face Landmarker's block (`conv.0` 1 x 1 to half, `conv.1` its PReLU,
    /// `conv.2` depthwise, `conv.3` 1 x 1 back) or transition (`conv.0` a
    /// 2 x 2 / 2, the skip pooled).
    fn landmarker_block(
        rd: &mut Reader<'_>,
        class: FaceClass,
        p: &str,
        cin: usize,
        cout: usize,
    ) -> Result<Layer, GpuModelError> {
        let s0 = shape(rd, &format!("{p}.conv.0.weight"));
        let (hid, k0) = (
            s0.first().copied().unwrap_or(0),
            s0.get(2).copied().unwrap_or(1),
        );
        let down = k0 == 2;
        let first = Cv {
            conv: conv(rd, class, &format!("{p}.conv.0"), (cin, hid, k0, k0))?,
            cin,
            k: k0,
            pad: 0,
            pad_end: None,
            alpha: Some(prelu(rd, &format!("{p}.conv.1"), hid)?),
        };
        let pre = vec![
            Layer::Conv(first),
            depth(rd, &format!("{p}.conv.2"), hid, 1, false)?,
        ];
        let (lo, lo_alpha, hi) = split_last(
            rd,
            class,
            &format!("{p}.conv.3"),
            &format!("{p}.act"),
            (hid, cout, cin),
        )?;
        Ok(Layer::Res(Box::new(Res {
            pre,
            lo,
            lo_alpha,
            hi,
            pool: down,
        })))
    }

    /// One layer over `x` ([n][h][h][c]); the new plane and its (h, c). A
    /// conv with `f32_out` writes the f32 plane `out` instead.
    #[allow(clippy::too_many_arguments)]
    fn layer<'p>(
        &self,
        exec: &GpuExecutor,
        pool: &'p Pool,
        n: usize,
        layer: &Layer,
        x: &Plane<'p>,
        (h, c): (usize, usize),
    ) -> Result<(Plane<'p>, usize, usize), GpuModelError> {
        let cl = self.class;
        let alloc = |h: usize, c: usize| pool.take(exec, cl, n * h * h * c);
        let side =
            |k: usize, s: usize, p: usize, pe: Option<usize>| (h + p + pe.unwrap_or(p) - k) / s + 1;
        match layer {
            Layer::Conv(cv) => {
                let ho = side(cv.k, cv.conv.stride, cv.pad, cv.pad_end);
                let mut y = alloc(ho, cv.conv.cout)?;
                exec.face_conv(cv_op(
                    cl,
                    cv,
                    x.p(),
                    Nhwc::dense(n, h, h, c),
                    (y.m(), Nhwc::dense(n, ho, ho, cv.conv.cout)),
                ))?;
                Ok((y, ho, cv.conv.cout))
            }
            Layer::Depth { cv, pad, pad_end } => {
                let ho = side(3, cv.stride, *pad, *pad_end);
                let mut y = alloc(ho, c)?;
                let mut o = FaceConvOp::new(
                    cl,
                    FaceIn::Plane(x.p(), Nhwc::dense(n, h, h, c)),
                    c,
                    FPlane::F32(&cv.w),
                    c,
                    3,
                    cv.stride,
                    Some(&cv.b),
                    FaceAct::None,
                    (y.m(), Nhwc::dense(n, ho, ho, c)),
                );
                o.pad = *pad;
                o.pad_end = *pad_end;
                exec.face_dwconv(o)?;
                Ok((y, ho, c))
            }
            Layer::Res(r) => {
                let mut cur: Option<(Plane<'p>, usize, usize)> = None;
                for l in &r.pre {
                    let (src, sh, sc) = match &cur {
                        Some((p, sh, sc)) => (p, *sh, *sc),
                        None => (x, h, c),
                    };
                    let (y, yh, yc) = self.layer(exec, pool, n, l, src, (sh, sc))?;
                    cur = Some((y, yh, yc));
                }
                let (t, th, tc) = cur.expect("a block's first layers");
                let skip = if r.pool {
                    let mut s = alloc(h / 2, c)?;
                    exec.face_maxpool(x.p(), s.m(), (n, h, h, c), (2, 2, 0))?;
                    Some(s)
                } else {
                    None
                };
                let cout = r.lo.conv.cout + r.hi.as_ref().map_or(0, |v| v.conv.cout);
                let mut y = alloc(th, cout)?;
                let out = Nhwc::dense(n, th, th, cout);
                let mut o = cv_op(cl, &r.lo, t.p(), Nhwc::dense(n, th, th, tc), (y.m(), out));
                o.res = Some(match &skip {
                    Some(s) => (s.p(), Nhwc::dense(n, th, th, c), FaceRes::Strided(1)),
                    None => (x.p(), Nhwc::dense(n, h, h, c), FaceRes::Strided(1)),
                });
                o.act2 = FaceAct::Prelu;
                o.alpha = Some(&r.lo_alpha);
                exec.face_conv(o)?;
                if let Some(hi) = &r.hi {
                    exec.face_conv(cv_op(
                        cl,
                        hi,
                        t.p(),
                        Nhwc::dense(n, th, th, tc),
                        (y.m(), out.at(r.lo.conv.cout)),
                    ))?;
                }
                Ok((y, th, cout))
            }
        }
    }

    /// Each face's raw points [points][3] (crop pixels) and score logit for
    /// `n` RGB crops [n][side][side][3].
    pub(super) fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        pics: &CudaSlice<u8>,
        n: usize,
    ) -> Result<Vec<(Vec<f32>, f32)>, GpuModelError> {
        let cl = self.class;
        let s = self.side;
        let norm = PdFaceStem {
            mean: [0.0; 3],
            inv_std: [1.0 / 255.0; 3],
            perm: [0, 1, 2],
        };
        let h0 = (s + 1 - 3) / 2 + 1;
        let mut x = pool.take(exec, cl, n * h0 * h0 * 16)?;
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::U8 {
                data: pics,
                n,
                h: s,
                w: s,
                pitch: s * 3,
            },
            3,
            FPlane::F32(&self.stem.w),
            16,
            3,
            2,
            Some(&self.stem.b),
            FaceAct::Prelu,
            (x.m(), Nhwc::dense(n, h0, h0, 16)),
        );
        o.pad = 0;
        o.pad_end = Some(1);
        o.alpha = Some(&self.stem_alpha);
        exec.face_stem(o, &norm)?;
        let (mut h, mut c) = (h0, 16);
        for l in &self.trunk {
            let (y, yh, yc) = self.layer(exec, pool, n, l, &x, (h, c))?;
            (x, h, c) = (y, yh, yc);
        }
        // the branches; each one's last conv writes f32 [n][1][1][cols]
        let mut outs = Vec::new();
        for b in &self.branches {
            let (mut bx, mut bh, mut bc) = (None::<Plane<'_>>, h, c);
            let last = b.layers.len() - 1;
            for l in &b.layers[..last] {
                let src = bx.as_ref().unwrap_or(&x);
                let (y, yh, yc) = self.layer(exec, pool, n, l, src, (bh, bc))?;
                (bx, bh, bc) = (Some(y), yh, yc);
            }
            let Layer::Conv(cv) = &b.layers[last] else {
                return Err(GpuModelError::Unsupported("face mesh head".into()));
            };
            let src = bx.as_ref().unwrap_or(&x);
            let cp = cv.conv.cout;
            let mut f = exec.alloc(n * cp)?;
            exec.face_conv(cv_op(
                cl,
                cv,
                src.p(),
                Nhwc::dense(n, bh, bh, bc),
                (FPlaneMut::F32(&mut f), Nhwc::dense(n, 1, 1, cp)),
            ))?;
            outs.push((exec.to_host(&f)?, cp));
        }
        let p3 = 3 * self.points;
        Ok((0..n)
            .map(|i| {
                let (l, lp) = &outs[0];
                let pts = l[i * lp..i * lp + p3].to_vec();
                let score = match outs.get(1) {
                    Some((s, sp)) => s[i * sp],
                    None => l[i * lp + p3],
                };
                (pts, score)
            })
            .collect())
    }
}

fn cv_op<'a>(
    cl: FaceClass,
    cv: &'a Cv,
    x: FPlane<'a>,
    ig: Nhwc,
    out: (FPlaneMut<'a>, Nhwc),
) -> FaceConvOp<'a> {
    let mut o = FaceConvOp::new(
        cl,
        FaceIn::Plane(x, ig),
        cv.cin,
        cv.conv.w.p(),
        cv.conv.cout,
        cv.k,
        cv.conv.stride,
        Some(&cv.conv.b),
        if cv.alpha.is_some() {
            FaceAct::Prelu
        } else {
            FaceAct::None
        },
        out,
    );
    o.pad = cv.pad;
    o.pad_end = cv.pad_end;
    o.alpha = cv.alpha.as_ref();
    o
}

/// MediaPipe's face ROI as UniFace builds it from a detection: centre, the
/// square side (1.5 x the long side) and the roll (degrees) of the eye line.
pub fn mesh_roi(det: &Detection) -> (f64, f64, f64, f64) {
    let [x1, y1, x2, y2] = det.bbox.map(|v| v as f64);
    let side = 1.5 * (x2 - x1).max(y2 - y1);
    let (l, r) = (det.landmarks[0], det.landmarks[1]);
    let angle = ((r[1] as f64 - l[1] as f64).atan2(r[0] as f64 - l[0] as f64)).to_degrees();
    ((x1 + x2) / 2.0, (y1 + y2) / 2.0, side, angle)
}

/// cv2.getRotationMatrix2D((cx, cy), angle, size / side) moved so the
/// centre lands mid-crop: the forward 2 x 3 matrix. OpenCV takes the centre
/// as a Point2f, so it is rounded to f32 inside the rotation, and its build
/// fuses the translation's products (a * b - c * d as fma(a, b, -(c * d)),
/// a * b + c * d as fma(a, b, c * d)) - equal to the last bit only so.
pub fn mesh_matrix((cx, cy, side, angle): (f64, f64, f64, f64), size: usize) -> [f64; 6] {
    let a = angle * (std::f64::consts::PI / 180.0);
    let scale = size as f64 / side;
    let (alpha, beta) = (a.cos() * scale, a.sin() * scale);
    let (fx, fy) = (cx as f32 as f64, cy as f32 as f64);
    [
        alpha,
        beta,
        (1.0 - alpha).mul_add(fx, -(beta * fy)) + (size as f64 / 2.0 - cx),
        -beta,
        alpha,
        beta.mul_add(fx, (1.0 - alpha) * fy) + (size as f64 / 2.0 - cy),
    ]
}

/// cv2.invertAffineTransform.
fn invert(m: &[f64; 6]) -> [f64; 6] {
    let d = m[0] * m[4] - m[1] * m[3];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (a11, a22, a12, a21) = (m[4] * d, m[0] * d, -m[1] * d, -m[3] * d);
    [
        a11,
        a12,
        -a11 * m[2] - a12 * m[5],
        a21,
        a22,
        -a21 * m[2] - a22 * m[5],
    ]
}

/// A face's mesh: points (x, y in picture pixels, z on that scale) and the
/// face-presence probability.
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub points: Vec<[f32; 3]>,
    pub presence: f32,
}

/// MediaPipe Face Mesh (468) or Face Landmarker (478), read off the cut.
pub struct FaceMesh {
    exec: Arc<GpuExecutor>,
    net: MeshNet,
    pub(super) pool: Arc<Pool>,
    /// the points a face
    pub points: usize,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceMesh {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no faces ops (slots 1024-1036)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("face mesh weights: {e}")))?;
        let mut rd = load::Reader::new(&st, &exec, "facemesh");
        let net = MeshNet::load(&mut rd, class)?;
        let weight_bytes = rd.bytes;
        Ok(Self {
            points: net.points,
            exec,
            net,
            pool: Arc::default(),
            weight_bytes,
        })
    }

    fn crop_plane(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<(CudaSlice<u8>, Vec<[f64; 6]>), GpuModelError> {
        let s = self.net.side;
        let ms: Vec<[f64; 6]> = faces.iter().map(|f| mesh_matrix(mesh_roi(f), s)).collect();
        let flat: Vec<f64> = ms.iter().flatten().copied().collect();
        let m = self
            .exec
            .stream
            .clone_htod(&flat)
            .map_err(|e| GpuModelError::Unsupported(format!("upload: {e}")))?;
        let of = self.exec.to_device_u32(&vec![0u32; faces.len()])?;
        let mut c = self.exec.alloc_u8(faces.len().max(1) * s * s * 3)?;
        self.exec.face_warp(
            &pic.data,
            (pic.width, pic.height, pic.pitch, pic.bgr),
            1,
            &m,
            &of,
            faces.len(),
            &mut c,
            (s, s, false),
        )?;
        Ok((c, ms))
    }

    /// The RGB crops the net reads [faces][side][side][3] - for the pixel gates.
    pub fn crops(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<u8>, GpuModelError> {
        let s = self.net.side;
        let (c, _) = self.crop_plane(pic, faces)?;
        Ok(self.exec.to_host_u8_len(&c, faces.len() * s * s * 3)?)
    }

    /// The raw outputs a face: [points][3] in crop pixels and the score
    /// logit - for the gates.
    pub fn raw(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<(Vec<f32>, f32)>, GpuModelError> {
        let mut out = Vec::with_capacity(faces.len());
        for chunk in faces.chunks(REC_BATCH) {
            let (c, _) = self.crop_plane(pic, chunk)?;
            out.extend(self.net.forward(&self.exec, &self.pool, &c, chunk.len())?);
        }
        Ok(out)
    }

    /// Each face's mesh in picture pixels.
    pub fn mesh(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<Mesh>, GpuModelError> {
        let s = self.net.side as f64;
        let mut out = Vec::with_capacity(faces.len());
        for chunk in faces.chunks(REC_BATCH) {
            let (c, ms) = self.crop_plane(pic, chunk)?;
            for ((pts, logit), (m, f)) in self
                .net
                .forward(&self.exec, &self.pool, &c, chunk.len())?
                .into_iter()
                .zip(ms.iter().zip(chunk))
            {
                let inv = invert(m);
                let zs = mesh_roi(f).2 / s;
                let points = pts
                    .chunks(3)
                    .map(|p| {
                        let (x, y) = (p[0] as f64, p[1] as f64);
                        [
                            (x * inv[0] + y * inv[1] + inv[2]) as f32,
                            (x * inv[3] + y * inv[4] + inv[5]) as f32,
                            (p[2] as f64 * zs) as f32,
                        ]
                    })
                    .collect();
                out.push(Mesh {
                    points,
                    presence: (1.0 / (1.0 + (-(logit as f64)).exp())) as f32,
                });
            }
        }
        Ok(out)
    }
}
