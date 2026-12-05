//! RetinaFace with the MobileNetV2 backbone (yakhyo/retinaface-pytorch, the
//! weights UniFace ships as `RetinaFaceWeights.MNET_V2`): torchvision's
//! MobileNetV2 features, tapped after blocks 6 / 13 / 18 (strides 8 / 16 /
//! 32), a 3-level FPN (1x1 laterals, nearest top-down adds, 3x3 merges), one
//! SSH context module a level, and three 1x1 heads (class pairs, box deltas,
//! landmark deltas for two anchors a pixel).
//!
//! On the device: every conv an implicit GEMM with its BatchNorm folded and
//! its activation fused, depthwise convs on their own kernel, the lateral's
//! top-down add fused into its epilogue (a nearest-upsample residual), SSH's
//! two pairs of convs that read the same input fused into one conv each
//! with a split output (the branch ReLU after SSH's concat distributes over
//! the branches), the three heads one 32-column conv a level writing f32
//! straight into the level-major plane the anchor decode reads.

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::{Conv, ConvF32, GpuModelError, Plane, Pool, op};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, Nhwc,
    PdFaceStem,
};

/// torchvision MobileNetV2's inverted-residual settings: (expand t, out c,
/// repeats n, first stride s).
const MNV2: [(usize, usize, usize, usize); 7] = [
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
];

/// The FPN's input taps: after features 6, 13 and 18.
const TAPS: [usize; 2] = [6, 13];

/// The FPN / SSH width.
const WIDTH: usize = 128;

/// A head conv's columns a pixel: class pairs (2 x 2), box (2 x 4),
/// landmarks (2 x 10).
pub(super) const HEAD_COLS: usize = 32;

struct Inverted {
    expand: Option<Conv>,
    dw: ConvF32,
    project: Conv,
    residual: bool,
}

/// One SSH module as three convs: `a` = the 3x3 branch (64) beside the 5x5
/// branch's first conv (32), `b` = the 5x5 branch's second conv (32) beside
/// the 7x7 branch's first (32), `c` = the 7x7 branch's last (32).
struct Ssh {
    a: Conv,
    b: Conv,
    c: Conv,
}

pub(super) struct RetinaMnv2 {
    class: FaceClass,
    stem: ConvF32,
    blocks: Vec<Inverted>,
    last: Conv,
    lat: [Conv; 3],
    merge: [Conv; 2],
    ssh: [Ssh; 3],
    heads: [Conv; 3],
}

/// Two convs over the same input, their output channels side by side.
fn concat(
    rd: &mut Reader<'_>,
    class: FaceClass,
    parts: &[(&str, &str, usize)],
    cin: usize,
) -> Result<Conv, GpuModelError> {
    let mut w = Vec::new();
    let mut b = Vec::new();
    let mut cout = 0;
    for (weight, bn, co) in parts {
        let (pw, pb) = rd.conv_host(weight, Some(bn), None, (cin, *co, 3))?;
        w.extend_from_slice(&pw);
        b.extend_from_slice(&pb);
        cout += co;
    }
    Ok(Conv {
        w: rd.wdev(&w, class, parts[0].0)?,
        b: rd.dev(&b)?,
        cout,
        stride: 1,
    })
}

impl RetinaMnv2 {
    pub(super) fn load(rd: &mut Reader<'_>, class: FaceClass) -> Result<Self, GpuModelError> {
        let stem = rd.stem("fx.features.0.0.weight", "fx.features.0.1", (32, 3, 2))?;
        let mut blocks = Vec::new();
        let mut cin = 32;
        let mut idx = 1;
        for &(t, c, n, s) in &MNV2 {
            for r in 0..n {
                let stride = if r == 0 { s } else { 1 };
                let hidden = cin * t;
                let p = format!("fx.features.{idx}.conv");
                let (expand, dw, proj, proj_bn) = if t == 1 {
                    (
                        None,
                        rd.dwconv(
                            &format!("{p}.0.0.weight"),
                            &format!("{p}.0.1"),
                            (hidden, 3, stride),
                        )?,
                        format!("{p}.1.weight"),
                        format!("{p}.2"),
                    )
                } else {
                    (
                        Some(rd.conv(
                            class,
                            &format!("{p}.0.0.weight"),
                            Some(&format!("{p}.0.1")),
                            None,
                            (cin, hidden, 1, 1),
                        )?),
                        rd.dwconv(
                            &format!("{p}.1.0.weight"),
                            &format!("{p}.1.1"),
                            (hidden, 3, stride),
                        )?,
                        format!("{p}.2.weight"),
                        format!("{p}.3"),
                    )
                };
                let project = rd.conv(class, &proj, Some(&proj_bn), None, (hidden, c, 1, 1))?;
                blocks.push(Inverted {
                    expand,
                    dw,
                    project,
                    residual: stride == 1 && cin == c,
                });
                cin = c;
                idx += 1;
            }
        }
        let last = rd.conv(
            class,
            "fx.features.18.0.weight",
            Some("fx.features.18.1"),
            None,
            (320, 1280, 1, 1),
        )?;
        let lat_in = [32, 96, 1280];
        let lat = [0, 1, 2].map(|l| {
            rd.conv(
                class,
                &format!("fpn.output{}.0.weight", l + 1),
                Some(&format!("fpn.output{}.1", l + 1)),
                None,
                (lat_in[l], WIDTH, 1, 1),
            )
        });
        let [l0, l1, l2] = lat;
        let lat = [l0?, l1?, l2?];
        let m1 = rd.conv(
            class,
            "fpn.merge1.0.weight",
            Some("fpn.merge1.1"),
            None,
            (WIDTH, WIDTH, 3, 1),
        )?;
        let m2 = rd.conv(
            class,
            "fpn.merge2.0.weight",
            Some("fpn.merge2.1"),
            None,
            (WIDTH, WIDTH, 3, 1),
        )?;
        let mut ssh = Vec::new();
        for l in 1..=3 {
            let p = format!("ssh{l}");
            let w = |s: &str| format!("{p}.{s}.0.weight");
            let n = |s: &str| format!("{p}.{s}.1");
            let a = concat(
                rd,
                class,
                &[
                    (&w("conv3X3"), &n("conv3X3"), 64),
                    (&w("conv5X5_1"), &n("conv5X5_1"), 32),
                ],
                WIDTH,
            )?;
            let b = concat(
                rd,
                class,
                &[
                    (&w("conv5X5_2"), &n("conv5X5_2"), 32),
                    (&w("conv7X7_2"), &n("conv7X7_2"), 32),
                ],
                32,
            )?;
            let c = rd.conv(
                class,
                &w("conv7x7_3"),
                Some(&n("conv7x7_3")),
                None,
                (32, 32, 3, 1),
            )?;
            ssh.push(Ssh { a, b, c });
        }
        let mut heads = Vec::new();
        for l in 0..3 {
            let mut w = Vec::new();
            let mut b = Vec::new();
            for (name, co) in [
                ("class_head.class_head", 4),
                ("bbox_head.bbox_head", 8),
                ("landmark_head.landmark_head", 20),
            ] {
                let (pw, pb) = rd.conv_host(
                    &format!("{name}.{l}.weight"),
                    None,
                    Some(&format!("{name}.{l}.bias")),
                    (WIDTH, co, 1),
                )?;
                w.extend_from_slice(&pw);
                b.extend_from_slice(&pb);
            }
            heads.push(Conv {
                w: rd.wdev(&w, class, "retinaface head")?,
                b: rd.dev(&b)?,
                cout: HEAD_COLS,
                stride: 1,
            });
        }
        let ssh: [Ssh; 3] = ssh.try_into().ok().expect("three levels");
        let heads: [Conv; 3] = heads.try_into().ok().expect("three levels");
        Ok(Self {
            class,
            stem,
            blocks,
            last,
            lat,
            merge: [m1, m2],
            ssh,
            heads,
        })
    }

    /// The level sides for a square `side` canvas (strides 8 / 16 / 32,
    /// rounded up as the prior table is).
    pub(super) fn levels(side: usize) -> [usize; 3] {
        [8, 16, 32].map(|s| side.div_ceil(s))
    }

    /// The anchors a `side` canvas carries (two a level pixel).
    pub(super) fn priors(side: usize) -> usize {
        Self::levels(side).iter().map(|l| l * l * 2).sum()
    }

    /// The network over `n` BGR u8 canvases [n][side][side][3], into the
    /// level-major head plane `head` ([level][n][l * l][32], f32).
    pub(super) fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        canvas: &CudaSlice<u8>,
        n: usize,
        side: usize,
        head: &mut CudaSlice<f32>,
    ) -> Result<(), GpuModelError> {
        let cl = self.class;
        let alloc = |h: usize, w: usize, c: usize| pool.take(exec, cl, n * h * w * c);
        // stem: 3x3 / 2, BGR minus the training means, std 1
        let mut h = side.div_ceil(2);
        let mut x = alloc(h, h, 32)?;
        let stem = PdFaceStem {
            mean: [104.0, 117.0, 123.0],
            inv_std: [1.0; 3],
            perm: [0, 1, 2],
        };
        exec.face_stem(
            FaceConvOp::new(
                cl,
                FaceIn::U8 {
                    data: canvas,
                    n,
                    h: side,
                    w: side,
                    pitch: side * 3,
                },
                3,
                FPlane::F32(&self.stem.w),
                32,
                3,
                2,
                Some(&self.stem.b),
                FaceAct::Relu6,
                (x.m(), Nhwc::dense(n, h, h, 32)),
            ),
            &stem,
        )?;
        let mut c = 32;
        let mut taps: Vec<(Plane<'_>, usize, usize)> = Vec::new();
        for (i, b) in self.blocks.iter().enumerate() {
            let hidden = b.dw.cin;
            let e = match &b.expand {
                Some(ex) => {
                    let mut e = alloc(h, h, hidden)?;
                    exec.face_conv(op(
                        cl,
                        x.p(),
                        Nhwc::dense(n, h, h, c),
                        c,
                        ex,
                        1,
                        FaceAct::Relu6,
                        (e.m(), Nhwc::dense(n, h, h, hidden)),
                    ))?;
                    Some(e)
                }
                None => None,
            };
            let ho = h.div_ceil(b.dw.stride);
            let mut d = alloc(ho, ho, hidden)?;
            exec.face_dwconv(FaceConvOp::new(
                cl,
                FaceIn::Plane(e.as_ref().unwrap_or(&x).p(), Nhwc::dense(n, h, h, hidden)),
                hidden,
                FPlane::F32(&b.dw.w),
                hidden,
                3,
                b.dw.stride,
                Some(&b.dw.b),
                FaceAct::Relu6,
                (d.m(), Nhwc::dense(n, ho, ho, hidden)),
            ))?;
            let co = b.project.cout;
            let mut y = alloc(ho, ho, co)?;
            let mut o = op(
                cl,
                d.p(),
                Nhwc::dense(n, ho, ho, hidden),
                hidden,
                &b.project,
                1,
                FaceAct::None,
                (y.m(), Nhwc::dense(n, ho, ho, co)),
            );
            if b.residual {
                o.res = Some((x.p(), Nhwc::dense(n, h, h, c), FaceRes::Strided(1)));
            }
            exec.face_conv(o)?;
            h = ho;
            c = co;
            x = y;
            if TAPS.contains(&(i + 1)) {
                // the FPN reads this plane after the backbone moves on
                let mut t = alloc(h, h, c)?;
                exec.face_copy(x.p(), t.m())?;
                taps.push((t, h, c));
            }
        }
        let mut f18 = alloc(h, h, 1280)?;
        exec.face_conv(op(
            cl,
            x.p(),
            Nhwc::dense(n, h, h, c),
            c,
            &self.last,
            1,
            FaceAct::Relu6,
            (f18.m(), Nhwc::dense(n, h, h, 1280)),
        ))?;
        let sides = Self::levels(side);
        let ins: [(FPlane<'_>, usize); 3] = [
            (taps[0].0.p(), taps[0].2),
            (taps[1].0.p(), taps[1].2),
            (f18.p(), 1280),
        ];
        // FPN: the top level is its lateral; each finer level its lateral plus
        // the coarser merged level, nearest-upsampled, then a 3x3 merge
        let lateral =
            |l: usize, up: Option<(FPlane<'_>, usize)>| -> Result<Plane<'_>, GpuModelError> {
                let s = sides[l];
                let mut o = alloc(s, s, WIDTH)?;
                let mut c = op(
                    cl,
                    ins[l].0,
                    Nhwc::dense(n, s, s, ins[l].1),
                    ins[l].1,
                    &self.lat[l],
                    1,
                    FaceAct::Relu,
                    (o.m(), Nhwc::dense(n, s, s, WIDTH)),
                );
                if let Some((p, ps)) = up {
                    c.res = Some((p, Nhwc::dense(n, ps, ps, WIDTH), FaceRes::Nearest));
                }
                exec.face_conv(c)?;
                Ok(o)
            };
        let merge = |m: &Conv, s: usize, src: FPlane<'_>| -> Result<Plane<'_>, GpuModelError> {
            let mut o = alloc(s, s, WIDTH)?;
            exec.face_conv(op(
                cl,
                src,
                Nhwc::dense(n, s, s, WIDTH),
                WIDTH,
                m,
                3,
                FaceAct::Relu,
                (o.m(), Nhwc::dense(n, s, s, WIDTH)),
            ))?;
            Ok(o)
        };
        let o3 = lateral(2, None)?;
        let o2 = lateral(1, Some((o3.p(), sides[2])))?;
        let m2 = merge(&self.merge[1], sides[1], o2.p())?;
        let o1 = lateral(0, Some((m2.p(), sides[1])))?;
        let m1 = merge(&self.merge[0], sides[0], o1.p())?;
        let levels = [&m1, &m2, &o3];
        let mut base = 0;
        for l in 0..3 {
            let s = sides[l];
            let g = |c: usize| Nhwc::dense(n, s, s, c);
            let ssh = &self.ssh[l];
            let mut out = alloc(s, s, WIDTH)?;
            let mut t1 = alloc(s, s, 32)?;
            let mut t2 = alloc(s, s, 32)?;
            // SSH: relu(concat(branches)) = concat(relu(branch)) - every
            // branch's last conv carries the ReLU, the intermediate convs
            // carry their own (LeakyReLU slope 0 at width 128)
            let mut a = op(
                cl,
                levels[l].p(),
                g(WIDTH),
                WIDTH,
                &ssh.a,
                3,
                FaceAct::Relu,
                (out.m(), g(WIDTH)),
            );
            a.split = Some((64, t1.m(), g(32)));
            exec.face_conv(a)?;
            let mut b = op(
                cl,
                t1.p(),
                g(32),
                32,
                &ssh.b,
                3,
                FaceAct::Relu,
                (out.m(), g(WIDTH).at(64)),
            );
            b.split = Some((32, t2.m(), g(32)));
            exec.face_conv(b)?;
            exec.face_conv(op(
                cl,
                t2.p(),
                g(32),
                32,
                &ssh.c,
                3,
                FaceAct::Relu,
                (out.m(), g(WIDTH).at(96)),
            ))?;
            exec.face_conv(FaceConvOp::new(
                cl,
                FaceIn::Plane(out.p(), g(WIDTH)),
                WIDTH,
                self.heads[l].w.p(),
                HEAD_COLS,
                1,
                1,
                Some(&self.heads[l].b),
                FaceAct::None,
                (FPlaneMut::F32(head), g(HEAD_COLS).offset(base)),
            ))?;
            base += n * s * s * HEAD_COLS;
        }
        Ok(())
    }
}
