//! The light backbones the head-pose and gaze nets ship on, as their ports
//! lay them out: torchvision's MobileNetV2 and MobileNetV3 (small, large)
//! and Apple's MobileOne-S0 in its reparameterized (inference) form - all
//! one sequential runner. A block is a list of layers (implicit-GEMM convs,
//! depthwise convs, a squeeze-and-excitation) whose last conv takes the
//! block's input as its residual when the shapes allow; then the global
//! mean (a depthwise conv as wide as the plane) and the Linear head(s) - for
//! MobileNetV3 its two-layer regressor with Hardswish between.
//!
//! BatchNorm eps follows the ports: their Conv2dNormActivation blocks train
//! at 1e-3, MobileNetV2's projection BatchNorm at torch's 1e-5.

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::resnet::linear_heads;
use super::{Buf, Conv, ConvF32, GpuModelError, Plane, Pool, op};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, Nhwc,
    PdFaceStem,
};

/// torchvision MobileNetV2's inverted residuals: (expand t, out c, repeats
/// n, first stride s).
const V2: [(usize, usize, usize, usize); 7] = [
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
];

/// torchvision MobileNetV3's blocks: (kernel, expanded, out, SE, Hardswish,
/// stride); the input is the previous block's output (16 after the stem).
type V3Block = (usize, usize, usize, bool, bool, usize);
const V3_LARGE: [V3Block; 15] = [
    (3, 16, 16, false, false, 1),
    (3, 64, 24, false, false, 2),
    (3, 72, 24, false, false, 1),
    (5, 72, 40, true, false, 2),
    (5, 120, 40, true, false, 1),
    (5, 120, 40, true, false, 1),
    (3, 240, 80, false, true, 2),
    (3, 200, 80, false, true, 1),
    (3, 184, 80, false, true, 1),
    (3, 184, 80, false, true, 1),
    (3, 480, 112, true, true, 1),
    (3, 672, 112, true, true, 1),
    (5, 672, 160, true, true, 2),
    (5, 960, 160, true, true, 1),
    (5, 960, 160, true, true, 1),
];
const V3_SMALL: [V3Block; 11] = [
    (3, 16, 16, true, false, 2),
    (3, 72, 24, false, false, 2),
    (3, 88, 24, false, false, 1),
    (5, 96, 40, true, true, 2),
    (5, 240, 40, true, true, 1),
    (5, 240, 40, true, true, 1),
    (5, 120, 48, true, true, 1),
    (5, 144, 48, true, true, 1),
    (5, 288, 96, true, true, 2),
    (5, 576, 96, true, true, 1),
    (5, 576, 96, true, true, 1),
];

/// MobileOne-S0's stages after its stem: (blocks, width); every block a
/// depthwise 3 x 3 (the stage's first at stride 2) and a 1 x 1, both ReLU.
const ONE_S0: [(usize, usize); 4] = [(2, 48), (8, 128), (10, 256), (1, 1024)];

enum Layer {
    /// an implicit-GEMM conv over `cin` channels
    Conv {
        cv: Conv,
        cin: usize,
        k: usize,
        act: FaceAct,
    },
    /// a depthwise k x k
    Depth { cv: ConvF32, k: usize, act: FaceAct },
    /// squeeze-and-excitation over `c` channels of a `side`-square plane:
    /// the plane's mean, fc1 + ReLU, fc2 + Hardsigmoid (f32), x * g
    Se(Box<Se>),
}

struct Se {
    fc1: Conv,
    fc2: Conv,
    c: usize,
    sq: usize,
    mean: CudaSlice<f32>,
    zero: CudaSlice<f32>,
}

struct Block {
    layers: Vec<Layer>,
    /// the input added to the last conv's output (same shape)
    residual: bool,
}

/// The backbones this module serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Arch {
    V2,
    V3Small,
    V3Large,
    MobileOneS0,
}

impl Arch {
    /// The architecture a checkpoint holds, from its tensor names.
    pub(super) fn detect(rd: &Reader<'_>) -> Option<Self> {
        if rd.has("stage0.reparam_conv.weight") {
            Some(Arch::MobileOneS0)
        } else if rd.has("features.1.conv.0.0.weight") {
            Some(Arch::V2)
        } else if rd.has("features.1.block.0.0.weight") {
            // large's 15 blocks end at features.15, small's 11 at features.11
            Some(if rd.has("features.13.block.0.0.weight") {
                Arch::V3Large
            } else {
                Arch::V3Small
            })
        } else {
            None
        }
    }
}

pub(super) struct MobileNet {
    class: FaceClass,
    side: usize,
    stem: ConvF32,
    stem_cout: usize,
    stem_act: FaceAct,
    blocks: Vec<Block>,
    /// the last plane's channels and side
    c: usize,
    end: usize,
    mean: CudaSlice<f32>,
    zero: CudaSlice<f32>,
    /// MobileNetV3's hidden regressor layer (Hardswish after it)
    hidden: Option<(Buf, CudaSlice<f32>, usize)>,
    head: (Buf, CudaSlice<f32>),
    classes: usize,
}

fn out_side(h: usize, k: usize, s: usize) -> usize {
    (h + 2 * (k / 2) - k) / s + 1
}

impl MobileNet {
    /// `arch` reading `side` x `side` pictures, its Linear `heads` side by
    /// side (MobileNetV3's `linear_reg` is its two-layer regressor).
    pub(super) fn load(
        rd: &mut Reader<'_>,
        class: FaceClass,
        arch: Arch,
        side: usize,
        heads: &[&str],
    ) -> Result<Self, GpuModelError> {
        let mut blocks = Vec::new();
        let mut h;
        let (stem, stem_cout, stem_act, c);
        let conv = |rd: &mut Reader<'_>,
                    w: &str,
                    bn: Option<&str>,
                    b: Option<&str>,
                    (ci, co, k, s): (usize, usize, usize, usize),
                    act| {
            rd.conv(class, w, bn, b, (ci, co, k, s))
                .map(|cv| Layer::Conv {
                    cv,
                    cin: ci,
                    k,
                    act,
                })
        };
        match arch {
            Arch::V2 => {
                rd.eps = 1e-3;
                stem = rd.stem("features.0.0.weight", "features.0.1", (32, 3, 2))?;
                (stem_cout, stem_act) = (32, FaceAct::Relu6);
                h = out_side(side, 3, 2);
                let mut cin = 32;
                let mut idx = 1;
                for &(t, co, n, s) in &V2 {
                    for r in 0..n {
                        let stride = if r == 0 { s } else { 1 };
                        let hid = cin * t;
                        let p = format!("features.{idx}.conv");
                        let mut layers = Vec::new();
                        rd.eps = 1e-3;
                        let mut j = 0;
                        if t != 1 {
                            layers.push(conv(
                                rd,
                                &format!("{p}.0.0.weight"),
                                Some(&format!("{p}.0.1")),
                                None,
                                (cin, hid, 1, 1),
                                FaceAct::Relu6,
                            )?);
                            j = 1;
                        }
                        layers.push(Layer::Depth {
                            cv: rd.dwconv(
                                &format!("{p}.{j}.0.weight"),
                                &format!("{p}.{j}.1"),
                                (hid, 3, stride),
                            )?,
                            k: 3,
                            act: FaceAct::Relu6,
                        });
                        // the projection's BatchNorm is a plain nn.BatchNorm2d
                        rd.eps = load_eps_default();
                        layers.push(conv(
                            rd,
                            &format!("{p}.{}.weight", j + 1),
                            Some(&format!("{p}.{}", j + 2)),
                            None,
                            (hid, co, 1, 1),
                            FaceAct::None,
                        )?);
                        blocks.push(Block {
                            layers,
                            residual: stride == 1 && cin == co,
                        });
                        h = out_side(h, 3, stride);
                        cin = co;
                        idx += 1;
                    }
                }
                rd.eps = 1e-3;
                blocks.push(Block {
                    layers: vec![conv(
                        rd,
                        "features.18.0.weight",
                        Some("features.18.1"),
                        None,
                        (320, 1280, 1, 1),
                        FaceAct::Relu6,
                    )?],
                    residual: false,
                });
                c = 1280;
            }
            Arch::V3Small | Arch::V3Large => {
                let (table, last): (&[V3Block], usize) = if arch == Arch::V3Large {
                    (&V3_LARGE, 960)
                } else {
                    (&V3_SMALL, 576)
                };
                rd.eps = 1e-3;
                stem = rd.stem("features.0.0.weight", "features.0.1", (16, 3, 2))?;
                (stem_cout, stem_act) = (16, FaceAct::Hardswish);
                h = out_side(side, 3, 2);
                let mut cin = 16;
                for (i, &(k, exp, co, se, hs, stride)) in table.iter().enumerate() {
                    let act = if hs {
                        FaceAct::Hardswish
                    } else {
                        FaceAct::Relu
                    };
                    let p = format!("features.{}.block", i + 1);
                    let mut layers = Vec::new();
                    let mut j = 0;
                    if exp != cin {
                        layers.push(conv(
                            rd,
                            &format!("{p}.0.0.weight"),
                            Some(&format!("{p}.0.1")),
                            None,
                            (cin, exp, 1, 1),
                            act,
                        )?);
                        j = 1;
                    }
                    layers.push(Layer::Depth {
                        cv: rd.dwconv(
                            &format!("{p}.{j}.0.weight"),
                            &format!("{p}.{j}.1"),
                            (exp, k, stride),
                        )?,
                        k,
                        act,
                    });
                    h = out_side(h, k, stride);
                    j += 1;
                    if se {
                        let sq = make_divisible(exp / 4);
                        let fc1 = rd.conv(
                            class,
                            &format!("{p}.{j}.fc1.weight"),
                            None,
                            Some(&format!("{p}.{j}.fc1.bias")),
                            (exp, sq, 1, 1),
                        )?;
                        let fc2 = rd.conv(
                            class,
                            &format!("{p}.{j}.fc2.weight"),
                            None,
                            Some(&format!("{p}.{j}.fc2.bias")),
                            (sq, exp, 1, 1),
                        )?;
                        layers.push(Layer::Se(Box::new(Se {
                            fc1,
                            fc2,
                            c: exp,
                            sq,
                            mean: rd.dev(&vec![1.0 / (h * h) as f32; exp * h * h])?,
                            zero: rd.dev(&vec![0.0; exp])?,
                        })));
                        j += 1;
                    }
                    layers.push(conv(
                        rd,
                        &format!("{p}.{j}.0.weight"),
                        Some(&format!("{p}.{j}.1")),
                        None,
                        (exp, co, 1, 1),
                        FaceAct::None,
                    )?);
                    blocks.push(Block {
                        layers,
                        residual: stride == 1 && cin == co,
                    });
                    cin = co;
                }
                let li = table.len() + 1;
                blocks.push(Block {
                    layers: vec![conv(
                        rd,
                        &format!("features.{li}.0.weight"),
                        Some(&format!("features.{li}.1")),
                        None,
                        (cin, last, 1, 1),
                        FaceAct::Hardswish,
                    )?],
                    residual: false,
                });
                c = last;
            }
            Arch::MobileOneS0 => {
                stem = rd.stem_with(
                    "stage0.reparam_conv.weight",
                    None,
                    Some("stage0.reparam_conv.bias"),
                    (48, 3, 2),
                )?;
                (stem_cout, stem_act) = (48, FaceAct::Relu);
                h = out_side(side, 3, 2);
                let mut cin = 48;
                for (s, &(n, co)) in ONE_S0.iter().enumerate() {
                    for b in 0..n {
                        let stride = if b == 0 { 2 } else { 1 };
                        let p = format!("stage{}", s + 1);
                        let dw = rd.dwconv_bias(
                            &format!("{p}.{}.reparam_conv.weight", 2 * b),
                            &format!("{p}.{}.reparam_conv.bias", 2 * b),
                            (cin, 3, stride),
                        )?;
                        let pw = conv(
                            rd,
                            &format!("{p}.{}.reparam_conv.weight", 2 * b + 1),
                            None,
                            Some(&format!("{p}.{}.reparam_conv.bias", 2 * b + 1)),
                            (cin, co, 1, 1),
                            FaceAct::Relu,
                        )?;
                        blocks.push(Block {
                            layers: vec![
                                Layer::Depth {
                                    cv: dw,
                                    k: 3,
                                    act: FaceAct::Relu,
                                },
                                pw,
                            ],
                            residual: false,
                        });
                        h = out_side(h, 3, stride);
                        cin = co;
                    }
                }
                c = cin;
            }
        }
        rd.eps = load_eps_default();
        let end = h;
        let mean = rd.dev(&vec![1.0 / (end * end) as f32; c * end * end])?;
        let zero = rd.dev(&vec![0.0; c])?;
        let (hidden, head, classes) = if heads == ["linear_reg"] && rd.has("linear_reg.0.weight") {
            let ((hw, hb), hc) = linear_heads(rd, class, &["linear_reg.0"], c)?;
            let (head, classes) = linear_heads(rd, class, &["linear_reg.2"], hc)?;
            (Some((hw, hb, hc)), head, classes)
        } else {
            let (head, classes) = linear_heads(rd, class, heads, c)?;
            (None, head, classes)
        };
        Ok(Self {
            class,
            side,
            stem,
            stem_cout,
            stem_act,
            blocks,
            c,
            end,
            mean,
            zero,
            hidden,
            head,
            classes,
        })
    }

    /// The heads' outputs [n][their columns side by side] for `n` u8
    /// pictures [n][side][side][3] read through `norm`.
    pub(super) fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        pics: &CudaSlice<u8>,
        n: usize,
        norm: &PdFaceStem,
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        let cl = self.class;
        let alloc = |h: usize, c: usize| pool.take(exec, cl, n * h * h * c);
        let mut h = out_side(self.side, 3, self.stem.stride);
        let mut c = self.stem_cout;
        let mut x = alloc(h, c)?;
        exec.face_stem(
            FaceConvOp::new(
                cl,
                FaceIn::U8 {
                    data: pics,
                    n,
                    h: self.side,
                    w: self.side,
                    pitch: self.side * 3,
                },
                3,
                FPlane::F32(&self.stem.w),
                c,
                3,
                self.stem.stride,
                Some(&self.stem.b),
                self.stem_act,
                (x.m(), Nhwc::dense(n, h, h, c)),
            ),
            norm,
        )?;
        for b in &self.blocks {
            let (bh, bc) = (h, c);
            let mut cur: Option<Plane<'_>> = None;
            let last = b.layers.len() - 1;
            for (li, layer) in b.layers.iter().enumerate() {
                let src = cur.as_ref().map_or(x.p(), |p| p.p());
                let y = match layer {
                    Layer::Conv { cv, cin, k, act } => {
                        let ho = out_side(h, *k, cv.stride);
                        let mut y = alloc(ho, cv.cout)?;
                        let mut o = op(
                            cl,
                            src,
                            Nhwc::dense(n, h, h, *cin),
                            *cin,
                            cv,
                            *k,
                            *act,
                            (y.m(), Nhwc::dense(n, ho, ho, cv.cout)),
                        );
                        if li == last && b.residual {
                            o.res = Some((x.p(), Nhwc::dense(n, bh, bh, bc), FaceRes::Strided(1)));
                        }
                        exec.face_conv(o)?;
                        (h, c) = (ho, cv.cout);
                        y
                    }
                    Layer::Depth { cv, k, act } => {
                        let ho = out_side(h, *k, cv.stride);
                        let mut y = alloc(ho, c)?;
                        exec.face_dwconv(FaceConvOp::new(
                            cl,
                            FaceIn::Plane(src, Nhwc::dense(n, h, h, c)),
                            c,
                            FPlane::F32(&cv.w),
                            c,
                            *k,
                            cv.stride,
                            Some(&cv.b),
                            *act,
                            (y.m(), Nhwc::dense(n, ho, ho, c)),
                        ))?;
                        h = ho;
                        y
                    }
                    Layer::Se(se) => {
                        let Se {
                            fc1,
                            fc2,
                            c: sc,
                            sq,
                            mean,
                            zero,
                        } = &**se;
                        let mut m = pool.take(exec, cl, n * sc)?;
                        let mut o = FaceConvOp::new(
                            cl,
                            FaceIn::Plane(src, Nhwc::dense(n, h, h, *sc)),
                            *sc,
                            FPlane::F32(mean),
                            *sc,
                            h,
                            1,
                            Some(zero),
                            FaceAct::None,
                            (m.m(), Nhwc::dense(n, 1, 1, *sc)),
                        );
                        o.pad = 0;
                        exec.face_dwconv(o)?;
                        let mut q = pool.take(exec, cl, n * sq)?;
                        exec.face_conv(op(
                            cl,
                            m.p(),
                            Nhwc::dense(n, 1, 1, *sc),
                            *sc,
                            fc1,
                            1,
                            FaceAct::Relu,
                            (q.m(), Nhwc::dense(n, 1, 1, *sq)),
                        ))?;
                        let mut g = exec.alloc(n * sc)?;
                        exec.face_conv(op(
                            cl,
                            q.p(),
                            Nhwc::dense(n, 1, 1, *sq),
                            *sq,
                            fc2,
                            1,
                            FaceAct::Hardsigmoid,
                            (FPlaneMut::F32(&mut g), Nhwc::dense(n, 1, 1, *sc)),
                        ))?;
                        let mut y = alloc(h, *sc)?;
                        exec.face_scale(src, &g, y.m(), (n, h * h, *sc))?;
                        y
                    }
                };
                cur = Some(y);
            }
            x = cur.expect("a block of one or more layers");
        }
        // the global mean: a depthwise conv as wide as the plane
        let (cc, end) = (self.c, self.end);
        let mut v = pool.take(exec, cl, n * cc)?;
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::Plane(x.p(), Nhwc::dense(n, end, end, cc)),
            cc,
            FPlane::F32(&self.mean),
            cc,
            end,
            1,
            Some(&self.zero),
            FaceAct::None,
            (v.m(), Nhwc::dense(n, 1, 1, cc)),
        );
        o.pad = 0;
        exec.face_dwconv(o)?;
        let (mut v, mut vc) = (v, cc);
        if let Some((hw, hb, hc)) = &self.hidden {
            let hp = hb.len();
            let mut z = pool.take(exec, cl, n * hp)?;
            exec.face_conv(FaceConvOp::new(
                cl,
                FaceIn::Plane(v.p(), Nhwc::dense(n, 1, 1, vc)),
                vc,
                hw.p(),
                hp,
                1,
                1,
                Some(hb),
                FaceAct::Hardswish,
                (z.m(), Nhwc::dense(n, 1, 1, hp)),
            ))?;
            debug_assert_eq!(hp, *hc);
            (v, vc) = (z, hp);
        }
        let cp = self.head.1.len();
        let mut logits = exec.alloc(n * cp)?;
        exec.face_conv(FaceConvOp::new(
            cl,
            FaceIn::Plane(v.p(), Nhwc::dense(n, 1, 1, vc)),
            vc,
            self.head.0.p(),
            cp,
            1,
            1,
            Some(&self.head.1),
            FaceAct::None,
            (FPlaneMut::F32(&mut logits), Nhwc::dense(n, 1, 1, cp)),
        ))?;
        let l = exec.to_host(&logits)?;
        Ok((0..n)
            .map(|i| l[i * cp..i * cp + self.classes].to_vec())
            .collect())
    }
}

/// torchvision's `_make_divisible(v, 8)`: the nearest multiple of 8, never
/// below 90 % of `v`.
fn make_divisible(v: usize) -> usize {
    let mut n = ((v + 4) / 8 * 8).max(8);
    if (n as f64) < 0.9 * v as f64 {
        n += 8;
    }
    n
}

fn load_eps_default() -> f32 {
    super::load::BN_EPS
}
