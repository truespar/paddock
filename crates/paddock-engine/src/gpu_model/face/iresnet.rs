//! IResNet ("IR") face recognizers - ArcFace's backbone family as AdaFace /
//! CVLFace train it (`models/iresnet/model.py`, and InsightFace's
//! arcface_torch naming of the same network, which eDifFIQA ships): a 3x3 stem with BatchNorm
//! and PReLU, four stages of BasicBlockIR (pre-BatchNorm -> 3x3 -> BN ->
//! PReLU -> 3x3 / stride -> BN, plus a MaxPool(1, s) or 1x1 + BN shortcut),
//! then BatchNorm2d -> flatten -> Linear(512 * 7 * 7 -> 512) ->
//! BatchNorm1d(affine=False) at 112 x 112, the embedding taken to unit
//! length.
//!
//! On the device: the block's opening BatchNorm sits BEFORE a zero-padded
//! conv, so it cannot fold into that conv's weights (the padding would see
//! the norm's bias); instead the previous conv's epilogue writes BN(x) as a
//! second output beside x. Every BatchNorm that follows a conv folds into it;
//! the output BatchNorm2d and BatchNorm1d both fold into the Linear (no
//! padding there), which runs as a 1 x 1 conv over a 1 x 1 "image" of
//! 25088 channels - its weight re-laid from PyTorch's (c, h, w) flatten
//! order to the NHWC plane's (h, w, c).

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::{Conv, ConvF32, GpuModelError, Pool, op};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, Nhwc,
    PdFaceStem,
};

/// The crop side these recognizers take.
pub const CROP: usize = 112;

/// The embedding width.
pub const EMBED: usize = 512;

struct Block {
    c1: Conv,
    a1: CudaSlice<f32>,
    c2: Conv,
    shortcut: Option<Conv>,
    /// this block's output BatchNorm for the next block's input, or None on
    /// the last block
    next: Option<(CudaSlice<f32>, CudaSlice<f32>)>,
}

pub(super) struct IResNet {
    class: FaceClass,
    /// the net reads B, G, R (AdaFace's original code and what it trained,
    /// HyperFace's); RGB otherwise (CVLFace's AdaFace, arcface_torch)
    pub(super) bgr: bool,
    stem: ConvF32,
    stem_alpha: CudaSlice<f32>,
    first: (CudaSlice<f32>, CudaSlice<f32>),
    blocks: Vec<Block>,
    fc: Conv,
}

/// (in, depth, units) per stage for a depth (the CVLFace / InsightFace
/// tables; each stage opens at stride 2).
fn stages(layers: usize) -> Option<[(usize, usize, usize); 4]> {
    let u = match layers {
        18 => [2, 2, 2, 2],
        34 => [3, 4, 6, 3],
        50 => [3, 4, 14, 3],
        100 => [3, 13, 30, 3],
        _ => return None,
    };
    Some([
        (64, 64, u[0]),
        (64, 128, u[1]),
        (128, 256, u[2]),
        (256, 512, u[3]),
    ])
}

/// Where each tensor sits in a checkpoint: CVLFace's layout
/// (`input_layer.*`, `body.<i>.res_layer.*`, `output_layer.*`) or
/// InsightFace's arcface_torch one (`conv1`, `layer<s>.<j>.*`, `bn2`, `fc`,
/// `features`) - the same network, its blocks named apart.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    CvlFace,
    ArcfaceTorch,
}

struct Names {
    layout: Layout,
    prefix: String,
}

impl Names {
    fn stem(&self) -> (String, String, String) {
        let p = &self.prefix;
        match self.layout {
            Layout::CvlFace => (
                format!("{p}input_layer.0.weight"),
                format!("{p}input_layer.1"),
                format!("{p}input_layer.2.weight"),
            ),
            Layout::ArcfaceTorch => (
                format!("{p}conv1.weight"),
                format!("{p}bn1"),
                format!("{p}prelu.weight"),
            ),
        }
    }
    /// block `i` (flat), stage `s` unit `j`: (pre-BN, conv1, BN, PReLU,
    /// conv2, BN, shortcut conv, shortcut BN)
    fn block(&self, i: usize, s: usize, j: usize) -> [String; 8] {
        let p = &self.prefix;
        match self.layout {
            Layout::CvlFace => {
                let b = format!("{p}body.{i}");
                [
                    format!("{b}.res_layer.0"),
                    format!("{b}.res_layer.1.weight"),
                    format!("{b}.res_layer.2"),
                    format!("{b}.res_layer.3.weight"),
                    format!("{b}.res_layer.4.weight"),
                    format!("{b}.res_layer.5"),
                    format!("{b}.shortcut_layer.0.weight"),
                    format!("{b}.shortcut_layer.1"),
                ]
            }
            Layout::ArcfaceTorch => {
                let b = format!("{p}layer{}.{j}", s + 1);
                [
                    format!("{b}.bn1"),
                    format!("{b}.conv1.weight"),
                    format!("{b}.bn2"),
                    format!("{b}.prelu.weight"),
                    format!("{b}.conv2.weight"),
                    format!("{b}.bn3"),
                    format!("{b}.downsample.0.weight"),
                    format!("{b}.downsample.1"),
                ]
            }
        }
    }
    /// (BN2d, Linear weight, Linear bias, BN1d)
    fn head(&self) -> [String; 4] {
        let p = &self.prefix;
        match self.layout {
            Layout::CvlFace => [
                format!("{p}output_layer.0"),
                format!("{p}output_layer.3.weight"),
                format!("{p}output_layer.3.bias"),
                format!("{p}output_layer.4"),
            ],
            Layout::ArcfaceTorch => [
                format!("{p}bn2"),
                format!("{p}fc.weight"),
                format!("{p}fc.bias"),
                format!("{p}features"),
            ],
        }
    }
}

impl IResNet {
    /// `prefix` names the backbone in the file (`model.net` for the CVLFace
    /// layout, `base_model` for eDifFIQA's arcface_torch one - read off the
    /// tensor names), `layers` its depth (18 / 34 / 50 / 100).
    pub(super) fn load(
        rd: &mut Reader<'_>,
        class: FaceClass,
        prefix: &str,
        layers: usize,
    ) -> Result<Self, GpuModelError> {
        let st = stages(layers).ok_or_else(|| {
            GpuModelError::Unsupported(format!("IResNet-{layers} is not a depth these nets ship"))
        })?;
        // the names' common head: "model.net." / "base_model." / ""
        let dot = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let layout = if rd.has(&format!("{dot}input_layer.0.weight")) {
            Layout::CvlFace
        } else if rd.has(&format!("{dot}conv1.weight")) {
            Layout::ArcfaceTorch
        } else {
            return Err(GpuModelError::MissingMeta(format!(
                "{}: no IResNet stem under {prefix}",
                rd.what
            )));
        };
        let nm = Names {
            layout,
            prefix: dot,
        };
        let (sw, sb, sa) = nm.stem();
        let stem = rd.stem(&sw, &sb, (64, 3, 1))?;
        let stem_alpha = rd.f32s(&sa, &[64])?;
        let stem_alpha = rd.dev(&stem_alpha)?;
        // (cin, depth, stride, stage, unit)
        let mut specs = Vec::new();
        for (s, &(cin, depth, units)) in st.iter().enumerate() {
            for u in 0..units {
                specs.push(if u == 0 {
                    (cin, depth, 2, s, u)
                } else {
                    (depth, depth, 1, s, u)
                });
            }
        }
        // every block's opening BatchNorm, as the affine the previous conv writes
        let mut pre = Vec::new();
        for (i, &(cin, _, _, s, u)) in specs.iter().enumerate() {
            let (sc, b) = rd.bn(&nm.block(i, s, u)[0], cin)?;
            pre.push((rd.dev(&sc)?, rd.dev(&b)?));
        }
        let mut pre = pre.into_iter();
        let first = pre.next().expect("blocks");
        let mut blocks = Vec::new();
        for (i, &(cin, depth, stride, s, u)) in specs.iter().enumerate() {
            let [_, c1w, c1bn, a1n, c2w, c2bn, scw, scbn] = nm.block(i, s, u);
            let c1 = rd.conv(class, &c1w, Some(&c1bn), None, (cin, depth, 3, 1))?;
            let a1 = rd.f32s(&a1n, &[depth])?;
            let a1 = rd.dev(&a1)?;
            let c2 = rd.conv(class, &c2w, Some(&c2bn), None, (depth, depth, 3, stride))?;
            // CVLFace subsamples a same-width shortcut (MaxPool(1, s));
            // arcface_torch convolves every stage's first one
            let shortcut = if rd.has(&scw) {
                Some(rd.conv(class, &scw, Some(&scbn), None, (cin, depth, 1, stride))?)
            } else if cin == depth {
                None
            } else {
                return Err(GpuModelError::MissingMeta(format!("{}: {scw}", rd.what)));
            };
            blocks.push(Block {
                c1,
                a1,
                c2,
                shortcut,
                next: pre.next(),
            });
        }
        // the head: BN2d(512) -> Linear(25088 -> 512) -> BN1d
        let side = CROP / 16;
        let k = 512 * side * side;
        let [h_bn2, h_w, h_b, h_bn1] = nm.head();
        let (s2, t2) = rd.bn(&h_bn2, 512)?;
        let w = rd.f32s(&h_w, &[EMBED, k])?;
        let b = rd.f32s(&h_b, &[EMBED])?;
        let (s1, t1) = rd.bn(&h_bn1, EMBED)?;
        let hw = side * side;
        let mut wf = vec![0f32; EMBED * k];
        let mut bf = vec![0f32; EMBED];
        for o in 0..EMBED {
            let mut acc = b[o] as f64;
            for c in 0..512 {
                for q in 0..hw {
                    let v = w[o * k + c * hw + q];
                    acc += v as f64 * t2[c] as f64;
                    wf[o * k + q * 512 + c] = v * s2[c] * s1[o];
                }
            }
            bf[o] = (acc as f32) * s1[o] + t1[o];
        }
        let fc = Conv {
            w: rd.wdev(&wf, class, "iresnet linear")?,
            b: rd.dev(&bf)?,
            cout: EMBED,
            stride: 1,
        };
        Ok(Self {
            class,
            bgr: false,
            stem,
            stem_alpha,
            first,
            blocks,
            fc,
        })
    }

    /// Embeddings [n][512] (f32) for `n` aligned RGB u8 crops
    /// [n][112][112][3], read as (x - 127.5) / 127.5 - to unit length when
    /// `unit` (a recognizer's), as the head left them otherwise (a quality
    /// regressor's input).
    pub(super) fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        crops: &CudaSlice<u8>,
        n: usize,
        emb: &mut CudaSlice<f32>,
        unit: bool,
    ) -> Result<(), GpuModelError> {
        let cl = self.class;
        let alloc = |h: usize, c: usize| pool.take(exec, cl, n * h * h * c);
        let mut h = CROP;
        let mut x = alloc(h, 64)?;
        let mut xb = alloc(h, 64)?;
        let stem = PdFaceStem {
            mean: [127.5; 3],
            inv_std: [1.0 / 127.5; 3],
            perm: if self.bgr { [2, 1, 0] } else { [0, 1, 2] },
        };
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::U8 {
                data: crops,
                n,
                h: CROP,
                w: CROP,
                pitch: CROP * 3,
            },
            3,
            FPlane::F32(&self.stem.w),
            64,
            3,
            1,
            Some(&self.stem.b),
            FaceAct::Prelu,
            (x.m(), Nhwc::dense(n, h, h, 64)),
        );
        o.alpha = Some(&self.stem_alpha);
        o.out2 = Some((xb.m(), &self.first.0, &self.first.1));
        exec.face_stem(o, &stem)?;
        let mut c = 64;
        for b in &self.blocks {
            let d = b.c1.cout;
            let ho = h.div_ceil(b.c2.stride);
            let mut t = alloc(h, d)?;
            let mut o = op(
                cl,
                xb.p(),
                Nhwc::dense(n, h, h, c),
                c,
                &b.c1,
                3,
                FaceAct::Prelu,
                (t.m(), Nhwc::dense(n, h, h, d)),
            );
            o.alpha = Some(&b.a1);
            exec.face_conv(o)?;
            let short = match &b.shortcut {
                Some(sc) => {
                    let mut s = alloc(ho, d)?;
                    exec.face_conv(op(
                        cl,
                        x.p(),
                        Nhwc::dense(n, h, h, c),
                        c,
                        sc,
                        1,
                        FaceAct::None,
                        (s.m(), Nhwc::dense(n, ho, ho, d)),
                    ))?;
                    Some(s)
                }
                None => None,
            };
            let mut y = alloc(ho, d)?;
            let mut yb = match &b.next {
                Some(_) => Some(alloc(ho, d)?),
                None => None,
            };
            let mut o = op(
                cl,
                t.p(),
                Nhwc::dense(n, h, h, d),
                d,
                &b.c2,
                3,
                FaceAct::None,
                (y.m(), Nhwc::dense(n, ho, ho, d)),
            );
            o.res = Some(match &short {
                Some(s) => (s.p(), Nhwc::dense(n, ho, ho, d), FaceRes::Strided(1)),
                None => (
                    x.p(),
                    Nhwc::dense(n, h, h, c),
                    FaceRes::Strided(b.c2.stride),
                ),
            });
            if let (Some(yb), Some((s, t))) = (yb.as_mut(), &b.next) {
                o.out2 = Some((yb.m(), s, t));
            }
            exec.face_conv(o)?;
            x = y;
            if let Some(v) = yb {
                xb = v;
            }
            h = ho;
            c = d;
        }
        exec.face_conv(FaceConvOp::new(
            cl,
            FaceIn::Plane(x.p(), Nhwc::dense(n, 1, 1, h * h * c)),
            h * h * c,
            self.fc.w.p(),
            EMBED,
            1,
            1,
            Some(&self.fc.b),
            FaceAct::None,
            (FPlaneMut::F32(emb), Nhwc::dense(n, 1, 1, EMBED)),
        ))?;
        if unit {
            exec.face_l2norm(emb, n, EMBED)?;
        }
        Ok(())
    }
}
