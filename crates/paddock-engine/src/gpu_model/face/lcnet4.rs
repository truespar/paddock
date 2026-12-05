//! PP-LCNetV4 - PP-OCRv6's backbone (PaddlePaddle, Apache-2.0) as
//! transformers 5.24.1 lays it out, for the MRZ read's detector and
//! recognizer. The large stem: a 3 x 3 / 2, then a 2 x 2 max pool beside a
//! 2 x 2 -> 2 x 2 branch, both over the zero row and column an F.pad adds at
//! the bottom / right, concatenated (pool first), a 3 x 3 / 2 and a 1 x 1 -
//! all conv + BatchNorm + ReLU. Then stages of depthwise-separable blocks: a
//! depthwise 3 x 3 (its own bias and no BatchNorm when the block keeps its
//! shape, else BatchNorm; the recognizer halves rows only, (2, 1)), an
//! optional squeeze-and-excitation (mean, 1 x 1 + ReLU, 1 x 1 + Hardsigmoid,
//! x * g), a 1 x 1 to 2 c + GELU and a 1 x 1 to the block's width - plus,
//! when the block keeps its shape, the depthwise (+ SE) output added back.
//! No learnable affine blocks in either model's config.
//!
//! The input is a plane of normalized pixels, 3 channels padded to 8 (the
//! implicit GEMM reads 16-byte channel runs).

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::{Conv, ConvF32, GpuModelError, Plane, Pool};
use crate::gpu::{
    ConvGeom, FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor,
    LayoutOp, Nhwc, PdFaceStem,
};

/// The channels a picture plane carries (3 used).
pub(super) const IN_C: usize = 8;

/// u8 BGR pixels [n][h][w][3] to a picture plane: (x - mean) * inv_std per
/// channel (the slot-1029 stem as a 1 x 1 identity), 3 channels of 8.
pub(super) struct PixelStem {
    w: CudaSlice<f32>,
    b: CudaSlice<f32>,
    norm: PdFaceStem,
}

impl PixelStem {
    pub(super) fn new(
        rd: &mut Reader<'_>,
        mean: [f32; 3],
        inv_std: [f32; 3],
    ) -> Result<Self, GpuModelError> {
        let mut w = vec![0f32; IN_C * 3];
        for c in 0..3 {
            w[c * 3 + c] = 1.0;
        }
        Ok(Self {
            w: rd.dev(&w)?,
            b: rd.dev(&[0f32; IN_C])?,
            norm: PdFaceStem {
                mean,
                inv_std,
                perm: [0, 1, 2],
            },
        })
    }

    pub(super) fn run(
        &self,
        exec: &GpuExecutor,
        class: FaceClass,
        px: &CudaSlice<u8>,
        (n, h, w): (usize, usize, usize),
        out: FPlaneMut<'_>,
    ) -> Result<(), GpuModelError> {
        let mut o = FaceConvOp::new(
            class,
            FaceIn::U8 {
                data: px,
                n,
                h,
                w,
                pitch: w * 3,
            },
            3,
            FPlane::F32(&self.w),
            IN_C,
            1,
            1,
            Some(&self.b),
            FaceAct::None,
            (out, Nhwc::dense(n, h, w, IN_C)),
        );
        o.pad = 0;
        exec.face_stem(o, &self.norm)?;
        Ok(())
    }
}

/// A block: (kernel, in, out, (row stride, column stride), SE).
pub(super) type BlockCfg = (usize, usize, usize, (usize, usize), bool);

/// PP-OCRv6 medium det's stages (its config.json `block_configs`).
pub(super) const DET_STAGES: [&[BlockCfg]; 4] = [
    &[(3, 128, 128, (1, 1), true), (3, 128, 128, (1, 1), false)],
    &[
        (3, 128, 256, (2, 2), false),
        (3, 256, 256, (1, 1), true),
        (3, 256, 256, (1, 1), false),
    ],
    &[
        (3, 256, 512, (2, 2), false),
        (3, 512, 512, (1, 1), true),
        (3, 512, 512, (1, 1), false),
        (3, 512, 512, (1, 1), true),
        (3, 512, 512, (1, 1), false),
    ],
    &[
        (3, 512, 896, (2, 2), false),
        (3, 896, 896, (1, 1), true),
        (3, 896, 896, (1, 1), false),
    ],
];

/// PP-OCRv6 medium rec's stages: rows halve twice more, columns never.
pub(super) const REC_STAGES: [&[BlockCfg]; 4] = [
    &[(3, 128, 128, (1, 1), true)],
    &[
        (3, 128, 256, (1, 1), false),
        (3, 256, 256, (1, 1), false),
        (3, 256, 256, (1, 1), true),
    ],
    &[
        (3, 256, 512, (2, 1), false),
        (3, 512, 512, (1, 1), true),
        (3, 512, 512, (1, 1), false),
        (3, 512, 512, (1, 1), true),
        (3, 512, 512, (1, 1), false),
        (3, 512, 512, (1, 1), true),
        (3, 512, 512, (1, 1), false),
    ],
    &[
        (3, 512, 768, (2, 1), false),
        (3, 768, 768, (1, 1), true),
        (3, 768, 768, (1, 1), false),
    ],
];

struct Se {
    fc1: Conv,
    fc2: Conv,
    sq: usize,
}

struct Block {
    k: usize,
    cin: usize,
    cout: usize,
    stride: (usize, usize),
    dw: ConvF32,
    se: Option<Se>,
    c1: Conv,
    c2: Conv,
    residual: bool,
}

/// A feature map the backbone hands on: [n][h][w][c] dense.
pub(super) struct Feat<'p> {
    pub(super) x: Plane<'p>,
    pub(super) h: usize,
    pub(super) w: usize,
    pub(super) c: usize,
}

pub(super) struct Lcnet4 {
    class: FaceClass,
    stem1: Conv,
    stem2a: Conv,
    stem2b: Conv,
    stem3: Conv,
    stem4: Conv,
    stages: Vec<Vec<Block>>,
}

/// The output side of a k-tap conv padded `pad` both ends at `s`.
fn side(x: usize, k: usize, pad: usize, s: usize) -> usize {
    (x + 2 * pad - k) / s + 1
}

/// The stem's 2 x 2 convs: no padding but the F.pad row / column at the end.
const TWO: ConvGeom = ConvGeom {
    kh: 2,
    kw: 2,
    sh: 1,
    sw: 1,
    pad_t: 0,
    pad_l: 0,
    pad_b: 1,
    pad_r: 1,
};

impl Lcnet4 {
    /// The backbone under `rd`'s prefix (`model.backbone.encoder.` in both
    /// PP-OCRv6 checkpoints), its stages `stages`.
    pub(super) fn load(
        rd: &mut Reader<'_>,
        class: FaceClass,
        stages: &[&[BlockCfg]],
    ) -> Result<Self, GpuModelError> {
        let p = "convolution";
        let cbr = |rd: &mut Reader<'_>, n: &str, (ci, co, k): (usize, usize, usize)| {
            rd.conv(
                class,
                &format!("{p}.{n}.convolution.weight"),
                Some(&format!("{p}.{n}.normalization")),
                None,
                (ci, co, k, 1),
            )
        };
        // stem1 reads the 8-channel picture plane: its 3 channels' weights,
        // zeros for the rest
        let (w3, b1) = rd.conv_host(
            &format!("{p}.stem1.convolution.weight"),
            Some(&format!("{p}.stem1.normalization")),
            None,
            (3, 64, 3),
        )?;
        let mut w8 = vec![0f32; 64 * 9 * IN_C];
        for (i, v) in w3.iter().enumerate() {
            w8[i / 3 * IN_C + i % 3] = *v;
        }
        let stem1 = Conv {
            w: rd.wdev(&w8, class, "lcnet stem1")?,
            b: rd.dev(&b1)?,
            cout: 64,
            stride: 2,
        };
        let stem2a = cbr(rd, "stem2a", (64, 32, 2))?;
        let stem2b = cbr(rd, "stem2b", (32, 64, 2))?;
        let mut stem3 = cbr(rd, "stem3", (128, 64, 3))?;
        stem3.stride = 2;
        let stem4 = cbr(rd, "stem4", (64, 128, 1))?;
        let mut out = Vec::new();
        for (s, cfg) in stages.iter().enumerate() {
            let mut blocks = Vec::new();
            for (b, &(k, cin, cout, stride, se)) in cfg.iter().enumerate() {
                let q = format!("blocks.{s}.blocks.{b}");
                let keep = stride == (1, 1) && cin == cout;
                let dw = if keep {
                    rd.dwconv_rect(
                        &format!("{q}.token_conv.weight"),
                        None,
                        Some(&format!("{q}.token_conv.bias")),
                        (cin, k, k, 1),
                    )?
                } else {
                    rd.dwconv_rect(
                        &format!("{q}.token_conv.convolution.weight"),
                        Some(&format!("{q}.token_conv.normalization")),
                        None,
                        (cin, k, k, 1),
                    )?
                };
                let se = if se {
                    let sq = cin / 4;
                    let e = format!("{q}.token_squeeze_excitation.convolutions");
                    let fc1 = rd.conv(
                        class,
                        &format!("{e}.0.weight"),
                        None,
                        Some(&format!("{e}.0.bias")),
                        (cin, sq, 1, 1),
                    )?;
                    let fc2 = rd.conv(
                        class,
                        &format!("{e}.2.weight"),
                        None,
                        Some(&format!("{e}.2.bias")),
                        (sq, cin, 1, 1),
                    )?;
                    Some(Se { fc1, fc2, sq })
                } else {
                    None
                };
                let pw = |rd: &mut Reader<'_>, n: &str, ci: usize, co: usize| {
                    rd.conv(
                        class,
                        &format!("{q}.{n}.convolution.weight"),
                        Some(&format!("{q}.{n}.normalization")),
                        None,
                        (ci, co, 1, 1),
                    )
                };
                let c1 = pw(rd, "channel_conv1", cin, 2 * cin)?;
                let c2 = pw(rd, "channel_conv2", 2 * cin, cout)?;
                blocks.push(Block {
                    k,
                    cin,
                    cout,
                    stride,
                    dw,
                    se,
                    c1,
                    c2,
                    residual: keep,
                });
            }
            out.push(blocks);
        }
        Ok(Self {
            class,
            stem1,
            stem2a,
            stem2b,
            stem3,
            stem4,
            stages: out,
        })
    }

    /// The stages' outputs for `n` picture planes [n][h][w][8] - those whose
    /// index is in `keep`, in stage order.
    pub(super) fn forward<'p>(
        &self,
        exec: &GpuExecutor,
        pool: &'p Pool,
        x: FPlane<'_>,
        (n, h, w): (usize, usize, usize),
        keep: &[usize],
    ) -> Result<Vec<Feat<'p>>, GpuModelError> {
        let cl = self.class;
        let take = |len: usize| pool.take(exec, cl, len);
        let conv = |cv: &Conv,
                    input: (FPlane<'_>, Nhwc),
                    cin: usize,
                    k: usize,
                    geom: Option<ConvGeom>,
                    act: FaceAct,
                    out: (FPlaneMut<'_>, Nhwc),
                    res: Option<(FPlane<'_>, Nhwc)>|
         -> Result<(), GpuModelError> {
            let mut o = FaceConvOp::new(
                cl,
                FaceIn::Plane(input.0, input.1),
                cin,
                cv.w.p(),
                cv.cout,
                k,
                cv.stride,
                Some(&cv.b),
                act,
                out,
            );
            o.geom = geom;
            o.res = res.map(|(p, g)| (p, g, FaceRes::Strided(1)));
            exec.face_conv(o)?;
            Ok(())
        };
        // the stem
        let (h1, w1) = (side(h, 3, 1, 2), side(w, 3, 1, 2));
        let mut s1 = take(n * h1 * w1 * 64)?;
        conv(
            &self.stem1,
            (x, Nhwc::dense(n, h, w, IN_C)),
            IN_C,
            3,
            None,
            FaceAct::Relu,
            (s1.m(), Nhwc::dense(n, h1, w1, 64)),
            None,
        )?;
        let g1 = Nhwc::dense(n, h1, w1, 64);
        let mut cat = take(n * h1 * w1 * 128)?;
        let cg = Nhwc::dense(n, h1, w1, 128);
        exec.face_layout(
            LayoutOp::MaxPool {
                kh: 2,
                kw: 2,
                sh: 1,
                sw: 1,
                pad_t: 0,
                pad_l: 0,
                zero_pad: true,
            },
            64,
            (s1.p(), g1),
            (cat.m(), cg),
        )?;
        let mut s2a = take(n * h1 * w1 * 32)?;
        conv(
            &self.stem2a,
            (s1.p(), g1),
            64,
            2,
            Some(TWO),
            FaceAct::Relu,
            (s2a.m(), Nhwc::dense(n, h1, w1, 32)),
            None,
        )?;
        drop(s1);
        conv(
            &self.stem2b,
            (s2a.p(), Nhwc::dense(n, h1, w1, 32)),
            32,
            2,
            Some(TWO),
            FaceAct::Relu,
            (cat.m(), cg.at(64)),
            None,
        )?;
        drop(s2a);
        let (mut h, mut w) = (side(h1, 3, 1, 2), side(w1, 3, 1, 2));
        let mut s3 = take(n * h * w * 64)?;
        conv(
            &self.stem3,
            (cat.p(), cg),
            128,
            3,
            None,
            FaceAct::Relu,
            (s3.m(), Nhwc::dense(n, h, w, 64)),
            None,
        )?;
        drop(cat);
        let mut x0 = take(n * h * w * 128)?;
        conv(
            &self.stem4,
            (s3.p(), Nhwc::dense(n, h, w, 64)),
            64,
            1,
            None,
            FaceAct::Relu,
            (x0.m(), Nhwc::dense(n, h, w, 128)),
            None,
        )?;
        drop(s3);
        // the current plane: owned, or a kept stage output (read in place)
        let mut c = 128;
        let mut feats: Vec<Feat<'p>> = Vec::new();
        let mut own = Some(x0);
        for (si, stage) in self.stages.iter().enumerate() {
            for b in stage {
                debug_assert_eq!(b.cin, c);
                let xin = match &own {
                    Some(p) => p.p(),
                    None => feats.last().expect("a kept stage").x.p(),
                };
                let (sh, sw) = b.stride;
                let pad = b.k / 2;
                let (ho, wo) = (side(h, b.k, pad, sh), side(w, b.k, pad, sw));
                let tg = Nhwc::dense(n, ho, wo, b.cin);
                let mut t = take(n * ho * wo * b.cin)?;
                let mut o = FaceConvOp::new(
                    cl,
                    FaceIn::Plane(xin, Nhwc::dense(n, h, w, b.cin)),
                    b.cin,
                    FPlane::F32(&b.dw.w),
                    b.cin,
                    b.k,
                    sh,
                    Some(&b.dw.b),
                    FaceAct::None,
                    (t.m(), tg),
                );
                if sh != sw {
                    o.geom = Some(ConvGeom::centered(b.k, b.k, sh, sw));
                }
                exec.face_dwconv(o)?;
                if let Some(se) = &b.se {
                    t = self.se(exec, pool, se, t, (n, ho, wo, b.cin))?;
                }
                let mut u = take(n * ho * wo * 2 * b.cin)?;
                conv(
                    &b.c1,
                    (t.p(), tg),
                    b.cin,
                    1,
                    None,
                    FaceAct::Gelu,
                    (u.m(), Nhwc::dense(n, ho, wo, 2 * b.cin)),
                    None,
                )?;
                let mut y = take(n * ho * wo * b.cout)?;
                conv(
                    &b.c2,
                    (u.p(), Nhwc::dense(n, ho, wo, 2 * b.cin)),
                    2 * b.cin,
                    1,
                    None,
                    FaceAct::None,
                    (y.m(), Nhwc::dense(n, ho, wo, b.cout)),
                    b.residual.then(|| (t.p(), tg)),
                )?;
                own = Some(y);
                (h, w, c) = (ho, wo, b.cout);
            }
            if keep.contains(&si) {
                let x = own.take().expect("a stage output");
                feats.push(Feat { x, h, w, c });
                if keep.iter().all(|&k| k <= si) {
                    break;
                }
            }
        }
        Ok(feats)
    }

    /// Squeeze-and-excitation over `t` [n][h][w][c]: the plane's mean, fc1 +
    /// ReLU, fc2 + Hardsigmoid (f32), t * g.
    fn se<'p>(
        &self,
        exec: &GpuExecutor,
        pool: &'p Pool,
        se: &Se,
        t: Plane<'p>,
        (n, h, w, c): (usize, usize, usize, usize),
    ) -> Result<Plane<'p>, GpuModelError> {
        let cl = self.class;
        let mut m = pool.take(exec, cl, n * c)?;
        exec.face_layout(
            LayoutOp::Mean,
            c,
            (t.p(), Nhwc::dense(n, h, w, c)),
            (m.m(), Nhwc::dense(n, 1, 1, c)),
        )?;
        let mut q = pool.take(exec, cl, n * se.sq)?;
        exec.face_conv(FaceConvOp::new(
            cl,
            FaceIn::Plane(m.p(), Nhwc::dense(n, 1, 1, c)),
            c,
            se.fc1.w.p(),
            se.sq,
            1,
            1,
            Some(&se.fc1.b),
            FaceAct::Relu,
            (q.m(), Nhwc::dense(n, 1, 1, se.sq)),
        ))?;
        let mut g = exec.alloc(n * c)?;
        exec.face_conv(FaceConvOp::new(
            cl,
            FaceIn::Plane(q.p(), Nhwc::dense(n, 1, 1, se.sq)),
            se.sq,
            se.fc2.w.p(),
            c,
            1,
            1,
            Some(&se.fc2.b),
            FaceAct::Hardsigmoid,
            (FPlaneMut::F32(&mut g), Nhwc::dense(n, 1, 1, c)),
        ))?;
        let mut y = pool.take(exec, cl, n * h * w * c)?;
        exec.face_scale(t.p(), &g, y.m(), (n, h * w, c))?;
        Ok(y)
    }
}
