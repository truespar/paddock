//! Qualcomm's FaceAttribNet (AI Hub "Facial-Attribute-Detection") - five
//! binary heads over a 128 x 128 face: left / right eye open, eyeglasses,
//! mask, sunglasses. The trunk is FaceAttribNet(64, [2, 6, 3]): a head block
//! (3 x 3 conv + BN + PReLU, then two branches of grouped 3 x 3 convs and
//! 1 x 1 convs), three stages of a downsample block and normal blocks, every
//! grouped conv 32 input channels a group. Each attribute head reads the
//! 16 x 16 and 8 x 8 features: a grouped 3 x 3 / 2 of the first, concatenated
//! with the second, another grouped 3 x 3 / 2, a 1 x 1, the 4 x 4 mean and
//! the classifier.
//!
//! Every grouped conv is one launch (slot 1038, the group on the grid's z);
//! the head's concat never materializes - its grouped conv runs as two
//! launches, the groups over the first branch and the groups over the 8 x 8
//! features, into the two halves of one plane. The 4 x 4 mean and the
//! classifier are one 4 x 4 conv whose taps each carry the classifier / 16.
//! PReLU here is nn.PReLU(): one slope a layer, broadcast to its channels.

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::{Buf, ConvF32, GpuModelError, Pool};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, Nhwc,
    PdFaceStem,
};

/// The input side.
pub(super) const SIDE: usize = 128;
/// The attribute heads in the net's (and the output's) order.
pub(super) const HEADS: [&str; 5] = [
    "left_openness",
    "right_openness",
    "eyeglasses",
    "mask",
    "sunglasses",
];
const GROUP_IN: usize = 32;

/// A conv with its BatchNorm folded, `groups` groups of `cin` -> `cout`
/// (one group's), `[groups * cout][k][k][cin]`; the PReLU after it, if any.
struct Gc {
    w: Buf,
    b: Option<CudaSlice<f32>>,
    alpha: Option<CudaSlice<f32>>,
    cin: usize,
    cout: usize,
    groups: usize,
    k: usize,
    stride: usize,
}

impl Gc {
    /// `<p>.conv.weight` (+ `<p>.norm`, `<p>.activ` when the checkpoint has
    /// them): a Conv2dBlock.
    fn load(
        rd: &mut Reader<'_>,
        class: FaceClass,
        p: &str,
        (cin_all, cout_all, k, stride, groups): (usize, usize, usize, usize, usize),
    ) -> Result<Self, GpuModelError> {
        let cin = cin_all / groups;
        let bn = format!("{p}.norm");
        let has_bn = rd.has(&format!("{bn}.running_mean"));
        let (w, b) = rd.conv_host(
            &format!("{p}.conv.weight"),
            has_bn.then_some(bn.as_str()),
            None,
            (cin, cout_all, k),
        )?;
        let alpha = prelu(rd, &format!("{p}.activ"), cout_all)?;
        Ok(Self {
            w: rd.wdev(&w, class, p)?,
            b: if has_bn { Some(rd.dev(&b)?) } else { None },
            alpha,
            cin,
            cout: cout_all / groups,
            groups,
            k,
            stride,
        })
    }

    /// Its op over `x` (window `ig`) into `out`; `act` is the conv's own
    /// PReLU when it has one.
    fn op<'a>(
        &'a self,
        cl: FaceClass,
        x: FPlane<'a>,
        ig: Nhwc,
        out: (FPlaneMut<'a>, Nhwc),
    ) -> FaceConvOp<'a> {
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::Plane(x, ig),
            self.cin,
            self.w.p(),
            self.cout,
            self.k,
            self.stride,
            self.b.as_ref(),
            if self.alpha.is_some() {
                FaceAct::Prelu
            } else {
                FaceAct::None
            },
            out,
        );
        o.alpha = self.alpha.as_ref();
        o
    }

    fn run(&self, exec: &GpuExecutor, o: FaceConvOp<'_>) -> Result<(), GpuModelError> {
        if self.groups > 1 {
            exec.face_conv_groups(o, self.groups)?;
        } else {
            exec.face_conv(o)?;
        }
        Ok(())
    }
}

/// nn.PReLU()'s one slope, broadcast to `c` channels (None when `<p>` has
/// no PReLU).
fn prelu(rd: &mut Reader<'_>, p: &str, c: usize) -> Result<Option<CudaSlice<f32>>, GpuModelError> {
    let name = format!("{p}.weight");
    if !rd.has(&name) {
        return Ok(None);
    }
    let a = rd.f32s(&name, &[1])?;
    Ok(Some(rd.dev(&vec![a[0]; c])?))
}

/// A two-branch block: `out = act(main(x) + short)`, where `short` is the
/// second branch (or the input itself when it has none).
struct Block {
    main: Vec<Gc>,
    short: Vec<Gc>,
    alpha: CudaSlice<f32>,
}

struct Head {
    b1g: Gc,
    b1c: Gc,
    /// the concat's grouped conv, split at the concat: the groups over the
    /// first branch's 128 channels, then those over the 512 features
    b2g: (Gc, Gc),
    b2c: Gc,
    /// the 4 x 4 mean + classifier as one 4 x 4 conv, 2 -> 8 columns
    cls: (Buf, CudaSlice<f32>),
}

pub(super) struct FaceAttribNet {
    class: FaceClass,
    stem: ConvF32,
    stem_alpha: CudaSlice<f32>,
    /// the head block, then the stages' blocks
    blocks: Vec<Block>,
    heads: Vec<Head>,
}

const CLS: usize = 8;
/// The block that reads fea3: the head block, then stages of 2 and 6.
const FEA3_NEXT: usize = 1 + 2 + 6;

impl FaceAttribNet {
    pub(super) fn load(rd: &mut Reader<'_>, class: FaceClass) -> Result<Self, GpuModelError> {
        let g = |c: usize| c / GROUP_IN;
        let stem = rd.stem("head.conv.conv.weight", "head.conv.norm", (64, 3, 1))?;
        let stem_alpha = prelu(rd, "head.conv.activ", 64)?
            .ok_or_else(|| GpuModelError::MissingMeta("faceattribnet head.conv.activ".into()))?;
        let block_alpha = |rd: &mut Reader<'_>, p: &str, c: usize| {
            prelu(rd, &format!("{p}.activ"), c)?
                .ok_or_else(|| GpuModelError::MissingMeta(format!("faceattribnet {p}.activ")))
        };
        let mut blocks = Vec::new();
        let c = 64;
        blocks.push(Block {
            main: vec![
                Gc::load(rd, class, "head.bran1.0", (c, c, 3, 2, g(c)))?,
                Gc::load(rd, class, "head.bran1.1", (c, c, 1, 1, 1))?,
                Gc::load(rd, class, "head.bran1.2", (c, c, 3, 1, g(c)))?,
                Gc::load(rd, class, "head.bran1.3", (c, c, 1, 1, 1))?,
            ],
            short: vec![
                Gc::load(rd, class, "head.bran2.0", (c, c, 3, 2, g(c)))?,
                Gc::load(rd, class, "head.bran2.1", (c, c, 1, 1, 1))?,
            ],
            alpha: block_alpha(rd, "head", c)?,
        });
        let mut c = 64;
        for (s, n) in [2, 6, 3].into_iter().enumerate() {
            let p = format!("main_module.{s}.0");
            blocks.push(Block {
                main: vec![
                    Gc::load(rd, class, &format!("{p}.bran2.0"), (c, 4 * c, 3, 2, g(c)))?,
                    Gc::load(rd, class, &format!("{p}.bran2.1"), (4 * c, 2 * c, 1, 1, 1))?,
                    Gc::load(
                        rd,
                        class,
                        &format!("{p}.bran2.2"),
                        (2 * c, 4 * c, 3, 1, g(c)),
                    )?,
                    Gc::load(rd, class, &format!("{p}.bran2.3"), (4 * c, 2 * c, 1, 1, 1))?,
                ],
                short: vec![
                    Gc::load(rd, class, &format!("{p}.bran1.0"), (c, 2 * c, 3, 2, g(c)))?,
                    Gc::load(rd, class, &format!("{p}.bran1.1"), (2 * c, 2 * c, 1, 1, 1))?,
                ],
                alpha: block_alpha(rd, &p, 2 * c)?,
            });
            c *= 2;
            for j in 1..n {
                let p = format!("main_module.{s}.{j}");
                blocks.push(Block {
                    main: vec![
                        Gc::load(rd, class, &format!("{p}.model.0"), (c, 2 * c, 3, 1, g(c)))?,
                        Gc::load(rd, class, &format!("{p}.model.1"), (2 * c, c, 1, 1, 1))?,
                        Gc::load(rd, class, &format!("{p}.model.2"), (c, 2 * c, 3, 1, g(c)))?,
                        Gc::load(rd, class, &format!("{p}.model.3"), (2 * c, c, 1, 1, 1))?,
                    ],
                    short: Vec::new(),
                    alpha: block_alpha(rd, &p, c)?,
                });
            }
        }
        let mut heads = Vec::new();
        for h in HEADS {
            // the concat's grouped conv (640 -> 320, 20 groups) split at the
            // concat: groups 0..4 read the first branch, 4..20 the 8 x 8
            // features (16 output channels a group)
            let (w, _) = rd.conv_host(
                &format!("{h}_bran2_gconv.conv.weight"),
                None,
                None,
                (32, 320, 3),
            )?;
            let cut = 4 * 16 * 9 * 32;
            let part =
                |rd: &mut Reader<'_>, w: &[f32], groups: usize| -> Result<Gc, GpuModelError> {
                    Ok(Gc {
                        w: rd.wdev(w, class, h)?,
                        b: None,
                        alpha: None,
                        cin: 32,
                        cout: 16,
                        groups,
                        k: 3,
                        stride: 2,
                    })
                };
            let b2g = (part(rd, &w[..cut], 4)?, part(rd, &w[cut..], 16)?);
            let fw = rd.f32s(&format!("{h}_cls.weight"), &[2, 128])?;
            let fb = rd.f32s(&format!("{h}_cls.bias"), &[2])?;
            // [8][4][4][128]: each tap the classifier / 16, columns 2..8 zero
            let mut w = vec![0f32; CLS * 16 * 128];
            for o in 0..2 {
                for t in 0..16 {
                    for i in 0..128 {
                        w[(o * 16 + t) * 128 + i] = fw[o * 128 + i] / 16.0;
                    }
                }
            }
            let mut b = vec![0f32; CLS];
            b[..2].copy_from_slice(&fb);
            heads.push(Head {
                b1g: Gc::load(rd, class, &format!("{h}_bran1_gconv"), (256, 128, 3, 2, 8))?,
                b1c: Gc::load(rd, class, &format!("{h}_bran1_conv"), (128, 128, 1, 1, 1))?,
                b2g,
                b2c: Gc::load(rd, class, &format!("{h}_bran2_conv"), (320, 128, 1, 1, 1))?,
                cls: (rd.wdev(&w, class, h)?, rd.dev(&b)?),
            });
        }
        Ok(Self {
            class,
            stem,
            stem_alpha,
            blocks,
            heads,
        })
    }

    /// The heads' logits [n][5][2] for `n` u8 RGB pictures [n][128][128][3].
    pub(super) fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        pics: &CudaSlice<u8>,
        n: usize,
    ) -> Result<Vec<[[f32; 2]; 5]>, GpuModelError> {
        let cl = self.class;
        let alloc = |h: usize, c: usize| pool.take(exec, cl, n * h * h * c);
        // (u / 255 - 0.5) / 0.50196078, folded into one affine of the u8
        let norm = PdFaceStem {
            mean: [127.5; 3],
            inv_std: [1.0 / (0.501_960_78 * 255.0); 3],
            perm: [0, 1, 2],
        };
        let mut x = alloc(SIDE, 64)?;
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::U8 {
                data: pics,
                n,
                h: SIDE,
                w: SIDE,
                pitch: SIDE * 3,
            },
            3,
            FPlane::F32(&self.stem.w),
            64,
            3,
            1,
            Some(&self.stem.b),
            FaceAct::Prelu,
            (x.m(), Nhwc::dense(n, SIDE, SIDE, 64)),
        );
        o.alpha = Some(&self.stem_alpha);
        exec.face_stem(o, &norm)?;
        let (mut h, mut c) = (SIDE, 64);
        let mut fea3 = None;
        for (bi, b) in self.blocks.iter().enumerate() {
            // the shortcut branch first (or the input itself)
            let ho = (h + 2 - 3) / b.main[0].stride + 1;
            let co = b.main[3].cout;
            let short = if b.short.is_empty() {
                None
            } else {
                let s0 = &b.short[0];
                let mut t = alloc(ho, s0.cout * s0.groups)?;
                s0.run(
                    exec,
                    s0.op(
                        cl,
                        x.p(),
                        Nhwc::dense(n, h, h, c),
                        (t.m(), Nhwc::dense(n, ho, ho, s0.cout * s0.groups)),
                    ),
                )?;
                let s1 = &b.short[1];
                let mut s = alloc(ho, co)?;
                s1.run(
                    exec,
                    s1.op(
                        cl,
                        t.p(),
                        Nhwc::dense(n, ho, ho, s0.cout * s0.groups),
                        (s.m(), Nhwc::dense(n, ho, ho, co)),
                    ),
                )?;
                Some(s)
            };
            let mut cur = (h, c);
            let mut t: Option<super::Plane<'_>> = None;
            for (i, m) in b.main[..3].iter().enumerate() {
                let hi = cur.0;
                let ho_i = (hi + 2 * (m.k / 2) - m.k) / m.stride + 1;
                let cw = m.cout * m.groups;
                let mut y = alloc(ho_i, cw)?;
                let src = if i == 0 {
                    x.p()
                } else {
                    t.as_ref().expect("plane").p()
                };
                m.run(
                    exec,
                    m.op(
                        cl,
                        src,
                        Nhwc::dense(n, hi, hi, cur.1),
                        (y.m(), Nhwc::dense(n, ho_i, ho_i, cw)),
                    ),
                )?;
                t = Some(y);
                cur = (ho_i, cw);
            }
            // the last 1 x 1: BN, the shortcut added, the block's PReLU
            let m = &b.main[3];
            let mut y = alloc(ho, co)?;
            let tp = t.expect("plane");
            let mut o = m.op(
                cl,
                tp.p(),
                Nhwc::dense(n, ho, ho, cur.1),
                (y.m(), Nhwc::dense(n, ho, ho, co)),
            );
            o.res = Some(match &short {
                Some(s) => (s.p(), Nhwc::dense(n, ho, ho, co), FaceRes::Strided(1)),
                None => (x.p(), Nhwc::dense(n, h, h, c), FaceRes::Strided(1)),
            });
            o.act2 = FaceAct::Prelu;
            o.alpha = Some(&b.alpha);
            m.run(exec, o)?;
            drop(tp);
            drop(short);
            let prev = std::mem::replace(&mut x, y);
            // fea3, the second stage's output (16 x 16 x 256): the input of
            // the last stage's first block, kept for the heads
            if bi == FEA3_NEXT {
                fea3 = Some(prev);
            }
            h = ho;
            c = co;
        }
        let fea3 = fea3.ok_or_else(|| GpuModelError::Unsupported("faceattribnet stages".into()))?;
        let fea4 = x;
        let (h3, h4) = (SIDE / 8, SIDE / 16);
        let mut logits = exec.alloc(n * HEADS.len() * CLS)?;
        for (hi, hd) in self.heads.iter().enumerate() {
            let mut a = alloc(h4, 128)?;
            hd.b1g.run(
                exec,
                hd.b1g.op(
                    cl,
                    fea3.p(),
                    Nhwc::dense(n, h3, h3, 256),
                    (a.m(), Nhwc::dense(n, h4, h4, 128)),
                ),
            )?;
            let mut a1 = alloc(h4, 128)?;
            hd.b1c.run(
                exec,
                hd.b1c.op(
                    cl,
                    a.p(),
                    Nhwc::dense(n, h4, h4, 128),
                    (a1.m(), Nhwc::dense(n, h4, h4, 128)),
                ),
            )?;
            drop(a);
            let h5 = h4 / 2;
            let mut g2 = alloc(h5, 320)?;
            hd.b2g.0.run(
                exec,
                hd.b2g.0.op(
                    cl,
                    a1.p(),
                    Nhwc::dense(n, h4, h4, 128),
                    (g2.m(), Nhwc::dense(n, h5, h5, 320)),
                ),
            )?;
            hd.b2g.1.run(
                exec,
                hd.b2g.1.op(
                    cl,
                    fea4.p(),
                    Nhwc::dense(n, h4, h4, 512),
                    (g2.m(), Nhwc::dense(n, h5, h5, 320).at(64)),
                ),
            )?;
            drop(a1);
            let mut z = alloc(h5, 128)?;
            hd.b2c.run(
                exec,
                hd.b2c.op(
                    cl,
                    g2.p(),
                    Nhwc::dense(n, h5, h5, 320),
                    (z.m(), Nhwc::dense(n, h5, h5, 128)),
                ),
            )?;
            drop(g2);
            let mut o = FaceConvOp::new(
                cl,
                FaceIn::Plane(z.p(), Nhwc::dense(n, h5, h5, 128)),
                128,
                hd.cls.0.p(),
                CLS,
                h5,
                1,
                Some(&hd.cls.1),
                FaceAct::None,
                (
                    FPlaneMut::F32(&mut logits),
                    Nhwc::dense(n, 1, 1, HEADS.len() * CLS).at(hi * CLS),
                ),
            );
            o.pad = 0;
            exec.face_conv(o)?;
        }
        let l = exec.to_host(&logits)?;
        Ok((0..n)
            .map(|i| {
                std::array::from_fn(|hi| {
                    let b = (i * HEADS.len() + hi) * CLS;
                    [l[b], l[b + 1]]
                })
            })
            .collect())
    }
}
