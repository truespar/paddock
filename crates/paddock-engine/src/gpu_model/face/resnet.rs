//! torchvision's ResNet-18 / 34 (BasicBlock) and ResNet-50 (Bottleneck) -
//! the backbone of FairFace and of the head-pose and gaze nets: conv1 7 x 7 /
//! 2 with BN and ReLU, max pool 3 x 3 / 2, four stages of blocks (BasicBlock:
//! 3 x 3 with BN and ReLU, 3 x 3 with BN; Bottleneck: 1 x 1, the 3 x 3
//! carrying the stride, 1 x 1 to four times the width; plus the identity or
//! a 1 x 1 downsample with BN, then ReLU), the global mean, the net's Linear
//! heads side by side. Every BatchNorm folds into its conv; the ReLU after
//! the residual add is the epilogue's second act; the global mean is a
//! depthwise conv whose kernel is the whole plane. The depth is read off the
//! checkpoint (blocks a stage, a conv3 or not). PIPNet reads the last plane
//! itself: its heads are 1 x 1 convs over the 8 x 8 map ([`ResNet::forward_map`]).

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::{Buf, Conv, ConvF32, GpuModelError, Plane, Pool, op};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, Nhwc,
    PdFaceStem,
};

struct Block {
    /// the main path and its kernel sizes (the last conv takes the residual)
    convs: Vec<(Conv, usize)>,
    down: Option<Conv>,
}

pub(super) struct ResNet {
    class: FaceClass,
    stem: ConvF32,
    blocks: Vec<Block>,
    /// each stage's last block
    stage_ends: Vec<usize>,
    mean: CudaSlice<f32>,
    zero: CudaSlice<f32>,
    /// the heads (none for a backbone a bigger net reads stage by stage)
    fc: Option<(Buf, CudaSlice<f32>)>,
    classes: usize,
    side: usize,
}

/// The Linear layers `names` (each `<name>.weight` [out][cin] + bias, or a
/// 1 x 1 conv's [out][cin][1][1]) as one GEMM, their outputs side by side,
/// the columns padded to 8 (the GEMM's stores): the device weights + bias
/// and the real column count.
pub(super) fn linear_heads(
    rd: &mut Reader<'_>,
    class: FaceClass,
    names: &[&str],
    cin: usize,
) -> Result<((Buf, CudaSlice<f32>), usize), GpuModelError> {
    let mut w = Vec::new();
    let mut b = Vec::new();
    for name in names {
        let wn = format!("{name}.weight");
        let shape = rd.shape(&wn);
        let out = shape.first().copied().unwrap_or(0);
        if shape.len() == 4 {
            w.extend(rd.f32s(&wn, &[out, cin, 1, 1])?);
        } else {
            w.extend(rd.f32s(&wn, &[out, cin])?);
        }
        b.extend(rd.f32s(&format!("{name}.bias"), &[out])?);
    }
    let classes = b.len();
    let cp = classes.div_ceil(8) * 8;
    w.resize(cp * cin, 0.0);
    b.resize(cp, 0.0);
    Ok(((rd.wdev(&w, class, names[0])?, rd.dev(&b)?), classes))
}

impl ResNet {
    /// A torchvision ResNet reading `side` x `side` pictures, its Linear
    /// `heads` side by side (none: a backbone read through [`ResNet::taps`]).
    pub(super) fn load(
        rd: &mut Reader<'_>,
        class: FaceClass,
        side: usize,
        heads: &[&str],
    ) -> Result<Self, GpuModelError> {
        let bottleneck = rd.has("layer1.0.conv3.weight");
        let units: Vec<usize> = (1..=4)
            .map(|s| {
                (0..)
                    .take_while(|j| rd.has(&format!("layer{s}.{j}.conv1.weight")))
                    .count()
            })
            .collect();
        if units.contains(&0) {
            return Err(GpuModelError::Unsupported(
                "ResNet: a stage without blocks".into(),
            ));
        }
        let stem = rd.stem("conv1.weight", "bn1", (64, 7, 2))?;
        let mut blocks = Vec::new();
        let mut stage_ends = Vec::new();
        let mut cin = 64;
        for (s, &u) in units.iter().enumerate() {
            let c = 64 << s;
            let cout = if bottleneck { 4 * c } else { c };
            for j in 0..u {
                let p = format!("layer{}.{j}", s + 1);
                let stride = if s > 0 && j == 0 { 2 } else { 1 };
                let mut cv = |i: usize, (ci, co, k, st): (usize, usize, usize, usize)| {
                    rd.conv(
                        class,
                        &format!("{p}.conv{i}.weight"),
                        Some(&format!("{p}.bn{i}")),
                        None,
                        (ci, co, k, st),
                    )
                    .map(|v| (v, k))
                };
                let convs = if bottleneck {
                    vec![
                        cv(1, (cin, c, 1, 1))?,
                        cv(2, (c, c, 3, stride))?,
                        cv(3, (c, cout, 1, 1))?,
                    ]
                } else {
                    vec![cv(1, (cin, c, 3, stride))?, cv(2, (c, c, 3, 1))?]
                };
                let down = if rd.has(&format!("{p}.downsample.0.weight")) {
                    Some(rd.conv(
                        class,
                        &format!("{p}.downsample.0.weight"),
                        Some(&format!("{p}.downsample.1")),
                        None,
                        (cin, cout, 1, stride),
                    )?)
                } else {
                    None
                };
                blocks.push(Block { convs, down });
                cin = cout;
            }
            stage_ends.push(blocks.len() - 1);
        }
        let end = side / 32;
        let mean = rd.dev(&vec![1.0 / (end * end) as f32; cin * end * end])?;
        let zero = rd.dev(&vec![0.0; cin])?;
        let (fc, classes) = if heads.is_empty() {
            (None, 0)
        } else {
            let (fc, classes) = linear_heads(rd, class, heads, cin)?;
            (Some(fc), classes)
        };
        Ok(Self {
            class,
            stem,
            blocks,
            stage_ends,
            mean,
            zero,
            fc,
            classes,
            side,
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
        let fc = self
            .fc
            .as_ref()
            .ok_or_else(|| GpuModelError::Unsupported("ResNet: no heads".into()))?;
        let (x, h, c) = self.trunk(exec, pool, pics, n, norm)?;
        // the global mean: a depthwise conv as wide as the plane
        let mut v = pool.take(exec, cl, n * c)?;
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::Plane(x.p(), Nhwc::dense(n, h, h, c)),
            c,
            FPlane::F32(&self.mean),
            c,
            h,
            1,
            Some(&self.zero),
            FaceAct::None,
            (v.m(), Nhwc::dense(n, 1, 1, c)),
        );
        o.pad = 0;
        exec.face_dwconv(o)?;
        let cp = fc.1.len();
        let mut logits = exec.alloc(n * cp)?;
        exec.face_conv(FaceConvOp::new(
            cl,
            FaceIn::Plane(v.p(), Nhwc::dense(n, 1, 1, c)),
            c,
            fc.0.p(),
            cp,
            1,
            1,
            Some(&fc.1),
            FaceAct::None,
            (FPlaneMut::F32(&mut logits), Nhwc::dense(n, 1, 1, cp)),
        ))?;
        let l = exec.to_host(&logits)?;
        Ok((0..n)
            .map(|i| l[i * cp..i * cp + self.classes].to_vec())
            .collect())
    }

    /// The stem, the pool and every block: the last plane [n][h][h][c]
    /// and its (h, c).
    fn trunk<'p>(
        &self,
        exec: &GpuExecutor,
        pool: &'p Pool,
        pics: &CudaSlice<u8>,
        n: usize,
        norm: &PdFaceStem,
    ) -> Result<(Plane<'p>, usize, usize), GpuModelError> {
        let mut t = self.taps(exec, pool, pics, n, norm, &[self.stage_ends.len()])?;
        Ok(t.pop().expect("the last stage"))
    }

    /// The outputs of `stages` (1-based, ascending) [n][h][h][c] with their
    /// (h, c) - a backbone's feature pyramid.
    pub(super) fn taps<'p>(
        &self,
        exec: &GpuExecutor,
        pool: &'p Pool,
        pics: &CudaSlice<u8>,
        n: usize,
        norm: &PdFaceStem,
        stages: &[usize],
    ) -> Result<Vec<(Plane<'p>, usize, usize)>, GpuModelError> {
        let keep: Vec<usize> = stages.iter().map(|&s| self.stage_ends[s - 1]).collect();
        let mut kept = Vec::new();
        let cl = self.class;
        let alloc = |h: usize, c: usize| pool.take(exec, cl, n * h * h * c);
        let mut h = self.side / 2;
        let mut s0 = alloc(h, 64)?;
        let mut o = FaceConvOp::new(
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
            64,
            7,
            2,
            Some(&self.stem.b),
            FaceAct::Relu,
            (s0.m(), Nhwc::dense(n, h, h, 64)),
        );
        o.pad = 3;
        exec.face_stem(o, norm)?;
        let hp = (h + 2 - 3) / 2 + 1;
        let mut x = alloc(hp, 64)?;
        exec.face_maxpool(s0.p(), x.m(), (n, h, h, 64), (3, 2, 1))?;
        drop(s0);
        h = hp;
        let mut c = 64;
        for (bi, b) in self.blocks.iter().enumerate() {
            // every conv but the last, ReLU'd (one of them carries the stride)
            let (mut th, mut tc) = (h, c);
            let mut t: Option<Plane<'_>> = None;
            let last = b.convs.len() - 1;
            for (cv, k) in &b.convs[..last] {
                let ho = (th + 2 * (k / 2) - k) / cv.stride + 1;
                let mut y = alloc(ho, cv.cout)?;
                let src = t.as_ref().map_or(x.p(), |p| p.p());
                exec.face_conv(op(
                    cl,
                    src,
                    Nhwc::dense(n, th, th, tc),
                    tc,
                    cv,
                    *k,
                    FaceAct::Relu,
                    (y.m(), Nhwc::dense(n, ho, ho, cv.cout)),
                ))?;
                t = Some(y);
                (th, tc) = (ho, cv.cout);
            }
            let (lc, lk) = &b.convs[last];
            let ho = (th + 2 * (lk / 2) - lk) / lc.stride + 1;
            let d = lc.cout;
            let short = match &b.down {
                Some(dn) => {
                    let mut s = alloc(ho, d)?;
                    exec.face_conv(op(
                        cl,
                        x.p(),
                        Nhwc::dense(n, h, h, c),
                        c,
                        dn,
                        1,
                        FaceAct::None,
                        (s.m(), Nhwc::dense(n, ho, ho, d)),
                    ))?;
                    Some(s)
                }
                None => None,
            };
            let t = t.expect("a block of two or more convs");
            let mut y = alloc(ho, d)?;
            let mut o = op(
                cl,
                t.p(),
                Nhwc::dense(n, th, th, tc),
                tc,
                lc,
                *lk,
                FaceAct::None,
                (y.m(), Nhwc::dense(n, ho, ho, d)),
            );
            o.res = Some(match &short {
                Some(s) => (s.p(), Nhwc::dense(n, ho, ho, d), FaceRes::Strided(1)),
                None => (x.p(), Nhwc::dense(n, h, h, c), FaceRes::Strided(1)),
            });
            o.act2 = FaceAct::Relu;
            exec.face_conv(o)?;
            drop(t);
            drop(short);
            let prev = std::mem::replace(&mut x, y);
            if bi > 0 && keep.contains(&(bi - 1)) {
                kept.push((prev, h, c));
            }
            h = ho;
            c = d;
        }
        if keep.contains(&(self.blocks.len() - 1)) {
            kept.push((x, h, c));
        }
        Ok(kept)
    }

    /// The heads as 1 x 1 convs over the last plane: f32 [n][h * h][their
    /// columns side by side, padded to 8] on the device, and (h, columns).
    pub(super) fn forward_map(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        pics: &CudaSlice<u8>,
        n: usize,
        norm: &PdFaceStem,
    ) -> Result<(CudaSlice<f32>, usize, usize), GpuModelError> {
        let fc = self
            .fc
            .as_ref()
            .ok_or_else(|| GpuModelError::Unsupported("ResNet: no heads".into()))?;
        let (x, h, c) = self.trunk(exec, pool, pics, n, norm)?;
        let cp = fc.1.len();
        let mut maps = exec.alloc(n * h * h * cp)?;
        exec.face_conv(FaceConvOp::new(
            self.class,
            FaceIn::Plane(x.p(), Nhwc::dense(n, h, h, c)),
            c,
            fc.0.p(),
            cp,
            1,
            1,
            Some(&fc.1),
            FaceAct::None,
            (FPlaneMut::F32(&mut maps), Nhwc::dense(n, h, h, cp)),
        ))?;
        Ok((maps, h, cp))
    }
}
