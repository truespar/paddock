//! PP-OCRv6 medium's text detector (PaddlePaddle, Apache-2.0) - the MRZ
//! read's first pass - as transformers 5.24.1 lays it out: PP-LCNetV4's four
//! stage outputs (1/4 .. 1/32), then the large-kernel PAN neck and the DB
//! head, the probability map at the input's size.
//!
//! The neck: each stage 1 x 1 to 256 (no bias); top-down, each plus the
//! nearest 2x of the coarser sum (the 1 x 1's residual, read through the
//! upsample); a 9 x 9 to 64 (bias) of each; bottom-up, each plus a 3 x 3 / 2
//! of the finer result (no bias); a 9 x 9 lateral (bias) of each; an
//! intra-class block on each (a 1 x 1 to 32, then three steps each the sum
//! of a k x k, a k x 1 and a 1 x k - k = 7, 5, 3 - a 1 x 1 back to 64 with
//! BatchNorm + ReLU and the block's input added); the four nearest-upsampled
//! to 1/4 and concatenated coarsest first. Each step's three convs fold into
//! one k x k at load (the k x 1 down the middle column, the 1 x k along the
//! middle row, the biases summed) - the same sum, one conv.
//!
//! The head: a 3 x 3 to 64 with BatchNorm and ReLU; a 2 x 2 / 2 transposed
//! conv with BatchNorm and ReLU, run as a 1 x 1 to 4 x 64 and a
//! depth-to-space; the last 2 x 2 / 2 transposed conv the same way to 4 x 1,
//! its sigmoid in the 1 x 1's epilogue (it commutes with the shuffle).
//!
//! The input: BGR, (x / 255 - mean) / std with ImageNet's statistics in BGR
//! order; sides multiples of 32 (the neck's 2x steps meet exactly).

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;

use super::lcnet4::{DET_STAGES, Feat, IN_C, Lcnet4, PixelStem};
use super::load::Reader;
use super::{Buf, Conv, DevPicture, GpuModelError, Plane, Pool};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, LayoutOp, Nhwc,
};

/// The neck's width and its per-scale width.
const NECK: usize = 256;
const Q: usize = NECK / 4;
/// The intra-class blocks' reduced width.
const R: usize = Q / 2;
/// The stages' widths (PP-LCNetV4 as the detector configures it).
const STAGE_C: [usize; 4] = [128, 256, 512, 896];

/// The detector's input normalization: (x / 255 - mean) / std, BGR order.
pub const DET_MEAN: [f32; 3] = [0.406, 0.456, 0.485];
pub const DET_STD: [f32; 3] = [0.225, 0.224, 0.229];

struct Intra {
    reduce: Conv,
    steps: [(Conv, usize); 3],
    fin: Conv,
}

/// The detector's planes for the gates: the probability map [n][h][w] and
/// the backbone's four stage outputs (dense NHWC, f32).
pub struct DetPlanes {
    pub prob: Vec<f32>,
    pub stages: Vec<(Vec<f32>, [usize; 4])>,
}

pub struct TextDetector {
    exec: Arc<GpuExecutor>,
    class: FaceClass,
    stem: PixelStem,
    backbone: Lcnet4,
    adj: Vec<Conv>,
    proj: Vec<Conv>,
    pan: Vec<Conv>,
    lat: Vec<Conv>,
    intra: Vec<Intra>,
    down: Conv,
    up: Conv,
    fin: Conv,
    pub(super) pool: Arc<Pool>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

/// A GEMM conv from host weights `[cout][kh][kw][cin]` + bias.
fn conv_of(
    rd: &mut Reader<'_>,
    class: FaceClass,
    (w, b): (Vec<f32>, Vec<f32>),
    stride: usize,
    what: &str,
) -> Result<Conv, GpuModelError> {
    let cout = b.len();
    Ok(Conv {
        w: rd.wdev(&w, class, what)?,
        b: rd.dev(&b)?,
        cout,
        stride,
    })
}

/// One intra-class step: the k x k, k x 1 and 1 x k convs `step` names as
/// one k x k, `[c][k][k][c]` + the summed biases.
fn fold_step(
    rd: &Reader<'_>,
    p: &str,
    step: &str,
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>), GpuModelError> {
    let c = R;
    let sym = rd.f32s(
        &format!("{p}.symmetric_conv_long_{step}.weight"),
        &[c, c, k, k],
    )?;
    let ver = rd.f32s(
        &format!("{p}.vertical_long_to_small_conv_{step}.weight"),
        &[c, c, k, 1],
    )?;
    let hor = rd.f32s(
        &format!("{p}.horizontal_small_to_long_conv_{step}.weight"),
        &[c, c, 1, k],
    )?;
    let mut b = rd.f32s(&format!("{p}.symmetric_conv_long_{step}.bias"), &[c])?;
    for n in [
        "vertical_long_to_small_conv",
        "horizontal_small_to_long_conv",
    ] {
        let v = rd.f32s(&format!("{p}.{n}_{step}.bias"), &[c])?;
        for (x, y) in b.iter_mut().zip(v) {
            *x += y;
        }
    }
    let m = k / 2;
    let mut w = vec![0f32; c * k * k * c];
    for o in 0..c {
        for i in 0..c {
            for ky in 0..k {
                for kx in 0..k {
                    let mut v = sym[((o * c + i) * k + ky) * k + kx];
                    if kx == m {
                        v += ver[(o * c + i) * k + ky];
                    }
                    if ky == m {
                        v += hor[(o * c + i) * k + kx];
                    }
                    w[((o * k + ky) * k + kx) * c + i] = v;
                }
            }
        }
    }
    Ok((w, b))
}

/// A 2 x 2 / 2 transposed conv `[cin][cout][2][2]` (+ bias, + BatchNorm) as
/// a 1 x 1 to 4 cout: output channel (dy * 2 + dx) * cout + o.
fn transposed(
    rd: &Reader<'_>,
    weight: &str,
    bias: &str,
    bn: Option<&str>,
    (cin, cout): (usize, usize),
) -> Result<(Vec<f32>, Vec<f32>), GpuModelError> {
    let w = rd.f32s(weight, &[cin, cout, 2, 2])?;
    let cb = rd.f32s(bias, &[cout])?;
    let (s, t) = match bn {
        Some(p) => rd.bn(p, cout)?,
        None => (vec![1.0; cout], vec![0.0; cout]),
    };
    let mut ow = vec![0f32; 4 * cout * cin];
    let mut ob = vec![0f32; 4 * cout];
    for d in 0..4 {
        for o in 0..cout {
            let oc = d * cout + o;
            ob[oc] = cb[o] * s[o] + t[o];
            for i in 0..cin {
                ow[oc * cin + i] = w[(i * cout + o) * 4 + d] * s[o];
            }
        }
    }
    Ok((ow, ob))
}

impl TextDetector {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() || !exec.has_ocr() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no MRZ read ops (slots 1043-1047)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("PP-OCRv6 det weights: {e}")))?;
        let mut rd = Reader::new(&st, &exec, "PP-OCRv6 det");
        let stem = PixelStem::new(
            &mut rd,
            DET_MEAN.map(|m| m * 255.0),
            DET_STD.map(|s| 1.0 / (s * 255.0)),
        )?;
        rd.prefix = "model.backbone.encoder.".into();
        let backbone = Lcnet4::load(&mut rd, class, &DET_STAGES)?;
        rd.prefix = "model.neck.".into();
        let (mut adj, mut proj, mut pan, mut lat, mut intra) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, &c) in STAGE_C.iter().enumerate() {
            adj.push(rd.conv(
                class,
                &format!("input_channel_adjustment_convolution.{i}.weight"),
                None,
                None,
                (c, NECK, 1, 1),
            )?);
            proj.push(rd.conv(
                class,
                &format!("input_feature_projection_convolution.{i}.weight"),
                None,
                Some(&format!("input_feature_projection_convolution.{i}.bias")),
                (NECK, Q, 9, 1),
            )?);
            if i > 0 {
                pan.push(rd.conv(
                    class,
                    &format!("path_aggregation_head_convolution.{}.weight", i - 1),
                    None,
                    None,
                    (Q, Q, 3, 2),
                )?);
            }
            lat.push(rd.conv(
                class,
                &format!("path_aggregation_lateral_convolution.{i}.weight"),
                None,
                Some(&format!("path_aggregation_lateral_convolution.{i}.bias")),
                (Q, Q, 9, 1),
            )?);
            let p = format!("intraclass_blocks.{i}");
            let reduce = rd.conv(
                class,
                &format!("{p}.conv_reduce_channel.weight"),
                None,
                Some(&format!("{p}.conv_reduce_channel.bias")),
                (Q, R, 1, 1),
            )?;
            let mut steps = Vec::new();
            for (step, k) in [("longratio", 7), ("midratio", 5), ("shortratio", 3)] {
                let host = fold_step(&rd, &p, step, k)?;
                steps.push((conv_of(&mut rd, class, host, 1, "intraclass step")?, k));
            }
            let fin = rd.conv(
                class,
                &format!("{p}.conv_final.convolution.weight"),
                Some(&format!("{p}.conv_final.norm")),
                Some(&format!("{p}.conv_final.convolution.bias")),
                (R, Q, 1, 1),
            )?;
            let steps: [(Conv, usize); 3] = steps
                .try_into()
                .map_err(|_| GpuModelError::Unsupported("intraclass steps".into()))?;
            intra.push(Intra { reduce, steps, fin });
        }
        rd.prefix = "head.".into();
        let down = rd.conv(
            class,
            "conv_down.convolution.weight",
            Some("conv_down.norm"),
            None,
            (NECK, Q, 3, 1),
        )?;
        let host = transposed(
            &rd,
            "conv_up.convolution.weight",
            "conv_up.convolution.bias",
            Some("conv_up.norm"),
            (Q, Q),
        )?;
        let up = conv_of(&mut rd, class, host, 1, "det conv_up")?;
        let host = transposed(&rd, "conv_final.weight", "conv_final.bias", None, (Q, 1))?;
        let fin = conv_of(&mut rd, class, host, 1, "det conv_final")?;
        let weight_bytes = rd.bytes;
        Ok(Self {
            exec,
            class,
            stem,
            backbone,
            adj,
            proj,
            pan,
            lat,
            intra,
            down,
            up,
            fin,
            pool: Arc::default(),
            weight_bytes,
        })
    }

    /// The class the net runs in.
    pub fn class(&self) -> FaceClass {
        self.class
    }

    /// The probability map [n][h][w] (f32 on the device) for picture planes
    /// [n][h][w][8] of the class's storage; `stages` keeps the backbone's
    /// outputs for the gates.
    fn run(
        &self,
        x: FPlane<'_>,
        (n, h, w): (usize, usize, usize),
        stages: Option<&mut Vec<(Vec<f32>, [usize; 4])>>,
    ) -> Result<CudaSlice<f32>, GpuModelError> {
        if h % 32 != 0 || w % 32 != 0 || h == 0 || w == 0 {
            return Err(GpuModelError::Unsupported(format!(
                "a detector plane of {w} x {h} (sides multiples of 32)"
            )));
        }
        let exec = &*self.exec;
        let pool = &*self.pool;
        let cl = self.class;
        let take = |len: usize| pool.take(exec, cl, len);
        let feats = self
            .backbone
            .forward(exec, pool, x, (n, h, w), &[0, 1, 2, 3])?;
        if let Some(out) = stages {
            for f in &feats {
                out.push((host(exec, &f.x, n * f.h * f.w * f.c)?, [n, f.h, f.w, f.c]));
            }
        }
        let dims: Vec<(usize, usize)> = feats.iter().map(|f| (f.h, f.w)).collect();
        let conv = |cv: &Conv,
                    input: (FPlane<'_>, Nhwc),
                    cin: usize,
                    k: usize,
                    act: FaceAct,
                    out: (FPlaneMut<'_>, Nhwc),
                    res: Option<(FPlane<'_>, Nhwc, FaceRes)>|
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
            o.res = res;
            exec.face_conv(o)?;
            Ok(())
        };
        let g = |i: usize, c: usize| Nhwc::dense(n, dims[i].0, dims[i].1, c);
        // top-down: td3 = adj3, td_i = adj_i + up2(td_{i+1})
        let mut td: Vec<Option<Plane<'_>>> = (0..4).map(|_| None).collect();
        for (i, f) in feats.iter().enumerate().rev() {
            let Feat { x: fx, c, .. } = f;
            let mut t = take(n * dims[i].0 * dims[i].1 * NECK)?;
            let res = td
                .get(i + 1)
                .and_then(|p| p.as_ref())
                .map(|p| (p.p(), g(i + 1, NECK), FaceRes::Nearest));
            conv(
                &self.adj[i],
                (fx.p(), g(i, *c)),
                *c,
                1,
                FaceAct::None,
                (t.m(), g(i, NECK)),
                res,
            )?;
            td[i] = Some(t);
        }
        drop(feats);
        // the 9 x 9 projections
        let mut proj = Vec::new();
        for (i, t) in td.iter().enumerate() {
            let t = t.as_ref().expect("a top-down plane");
            let mut p = take(n * dims[i].0 * dims[i].1 * Q)?;
            conv(
                &self.proj[i],
                (t.p(), g(i, NECK)),
                NECK,
                9,
                FaceAct::None,
                (p.m(), g(i, Q)),
                None,
            )?;
            proj.push(p);
        }
        drop(td);
        // bottom-up: bu0 = p0, bu_i = p_i + pan(bu_{i-1})
        let mut bu: Vec<Plane<'_>> = Vec::new();
        let mut proj = proj.into_iter();
        bu.push(proj.next().expect("four projections"));
        for (i, p) in proj.enumerate().map(|(j, p)| (j + 1, p)) {
            let mut b = take(n * dims[i].0 * dims[i].1 * Q)?;
            conv(
                &self.pan[i - 1],
                (bu[i - 1].p(), g(i - 1, Q)),
                Q,
                3,
                FaceAct::None,
                (b.m(), g(i, Q)),
                Some((p.p(), g(i, Q), FaceRes::Strided(1))),
            )?;
            bu.push(b);
        }
        // laterals, intra-class blocks, the concat at 1/4
        let (h4, w4) = dims[0];
        let mut cat = take(n * h4 * w4 * NECK)?;
        let cg = Nhwc::dense(n, h4, w4, NECK);
        for i in 0..4 {
            let gi = g(i, Q);
            let mut l = take(n * dims[i].0 * dims[i].1 * Q)?;
            conv(
                &self.lat[i],
                (bu[i].p(), gi),
                Q,
                9,
                FaceAct::None,
                (l.m(), gi),
                None,
            )?;
            let ib = &self.intra[i];
            let gr = g(i, R);
            let mut r = take(n * dims[i].0 * dims[i].1 * R)?;
            conv(
                &ib.reduce,
                (l.p(), gi),
                Q,
                1,
                FaceAct::None,
                (r.m(), gr),
                None,
            )?;
            for (cv, k) in &ib.steps {
                let mut s = take(n * dims[i].0 * dims[i].1 * R)?;
                conv(cv, (r.p(), gr), R, *k, FaceAct::None, (s.m(), gr), None)?;
                r = s;
            }
            // the coarsest lands first in the concat: block i at (3 - i) * Q
            let coff = (3 - i) * Q;
            if i == 0 {
                conv(
                    &ib.fin,
                    (r.p(), gr),
                    R,
                    1,
                    FaceAct::Relu,
                    (cat.m(), cg.at(coff)),
                    Some((l.p(), gi, FaceRes::Strided(1))),
                )?;
            } else {
                let mut o = take(n * dims[i].0 * dims[i].1 * Q)?;
                conv(
                    &ib.fin,
                    (r.p(), gr),
                    R,
                    1,
                    FaceAct::Relu,
                    (o.m(), gi),
                    Some((l.p(), gi, FaceRes::Strided(1))),
                )?;
                exec.face_layout(LayoutOp::Nearest, Q, (o.p(), gi), (cat.m(), cg.at(coff)))?;
            }
        }
        drop(bu);
        // the head
        let mut d = take(n * h4 * w4 * Q)?;
        conv(
            &self.down,
            (cat.p(), cg),
            NECK,
            3,
            FaceAct::Relu,
            (d.m(), Nhwc::dense(n, h4, w4, Q)),
            None,
        )?;
        drop(cat);
        let mut u4 = take(n * h4 * w4 * 4 * Q)?;
        conv(
            &self.up,
            (d.p(), Nhwc::dense(n, h4, w4, Q)),
            Q,
            1,
            FaceAct::Relu,
            (u4.m(), Nhwc::dense(n, h4, w4, 4 * Q)),
            None,
        )?;
        drop(d);
        let (h2, w2) = (2 * h4, 2 * w4);
        let mut u = take(n * h2 * w2 * Q)?;
        exec.face_layout(
            LayoutOp::Shuffle2,
            Q,
            (u4.p(), Nhwc::dense(n, h4, w4, 4 * Q)),
            (u.m(), Nhwc::dense(n, h2, w2, Q)),
        )?;
        drop(u4);
        let mut f4 = exec.alloc(n * h2 * w2 * 4)?;
        conv(
            &self.fin,
            (u.p(), Nhwc::dense(n, h2, w2, Q)),
            Q,
            1,
            FaceAct::Sigmoid,
            (FPlaneMut::F32(&mut f4), Nhwc::dense(n, h2, w2, 4)),
            None,
        )?;
        let mut prob = exec.alloc(n * h * w)?;
        exec.face_layout(
            LayoutOp::Shuffle2,
            1,
            (FPlane::F32(&f4), Nhwc::dense(n, h2, w2, 4)),
            (FPlaneMut::F32(&mut prob), Nhwc::dense(n, h, w, 1)),
        )?;
        Ok(prob)
    }

    /// The probability map [h][w] of `pic` resized (OpenCV's INTER_LINEAR)
    /// to `w` x `h`, both multiples of 32, into `out` - a buffer the caller
    /// keeps: a fresh multi-megabyte Vec page-faults its way in, which cost
    /// more than the network.
    pub fn prob_map(
        &self,
        pic: &DevPicture,
        (w, h): (usize, usize),
        out: &mut Vec<f32>,
    ) -> Result<(), GpuModelError> {
        let exec = &*self.exec;
        let mut canvas = exec.alloc_u8(w * h * 3)?;
        exec.face_resize(
            &pic.data,
            pic.geom(),
            &mut canvas,
            (w, h, w, h, true),
            (0, 1),
        )?;
        let mut x = self.pool.take(exec, self.class, h * w * IN_C)?;
        self.stem.run(exec, self.class, &canvas, (1, h, w), x.m())?;
        let prob = self.run(x.p(), (1, h, w), None)?;
        out.resize(w * h, 0.0);
        let drv = |e: cudarc::driver::DriverError| GpuModelError::Unsupported(format!("copy: {e}"));
        exec.stream.synchronize().map_err(drv)?;
        exec.stream
            .memcpy_dtoh(&prob, out.as_mut_slice())
            .map_err(drv)?;
        Ok(())
    }

    /// The gates' entry: normalized pictures [n][h][w][3] (f32, the model's
    /// channel order) -> the probability map and the stage outputs.
    pub fn planes(
        &self,
        x: &[f32],
        (n, h, w): (usize, usize, usize),
    ) -> Result<DetPlanes, GpuModelError> {
        let buf = upload(&self.exec, self.class, x, n * h * w)?;
        let mut stages = Vec::new();
        let prob = self.run(buf.p(), (n, h, w), Some(&mut stages))?;
        Ok(DetPlanes {
            prob: self.exec.to_host(&prob)?,
            stages,
        })
    }
}

/// Pixels [len][3] (f32) as a picture plane [len][8] in `class`'s storage.
pub(super) fn upload(
    exec: &GpuExecutor,
    class: FaceClass,
    x: &[f32],
    len: usize,
) -> Result<Buf, GpuModelError> {
    if x.len() != len * 3 {
        return Err(GpuModelError::Unsupported(
            "a picture plane's length".into(),
        ));
    }
    let mut p = vec![0f32; len * IN_C];
    for (i, px) in x.as_chunks::<3>().0.iter().enumerate() {
        p[i * IN_C..i * IN_C + 3].copy_from_slice(px);
    }
    Ok(if class.wide() {
        Buf::F(exec.to_device(&p)?)
    } else {
        Buf::H(exec.to_device_f16(&p, "picture plane")?)
    })
}

/// A plane's first `len` values on the host as f32.
pub(super) fn host(exec: &GpuExecutor, b: &Buf, len: usize) -> Result<Vec<f32>, GpuModelError> {
    Ok(match b {
        Buf::F(b) => exec.to_host_len(b, len)?,
        Buf::H(b) => exec
            .to_host_f16_len(b, len)?
            .into_iter()
            .map(f32::from)
            .collect(),
    })
}
