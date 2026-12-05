//! Face parsing: BiSeNet (Yu et al., ECCV 2018) as yakhyo's face-parsing
//! trains it on CelebAMask-HQ - 19 classes at 512 x 512 over a ResNet-18 /
//! 34 context path. The ResNet's stage 2 / 3 / 4 planes (64, 32, 16 a side)
//! feed the attention-refinement modules, the pooled context and the
//! feature-fusion module; only the main head serves (the two auxiliary heads
//! are training-only and not in the cut).
//!
//! On the device: each refinement module's gate is the sigmoid of a pooled
//! 1 x 1, applied where the plane is resampled next (nearest x 2, slot
//! 1041, the 32-side gate and the pooled context folded in) or with the
//! residual sum (slot 1035); the fusion module's concat is two 1 x 1 GEMMs
//! into one accumulator (the second takes the first as its residual), its
//! gate `f * sigmoid(a) + f` slot 1035 again; the logits resample to 512
//! (bilinear, align_corners) and argmax in one pass (slot 1042).
//!
//! The crop is ours (BiSeNet takes whatever crop a caller hands it): an
//! axis-aligned square twice the box's long side around its centre, sampled
//! by warpAffine straight to 512 (zero outside) - the face then covers about
//! as much of the frame as in CelebAMask-HQ's portraits.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;

use super::facemesh::mesh_matrix;
use super::load::Reader;
use super::resnet::ResNet;
use super::{Conv, Detection, DevPicture, GpuModelError, Plane, Pool, REC_BATCH, load, op};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, Nhwc,
    PdFaceStem,
};

/// The input side.
pub const PARSE_SIDE: usize = 512;
/// The crop's side over the box's long side.
const ROI_SCALE: f64 = 2.0;
/// CelebAMask-HQ's classes, the net's order.
pub const PARSE_CLASSES: [&str; 19] = [
    "background",
    "skin",
    "l_brow",
    "r_brow",
    "l_eye",
    "r_eye",
    "eye_g",
    "l_ear",
    "r_ear",
    "ear_r",
    "nose",
    "mouth",
    "u_lip",
    "l_lip",
    "neck",
    "neck_l",
    "cloth",
    "hair",
    "hat",
];

/// A pooled gate's parts: the plane's mean as a depthwise conv's weights.
struct Mean {
    w: CudaSlice<f32>,
    zero: CudaSlice<f32>,
    side: usize,
}

impl Mean {
    fn new(rd: &mut Reader<'_>, c: usize, side: usize) -> Result<Self, GpuModelError> {
        Ok(Self {
            w: rd.dev(&vec![1.0 / (side * side) as f32; c * side * side])?,
            zero: rd.dev(&vec![0.0; c])?,
            side,
        })
    }
}

pub(super) struct BiSeNet {
    class: FaceClass,
    trunk: ResNet,
    /// the refinement modules (conv_block, attention 1 x 1 + BN), 16 / 32
    arm16: (Conv, Conv, Mean),
    arm32: (Conv, Conv, Mean),
    conv_avg: (Conv, Mean),
    head32: Conv,
    head16: Conv,
    /// the fusion block's 1 x 1 split at the concat (stage-2 half carries
    /// the bias), its gate's two 1 x 1s
    ffm: (Conv, Conv, Conv, Conv, Mean),
    out_block: Conv,
    out: Conv,
    classes: usize,
}

/// `<p>.conv.weight` + `<p>.norm`: a ConvBNReLU's conv, BatchNorm folded.
fn cbr(
    rd: &mut Reader<'_>,
    class: FaceClass,
    p: &str,
    (cin, cout, k): (usize, usize, usize),
) -> Result<Conv, GpuModelError> {
    rd.conv(
        class,
        &format!("{p}.conv.weight"),
        Some(&format!("{p}.norm")),
        None,
        (cin, cout, k, 1),
    )
}

impl BiSeNet {
    pub(super) fn load(rd: &mut Reader<'_>, class: FaceClass) -> Result<Self, GpuModelError> {
        rd.prefix = "fpn.backbone.".into();
        let trunk = ResNet::load(rd, class, PARSE_SIDE, &[])?;
        rd.prefix.clear();
        let att = |rd: &mut Reader<'_>, p: &str| {
            rd.conv(
                class,
                &format!("{p}.attention.0.weight"),
                Some(&format!("{p}.attention.1")),
                None,
                (128, 128, 1, 1),
            )
        };
        let s = PARSE_SIDE;
        let arm16 = (
            cbr(rd, class, "fpn.arm16.conv_block", (256, 128, 3))?,
            att(rd, "fpn.arm16")?,
            Mean::new(rd, 128, s / 16)?,
        );
        let arm32 = (
            cbr(rd, class, "fpn.arm32.conv_block", (512, 128, 3))?,
            att(rd, "fpn.arm32")?,
            Mean::new(rd, 128, s / 32)?,
        );
        let conv_avg = (
            cbr(rd, class, "fpn.conv_avg", (512, 128, 1))?,
            Mean::new(rd, 512, s / 32)?,
        );
        let head32 = cbr(rd, class, "fpn.conv_head32", (128, 128, 3))?;
        let head16 = cbr(rd, class, "fpn.conv_head16", (128, 128, 3))?;
        // the fusion block's 1 x 1 over cat(stage 2, context 8): its weight
        // [256][256] split into the two inputs' columns, BatchNorm folded
        // into both, the bias on the first
        let (w, b) = rd.conv_host(
            "ffm.conv_block.conv.weight",
            Some("ffm.conv_block.norm"),
            None,
            (256, 256, 1),
        )?;
        let (mut wa, mut wb) = (Vec::with_capacity(256 * 128), Vec::with_capacity(256 * 128));
        for row in w.chunks(256) {
            wa.extend_from_slice(&row[..128]);
            wb.extend_from_slice(&row[128..]);
        }
        let ffa = Conv {
            w: rd.wdev(&wa, class, "ffm")?,
            b: rd.dev(&b)?,
            cout: 256,
            stride: 1,
        };
        let ffb = Conv {
            w: rd.wdev(&wb, class, "ffm")?,
            b: rd.dev(&vec![0.0; 256])?,
            cout: 256,
            stride: 1,
        };
        let ff1 = rd.conv(class, "ffm.conv1.weight", None, None, (256, 64, 1, 1))?;
        let ff2 = rd.conv(class, "ffm.conv2.weight", None, None, (64, 256, 1, 1))?;
        let ffm = (ffa, ffb, ff1, ff2, Mean::new(rd, 256, s / 8)?);
        let out_block = cbr(rd, class, "conv_out.conv_block", (256, 256, 3))?;
        let classes = rd
            .shape("conv_out.conv.weight")
            .first()
            .copied()
            .unwrap_or(0);
        let (w, _) = rd.conv_host("conv_out.conv.weight", None, None, (256, classes, 1))?;
        let cp = classes.div_ceil(8) * 8;
        let mut w = w;
        w.resize(cp * 256, 0.0);
        let out = Conv {
            w: rd.wdev(&w, class, "conv_out")?,
            b: rd.dev(&vec![0.0; cp])?,
            cout: cp,
            stride: 1,
        };
        Ok(Self {
            class,
            trunk,
            arm16,
            arm32,
            conv_avg,
            head32,
            head16,
            ffm,
            out_block,
            out,
            classes,
        })
    }

    /// The plane's mean f32 [n][c] (a depthwise conv as wide as the plane).
    fn mean<'p>(
        &self,
        exec: &GpuExecutor,
        pool: &'p Pool,
        n: usize,
        x: &Plane<'p>,
        c: usize,
        m: &Mean,
    ) -> Result<Plane<'p>, GpuModelError> {
        let mut v = pool.take(exec, self.class, n * c)?;
        let mut o = FaceConvOp::new(
            self.class,
            FaceIn::Plane(x.p(), Nhwc::dense(n, m.side, m.side, c)),
            c,
            FPlane::F32(&m.w),
            c,
            m.side,
            1,
            Some(&m.zero),
            FaceAct::None,
            (v.m(), Nhwc::dense(n, 1, 1, c)),
        );
        o.pad = 0;
        exec.face_dwconv(o)?;
        Ok(v)
    }

    /// A 1 x 1 over a pooled vector [n][cin] into f32 [n][cout].
    fn pooled(
        &self,
        exec: &GpuExecutor,
        n: usize,
        v: &Plane<'_>,
        cin: usize,
        cv: &Conv,
        act: FaceAct,
    ) -> Result<CudaSlice<f32>, GpuModelError> {
        let mut g = exec.alloc(n * cv.cout)?;
        exec.face_conv(op(
            self.class,
            v.p(),
            Nhwc::dense(n, 1, 1, cin),
            cin,
            cv,
            1,
            act,
            (FPlaneMut::F32(&mut g), Nhwc::dense(n, 1, 1, cv.cout)),
        ))?;
        Ok(g)
    }

    /// A conv over a dense plane into a new one.
    fn conv<'p>(
        &self,
        exec: &GpuExecutor,
        pool: &'p Pool,
        n: usize,
        x: &Plane<'p>,
        (h, cin): (usize, usize),
        cv: &Conv,
        k: usize,
        act: FaceAct,
    ) -> Result<Plane<'p>, GpuModelError> {
        let mut y = pool.take(exec, self.class, n * h * h * cv.cout)?;
        exec.face_conv(op(
            self.class,
            x.p(),
            Nhwc::dense(n, h, h, cin),
            cin,
            cv,
            k,
            act,
            (y.m(), Nhwc::dense(n, h, h, cv.cout)),
        ))?;
        Ok(y)
    }

    /// The class masks u8 [n][512][512] of `n` RGB crops [n][512][512][3].
    pub(super) fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        pics: &CudaSlice<u8>,
        n: usize,
    ) -> Result<CudaSlice<u8>, GpuModelError> {
        let cl = self.class;
        let norm = PdFaceStem {
            mean: [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0],
            inv_std: [
                1.0 / (0.229 * 255.0),
                1.0 / (0.224 * 255.0),
                1.0 / (0.225 * 255.0),
            ],
            perm: [0, 1, 2],
        };
        let mut taps = self
            .trunk
            .taps(exec, pool, pics, n, &norm, &[2, 3, 4])?
            .into_iter();
        let (f8, h8, c8) = taps.next().expect("stage 2");
        let (f16, h16, c16) = taps.next().expect("stage 3");
        let (f32p, h32, c32) = taps.next().expect("stage 4");
        // the pooled context: mean(stage 4) -> 1 x 1 + BN + ReLU, f32 [n][128]
        let avg = self.mean(exec, pool, n, &f32p, c32, &self.conv_avg.1)?;
        let ctx = self.pooled(exec, n, &avg, c32, &self.conv_avg.0, FaceAct::Relu)?;
        // ARM 32: conv, its gate's logits; then nearest x 2 of (x sigmoid(g) + ctx)
        let a32 = self.conv(
            exec,
            pool,
            n,
            &f32p,
            (h32, c32),
            &self.arm32.0,
            3,
            FaceAct::Relu,
        )?;
        let p32 = self.mean(exec, pool, n, &a32, 128, &self.arm32.2)?;
        let g32 = self.pooled(exec, n, &p32, 128, &self.arm32.1, FaceAct::None)?;
        let mut up32 = pool.take(exec, cl, n * h16 * h16 * 128)?;
        exec.face_upsample(
            a32.p(),
            up32.m(),
            (n, h32, h32, h16, h16, 128),
            Some(&g32),
            Some(&ctx),
            0,
        )?;
        let cp16 = self.conv(
            exec,
            pool,
            n,
            &up32,
            (h16, 128),
            &self.head32,
            3,
            FaceAct::Relu,
        )?;
        // ARM 16: x sigmoid(g) + the context, then nearest x 2
        let a16 = self.conv(
            exec,
            pool,
            n,
            &f16,
            (h16, c16),
            &self.arm16.0,
            3,
            FaceAct::Relu,
        )?;
        let p16 = self.mean(exec, pool, n, &a16, 128, &self.arm16.2)?;
        let g16 = self.pooled(exec, n, &p16, 128, &self.arm16.1, FaceAct::None)?;
        let mut s16 = pool.take(exec, cl, n * h16 * h16 * 128)?;
        exec.face_se_gate(a16.p(), &g16, cp16.p(), s16.m(), (n, h16 * h16, 128))?;
        let mut up16 = pool.take(exec, cl, n * h8 * h8 * 128)?;
        exec.face_upsample(s16.p(), up16.m(), (n, h16, h16, h8, h8, 128), None, None, 0)?;
        let cp8 = self.conv(
            exec,
            pool,
            n,
            &up16,
            (h8, 128),
            &self.head16,
            3,
            FaceAct::Relu,
        )?;
        // FFM: relu(Wa stage2 + Wb cp8 + b), then f * sigmoid(a) + f
        let (ffa, ffb, ff1, ff2, fm) = &self.ffm;
        let t = self.conv(exec, pool, n, &f8, (h8, c8), ffa, 1, FaceAct::None)?;
        let mut f = pool.take(exec, cl, n * h8 * h8 * 256)?;
        let mut o = op(
            cl,
            cp8.p(),
            Nhwc::dense(n, h8, h8, 128),
            128,
            ffb,
            1,
            FaceAct::None,
            (f.m(), Nhwc::dense(n, h8, h8, 256)),
        );
        o.res = Some((t.p(), Nhwc::dense(n, h8, h8, 256), FaceRes::Strided(1)));
        o.act2 = FaceAct::Relu;
        exec.face_conv(o)?;
        let pf = self.mean(exec, pool, n, &f, 256, fm)?;
        let mut q = pool.take(exec, cl, n * 64)?;
        exec.face_conv(op(
            cl,
            pf.p(),
            Nhwc::dense(n, 1, 1, 256),
            256,
            ff1,
            1,
            FaceAct::Relu,
            (q.m(), Nhwc::dense(n, 1, 1, 64)),
        ))?;
        let ga = self.pooled(exec, n, &q, 64, ff2, FaceAct::None)?;
        let mut fused = pool.take(exec, cl, n * h8 * h8 * 256)?;
        exec.face_se_gate(f.p(), &ga, f.p(), fused.m(), (n, h8 * h8, 256))?;
        // the head: 3 x 3 + BN + ReLU, 1 x 1 to the classes (f32), then
        // bilinear (align_corners) to 512 and argmax
        let ob = self.conv(
            exec,
            pool,
            n,
            &fused,
            (h8, 256),
            &self.out_block,
            3,
            FaceAct::Relu,
        )?;
        let cp = self.out.cout;
        let mut logits = exec.alloc(n * h8 * h8 * cp)?;
        exec.face_conv(op(
            cl,
            ob.p(),
            Nhwc::dense(n, h8, h8, 256),
            256,
            &self.out,
            1,
            FaceAct::None,
            (FPlaneMut::F32(&mut logits), Nhwc::dense(n, h8, h8, cp)),
        ))?;
        let mut mask = exec.alloc_u8(n * PARSE_SIDE * PARSE_SIDE)?;
        exec.face_seg_argmax(
            &logits,
            (n, h8, h8, cp, self.classes),
            (PARSE_SIDE, PARSE_SIDE),
            1,
            &mut mask,
        )?;
        Ok(mask)
    }
}

/// The parsing ROI: an axis-aligned square of twice the box's long side
/// around its centre, as (centre x, centre y, side).
pub fn parsing_roi(det: &Detection) -> (f64, f64, f64) {
    let [x1, y1, x2, y2] = det.bbox.map(|v| v as f64);
    (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0,
        ROI_SCALE * (x2 - x1).max(y2 - y1),
    )
}

/// A face's parsing: the class mask over its ROI (u8 class ids
/// [512][512], [`PARSE_CLASSES`]) and the ROI in picture pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Parsing {
    pub mask: Vec<u8>,
    /// centre x, centre y, side
    pub roi: (f64, f64, f64),
}

/// BiSeNet face parsing (ResNet-18 or 34, read off the cut).
pub struct FaceParsing {
    exec: Arc<GpuExecutor>,
    net: BiSeNet,
    pub(super) pool: Arc<Pool>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceParsing {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() || !exec.has_face_segmentation() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no segmentation ops (slots 1041, 1042)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("bisenet weights: {e}")))?;
        let mut rd = load::Reader::new(&st, &exec, "bisenet");
        let net = BiSeNet::load(&mut rd, class)?;
        let weight_bytes = rd.bytes;
        Ok(Self {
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
    ) -> Result<CudaSlice<u8>, GpuModelError> {
        let s = PARSE_SIDE;
        let flat: Vec<f64> = faces
            .iter()
            .flat_map(|f| {
                let (cx, cy, side) = parsing_roi(f);
                mesh_matrix((cx, cy, side, 0.0), s)
            })
            .collect();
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
        Ok(c)
    }

    /// The RGB crops the net reads [faces][512][512][3] - for the pixel gates.
    pub fn crops(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<u8>, GpuModelError> {
        let c = self.crop_plane(pic, faces)?;
        Ok(self
            .exec
            .to_host_u8_len(&c, faces.len() * PARSE_SIDE * PARSE_SIDE * 3)?)
    }

    /// Each face's parsing.
    pub fn parse(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Parsing>, GpuModelError> {
        let px = PARSE_SIDE * PARSE_SIDE;
        let mut out = Vec::with_capacity(faces.len());
        // 512 x 512 planes: a few faces a pass
        for chunk in faces.chunks(REC_BATCH / 16) {
            let c = self.crop_plane(pic, chunk)?;
            let m = self.net.forward(&self.exec, &self.pool, &c, chunk.len())?;
            let host = self.exec.to_host_u8_len(&m, chunk.len() * px)?;
            for (i, f) in chunk.iter().enumerate() {
                out.push(Parsing {
                    mask: host[i * px..(i + 1) * px].to_vec(),
                    roi: parsing_roi(f),
                });
            }
        }
        Ok(out)
    }
}
