//! The faces lane: detection, alignment and recognition - UniFace's
//! commercially usable model set (yakhyo/uniface) on in-house kernels.
//!
//! - [`FaceDetector`]: RetinaFace (MobileNetV2) over a 640 x 640 letterbox,
//!   five landmarks a face.
//! - [`FaceRecognizer`]: IResNet embeddings (AdaFace IR-101 by default) of
//!   112 x 112 crops aligned on the ArcFace template.
//!
//! The parity reference is UniFace's own pipeline (OpenCV pixels,
//! onnxruntime f32): the letterbox is OpenCV's INTER_LINEAR, the crop
//! OpenCV 5's warpAffine (bit-identical given the same matrix), the
//! similarity fit Umeyama's, the anchor decode and NMS its NumPy step for
//! step. The networks run in the vision towers' class: BatchNorm folded at
//! load, f16 weights and NHWC activations, f32 accumulate and epilogues.

mod bisenet;
mod faceattribnet;
mod facemesh;
mod index;
mod iresnet;
mod landmarks;
mod lcnet4;
mod load;
mod minifasnet;
mod mobilenet;
mod pose;
mod ppocr_det;
mod ppocr_rec;
mod resnet;
mod retinaface;
mod vit;

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use half::f16;

pub use crate::gpu::FaceClass as Class;
use crate::gpu::{FPlane, FPlaneMut, FaceClass, GpuExecutor};
pub use crate::gpu_model::gpt_oss::GpuModelError;
pub use bisenet::{FaceParsing, PARSE_CLASSES, PARSE_SIDE, Parsing, parsing_roi};
pub use facemesh::{FaceMesh, Mesh, mesh_matrix, mesh_roi};
pub use index::FaceIndex;
pub use iresnet::{CROP, EMBED};
pub use landmarks::{FaceLandmarks, landmark_crop};
pub use pose::{FaceGaze, FaceHeadPose, Gaze, HeadPose, gaze_crop, head_pose_crop};
pub use ppocr_det::{DET_MEAN, DET_STD, DetPlanes, TextDetector};
pub use ppocr_rec::{REC_FRAME, REC_HEIGHT, RecPlanes, TextRecognizer};

/// A plane in a class's storage (f16 for the f16 class, f32 otherwise).
enum Buf {
    H(CudaSlice<f16>),
    F(CudaSlice<f32>),
}

/// Activation planes a network reuses across passes: freed planes keyed by
/// (elements, storage), taken back by the next pass of the same shape - a
/// fixed-canvas detector allocates once. Planes come back UNINITIALIZED:
/// every network here writes a plane in full before reading it.
#[derive(Default)]
struct Pool {
    free: std::sync::Mutex<std::collections::HashMap<(usize, bool), Vec<Buf>>>,
}

/// The activation planes a worker's nets share: they run one at a time on
/// its thread, so a plane one net hands back serves the next.
#[derive(Clone, Default)]
pub struct FacePool(Arc<Pool>);

impl FacePool {
    /// Frees cached planes until at most `keep` bytes stay cached.
    pub fn trim(&self, keep: usize) {
        self.0.trim(keep);
    }
}

/// Every face net that draws planes, sharing one pool.
macro_rules! share_pool {
    ($($t:ty),* $(,)?) => {
        $(impl $t {
            /// Draws activation planes from `pool` (shared by a worker's nets).
            pub fn share_pool(&mut self, pool: &FacePool) {
                self.pool = pool.0.clone();
            }
        })*
    };
}

share_pool!(
    FaceDetector,
    FaceRecognizer,
    FaceLiveness,
    FaceQualityNet,
    FaceDemography,
    FaceAttributes,
    landmarks::FaceLandmarks,
    pose::FaceHeadPose,
    pose::FaceGaze,
    facemesh::FaceMesh,
    bisenet::FaceParsing,
    ppocr_det::TextDetector,
    ppocr_rec::TextRecognizer,
);

/// A pooled plane: back to its pool when dropped.
struct Plane<'p> {
    buf: Option<Buf>,
    pool: &'p Pool,
}

impl std::ops::Deref for Plane<'_> {
    type Target = Buf;
    fn deref(&self) -> &Buf {
        self.buf.as_ref().expect("live plane")
    }
}

impl std::ops::DerefMut for Plane<'_> {
    fn deref_mut(&mut self) -> &mut Buf {
        self.buf.as_mut().expect("live plane")
    }
}

impl Drop for Plane<'_> {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            let key = (b.len(), matches!(b, Buf::F(_)));
            if let Ok(mut m) = self.pool.free.lock() {
                m.entry(key).or_default().push(b);
            }
        }
    }
}

impl Pool {
    /// Frees cached planes, largest first, until at most `keep` bytes stay
    /// cached (a burst of many faces leaves big planes behind).
    fn trim(&self, keep: usize) {
        let Ok(mut m) = self.free.lock() else { return };
        let bytes = |k: &(usize, bool)| k.0 * if k.1 { 4 } else { 2 };
        let mut keys: Vec<(usize, bool)> = m.keys().copied().collect();
        keys.sort_by_key(|k| std::cmp::Reverse(bytes(k)));
        let mut total: usize = m.iter().map(|(k, v)| bytes(k) * v.len()).sum();
        for k in keys {
            while total > keep {
                let Some(list) = m.get_mut(&k) else { break };
                if list.pop().is_none() {
                    break;
                }
                total -= bytes(&k);
            }
        }
        m.retain(|_, v| !v.is_empty());
    }

    fn take<'p>(
        &'p self,
        exec: &GpuExecutor,
        class: FaceClass,
        n: usize,
    ) -> Result<Plane<'p>, GpuModelError> {
        let wide = class.wide();
        let hit = self
            .free
            .lock()
            .ok()
            .and_then(|mut m| m.get_mut(&(n, wide)).and_then(Vec::pop));
        let buf = match hit {
            Some(b) => b,
            None => {
                let e = |e: cudarc::driver::DriverError| {
                    GpuModelError::Unsupported(format!("alloc: {e}"))
                };
                // SAFETY: an uninitialized plane; every consumer writes it in
                // full before any read (the pool's contract)
                unsafe {
                    if wide {
                        Buf::F(exec.stream.alloc::<f32>(n).map_err(e)?)
                    } else {
                        Buf::H(exec.stream.alloc::<f16>(n).map_err(e)?)
                    }
                }
            }
        };
        Ok(Plane {
            buf: Some(buf),
            pool: self,
        })
    }
}

impl Buf {
    fn len(&self) -> usize {
        match self {
            Buf::H(b) => b.len(),
            Buf::F(b) => b.len(),
        }
    }
    fn p(&self) -> FPlane<'_> {
        match self {
            Buf::H(b) => FPlane::F16(b),
            Buf::F(b) => FPlane::F32(b),
        }
    }
    fn m(&mut self) -> FPlaneMut<'_> {
        match self {
            Buf::H(b) => FPlaneMut::F16(b),
            Buf::F(b) => FPlaneMut::F32(b),
        }
    }
}

/// A conv with its BatchNorm folded: `[cout][k][k][cin]` in its class's
/// storage + bias.
struct Conv {
    w: Buf,
    b: CudaSlice<f32>,
    cout: usize,
    stride: usize,
}

/// The plain op for `cv` over a plane: its weights, bias and stride, `act`.
#[allow(clippy::too_many_arguments)]
fn op<'a>(
    cl: FaceClass,
    input: FPlane<'a>,
    ig: crate::gpu::Nhwc,
    cin: usize,
    cv: &'a Conv,
    k: usize,
    act: crate::gpu::FaceAct,
    out: (FPlaneMut<'a>, crate::gpu::Nhwc),
) -> crate::gpu::FaceConvOp<'a> {
    crate::gpu::FaceConvOp::new(
        cl,
        crate::gpu::FaceIn::Plane(input, ig),
        cin,
        cv.w.p(),
        cv.cout,
        k,
        cv.stride,
        Some(&cv.b),
        act,
        out,
    )
}

/// An f32-weight conv (depthwise `[c][k * k]`, stems `[cout][k][k][3]`).
struct ConvF32 {
    w: CudaSlice<f32>,
    b: CudaSlice<f32>,
    cin: usize,
    stride: usize,
}

/// The ArcFace alignment template at 112 x 112 (left eye, right eye, nose,
/// left and right mouth corner).
pub const TEMPLATE: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// One detected face, in source-image pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// x1, y1, x2, y2
    pub bbox: [f32; 4],
    pub score: f32,
    /// left eye, right eye, nose, left / right mouth corner
    pub landmarks: [[f32; 2]; 5],
}

/// A decoded picture on the host: u8, 3 channels interleaved.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    /// channel order is B, G, R (else R, G, B)
    pub bgr: bool,
}

/// A picture on the device: u8, 3 channels interleaved, rows `pitch` bytes
/// apart - an upload, or a decoded video frame that never leaves the device.
pub struct DevPicture {
    pub data: CudaSlice<u8>,
    pub width: usize,
    pub height: usize,
    pub pitch: usize,
    /// channel order is B, G, R (else R, G, B)
    pub bgr: bool,
}

impl DevPicture {
    pub fn upload(exec: &GpuExecutor, p: &Picture<'_>) -> Result<Self, GpuModelError> {
        if p.data.len() != p.width * p.height * 3 {
            return Err(GpuModelError::Unsupported("picture size".into()));
        }
        Ok(Self {
            data: exec.to_device_u8(p.data)?,
            width: p.width,
            height: p.height,
            pitch: p.width * 3,
            bgr: p.bgr,
        })
    }

    fn geom(&self) -> (usize, usize, usize, bool) {
        (self.width, self.height, self.pitch, self.bgr)
    }
}

/// A face's quality signals (InsightFace Server's documented heuristics):
/// brightness = mean gray / 255 and sharpness = 1 - exp(-Var(Laplacian) / 100)
/// over the box crop, the head pose in degrees from the five landmarks, and
/// the blended score.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quality {
    pub brightness: f64,
    pub sharpness: f64,
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
    pub score: f64,
}

impl Quality {
    /// From the box crop's statistics (pixels, sum gray, sum Laplacian, sum
    /// Laplacian^2) and the detection.
    pub fn from_stats(stats: [i64; 4], det: &Detection) -> Self {
        let [n, sg, sl, sq] = stats;
        let mut q = Quality::default();
        if n > 0 {
            let nf = n as f64;
            q.brightness = (sg as f64 / nf / 255.0).clamp(0.0, 1.0);
            // population variance, exact: (n * sum x^2 - (sum x)^2) / n^2
            let var = (n as i128 * sq as i128 - sl as i128 * sl as i128) as f64 / (nf * nf);
            q.sharpness = (1.0 - (-var / 100.0).exp()).clamp(0.0, 1.0);
        }
        let p = det.landmarks.map(|[x, y]| [x as f64, y as f64]);
        let eyes = [(p[0][0] + p[1][0]) / 2.0, (p[0][1] + p[1][1]) / 2.0];
        let mouth = [(p[3][0] + p[4][0]) / 2.0, (p[3][1] + p[4][1]) / 2.0];
        let (dx, dy) = (p[1][0] - p[0][0], p[1][1] - p[0][1]);
        let eye_dist = dx.hypot(dy).max(1e-6);
        q.roll = dy.atan2(dx).to_degrees();
        q.yaw = (p[2][0] - eyes[0]) / eye_dist * 90.0;
        let vertical = (mouth[1] - eyes[1]).max(1e-6);
        q.pitch = ((p[2][1] - eyes[1]) / vertical - 0.45) * 90.0;
        let (w, h) = (
            (det.bbox[2] - det.bbox[0]).max(0.0) as f64,
            (det.bbox[3] - det.bbox[1]).max(0.0) as f64,
        );
        let size = (w.min(h) / 80.0).clamp(0.0, 1.0);
        let bright = (1.0 - (q.brightness - 0.5).abs() / 0.5).clamp(0.0, 1.0);
        let pose = (1.0 - q.yaw.abs().max(q.pitch.abs()).max(q.roll.abs()) / 90.0).clamp(0.0, 1.0);
        q.score = (0.35 * det.score as f64
            + 0.25 * q.sharpness
            + 0.15 * bright
            + 0.15 * size
            + 0.10 * pose)
            .clamp(0.0, 1.0);
        q
    }
}

/// RetinaFace's settings, UniFace's defaults.
#[derive(Clone, Copy, Debug)]
pub struct DetectConfig {
    pub side: usize,
    pub conf: f32,
    pub nms: f32,
    pub pre_k: usize,
    pub post_k: usize,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            side: 640,
            conf: 0.5,
            nms: 0.4,
            pre_k: 5000,
            post_k: 750,
        }
    }
}

/// Candidate slots an image (past any realistic count above the threshold).
const CAND_CAP: usize = 16384;

/// The keep-aspect fit onto the canvas, as UniFace's `resize_image`:
/// (new width, new height, resize factor).
pub fn letterbox_fit(width: usize, height: usize, side: usize) -> (usize, usize, f64) {
    let im_ratio = height as f64 / width as f64;
    let (nw, nh) = if im_ratio > 1.0 {
        (((side as f64 / im_ratio) as usize).max(1), side)
    } else {
        (side, ((side as f64 * im_ratio) as usize).max(1))
    };
    (nw, nh, nh as f64 / height as f64)
}

/// RetinaFace on the device.
pub struct FaceDetector {
    exec: Arc<GpuExecutor>,
    net: retinaface::RetinaMnv2,
    pool: Arc<Pool>,
    pub config: DetectConfig,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceDetector {
    /// Load `dir/model.safetensors` (RetinaFace MNet-V2, the yakhyo layout)
    /// to run in `class` ([`FaceClass::F32`], 3xTF32 over f32 planes, holds
    /// the reference's f32 landmarks to a hundredth of a pixel).
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no faces ops (slots 1024-1032)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("retinaface weights: {e}")))?;
        let mut rd = load::Reader::new(&st, &exec, "retinaface");
        let net = retinaface::RetinaMnv2::load(&mut rd, class)?;
        let weight_bytes = rd.bytes;
        Ok(Self {
            exec,
            net,
            pool: Arc::default(),
            config: DetectConfig::default(),
            weight_bytes,
        })
    }

    /// The raw head plane for `n` BGR canvases already letterboxed
    /// ([n][side][side][3] u8): level-major [level][n][l * l][32] f32 - the
    /// network alone, for the stage gates.
    pub fn heads(&self, canvas: &[u8], n: usize) -> Result<Vec<f32>, GpuModelError> {
        let side = self.config.side;
        if canvas.len() != n * side * side * 3 {
            return Err(GpuModelError::Unsupported("canvas size".into()));
        }
        let c = self.exec.to_device_u8(canvas)?;
        let priors = retinaface::RetinaMnv2::priors(side);
        let mut head = self.exec.alloc(n * priors / 2 * retinaface::HEAD_COLS)?;
        self.net
            .forward(&self.exec, &self.pool, &c, n, side, &mut head)?;
        Ok(self.exec.to_host(&head)?)
    }

    /// The letterbox canvases (BGR) for `pics`, as the detector reads them -
    /// for the pixel gates.
    pub fn canvases(&self, pics: &[Picture<'_>]) -> Result<(Vec<u8>, Vec<f64>), GpuModelError> {
        let dev = self.upload(pics)?;
        let (c, f) = self.letterbox(&dev.iter().collect::<Vec<_>>())?;
        Ok((self.exec.to_host_u8_len(&c, c.len())?, f))
    }

    fn upload(&self, pics: &[Picture<'_>]) -> Result<Vec<DevPicture>, GpuModelError> {
        pics.iter()
            .map(|p| DevPicture::upload(&self.exec, p))
            .collect()
    }

    fn letterbox(&self, pics: &[&DevPicture]) -> Result<(CudaSlice<u8>, Vec<f64>), GpuModelError> {
        let side = self.config.side;
        let per = side * side * 3;
        let mut canvas = self.exec.alloc_u8(pics.len() * per)?;
        let mut factors = Vec::with_capacity(pics.len());
        for (i, p) in pics.iter().enumerate() {
            let (nw, nh, f) = letterbox_fit(p.width, p.height, side);
            self.exec.face_resize(
                &p.data,
                p.geom(),
                &mut canvas,
                (nw, nh, side, side, true),
                (i, 1),
            )?;
            factors.push(f);
        }
        Ok((canvas, factors))
    }

    /// Detect the faces in each picture (UniFace's `RetinaFace.detect`:
    /// score > conf, NMS at the IoU, best first).
    pub fn detect(&self, pics: &[Picture<'_>]) -> Result<Vec<Vec<Detection>>, GpuModelError> {
        let dev = self.upload(pics)?;
        self.detect_dev(&dev.iter().collect::<Vec<_>>())
    }

    /// [`Self::detect`] over pictures already on the device.
    pub fn detect_dev(&self, pics: &[&DevPicture]) -> Result<Vec<Vec<Detection>>, GpuModelError> {
        if pics.is_empty() {
            return Ok(Vec::new());
        }
        let cfg = self.config;
        let n = pics.len();
        let (canvas, factors) = self.letterbox(pics)?;
        let priors = retinaface::RetinaMnv2::priors(cfg.side);
        let mut head = self.exec.alloc(n * priors / 2 * retinaface::HEAD_COLS)?;
        self.net
            .forward(&self.exec, &self.pool, &canvas, n, cfg.side, &mut head)?;
        let factor = self
            .exec
            .stream
            .clone_htod(&factors)
            .map_err(|e| GpuModelError::Unsupported(format!("upload: {e}")))?;
        let mut cand = self.exec.alloc(n * CAND_CAP * 16)?;
        let mut count = self.exec.alloc_u32(n)?;
        self.exec.face_retina_decode(
            &head,
            priors,
            (cfg.side, cfg.side),
            &factor,
            cfg.conf,
            (&mut cand, CAND_CAP),
            &mut count,
            n,
        )?;
        let mut keys = self.exec.alloc_u64(n * CAND_CAP)?;
        let mut dead = self.exec.alloc_u8(n * CAND_CAP)?;
        let mut faces = self.exec.alloc(n * cfg.post_k * 15)?;
        let mut nfaces = self.exec.alloc_u32(n)?;
        self.exec.face_nms(
            (&cand, CAND_CAP, &count),
            (&mut keys, CAND_CAP, &mut dead),
            (cfg.pre_k, cfg.post_k, cfg.nms),
            &mut faces,
            &mut nfaces,
            n,
        )?;
        let nf = self.exec.to_host_u32(&nfaces)?;
        let fv = self.exec.to_host(&faces)?;
        Ok((0..n)
            .map(|i| {
                (0..nf[i] as usize)
                    .map(|j| {
                        let r = &fv[(i * cfg.post_k + j) * 15..][..15];
                        Detection {
                            bbox: [r[0], r[1], r[2], r[3]],
                            score: r[4],
                            landmarks: [
                                [r[5], r[6]],
                                [r[7], r[8]],
                                [r[9], r[10]],
                                [r[11], r[12]],
                                [r[13], r[14]],
                            ],
                        }
                    })
                    .collect()
            })
            .collect())
    }
}

impl FaceDetector {
    /// The executor the detector runs on (an index on the same device).
    pub fn executor(&self) -> Arc<GpuExecutor> {
        Arc::clone(&self.exec)
    }

    /// The quality signals of `faces` in `pic`.
    pub fn quality(
        &self,
        pic: &Picture<'_>,
        faces: &[Detection],
    ) -> Result<Vec<Quality>, GpuModelError> {
        if faces.is_empty() {
            return Ok(Vec::new());
        }
        self.quality_dev(&DevPicture::upload(&self.exec, pic)?, faces)
    }

    /// [`Self::quality`] of a picture on the device.
    pub fn quality_dev(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Quality>, GpuModelError> {
        if faces.is_empty() {
            return Ok(Vec::new());
        }
        let boxes: Vec<f32> = faces.iter().flat_map(|f| f.bbox).collect();
        let boxes = self.exec.to_device(&boxes)?;
        let mut out = self
            .exec
            .stream
            .alloc_zeros::<i64>(faces.len() * 4)
            .map_err(|e| GpuModelError::Unsupported(format!("alloc: {e}")))?;
        self.exec
            .face_quality(&pic.data, pic.geom(), (&boxes, 4), &mut out, faces.len())?;
        self.exec.synchronize()?;
        let v = self
            .exec
            .stream
            .clone_dtoh(&out)
            .map_err(|e| GpuModelError::Unsupported(format!("readback: {e}")))?;
        Ok(faces
            .iter()
            .zip(v.as_chunks::<4>().0)
            .map(|(f, s)| Quality::from_stats(*s, f))
            .collect())
    }
}

/// An IResNet recognizer on the device.
/// A recognizer's backbone.
enum RecNet {
    /// IResNet in CVLFace's or arcface_torch's layout (AdaFace, HyperFace)
    IResNet(Box<iresnet::IResNet>),
    /// arcface_torch's ViT (LVFace)
    Vit(Box<vit::Vit>),
}

impl RecNet {
    fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        crops: &CudaSlice<u8>,
        n: usize,
        emb: &mut CudaSlice<f32>,
        unit: bool,
    ) -> Result<(), GpuModelError> {
        match self {
            RecNet::IResNet(net) => net.forward(exec, pool, crops, n, emb, unit),
            RecNet::Vit(net) => net.forward(exec, pool, crops, n, emb, unit),
        }
    }
}

pub struct FaceRecognizer {
    exec: Arc<GpuExecutor>,
    net: RecNet,
    pool: Arc<Pool>,
    tpl: CudaSlice<f32>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

/// Crops a recognizer pass takes at most (bounds the activation planes:
/// ~6.5 MB a face at the 112 x 112 stage).
const REC_BATCH: usize = 64;

impl FaceRecognizer {
    /// Load a recognizer from `dir/model.safetensors` to run in `class`: a
    /// ViT when the file holds one (LVFace: `pos_embed`, `blocks.*`), else
    /// an IResNet of `layers` depth under whichever prefix its stem sits
    /// (`model.net` - CVLFace's AdaFace - or `model` - HyperFace's Lightning
    /// checkpoint - or none). RGB input.
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        layers: usize,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no faces ops (slots 1024-1032)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("iresnet weights: {e}")))?;
        let mut rd = load::Reader::new(&st, &exec, "iresnet");
        let net = if rd.has("pos_embed") {
            let v = vit::Vit::load(&mut rd, class)?;
            if v.out() != EMBED {
                return Err(GpuModelError::Unsupported(format!(
                    "a {}-d ViT embedding (the lane serves {EMBED})",
                    v.out()
                )));
            }
            RecNet::Vit(Box::new(v))
        } else {
            let prefix = ["model.net", "model", "backbone", ""]
                .into_iter()
                .find(|p| {
                    let p = if p.is_empty() {
                        String::new()
                    } else {
                        format!("{p}.")
                    };
                    rd.has(&format!("{p}input_layer.0.weight"))
                        || rd.has(&format!("{p}conv1.weight"))
                })
                .ok_or_else(|| {
                    GpuModelError::MissingMeta(format!("{}: no recognizer stem", dir.display()))
                })?;
            RecNet::IResNet(Box::new(iresnet::IResNet::load(
                &mut rd, class, prefix, layers,
            )?))
        };
        let tpl: Vec<f32> = TEMPLATE.iter().flatten().copied().collect();
        let tpl = rd.dev(&tpl)?;
        let weight_bytes = rd.bytes;
        Ok(Self {
            exec,
            net,
            pool: Arc::default(),
            tpl,
            weight_bytes,
        })
    }

    /// The net reads its crops B, G, R (it was trained so - HyperFace,
    /// AdaFace's original release); the crops stay RGB, the stem swaps.
    pub fn with_bgr_input(mut self) -> Result<Self, GpuModelError> {
        match &mut self.net {
            RecNet::IResNet(n) => n.bgr = true,
            RecNet::Vit(_) => {
                return Err(GpuModelError::Unsupported(
                    "a BGR ViT recognizer is not one any release ships".into(),
                ));
            }
        }
        Ok(self)
    }

    /// Unit embeddings of `n` aligned RGB crops [n][112][112][3] (host).
    pub fn embed_crops(&self, crops: &[u8], n: usize) -> Result<Vec<[f32; EMBED]>, GpuModelError> {
        if crops.len() != n * CROP * CROP * 3 {
            return Err(GpuModelError::Unsupported("crop plane size".into()));
        }
        let mut out = Vec::with_capacity(n);
        for start in (0..n).step_by(REC_BATCH) {
            let m = REC_BATCH.min(n - start);
            let c = self
                .exec
                .to_device_u8(&crops[start * CROP * CROP * 3..(start + m) * CROP * CROP * 3])?;
            let mut emb = self.exec.alloc(m * EMBED)?;
            self.net
                .forward(&self.exec, &self.pool, &c, m, &mut emb, true)?;
            let v = self.exec.to_host(&emb)?;
            out.extend(v.as_chunks::<EMBED>().0.iter().copied());
        }
        Ok(out)
    }

    /// The aligned crops (RGB) for `faces` of `pic` - the similarity fit and
    /// the warp, as [faces][112][112][3] on the host (for the pixel gates).
    /// `matrices` overrides the fit (forward 2 x 3, row-major, f64).
    pub fn crops(
        &self,
        pic: &Picture<'_>,
        faces: &[Detection],
        matrices: Option<&[[f64; 6]]>,
    ) -> Result<Vec<u8>, GpuModelError> {
        let c = self.crops_dev(&DevPicture::upload(&self.exec, pic)?, faces, matrices)?;
        Ok(self
            .exec
            .to_host_u8_len(&c, faces.len() * CROP * CROP * 3)?)
    }

    fn crops_dev(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
        matrices: Option<&[[f64; 6]]>,
    ) -> Result<CudaSlice<u8>, GpuModelError> {
        align(&self.exec, &self.tpl, pic, faces, matrices)
    }

    /// Unit embeddings of `faces` in `pic`: aligned on the template, then the
    /// network.
    pub fn embed(
        &self,
        pic: &Picture<'_>,
        faces: &[Detection],
    ) -> Result<Vec<[f32; EMBED]>, GpuModelError> {
        if faces.is_empty() {
            return Ok(Vec::new());
        }
        self.embed_dev(&DevPicture::upload(&self.exec, pic)?, faces)
    }

    /// [`Self::embed`] of a picture on the device.
    pub fn embed_dev(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<[f32; EMBED]>, GpuModelError> {
        let mut out = Vec::with_capacity(faces.len());
        for chunk in faces.chunks(REC_BATCH) {
            let crops = self.crops_dev(pic, chunk, None)?;
            let mut emb = self.exec.alloc(chunk.len() * EMBED)?;
            self.net
                .forward(&self.exec, &self.pool, &crops, chunk.len(), &mut emb, true)?;
            let v = self.exec.to_host(&emb)?;
            out.extend(v.as_chunks::<EMBED>().0.iter().copied());
        }
        Ok(out)
    }
}

/// One face's liveness: the two nets' softmax averaged (Silent-Face's own
/// ensemble), `live` the averaged probability of class 1 (a live face).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Liveness {
    pub live: f32,
    /// the averaged probabilities (class 1 = live)
    pub probs: [f32; 3],
}

/// MiniFASNet's crop (Silent-Face-Anti-Spoofing's `CropImage`): the box
/// (x, y, w, h as UniFace hands it over - truncated) scaled about its centre
/// by `scale`, capped to what fits, then SHIFTED back inside the picture
/// rather than clipped (the nets were trained on these shifted crops).
/// Returns the inclusive corners, or None for an empty box.
pub fn liveness_crop(
    bbox: [f32; 4],
    width: usize,
    height: usize,
    scale: f64,
) -> Option<(usize, usize, usize, usize)> {
    let (x, y) = (bbox[0] as i64 as f64, bbox[1] as i64 as f64);
    let (bw, bh) = (
        (bbox[2] - bbox[0]) as i64 as f64,
        (bbox[3] - bbox[1]) as i64 as f64,
    );
    if bw <= 0.0 || bh <= 0.0 || width < 2 || height < 2 {
        return None;
    }
    let (sw, sh) = (width as f64, height as f64);
    let scale = ((sh - 1.0) / bh).min(((sw - 1.0) / bw).min(scale));
    let (nw, nh) = (bw * scale, bh * scale);
    let (cx, cy) = (bw / 2.0 + x, bh / 2.0 + y);
    let (mut l, mut t, mut r, mut b) = (cx - nw / 2.0, cy - nh / 2.0, cx + nw / 2.0, cy + nh / 2.0);
    if l < 0.0 {
        r -= l;
        l = 0.0;
    }
    if t < 0.0 {
        b -= t;
        t = 0.0;
    }
    if r > sw - 1.0 {
        l -= r - sw + 1.0;
        r = sw - 1.0;
    }
    if b > sh - 1.0 {
        t -= b - sh + 1.0;
        b = sh - 1.0;
    }
    // Python's int() truncates toward zero
    let (l, t, r, b) = (l as i64, t as i64, r as i64, b as i64);
    if l < 0 || t < 0 || r < l || b < t {
        return None;
    }
    Some((
        l as usize,
        t as usize,
        (r as usize).min(width - 1),
        (b as usize).min(height - 1),
    ))
}

/// MiniFASNet V2 (2.7x crop) + V1SE (4.0x) on the device.
pub struct FaceLiveness {
    exec: Arc<GpuExecutor>,
    nets: Vec<(minifasnet::MiniFas, f64)>,
    pool: Arc<Pool>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceLiveness {
    /// Load each `(dir, crop scale)` net (`dir/model.safetensors`, the
    /// Minivision layout) to run in `class`.
    pub fn load(
        exec: Arc<GpuExecutor>,
        nets: &[(std::path::PathBuf, f64)],
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() || !exec.has_face_se() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no liveness ops (slot 1035)".into(),
            ));
        }
        let mut out = Vec::new();
        let mut bytes = 0;
        for (dir, scale) in nets {
            let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
                .map_err(|e| GpuModelError::Unsupported(format!("minifasnet weights: {e}")))?;
            let mut rd = load::Reader::new(&st, &exec, "minifasnet");
            let net = minifasnet::MiniFas::load(&mut rd, class, "")?;
            if net.side() != minifasnet::SIDE {
                return Err(GpuModelError::Unsupported(format!(
                    "{}: a liveness net takes {} x {} crops",
                    dir.display(),
                    minifasnet::SIDE,
                    minifasnet::SIDE
                )));
            }
            out.push((net, *scale));
            bytes += rd.bytes;
        }
        Ok(Self {
            exec,
            nets: out,
            pool: Arc::default(),
            weight_bytes: bytes,
        })
    }

    /// Each net's crops of `faces` (BGR u8 [faces][80][80][3]) - for the
    /// pixel gates.
    pub fn crops(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Vec<u8>>, GpuModelError> {
        let side = minifasnet::SIDE;
        self.nets
            .iter()
            .map(|(_, scale)| {
                let c = self.crop_plane(pic, faces, *scale)?;
                Ok(self
                    .exec
                    .to_host_u8_len(&c, faces.len() * side * side * 3)?)
            })
            .collect()
    }

    fn crop_plane(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
        scale: f64,
    ) -> Result<CudaSlice<u8>, GpuModelError> {
        let side = minifasnet::SIDE;
        let mut c = self.exec.alloc_u8(faces.len().max(1) * side * side * 3)?;
        for (i, f) in faces.iter().enumerate() {
            let (l, t, r, b) = liveness_crop(f.bbox, pic.width, pic.height, scale)
                .ok_or_else(|| GpuModelError::Unsupported("an empty face box".into()))?;
            self.exec.face_resize_crop(
                &pic.data,
                (l, t, r - l + 1, b - t + 1, pic.pitch, pic.bgr),
                &mut c,
                (side, side, true),
                i,
            )?;
        }
        Ok(c)
    }

    /// Every net's raw logits for `faces` (net-major) - for the stage gates.
    pub fn logits(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Vec<[f32; 3]>>, GpuModelError> {
        self.nets
            .iter()
            .map(|(net, scale)| {
                let c = self.crop_plane(pic, faces, *scale)?;
                net.forward(&self.exec, &self.pool, &c, faces.len())
            })
            .collect()
    }

    /// The liveness of each face.
    pub fn score(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Liveness>, GpuModelError> {
        if faces.is_empty() {
            return Ok(Vec::new());
        }
        let all = self.logits(pic, faces)?;
        let k = all.len() as f32;
        Ok((0..faces.len())
            .map(|i| {
                let mut p = [0f32; 3];
                for net in &all {
                    let l = net[i];
                    let m = l[0].max(l[1]).max(l[2]);
                    let e = l.map(|v| (v - m).exp());
                    let s = e[0] + e[1] + e[2];
                    for j in 0..3 {
                        p[j] += e[j] / s / k;
                    }
                }
                Liveness {
                    live: p[1],
                    probs: p,
                }
            })
            .collect())
    }
}

/// The 112 x 112 RGB crops of `faces` aligned on the ArcFace template
/// (`tpl`): the similarity fit (or the given forward matrices) and the warp.
fn align(
    exec: &GpuExecutor,
    tpl: &CudaSlice<f32>,
    pic: &DevPicture,
    faces: &[Detection],
    matrices: Option<&[[f64; 6]]>,
) -> Result<CudaSlice<u8>, GpuModelError> {
    let n = faces.len();
    let m = match matrices {
        Some(ms) => {
            let flat: Vec<f64> = ms.iter().flatten().copied().collect();
            exec.stream
                .clone_htod(&flat)
                .map_err(|e| GpuModelError::Unsupported(format!("upload: {e}")))?
        }
        None => {
            let lm: Vec<f32> = faces
                .iter()
                .flat_map(|f| f.landmarks.iter().flatten().copied())
                .collect();
            let lm = exec.to_device(&lm)?;
            let mut m = exec.alloc_f64(n * 6)?;
            exec.face_similarity((&lm, 10), tpl, &mut m, n)?;
            m
        }
    };
    let img_of = exec.to_device_u32(&vec![0u32; n])?;
    let mut crops = exec.alloc_u8(n * CROP * CROP * 3)?;
    exec.face_warp(
        &pic.data,
        pic.geom(),
        1,
        &m,
        &img_of,
        n,
        &mut crops,
        (CROP, CROP, false),
    )?;
    Ok(crops)
}

/// The quality regressor's backbone.
enum FiqaBackbone {
    /// eDifFIQA L / M / S: its features as they leave the head
    IResNet(Box<iresnet::IResNet>),
    /// eDifFIQA T: MobileFaceNet, its embedding taken to unit length (as the
    /// net's own forward does) before the MLP
    MobileFaceNet(Box<minifasnet::MiniFas>),
}

/// An eDifFIQA quality regressor (Babnik et al., T-BIOM 2024; the authors'
/// checkpoints): an IResNet (L / M / S, arcface_torch's layout) or
/// MobileFaceNet (T) backbone over the same aligned 112 x 112 crops the
/// recognizer reads, into an MLP - Linear(512 -> 1024) + exact GELU +
/// Linear(1024 -> 1). Higher is better.
pub struct FaceQualityNet {
    exec: Arc<GpuExecutor>,
    net: FiqaBackbone,
    l1: (CudaSlice<f32>, CudaSlice<f32>),
    l2: (CudaSlice<f32>, CudaSlice<f32>),
    pool: Arc<Pool>,
    tpl: CudaSlice<f32>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceQualityNet {
    /// Load `dir/model.safetensors` (`base_model.*` + `mlp.*`): MobileFaceNet
    /// when the file holds one, else the IResNet of `layers` depth; in `class`.
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        layers: usize,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no faces ops (slots 1024-1032)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("ediffiqa weights: {e}")))?;
        let mut rd = load::Reader::new(&st, &exec, "ediffiqa");
        let net = if rd.has("base_model.conv_6_sep.conv.weight") {
            FiqaBackbone::MobileFaceNet(Box::new(minifasnet::MiniFas::load(
                &mut rd,
                class,
                "base_model",
            )?))
        } else {
            FiqaBackbone::IResNet(Box::new(iresnet::IResNet::load(
                &mut rd,
                class,
                "base_model",
                layers,
            )?))
        };
        let hidden = 1024;
        let w1 = rd.f32s("mlp.l1.weight", &[hidden, EMBED])?;
        let b1 = rd.f32s("mlp.l1.bias", &[hidden])?;
        let w2 = rd.f32s("mlp.l2.weight", &[1, hidden])?;
        let b2 = rd.f32s("mlp.l2.bias", &[1])?;
        // the head runs in the F32 class: one output column padded to 8
        let mut w2p = vec![0f32; 8 * hidden];
        w2p[..hidden].copy_from_slice(&w2);
        let mut b2p = vec![0f32; 8];
        b2p[0] = b2[0];
        let l1 = (rd.dev(&w1)?, rd.dev(&b1)?);
        let l2 = (rd.dev(&w2p)?, rd.dev(&b2p)?);
        let tpl: Vec<f32> = TEMPLATE.iter().flatten().copied().collect();
        let tpl = rd.dev(&tpl)?;
        let weight_bytes = rd.bytes;
        Ok(Self {
            exec,
            net,
            l1,
            l2,
            pool: Arc::default(),
            tpl,
            weight_bytes,
        })
    }

    /// Quality scores of `n` aligned RGB crops [n][112][112][3] (host) -
    /// for the stage gates.
    pub fn score_crops(&self, crops: &[u8], n: usize) -> Result<Vec<f32>, GpuModelError> {
        let per = CROP * CROP * 3;
        if crops.len() != n * per {
            return Err(GpuModelError::Unsupported("crop plane size".into()));
        }
        let mut out = Vec::with_capacity(n);
        for start in (0..n).step_by(REC_BATCH) {
            let m = REC_BATCH.min(n - start);
            let c = self
                .exec
                .to_device_u8(&crops[start * per..(start + m) * per])?;
            out.extend(self.run(&c, m)?);
        }
        Ok(out)
    }

    /// The backbone's features (before the MLP) of host crops - for the
    /// stage gates.
    pub fn features_crops(&self, crops: &[u8], n: usize) -> Result<Vec<f32>, GpuModelError> {
        let c = self.exec.to_device_u8(crops)?;
        let feat = self.features(&c, n)?;
        Ok(self.exec.to_host(&feat)?)
    }

    fn features(&self, crops: &CudaSlice<u8>, m: usize) -> Result<CudaSlice<f32>, GpuModelError> {
        match &self.net {
            FiqaBackbone::IResNet(net) => {
                let mut feat = self.exec.alloc(m * EMBED)?;
                net.forward(&self.exec, &self.pool, crops, m, &mut feat, false)?;
                Ok(feat)
            }
            FiqaBackbone::MobileFaceNet(net) => {
                let stem = crate::gpu::PdFaceStem {
                    mean: [127.5; 3],
                    inv_std: [1.0 / 127.5; 3],
                    perm: [0, 1, 2],
                };
                let mut feat = net.forward_raw(&self.exec, &self.pool, crops, m, &stem)?;
                if net.out_width() != EMBED || net.side() != CROP {
                    return Err(GpuModelError::Unsupported(
                        "ediffiqa(T): a 512-wide 112 x 112 MobileFaceNet".into(),
                    ));
                }
                self.exec.face_l2norm(&mut feat, m, EMBED)?;
                Ok(feat)
            }
        }
    }

    fn run(&self, crops: &CudaSlice<u8>, m: usize) -> Result<Vec<f32>, GpuModelError> {
        use crate::gpu::{FaceAct, FaceConvOp, FaceIn, Nhwc};
        let feat = self.features(crops, m)?;
        let mut h = self.exec.alloc(m * 1024)?;
        self.exec.face_conv(FaceConvOp::new(
            FaceClass::F32,
            FaceIn::Plane(FPlane::F32(&feat), Nhwc::dense(m, 1, 1, EMBED)),
            EMBED,
            FPlane::F32(&self.l1.0),
            1024,
            1,
            1,
            Some(&self.l1.1),
            FaceAct::Gelu,
            (FPlaneMut::F32(&mut h), Nhwc::dense(m, 1, 1, 1024)),
        ))?;
        let mut q = self.exec.alloc(m * 8)?;
        self.exec.face_conv(FaceConvOp::new(
            FaceClass::F32,
            FaceIn::Plane(FPlane::F32(&h), Nhwc::dense(m, 1, 1, 1024)),
            1024,
            FPlane::F32(&self.l2.0),
            8,
            1,
            1,
            Some(&self.l2.1),
            FaceAct::None,
            (FPlaneMut::F32(&mut q), Nhwc::dense(m, 1, 1, 8)),
        ))?;
        let v = self.exec.to_host(&q)?;
        Ok((0..m).map(|i| v[i * 8]).collect())
    }

    /// Quality scores of `faces` in `pic` (aligned as the recognizer aligns).
    pub fn score(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<f32>, GpuModelError> {
        if faces.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(faces.len());
        for chunk in faces.chunks(REC_BATCH) {
            let crops = align(&self.exec, &self.tpl, pic, chunk, None)?;
            out.extend(self.run(&crops, chunk.len())?);
        }
        Ok(out)
    }
}

/// One face's demography from FairFace (Karkkainen & Joo, WACV 2021): the
/// softmax of its gender head (Male, Female - the net's own order) and age
/// head (0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, 70+). The net
/// also has a race head; it is not served - inferring race from a face is
/// what the EU AI Act's biometric-categorisation ban (Art. 5(1)(g)) covers,
/// and its logits never leave [`FaceDemography::logits`] (the gates').
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Demography {
    pub gender: [f32; 2],
    pub age: [f32; 9],
}

/// FairFace's age groups, its age head's order.
pub const AGE_GROUPS: [&str; 9] = [
    "0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+",
];

impl Demography {
    /// The likelier gender ("male" / "female") and its probability.
    pub fn gender(&self) -> (&'static str, f32) {
        if self.gender[1] > self.gender[0] {
            ("female", self.gender[1])
        } else {
            ("male", self.gender[0])
        }
    }

    /// The likeliest age group and its probability (the first on a tie).
    pub fn age_group(&self) -> (&'static str, f32) {
        let mut best = 0;
        for (i, p) in self.age.iter().enumerate() {
            if *p > self.age[best] {
                best = i;
            }
        }
        (AGE_GROUPS[best], self.age[best])
    }
}

/// FairFace's crop (UniFace's): the box truncated to integers, a quarter of
/// its width and height added each side, clipped to the picture; the
/// exclusive corners.
pub fn demography_crop(
    bbox: [f32; 4],
    width: usize,
    height: usize,
) -> Option<(usize, usize, usize, usize)> {
    let (x1, y1, x2, y2) = (
        bbox[0] as i64,
        bbox[1] as i64,
        bbox[2] as i64,
        bbox[3] as i64,
    );
    let (w, h) = (x2 - x1, y2 - y1);
    let (xp, yp) = ((w as f64 * 0.25) as i64, (h as f64 * 0.25) as i64);
    let x1 = (x1 - xp).max(0);
    let y1 = (y1 - yp).max(0);
    let x2 = (x2 + xp).min(width as i64);
    let y2 = (y2 + yp).min(height as i64);
    (x2 > x1 && y2 > y1).then_some((x1 as usize, y1 as usize, x2 as usize, y2 as usize))
}

/// FairFace's ResNet-34 (the authors' `res34_fair_align_multi_7` checkpoint)
/// on 224 x 224 RGB crops, ImageNet-normalized.
pub struct FaceDemography {
    exec: Arc<GpuExecutor>,
    net: resnet::ResNet,
    pool: Arc<Pool>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

const DEMO_SIDE: usize = 224;

impl FaceDemography {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no faces ops (slots 1024-1032)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("fairface weights: {e}")))?;
        let mut rd = load::Reader::new(&st, &exec, "fairface");
        let net = resnet::ResNet::load(&mut rd, class, DEMO_SIDE, &["fc"])?;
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
        let mut c = self
            .exec
            .alloc_u8(faces.len().max(1) * DEMO_SIDE * DEMO_SIDE * 3)?;
        for (i, f) in faces.iter().enumerate() {
            let (x1, y1, x2, y2) = demography_crop(f.bbox, pic.width, pic.height)
                .ok_or_else(|| GpuModelError::Unsupported("an empty face box".into()))?;
            self.exec.face_resize_crop(
                &pic.data,
                (x1, y1, x2 - x1, y2 - y1, pic.pitch, pic.bgr),
                &mut c,
                (DEMO_SIDE, DEMO_SIDE, false),
                i,
            )?;
        }
        Ok(c)
    }

    /// The RGB crops the net reads [faces][224][224][3] - for the pixel gates.
    pub fn crops(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<u8>, GpuModelError> {
        let c = self.crop_plane(pic, faces)?;
        Ok(self
            .exec
            .to_host_u8_len(&c, faces.len() * DEMO_SIDE * DEMO_SIDE * 3)?)
    }

    /// The 18 raw logits a face (race 7, gender 2, age 9) - for the gates.
    pub fn logits(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        let mut out = Vec::with_capacity(faces.len());
        for chunk in faces.chunks(REC_BATCH) {
            let c = self.crop_plane(pic, chunk)?;
            let norm = crate::gpu::PdFaceStem {
                mean: [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0],
                inv_std: [
                    1.0 / (0.229 * 255.0),
                    1.0 / (0.224 * 255.0),
                    1.0 / (0.225 * 255.0),
                ],
                perm: [0, 1, 2],
            };
            out.extend(
                self.net
                    .forward(&self.exec, &self.pool, &c, chunk.len(), &norm)?,
            );
        }
        Ok(out)
    }

    /// Each face's demography.
    pub fn predict(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Demography>, GpuModelError> {
        if faces.is_empty() {
            return Ok(Vec::new());
        }
        let soft = |v: &[f32]| -> Vec<f32> {
            let m = v.iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f32> = v.iter().map(|x| (x - m).exp()).collect();
            let s: f32 = e.iter().sum();
            e.iter().map(|x| x / s).collect()
        };
        Ok(self
            .logits(pic, faces)?
            .into_iter()
            .map(|l| {
                let (g, a) = (soft(&l[7..9]), soft(&l[9..18]));
                Demography {
                    gender: g.try_into().expect("2"),
                    age: a.try_into().expect("9"),
                }
            })
            .collect())
    }
}

/// One face's states from FaceAttribNet: each head's softmax probability of
/// its "present / open" class - five independent binary classifiers, so the
/// values do not sum to one and threshold one by one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceState {
    pub left_eye_open: f32,
    pub right_eye_open: f32,
    pub eyeglasses: f32,
    pub mask: f32,
    pub sunglasses: f32,
}

/// FaceAttribNet's crop (UniFace's): the box rounded half to even, clipped
/// to the picture, no margin; the exclusive corners.
pub fn attribute_crop(
    bbox: [f32; 4],
    width: usize,
    height: usize,
) -> Option<(usize, usize, usize, usize)> {
    let r = |v: f32| (v as f64).round_ties_even() as i64;
    let x1 = r(bbox[0]).max(0);
    let y1 = r(bbox[1]).max(0);
    let x2 = r(bbox[2]).min(width as i64);
    let y2 = r(bbox[3]).min(height as i64);
    (x2 > x1 && y2 > y1).then_some((x1 as usize, y1 as usize, x2 as usize, y2 as usize))
}

/// The letterbox of a `w` x `h` crop on FaceAttribNet's square: the resized
/// size (int(side * scale), at least a pixel) and where it sits (centered).
fn attribute_fit(w: usize, h: usize) -> (usize, usize, usize, usize) {
    let s = faceattribnet::SIDE;
    let scale = (s as f64 / h as f64).min(s as f64 / w as f64);
    let nw = ((w as f64 * scale) as usize).clamp(1, s);
    let nh = ((h as f64 * scale) as usize).clamp(1, s);
    (nw, nh, (s - nw) / 2, (s - nh) / 2)
}

/// Qualcomm's FaceAttribNet (AI Hub's Facial-Attribute-Detection checkpoint)
/// on 128 x 128 RGB letterboxes of the detector's boxes.
pub struct FaceAttributes {
    exec: Arc<GpuExecutor>,
    net: faceattribnet::FaceAttribNet,
    pool: Arc<Pool>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceAttributes {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() || !exec.has_face_attributes() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no face attribute ops (slots 1037, 1038)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("faceattribnet weights: {e}")))?;
        let mut rd = load::Reader::new(&st, &exec, "faceattribnet");
        let net = faceattribnet::FaceAttribNet::load(&mut rd, class)?;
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
        let s = faceattribnet::SIDE;
        let mut c = self.exec.alloc_u8(faces.len().max(1) * s * s * 3)?;
        for (i, f) in faces.iter().enumerate() {
            let (x1, y1, x2, y2) = attribute_crop(f.bbox, pic.width, pic.height)
                .ok_or_else(|| GpuModelError::Unsupported("an empty face box".into()))?;
            let (nw, nh, ox, oy) = attribute_fit(x2 - x1, y2 - y1);
            self.exec.face_resize_crop_at(
                &pic.data,
                (x1, y1, x2 - x1, y2 - y1, pic.pitch, pic.bgr),
                &mut c,
                (nw, nh, ox, oy, s, false),
                i,
            )?;
        }
        Ok(c)
    }

    /// The RGB letterboxes the net reads [faces][128][128][3] - for the
    /// pixel gates.
    pub fn crops(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<u8>, GpuModelError> {
        let s = faceattribnet::SIDE;
        let c = self.crop_plane(pic, faces)?;
        Ok(self.exec.to_host_u8_len(&c, faces.len() * s * s * 3)?)
    }

    /// The five heads' logits a face [5][2] (in [`FaceState`]'s order).
    pub fn logits(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<[[f32; 2]; 5]>, GpuModelError> {
        let mut out = Vec::with_capacity(faces.len());
        for chunk in faces.chunks(REC_BATCH) {
            let c = self.crop_plane(pic, chunk)?;
            out.extend(self.net.forward(&self.exec, &self.pool, &c, chunk.len())?);
        }
        Ok(out)
    }

    /// Each face's states.
    pub fn predict(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<FaceState>, GpuModelError> {
        if faces.is_empty() {
            return Ok(Vec::new());
        }
        // softmax's index 1 of two logits
        let p = |l: [f32; 2]| 1.0 / (1.0 + (l[0] - l[1]).exp());
        Ok(self
            .logits(pic, faces)?
            .into_iter()
            .map(|l| FaceState {
                left_eye_open: p(l[0]),
                right_eye_open: p(l[1]),
                eyeglasses: p(l[2]),
                mask: p(l[3]),
                sunglasses: p(l[4]),
            })
            .collect())
    }
}
