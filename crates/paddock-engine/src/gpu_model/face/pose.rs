//! Head pose and gaze: yakhyo's head-pose-estimation (300W-LP, a 6-D
//! rotation regressor) and gaze-estimation (Gaze360, 90 yaw and 90 pitch
//! bins of 4 degrees) on ResNet-18 / 34 / 50, MobileNetV2, MobileNetV3
//! (pose) and MobileOne-S0 (gaze) - the backbone read off the checkpoint.
//!
//! Crops are the upstream inference scripts': head pose the detector box
//! truncated to integers and widened by int(0.2 x height) left and right,
//! int(0.2 x width) above and below (their factor, axes as they wrote it);
//! gaze the truncated box as is. Both stretch the crop to the net's square
//! (INTER_LINEAR), RGB, ImageNet-normalized.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;

use super::mobilenet::{Arch, MobileNet};
use super::resnet::ResNet;
use super::{Detection, DevPicture, GpuModelError, Pool, REC_BATCH, load};
use crate::gpu::{FaceClass, GpuExecutor, PdFaceStem};

enum Net {
    ResNet(Box<ResNet>),
    Mobile(Box<MobileNet>),
}

impl Net {
    fn load(
        exec: &GpuExecutor,
        dir: &Path,
        class: FaceClass,
        what: &'static str,
        side: usize,
        heads: &[&str],
    ) -> Result<(Self, u64), GpuModelError> {
        if !exec.has_faces() || !exec.has_face_scale() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no face pose ops (slots 1024-1039)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("{what} weights: {e}")))?;
        let mut rd = load::Reader::new(&st, exec, what);
        let net = if rd.has("conv1.weight") {
            Net::ResNet(Box::new(ResNet::load(&mut rd, class, side, heads)?))
        } else {
            let arch = Arch::detect(&rd).ok_or_else(|| {
                GpuModelError::Unsupported(format!("{what}: not a ResNet, MobileNet or MobileOne"))
            })?;
            Net::Mobile(Box::new(MobileNet::load(
                &mut rd, class, arch, side, heads,
            )?))
        };
        Ok((net, rd.bytes))
    }

    fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        pics: &CudaSlice<u8>,
        n: usize,
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        let norm = PdFaceStem {
            mean: [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0],
            inv_std: [
                1.0 / (0.229 * 255.0),
                1.0 / (0.224 * 255.0),
                1.0 / (0.225 * 255.0),
            ],
            perm: [0, 1, 2],
        };
        match self {
            Net::ResNet(r) => r.forward(exec, pool, pics, n, &norm),
            Net::Mobile(m) => m.forward(exec, pool, pics, n, &norm),
        }
    }
}

/// `faces`' crops stretched to `side` x `side` RGB.
fn crops(
    exec: &GpuExecutor,
    pic: &DevPicture,
    faces: &[Detection],
    side: usize,
    crop: fn([f32; 4], usize, usize) -> Option<(usize, usize, usize, usize)>,
) -> Result<CudaSlice<u8>, GpuModelError> {
    let mut c = exec.alloc_u8(faces.len().max(1) * side * side * 3)?;
    for (i, f) in faces.iter().enumerate() {
        let (x1, y1, x2, y2) = crop(f.bbox, pic.width, pic.height)
            .ok_or_else(|| GpuModelError::Unsupported("an empty face box".into()))?;
        exec.face_resize_crop(
            &pic.data,
            (x1, y1, x2 - x1, y2 - y1, pic.pitch, pic.bgr),
            &mut c,
            (side, side, false),
            i,
        )?;
    }
    Ok(c)
}

/// The head-pose crop: the box truncated, widened as the upstream script
/// does, clipped; the exclusive corners.
pub fn head_pose_crop(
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
    let (dx, dy) = ((0.2 * h as f64) as i64, (0.2 * w as f64) as i64);
    let x1 = (x1 - dx).max(0);
    let y1 = (y1 - dy).max(0);
    let x2 = (x2 + dx).min(width as i64);
    let y2 = (y2 + dy).min(height as i64);
    (x2 > x1 && y2 > y1).then_some((x1 as usize, y1 as usize, x2 as usize, y2 as usize))
}

/// The gaze crop: the box truncated, clipped; the exclusive corners.
pub fn gaze_crop(
    bbox: [f32; 4],
    width: usize,
    height: usize,
) -> Option<(usize, usize, usize, usize)> {
    let x1 = (bbox[0] as i64).max(0);
    let y1 = (bbox[1] as i64).max(0);
    let x2 = (bbox[2] as i64).min(width as i64);
    let y2 = (bbox[3] as i64).min(height as i64);
    (x2 > x1 && y2 > y1).then_some((x1 as usize, y1 as usize, x2 as usize, y2 as usize))
}

/// A face's head pose: Euler angles in degrees (ZYX: pitch about x, yaw
/// about y, roll about z) and the rotation they come from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadPose {
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub rotation: [[f32; 3]; 3],
}

impl HeadPose {
    /// The upstream post-processing: the 6-D output's two columns
    /// Gram-Schmidt'd into a rotation (x = a / |a|, z = x × b / |...|,
    /// y = z × x, the columns x y z), then its ZYX Euler angles.
    pub fn from_6d(v: &[f32]) -> Self {
        let unit = |a: [f32; 3]| {
            let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-8);
            [a[0] / n, a[1] / n, a[2] / n]
        };
        let cross = |u: [f32; 3], w: [f32; 3]| {
            [
                u[1] * w[2] - u[2] * w[1],
                u[2] * w[0] - u[0] * w[2],
                u[0] * w[1] - u[1] * w[0],
            ]
        };
        let x = unit([v[0], v[1], v[2]]);
        let z = unit(cross(x, [v[3], v[4], v[5]]));
        let y = cross(z, x);
        let r = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
        let sy = (r[0][0] * r[0][0] + r[1][0] * r[1][0]).sqrt();
        let (ex, ey, ez) = if sy < 1e-6 {
            (f32::atan2(-r[1][2], r[1][1]), f32::atan2(-r[2][0], sy), 0.0)
        } else {
            (
                f32::atan2(r[2][1], r[2][2]),
                f32::atan2(-r[2][0], sy),
                f32::atan2(r[1][0], r[0][0]),
            )
        };
        Self {
            pitch: ex.to_degrees(),
            yaw: ey.to_degrees(),
            roll: ez.to_degrees(),
            rotation: r,
        }
    }
}

const POSE_SIDE: usize = 224;
const GAZE_SIDE: usize = 448;
/// Gaze360's bins: 90 of 4 degrees from -180.
const GAZE_BINS: usize = 90;

/// A head-pose regressor (any of the upstream backbones).
pub struct FaceHeadPose {
    exec: Arc<GpuExecutor>,
    net: Net,
    pub(super) pool: Arc<Pool>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceHeadPose {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        let (net, weight_bytes) =
            Net::load(&exec, dir, class, "headpose", POSE_SIDE, &["linear_reg"])?;
        Ok(Self {
            exec,
            net,
            pool: Arc::default(),
            weight_bytes,
        })
    }

    /// The RGB crops the net reads [faces][224][224][3] - for the pixel gates.
    pub fn crops(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<u8>, GpuModelError> {
        let c = crops(&self.exec, pic, faces, POSE_SIDE, head_pose_crop)?;
        Ok(self
            .exec
            .to_host_u8_len(&c, faces.len() * POSE_SIDE * POSE_SIDE * 3)?)
    }

    /// The raw 6-D outputs a face - for the gates.
    pub fn raw(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        let mut out = Vec::with_capacity(faces.len());
        for chunk in faces.chunks(REC_BATCH) {
            let c = crops(&self.exec, pic, chunk, POSE_SIDE, head_pose_crop)?;
            out.extend(self.net.forward(&self.exec, &self.pool, &c, chunk.len())?);
        }
        Ok(out)
    }

    /// Each face's head pose.
    pub fn estimate(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<HeadPose>, GpuModelError> {
        Ok(self
            .raw(pic, faces)?
            .iter()
            .map(|v| HeadPose::from_6d(v))
            .collect())
    }
}

/// A face's gaze direction in radians (pitch up / down, yaw left / right).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaze {
    pub pitch: f32,
    pub yaw: f32,
}

impl Gaze {
    /// The upstream post-processing: each head's softmax, its expectation
    /// over the bin indices, x 4 - 180 degrees, in radians.
    pub fn from_logits(v: &[f32]) -> Self {
        let angle = |l: &[f32]| {
            let m = l.iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
            let s: f32 = e.iter().sum();
            let idx: f32 = e.iter().enumerate().map(|(i, p)| p / s * i as f32).sum();
            (idx * 4.0 - 180.0).to_radians()
        };
        Self {
            yaw: angle(&v[..GAZE_BINS]),
            pitch: angle(&v[GAZE_BINS..2 * GAZE_BINS]),
        }
    }
}

/// A gaze estimator (any of the upstream backbones).
pub struct FaceGaze {
    exec: Arc<GpuExecutor>,
    net: Net,
    pub(super) pool: Arc<Pool>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceGaze {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        let (net, weight_bytes) = Net::load(
            &exec,
            dir,
            class,
            "gaze",
            GAZE_SIDE,
            &["fc_yaw", "fc_pitch"],
        )?;
        Ok(Self {
            exec,
            net,
            pool: Arc::default(),
            weight_bytes,
        })
    }

    /// The RGB crops the net reads [faces][448][448][3] - for the pixel gates.
    pub fn crops(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<u8>, GpuModelError> {
        let c = crops(&self.exec, pic, faces, GAZE_SIDE, gaze_crop)?;
        Ok(self
            .exec
            .to_host_u8_len(&c, faces.len() * GAZE_SIDE * GAZE_SIDE * 3)?)
    }

    /// The raw logits a face: 90 yaw bins, then 90 pitch bins - for the gates.
    pub fn logits(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Vec<f32>>, GpuModelError> {
        let mut out = Vec::with_capacity(faces.len());
        // 448 x 448 pictures: a smaller batch keeps the planes in bounds
        for chunk in faces.chunks(REC_BATCH / 4) {
            let c = crops(&self.exec, pic, chunk, GAZE_SIDE, gaze_crop)?;
            out.extend(self.net.forward(&self.exec, &self.pool, &c, chunk.len())?);
        }
        Ok(out)
    }

    /// Each face's gaze.
    pub fn estimate(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Gaze>, GpuModelError> {
        Ok(self
            .logits(pic, faces)?
            .iter()
            .map(|v| Gaze::from_logits(v))
            .collect())
    }
}
