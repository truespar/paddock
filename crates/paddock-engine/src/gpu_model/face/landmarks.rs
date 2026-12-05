//! Dense landmarks: PIPNet (Jin et al., IJCV 2021) on a ResNet-18 at 256 x
//! 256 - yakhyo's conversions of the WFLW (98 points) and 300W + CelebA
//! (68, semi-supervised) checkpoints. The heads are five 1 x 1 convs over
//! the 8 x 8 map (a score map a landmark, its x / y offsets, ten neighbour
//! offsets each way), one GEMM side by side; the decode runs on the device
//! (slot 1040) through the cut's own reverse-neighbour table
//! (`pipnet.safetensors`, built from the training set's mean face).
//!
//! The crop is UniFace's / upstream's: the box widened by 10 % left and
//! right, its top and bottom moved down by 10 % of its height, clipped, the
//! corners inclusive; stretched to 256 (INTER_LINEAR), RGB, ImageNet
//! normalization.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use paddock_models::safetensors::{SafetensorsFile, StDtype};

use super::resnet::ResNet;
use super::{Detection, DevPicture, GpuModelError, Pool, REC_BATCH, load};
use crate::gpu::{FaceClass, GpuExecutor, PdFaceStem};

const SIDE: usize = 256;
const STRIDE: usize = 32;

/// PIPNet's crop of a box, the exclusive corners (upstream keeps the right
/// and bottom edges inclusive).
pub fn landmark_crop(
    bbox: [f32; 4],
    width: usize,
    height: usize,
) -> Option<(usize, usize, usize, usize)> {
    let (x1, y1, x2, y2) = (
        bbox[0] as f64,
        bbox[1] as f64,
        bbox[2] as f64,
        bbox[3] as f64,
    );
    let px = ((x2 - x1 + 1.0) * 0.1) as i64 as f64;
    let py = ((y2 - y1 + 1.0) * 0.1) as i64 as f64;
    let x1 = ((x1 - px) as i64).max(0);
    let y1 = ((y1 + py) as i64).max(0);
    let x2 = ((x2 + px) as i64).min(width as i64 - 1);
    let y2 = ((y2 + py) as i64).min(height as i64 - 1);
    (x2 >= x1 && y2 >= y1).then_some((x1 as usize, y1 as usize, x2 as usize + 1, y2 as usize + 1))
}

/// A PIPNet landmark regressor (98 or 68 points).
pub struct FaceLandmarks {
    exec: Arc<GpuExecutor>,
    net: ResNet,
    pub(super) pool: Arc<Pool>,
    rev: CudaSlice<i32>,
    max_len: usize,
    nb: usize,
    /// the landmarks a face
    pub points: usize,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

impl FaceLandmarks {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() || !exec.has_face_pipnet() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no landmark ops (slots 1024-1040)".into(),
            ));
        }
        let bad = |e: String| GpuModelError::Unsupported(format!("pipnet: {e}"));
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| bad(e.to_string()))?;
        let mut rd = load::Reader::new(&st, &exec, "pipnet");
        let points = rd
            .st
            .tensor("cls_layer.weight")
            .and_then(|(t, _)| t.shape.first().copied())
            .ok_or_else(|| bad("no cls_layer".into()))?;
        let nbl = rd
            .st
            .tensor("nb_x_layer.weight")
            .and_then(|(t, _)| t.shape.first().copied())
            .unwrap_or(0);
        if points == 0 || !nbl.is_multiple_of(points) {
            return Err(bad("head shapes".into()));
        }
        let nb = nbl / points;
        let net = ResNet::load(
            &mut rd,
            class,
            SIDE,
            &[
                "cls_layer",
                "x_layer",
                "y_layer",
                "nb_x_layer",
                "nb_y_layer",
            ],
        )?;
        // the decode table: (j, k) int64 pairs [points][max_len][2]
        let tf = SafetensorsFile::open(&dir.join("pipnet.safetensors"))
            .map_err(|e| bad(e.to_string()))?;
        let (t, b) = tf
            .bytes("reverse_index")
            .ok_or_else(|| bad("no reverse_index".into()))?;
        if t.dtype != StDtype::I64 || t.shape.len() != 3 || t.shape[0] != points || t.shape[2] != 2
        {
            return Err(bad(format!("reverse_index {:?} {:?}", t.dtype, t.shape)));
        }
        let max_len = t.shape[1];
        let host: Vec<i32> = b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c) as i32)
            .collect();
        if host
            .chunks(2)
            .any(|p| p[0] < 0 || p[0] as usize >= points || p[1] < 0 || p[1] as usize >= nb)
        {
            return Err(bad("reverse_index out of range".into()));
        }
        let rev = exec.to_device_i32(&host)?;
        let weight_bytes = rd.bytes + (host.len() * 4) as u64;
        Ok(Self {
            exec,
            net,
            pool: Arc::default(),
            rev,
            max_len,
            nb,
            points,
            weight_bytes,
        })
    }

    fn crop_plane(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<CudaSlice<u8>, GpuModelError> {
        let mut c = self.exec.alloc_u8(faces.len().max(1) * SIDE * SIDE * 3)?;
        for (i, f) in faces.iter().enumerate() {
            let (x1, y1, x2, y2) = landmark_crop(f.bbox, pic.width, pic.height)
                .ok_or_else(|| GpuModelError::Unsupported("an empty face box".into()))?;
            self.exec.face_resize_crop(
                &pic.data,
                (x1, y1, x2 - x1, y2 - y1, pic.pitch, pic.bgr),
                &mut c,
                (SIDE, SIDE, false),
                i,
            )?;
        }
        Ok(c)
    }

    /// The RGB crops the net reads [faces][256][256][3] - for the pixel gates.
    pub fn crops(&self, pic: &DevPicture, faces: &[Detection]) -> Result<Vec<u8>, GpuModelError> {
        let c = self.crop_plane(pic, faces)?;
        Ok(self
            .exec
            .to_host_u8_len(&c, faces.len() * SIDE * SIDE * 3)?)
    }

    /// Each face's landmarks in picture pixels.
    pub fn landmarks(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Vec<[f32; 2]>>, GpuModelError> {
        let norm = PdFaceStem {
            mean: [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0],
            inv_std: [
                1.0 / (0.229 * 255.0),
                1.0 / (0.224 * 255.0),
                1.0 / (0.225 * 255.0),
            ],
            perm: [0, 1, 2],
        };
        let l = self.points;
        let mut out = Vec::with_capacity(faces.len());
        for chunk in faces.chunks(REC_BATCH) {
            let n = chunk.len();
            let c = self.crop_plane(pic, chunk)?;
            let (maps, h, cp) = self.net.forward_map(&self.exec, &self.pool, &c, n, &norm)?;
            let mut unit = self.exec.alloc(n * l * 2)?;
            self.exec.face_pipnet(
                &maps,
                (n, h * h, h, cp),
                (l, self.nb),
                &self.rev,
                self.max_len,
                STRIDE as f32 / SIDE as f32,
                &mut unit,
            )?;
            let u = self.exec.to_host(&unit)?;
            for (i, f) in chunk.iter().enumerate() {
                let (x1, y1, x2, y2) = landmark_crop(f.bbox, pic.width, pic.height)
                    .ok_or_else(|| GpuModelError::Unsupported("an empty face box".into()))?;
                let (cw, ch) = ((x2 - x1) as f32, (y2 - y1) as f32);
                out.push(
                    (0..l)
                        .map(|p| {
                            let b = (i * l + p) * 2;
                            [u[b] * cw + x1 as f32, u[b + 1] * ch + y1 as f32]
                        })
                        .collect(),
                );
            }
        }
        Ok(out)
    }
}
