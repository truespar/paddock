//! The faces lane's GPU thread: it owns the executor, the detector, the
//! recognizer and the add-ons' nets, and runs one job at a time - detect a
//! request's pictures, order each picture's faces by box area (InsightFace
//! Server's order), take the quality signals, embed what the request asks
//! for, run the add-ons it asks for. Requests reach it over a bounded
//! channel; a full queue is a 503, not an unbounded backlog.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};

use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::face::{
    Class, Demography, Detection, DevPicture, FaceAttributes, FaceDemography, FaceDetector,
    FaceGaze, FaceHeadPose, FaceLandmarks, FaceLiveness, FaceMesh, FacePool, FaceQualityNet,
    FaceRecognizer, FaceState, Gaze, HeadPose, Mesh, Picture, Quality,
};
use paddock_engine::metrics::EngineMetrics;

use super::mrz::read::{MrzNets, Reading, read};

/// How one face is chosen from a picture (compare, embeddings, search,
/// enrollment): the largest box, or InsightFace's `center_largest` - area
/// minus twice the squared distance of the box centre from the picture's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    Largest,
    CenterLargest,
}

impl Selection {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "largest" => Some(Selection::Largest),
            "center_largest" => Some(Selection::CenterLargest),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Selection::Largest => "largest",
            Selection::CenterLargest => "center_largest",
        }
    }
}

/// A decoded picture: RGB u8, upright.
#[derive(Clone)]
pub struct Pic {
    pub rgb: Vec<u8>,
    pub w: usize,
    pub h: usize,
}

/// One face of a picture.
#[derive(Clone, Debug)]
pub struct Obs {
    pub det: Detection,
    pub quality: Quality,
    pub embedding: Option<Vec<f32>>,
    /// the liveness verdict, when the job asked for one
    pub live: Option<Live>,
    /// the learned quality score (eDifFIQA), when the job asked for one
    pub fiqa: Option<f32>,
    /// the attributes, when the job asked for them
    pub attributes: Option<Attributes>,
    /// the head pose and the gaze, when the job asked for them
    pub head_pose: Option<HeadPose>,
    pub gaze: Option<Gaze>,
    /// the dense landmarks (picture pixels), when the job asked for them
    pub landmarks: Option<Vec<[f32; 2]>>,
    /// the face mesh, when the job asked for it
    pub mesh: Option<Mesh>,
}

impl Obs {
    /// A detected face with nothing beyond the detector's signals yet.
    fn bare(det: Detection, quality: Quality) -> Self {
        Self {
            det,
            quality,
            embedding: None,
            live: None,
            fiqa: None,
            attributes: None,
            head_pose: None,
            gaze: None,
            landmarks: None,
            mesh: None,
        }
    }
}

/// One face's per-face add-on results (liveness has its own scope).
#[derive(Clone, Debug, Default)]
struct FaceExtras {
    fiqa: Option<f32>,
    attributes: Option<Attributes>,
    head_pose: Option<HeadPose>,
    gaze: Option<Gaze>,
    landmarks: Option<Vec<[f32; 2]>>,
    mesh: Option<Mesh>,
}

impl FaceExtras {
    fn apply(self, o: &mut Obs) {
        o.fiqa = self.fiqa;
        o.attributes = self.attributes;
        o.head_pose = self.head_pose;
        o.gaze = self.gaze;
        o.landmarks = self.landmarks;
        o.mesh = self.mesh;
    }
}

/// A face's attributes: FairFace's demography (age group and gender - its
/// race head is never served) and FaceAttribNet's states, each when the
/// bundle carries the net.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attributes {
    pub demography: Option<Demography>,
    pub state: Option<FaceState>,
}

/// The per-face add-ons a job runs beyond detection (each only when its
/// nets are loaded).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Addons {
    /// the learned quality score
    pub fiqa: bool,
    pub attributes: bool,
    pub head_pose: bool,
    pub gaze: bool,
    pub landmarks: bool,
    pub mesh: bool,
}

/// The nets a lane loads: the detector and recognizer, and the add-ons'
/// when they are on.
pub(crate) struct NetDirs {
    pub det: PathBuf,
    pub rec: PathBuf,
    /// the recognizer's IResNet depth (ViTs ignore it)
    pub layers: usize,
    pub rec_bgr: bool,
    /// the anti-spoofing nets and their crop scales
    pub live: Option<Vec<(PathBuf, f64)>>,
    /// an eDifFIQA regressor and its backbone depth
    pub fiqa: Option<(PathBuf, usize)>,
    pub demography: Option<PathBuf>,
    pub states: Option<PathBuf>,
    pub head_pose: Option<PathBuf>,
    pub gaze: Option<PathBuf>,
    pub landmarks: Option<PathBuf>,
    pub mesh: Option<PathBuf>,
    /// the MRZ read's detector and recognizer
    pub mrz: Option<(PathBuf, PathBuf)>,
}

/// The add-ons' nets, loaded.
struct Extras {
    live: Option<FaceLiveness>,
    fiqa: Option<FaceQualityNet>,
    demography: Option<FaceDemography>,
    states: Option<FaceAttributes>,
    head_pose: Option<FaceHeadPose>,
    gaze: Option<FaceGaze>,
    landmarks: Option<FaceLandmarks>,
    mesh: Option<FaceMesh>,
    mrz: Option<MrzNets>,
}

/// The activation planes kept cached between jobs: a camera's steady
/// frames reuse them, a burst of many faces gives the rest back.
const POOL_KEEP: usize = 768 << 20;

/// Freed device memory the CUDA pool keeps across requests.
const POOL_HOLD: u64 = 1 << 30;

impl Extras {
    fn share_pool(&mut self, pool: &FacePool) {
        if let Some(n) = self.live.as_mut() {
            n.share_pool(pool);
        }
        if let Some(n) = self.fiqa.as_mut() {
            n.share_pool(pool);
        }
        if let Some(n) = self.demography.as_mut() {
            n.share_pool(pool);
        }
        if let Some(n) = self.states.as_mut() {
            n.share_pool(pool);
        }
        if let Some(n) = self.head_pose.as_mut() {
            n.share_pool(pool);
        }
        if let Some(n) = self.gaze.as_mut() {
            n.share_pool(pool);
        }
        if let Some(n) = self.landmarks.as_mut() {
            n.share_pool(pool);
        }
        if let Some(n) = self.mesh.as_mut() {
            n.share_pool(pool);
        }
        if let Some(n) = self.mrz.as_mut() {
            n.share_pool(pool);
        }
    }
}

/// One face's pose-side add-ons.
type Poses = (Option<HeadPose>, Option<Gaze>);

impl Extras {
    /// The attributes of `faces` in `pic` (None for each when no net runs).
    fn attributes(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
    ) -> Result<Vec<Option<Attributes>>, String> {
        if self.demography.is_none() && self.states.is_none() {
            return Ok(vec![None; faces.len()]);
        }
        let e = |e: paddock_engine::gpu_model::face::GpuModelError| e.to_string();
        let demo = match &self.demography {
            Some(n) => n
                .predict(pic, faces)
                .map_err(e)?
                .into_iter()
                .map(Some)
                .collect(),
            None => vec![None; faces.len()],
        };
        let states = match &self.states {
            Some(n) => n
                .predict(pic, faces)
                .map_err(e)?
                .into_iter()
                .map(Some)
                .collect(),
            None => vec![None; faces.len()],
        };
        Ok(demo
            .into_iter()
            .zip(states)
            .map(|(demography, state)| Some(Attributes { demography, state }))
            .collect())
    }

    /// The head pose and gaze of `faces` in `pic`, those `addons` ask for.
    fn poses(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
        addons: Addons,
    ) -> Result<Vec<Poses>, String> {
        let e = |e: paddock_engine::gpu_model::face::GpuModelError| e.to_string();
        let pose: Vec<Option<HeadPose>> = match (&self.head_pose, addons.head_pose) {
            (Some(n), true) => n
                .estimate(pic, faces)
                .map_err(e)?
                .into_iter()
                .map(Some)
                .collect(),
            _ => vec![None; faces.len()],
        };
        let gaze: Vec<Option<Gaze>> = match (&self.gaze, addons.gaze) {
            (Some(n), true) => n
                .estimate(pic, faces)
                .map_err(e)?
                .into_iter()
                .map(Some)
                .collect(),
            _ => vec![None; faces.len()],
        };
        Ok(pose.into_iter().zip(gaze).collect())
    }

    /// The dense landmarks of `faces` in `pic`, when `addons` ask for them.
    fn landmarks(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
        addons: Addons,
    ) -> Result<Vec<Option<Vec<[f32; 2]>>>, String> {
        Ok(match (&self.landmarks, addons.landmarks) {
            (Some(n), true) => n
                .landmarks(pic, faces)
                .map_err(|e| e.to_string())?
                .into_iter()
                .map(Some)
                .collect(),
            _ => vec![None; faces.len()],
        })
    }

    /// Every per-face add-on `addons` asks for (all but liveness) on
    /// `faces` in `pic`.
    fn per_face(
        &self,
        pic: &DevPicture,
        faces: &[Detection],
        addons: Addons,
    ) -> Result<Vec<FaceExtras>, String> {
        let e = |e: paddock_engine::gpu_model::face::GpuModelError| e.to_string();
        let mut out = vec![FaceExtras::default(); faces.len()];
        if faces.is_empty() {
            return Ok(out);
        }
        if let (Some(q), true) = (&self.fiqa, addons.fiqa) {
            for (o, v) in out.iter_mut().zip(q.score(pic, faces).map_err(e)?) {
                o.fiqa = Some(v);
            }
        }
        if addons.attributes {
            for (o, a) in out.iter_mut().zip(self.attributes(pic, faces)?) {
                o.attributes = a;
            }
        }
        if addons.head_pose || addons.gaze {
            for (o, (p, g)) in out.iter_mut().zip(self.poses(pic, faces, addons)?) {
                o.head_pose = p;
                o.gaze = g;
            }
        }
        if addons.landmarks {
            for (o, l) in out.iter_mut().zip(self.landmarks(pic, faces, addons)?) {
                o.landmarks = l;
            }
        }
        if let (Some(m), true) = (&self.mesh, addons.mesh) {
            for (o, v) in out.iter_mut().zip(m.mesh(pic, faces).map_err(e)?) {
                o.mesh = Some(v);
            }
        }
        Ok(out)
    }
}

/// A face's liveness: the nets' averaged live probability and the verdict
/// at the threshold the job ran under.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Live {
    pub score: f32,
    pub is_live: bool,
}

/// Which faces a job scores for liveness (every face, or only the selected
/// one) and the verdict's threshold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LiveReq {
    pub all: bool,
    pub threshold: f32,
}

/// Which faces of each picture a job embeds.
#[derive(Clone, Copy, Debug)]
pub enum Embed {
    None,
    /// the one face the selection picks (it comes back first)
    Selected(Selection),
}

struct Analyze {
    pics: Vec<Pic>,
    conf: f32,
    nms: f32,
    embed: Embed,
    live: Option<LiveReq>,
    addons: Addons,
    reply: tokio::sync::oneshot::Sender<Result<Vec<Vec<Obs>>, String>>,
}

/// A change to (or a query of) a collection's device index.
pub(crate) enum IndexOp {
    /// (re)build it from every sample: (rowid, person, embedding)
    Load(Vec<(i64, String, Vec<f32>)>),
    Add(Vec<(i64, String, Vec<f32>)>),
    Remove(Vec<i64>),
    Drop,
    /// people ranked by their best sample's cosine to `query`, those at or
    /// above `threshold`, at most `limit`, `exclude` left out
    Search {
        query: Vec<f32>,
        limit: usize,
        threshold: f32,
        exclude: Option<String>,
    },
}

/// One person's best match: (person, the sample's rowid, cosine).
pub(crate) type Hit = (String, i64, f32);

enum Job {
    Analyze(Analyze),
    /// a picture's MRZ (the zone is personal data: nothing logged)
    Mrz {
        pic: Pic,
        reply: tokio::sync::oneshot::Sender<Result<Option<Reading>, String>>,
    },
    Scene(Box<SceneJob>),
    Index {
        collection: String,
        op: IndexOp,
        reply: tokio::sync::oneshot::Sender<Result<Option<Vec<Hit>>, String>>,
    },
}

/// A collection's device index and each row's person.
struct Indexed {
    index: paddock_engine::gpu_model::face::FaceIndex,
    person: std::collections::HashMap<u64, String>,
}

pub(crate) struct Worker {
    tx: SyncSender<Job>,
    metrics: Arc<EngineMetrics>,
    /// the device the lane runs on (video decoders open on it)
    pub(crate) exec: Arc<GpuExecutor>,
}

fn area(d: &Detection) -> f32 {
    (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])
}

/// The index `sel` picks among `faces` of a w x h picture (the first on a
/// tie, as InsightFace's max() keeps).
fn pick(faces: &[Obs], sel: Selection, w: usize, h: usize) -> Option<usize> {
    let score = |o: &Obs| {
        let a = area(&o.det) as f64;
        match sel {
            Selection::Largest => a,
            Selection::CenterLargest => {
                let cx = (o.det.bbox[0] + o.det.bbox[2]) as f64 * 0.5 - w as f64 * 0.5;
                let cy = (o.det.bbox[1] + o.det.bbox[3]) as f64 * 0.5 - h as f64 * 0.5;
                a - 2.0 * (cx * cx + cy * cy)
            }
        }
    };
    let mut best: Option<(usize, f64)> = None;
    for (i, o) in faces.iter().enumerate() {
        let s = score(o);
        if best.is_none_or(|(_, b)| s > b) {
            best = Some((i, s));
        }
    }
    best.map(|(i, _)| i)
}

impl Worker {
    pub(crate) fn spawn(
        nets: NetDirs,
        gpu: usize,
        pack: Option<PathBuf>,
        budget: Option<u64>,
    ) -> Result<Self, String> {
        let (tx, rx) = sync_channel::<Job>(32);
        let (ready, wait) = std::sync::mpsc::channel::<Result<Arc<GpuExecutor>, String>>();
        let metrics = Arc::new(EngineMetrics::default());
        let m = Arc::clone(&metrics);
        std::thread::Builder::new()
            .name("paddock-faces".into())
            .spawn(move || {
                let built = (|| -> Result<(FaceDetector, FaceRecognizer, Extras), String> {
                    let exec =
                        GpuExecutor::with_pack(gpu, pack.as_deref()).map_err(|e| e.to_string())?;
                    crate::serving::note_device_cc(&exec);
                    if let Some(b) = budget {
                        exec.set_vram_budget(b);
                    }
                    // the nets allocate per request (maps, logits): keep
                    // what they free instead of regrowing the pool each time
                    exec.keep_mem_pool(POOL_HOLD);
                    let exec = Arc::new(exec);
                    // the detector holds the reference's f32 landmarks only in
                    // its F32 class; the recognizer is exact enough in f16
                    let det = FaceDetector::load(exec.clone(), &nets.det, Class::F32)
                        .map_err(|e| format!("face detector: {e}"))?;
                    let mut rec =
                        FaceRecognizer::load(exec.clone(), &nets.rec, nets.layers, Class::F16)
                            .map_err(|e| format!("face recognizer: {e}"))?;
                    if nets.rec_bgr {
                        rec = rec
                            .with_bgr_input()
                            .map_err(|e| format!("face recognizer: {e}"))?;
                    }
                    // the anti-spoofing nets are tiny (80 x 80): their F32
                    // class costs nothing and holds the reference's logits
                    let live = match &nets.live {
                        Some(n) => Some(
                            FaceLiveness::load(exec.clone(), n, Class::F32)
                                .map_err(|e| format!("face liveness: {e}"))?,
                        ),
                        None => None,
                    };
                    // the regressor reads the recognizer's crops, in its class
                    let fiqa = match &nets.fiqa {
                        Some((dir, layers)) => Some(
                            FaceQualityNet::load(exec.clone(), dir, *layers, Class::F16)
                                .map_err(|e| format!("face quality: {e}"))?,
                        ),
                        None => None,
                    };
                    // the attribute nets in f16: both hold every decision of
                    // their f32 references (FaceAttribNet bar coin tosses)
                    let demography = match &nets.demography {
                        Some(dir) => Some(
                            FaceDemography::load(exec.clone(), dir, Class::F16)
                                .map_err(|e| format!("face demography: {e}"))?,
                        ),
                        None => None,
                    };
                    let states = match &nets.states {
                        Some(dir) => Some(
                            FaceAttributes::load(exec.clone(), dir, Class::F16)
                                .map_err(|e| format!("face attributes: {e}"))?,
                        ),
                        None => None,
                    };
                    // pose and gaze in the F32 class: f16 or TF32 activations
                    // move the light backbones' angles by degrees
                    let head_pose = match &nets.head_pose {
                        Some(dir) => Some(
                            FaceHeadPose::load(exec.clone(), dir, Class::F32)
                                .map_err(|e| format!("face head pose: {e}"))?,
                        ),
                        None => None,
                    };
                    let gaze = match &nets.gaze {
                        Some(dir) => Some(
                            FaceGaze::load(exec.clone(), dir, Class::F32)
                                .map_err(|e| format!("face gaze: {e}"))?,
                        ),
                        None => None,
                    };
                    // landmarks in the F32 class too: a flipped score-map cell
                    // moves a landmark by an eighth of its crop
                    let landmarks = match &nets.landmarks {
                        Some(dir) => Some(
                            FaceLandmarks::load(exec.clone(), dir, Class::F32)
                                .map_err(|e| format!("face landmarks: {e}"))?,
                        ),
                        None => None,
                    };
                    // the mesh in the F32 class: f16 moves its points by pixels
                    let mesh = match &nets.mesh {
                        Some(dir) => Some(
                            FaceMesh::load(exec.clone(), dir, Class::F32)
                                .map_err(|e| format!("face mesh: {e}"))?,
                        ),
                        None => None,
                    };
                    let mrz = match &nets.mrz {
                        Some((d, r)) => Some(MrzNets::load(exec, d, r)?),
                        None => None,
                    };
                    Ok((
                        det,
                        rec,
                        Extras {
                            live,
                            fiqa,
                            demography,
                            states,
                            head_pose,
                            gaze,
                            landmarks,
                            mesh,
                            mrz,
                        },
                    ))
                })();
                let (mut det, mut rec, mut extras) = match built {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let weights = det.weight_bytes
                    + rec.weight_bytes
                    + extras.live.as_ref().map_or(0, |l| l.weight_bytes)
                    + extras.fiqa.as_ref().map_or(0, |q| q.weight_bytes)
                    + extras.demography.as_ref().map_or(0, |n| n.weight_bytes)
                    + extras.states.as_ref().map_or(0, |n| n.weight_bytes)
                    + extras.head_pose.as_ref().map_or(0, |n| n.weight_bytes)
                    + extras.gaze.as_ref().map_or(0, |n| n.weight_bytes)
                    + extras.landmarks.as_ref().map_or(0, |n| n.weight_bytes)
                    + extras.mesh.as_ref().map_or(0, |n| n.weight_bytes)
                    + extras.mrz.as_ref().map_or(0, |n| n.weight_bytes());
                m.weights_mem_bytes.store(weights, Relaxed);
                m.model_mem_bytes.store(weights, Relaxed);
                // one pool of activation planes for every net: they run one
                // at a time here, so a plane one hands back serves the next
                let pool = FacePool::default();
                det.share_pool(&pool);
                rec.share_pool(&pool);
                extras.share_pool(&pool);
                if ready.send(Ok(det.executor())).is_err() {
                    return;
                }
                let mut indexes: std::collections::HashMap<String, Indexed> = Default::default();
                while let Ok(job) = rx.recv() {
                    match job {
                        Job::Analyze(job) => {
                            let out = run(&mut det, &rec, &extras, &job);
                            pool.trim(POOL_KEEP);
                            let _ = job.reply.send(out);
                        }
                        Job::Index {
                            collection,
                            op,
                            reply,
                        } => {
                            let out = index_op(&det, &mut indexes, collection, op);
                            let _ = reply.send(out);
                        }
                        Job::Mrz { pic, reply } => {
                            let out = mrz_job(&extras, &det, pic);
                            pool.trim(POOL_KEEP);
                            let _ = reply.send(out);
                        }
                        Job::Scene(job) => {
                            let out = scene(&mut det, &rec, &extras, &indexes, &job);
                            pool.trim(POOL_KEEP);
                            let _ = job.reply.send(out);
                        }
                    }
                }
            })
            .map_err(|e| format!("faces thread: {e}"))?;
        let exec = wait
            .recv()
            .map_err(|_| "the faces thread exited while loading".to_string())??;
        Ok(Self { tx, metrics, exec })
    }

    pub(crate) fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Detect (and embed per `embed`) every picture; faces ordered by box
    /// area, largest first, except that a selected face comes first.
    pub(crate) async fn analyze(
        &self,
        pics: Vec<Pic>,
        (conf, nms): (f32, f32),
        embed: Embed,
        live: Option<LiveReq>,
        addons: Addons,
    ) -> Result<Vec<Vec<Obs>>, WorkerError> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        match self.tx.try_send(Job::Analyze(Analyze {
            pics,
            conf,
            nms,
            embed,
            live,
            addons,
            reply,
        })) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(WorkerError::Busy),
            Err(TrySendError::Disconnected(_)) => return Err(WorkerError::Gone),
        }
        rx.await
            .map_err(|_| WorkerError::Gone)?
            .map_err(WorkerError::Engine)
    }
}

impl Worker {
    /// The MRZ of a picture (None when it holds none).
    pub(crate) async fn mrz(&self, pic: Pic) -> Result<Option<Reading>, WorkerError> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        match self.tx.try_send(Job::Mrz { pic, reply }) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(WorkerError::Busy),
            Err(TrySendError::Disconnected(_)) => return Err(WorkerError::Gone),
        }
        rx.await
            .map_err(|_| WorkerError::Gone)?
            .map_err(WorkerError::Engine)
    }

    /// One stream frame: every face, the strong ones quality-scored,
    /// embedded and searched (see [`Scene`]).
    pub(crate) async fn scene(
        &self,
        frame: Frame,
        (conf, nms): (f32, f32),
        max_faces: usize,
        search: Option<(String, f32)>,
        live: Option<f32>,
        addons: Addons,
    ) -> Result<Scene, WorkerError> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        match self.tx.try_send(Job::Scene(Box::new(SceneJob {
            frame,
            conf,
            nms,
            max_faces,
            search,
            live,
            addons,
            reply,
        }))) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(WorkerError::Busy),
            Err(TrySendError::Disconnected(_)) => return Err(WorkerError::Gone),
        }
        rx.await
            .map_err(|_| WorkerError::Gone)?
            .map_err(WorkerError::Engine)
    }

    /// Run `op` on `collection`'s index: the hits of a search; None when a
    /// search found no index loaded (the caller loads and retries).
    pub(crate) async fn index(
        &self,
        collection: &str,
        op: IndexOp,
    ) -> Result<Option<Vec<Hit>>, WorkerError> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        // index changes must not be dropped on a full queue: block for room
        let tx = self.tx.clone();
        let job = Job::Index {
            collection: collection.to_owned(),
            op,
            reply,
        };
        tokio::task::spawn_blocking(move || tx.send(job))
            .await
            .map_err(|_| WorkerError::Gone)?
            .map_err(|_| WorkerError::Gone)?;
        rx.await
            .map_err(|_| WorkerError::Gone)?
            .map_err(WorkerError::Engine)
    }
}

/// The MRZ job: the picture onto the device, the read.
fn mrz_job(extras: &Extras, det: &FaceDetector, pic: Pic) -> Result<Option<Reading>, String> {
    let nets = extras
        .mrz
        .as_ref()
        .ok_or("the MRZ add-on's nets are not loaded")?;
    let host = Picture {
        data: &pic.rgb,
        width: pic.w,
        height: pic.h,
        bgr: false,
    };
    let dev = DevPicture::upload(&det.executor(), &host).map_err(|e| e.to_string())?;
    read(nets, &dev)
}

/// A stream frame, decoded on the host or already on the device.
pub(crate) enum Frame {
    Host(Pic),
    Device(DevPicture),
}

impl Frame {
    pub(crate) fn size(&self) -> (usize, usize) {
        match self {
            Frame::Host(p) => (p.w, p.h),
            Frame::Device(d) => (d.width, d.height),
        }
    }
}

struct SceneJob {
    frame: Frame,
    conf: f32,
    nms: f32,
    max_faces: usize,
    /// the collection to search and the match threshold
    search: Option<(String, f32)>,
    /// score the faces' liveness at this threshold
    live: Option<f32>,
    addons: Addons,
    reply: tokio::sync::oneshot::Sender<Result<Scene, String>>,
}

/// What a stream frame holds.
pub(crate) struct Scene {
    /// faces over the profile's threshold, largest first, at most
    /// `max_faces`: quality, embedding, and the collection's best person
    pub faces: Vec<(Obs, Option<Hit>)>,
    /// the detections under it (down to the tracker's weak bound) and past
    /// `max_faces` - they only extend tracks
    pub weak: Vec<Detection>,
    /// false when the collection's index was not loaded (nothing searched)
    pub searched: bool,
}

fn scene(
    det: &mut FaceDetector,
    rec: &FaceRecognizer,
    x: &Extras,
    indexes: &std::collections::HashMap<String, Indexed>,
    job: &SceneJob,
) -> Result<Scene, String> {
    let e = |e: paddock_engine::gpu_model::face::GpuModelError| e.to_string();
    let uploaded;
    let pic = match &job.frame {
        Frame::Host(p) => {
            let host = Picture {
                data: &p.rgb,
                width: p.w,
                height: p.h,
                bgr: false,
            };
            uploaded = DevPicture::upload(&det.executor(), &host).map_err(e)?;
            &uploaded
        }
        Frame::Device(d) => d,
    };
    // one pass at the weak bound: NMS runs best-first and a weaker box only
    // ever loses to a stronger one, so the faces over `conf` are exactly
    // those a pass at `conf` keeps (score > conf, as the decode compares)
    det.config.conf = crate::faces::track::WEAK.min(job.conf);
    det.config.nms = job.nms;
    let mut all = det.detect_dev(&[pic]).map_err(e)?.pop().unwrap_or_default();
    all.sort_by(|a, b| area(b).total_cmp(&area(a)));
    let (mut strong, mut weak) = (Vec::new(), Vec::new());
    for d in all {
        if d.score > job.conf && strong.len() < job.max_faces {
            strong.push(d);
        } else {
            weak.push(d);
        }
    }
    let quality = det.quality_dev(pic, &strong).map_err(e)?;
    let emb = rec.embed_dev(pic, &strong).map_err(e)?;
    let lives: Vec<Option<Live>> = match (&x.live, job.live) {
        (Some(l), Some(t)) => l
            .score(pic, &strong)
            .map_err(e)?
            .into_iter()
            .map(|v| {
                Some(Live {
                    score: v.live,
                    is_live: v.live >= t,
                })
            })
            .collect(),
        _ => vec![None; strong.len()],
    };
    let extras = x.per_face(pic, &strong, job.addons)?;
    let mut hits: Vec<Option<Hit>> = vec![None; strong.len()];
    let mut searched = false;
    if let Some((cid, threshold)) = &job.search
        && let Some(ix) = indexes.get(cid)
    {
        searched = true;
        if !strong.is_empty() && !ix.index.is_empty() {
            let qs: Vec<&[f32]> = emb.iter().map(|v| v.as_slice()).collect();
            let ids = ix.index.ids();
            for (h, row) in hits.iter_mut().zip(ix.index.scores_many(&qs).map_err(e)?) {
                let best = row
                    .into_iter()
                    .enumerate()
                    .filter(|(_, s)| s >= threshold)
                    .max_by(|a, b| a.1.total_cmp(&b.1));
                *h = best.and_then(|(i, s)| {
                    ix.person
                        .get(&ids[i])
                        .map(|p| (p.clone(), ids[i] as i64, s))
                });
            }
        }
    }
    Ok(Scene {
        faces: strong
            .into_iter()
            .zip(quality)
            .zip(emb)
            .zip(hits)
            .zip(lives)
            .zip(extras)
            .map(|(((((det, quality), emb), hit), live), ex)| {
                let mut o = Obs::bare(det, quality);
                o.embedding = Some(emb.to_vec());
                o.live = live;
                ex.apply(&mut o);
                (o, hit)
            })
            .collect(),
        weak,
        searched,
    })
}

fn index_op(
    det: &FaceDetector,
    indexes: &mut std::collections::HashMap<String, Indexed>,
    collection: String,
    op: IndexOp,
) -> Result<Option<Vec<Hit>>, String> {
    let fresh = || -> Result<Indexed, String> {
        Ok(Indexed {
            index: paddock_engine::gpu_model::face::FaceIndex::new(det.executor())
                .map_err(|e| e.to_string())?,
            person: Default::default(),
        })
    };
    let add = |ix: &mut Indexed, rows: Vec<(i64, String, Vec<f32>)>| -> Result<(), String> {
        let items: Vec<(u64, &[f32])> = rows
            .iter()
            .map(|(r, _, v)| (*r as u64, v.as_slice()))
            .collect();
        ix.index.push(&items).map_err(|e| e.to_string())?;
        for (r, p, _) in rows {
            ix.person.insert(r as u64, p);
        }
        Ok(())
    };
    match op {
        IndexOp::Load(rows) => {
            let mut ix = fresh()?;
            add(&mut ix, rows)?;
            indexes.insert(collection, ix);
            Ok(Some(Vec::new()))
        }
        IndexOp::Add(rows) => {
            if let Some(ix) = indexes.get_mut(&collection) {
                add(ix, rows)?;
            }
            Ok(Some(Vec::new()))
        }
        IndexOp::Remove(rowids) => {
            if let Some(ix) = indexes.get_mut(&collection) {
                for r in rowids {
                    ix.index.remove(r as u64).map_err(|e| e.to_string())?;
                    ix.person.remove(&(r as u64));
                }
            }
            Ok(Some(Vec::new()))
        }
        IndexOp::Drop => {
            indexes.remove(&collection);
            Ok(Some(Vec::new()))
        }
        IndexOp::Search {
            query,
            limit,
            threshold,
            exclude,
        } => {
            let Some(ix) = indexes.get(&collection) else {
                return Ok(None);
            };
            let scores = ix.index.scores(&query).map_err(|e| e.to_string())?;
            // each person's best sample (the first on a tie)
            let mut best: std::collections::HashMap<&str, (i64, f32)> = Default::default();
            for (id, s) in scores {
                let Some(p) = ix.person.get(&id) else {
                    continue;
                };
                if exclude.as_deref() == Some(p.as_str()) || s < threshold {
                    continue;
                }
                let e = best.entry(p.as_str()).or_insert((id as i64, s));
                if s > e.1 {
                    *e = (id as i64, s);
                }
            }
            let mut hits: Vec<Hit> = best
                .into_iter()
                .map(|(p, (r, s))| (p.to_owned(), r, s))
                .collect();
            hits.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            hits.truncate(limit);
            Ok(Some(hits))
        }
    }
}

/// Why a job did not run.
#[derive(Debug)]
pub(crate) enum WorkerError {
    Busy,
    Gone,
    Engine(String),
}

fn run(
    det: &mut FaceDetector,
    rec: &FaceRecognizer,
    x: &Extras,
    job: &Analyze,
) -> Result<Vec<Vec<Obs>>, String> {
    det.config.conf = job.conf;
    det.config.nms = job.nms;
    let pics: Vec<Picture<'_>> = job
        .pics
        .iter()
        .map(|p| Picture {
            data: &p.rgb,
            width: p.w,
            height: p.h,
            bgr: false,
        })
        .collect();
    // each picture goes up once; detection, quality and the crops read it there
    let exec = det.executor();
    let dev = pics
        .iter()
        .map(|p| DevPicture::upload(&exec, p))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let found = det
        .detect_dev(&dev.iter().collect::<Vec<_>>())
        .map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(pics.len());
    for ((pic, d), mut faces) in pics.iter().zip(&dev).zip(found) {
        faces.sort_by(|a, b| area(b).total_cmp(&area(a)));
        let quality = det.quality_dev(d, &faces).map_err(|e| e.to_string())?;
        let mut obs: Vec<Obs> = faces
            .into_iter()
            .zip(quality)
            .map(|(det, quality)| Obs::bare(det, quality))
            .collect();
        match job.embed {
            Embed::None => {}
            Embed::Selected(sel) => {
                if let Some(i) = pick(&obs, sel, pic.width, pic.height) {
                    let e = rec.embed_dev(d, &[obs[i].det]).map_err(|e| e.to_string())?;
                    obs[i].embedding = e.first().map(|v| v.to_vec());
                    let chosen = obs.remove(i);
                    obs.insert(0, chosen);
                }
            }
        }
        // liveness on every face, or on the selected one (first now)
        if let (Some(l), Some(req)) = (&x.live, job.live) {
            let k = if req.all || matches!(job.embed, Embed::None) {
                obs.len()
            } else {
                obs.len().min(1)
            };
            let dets: Vec<Detection> = obs[..k].iter().map(|o| o.det).collect();
            for (o, v) in obs
                .iter_mut()
                .zip(l.score(d, &dets).map_err(|e| e.to_string())?)
            {
                o.live = Some(Live {
                    score: v.live,
                    is_live: v.live >= req.threshold,
                });
            }
        }
        // the learned quality and the attributes: every face for detect,
        // the selected one else
        let k = if matches!(job.embed, Embed::None) {
            obs.len()
        } else {
            obs.len().min(1)
        };
        let dets: Vec<Detection> = obs[..k].iter().map(|o| o.det).collect();
        for (o, ex) in obs.iter_mut().zip(x.per_face(d, &dets, job.addons)?) {
            ex.apply(o);
        }
        out.push(obs);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(b: [f32; 4]) -> Obs {
        Obs::bare(
            Detection {
                bbox: b,
                score: 0.9,
                landmarks: [[0.0; 2]; 5],
            },
            Quality::default(),
        )
    }

    #[test]
    fn selection_largest_and_center_largest() {
        // a big face in a corner and a smaller one at the centre of 100 x 100
        let faces = [obs([0.0, 0.0, 40.0, 40.0]), obs([40.0, 40.0, 60.0, 60.0])];
        assert_eq!(pick(&faces, Selection::Largest, 100, 100), Some(0));
        // 1600 - 2 * 30^2 * 2 < 400 - 0
        assert_eq!(pick(&faces, Selection::CenterLargest, 100, 100), Some(1));
        assert_eq!(pick(&[], Selection::Largest, 100, 100), None);
        assert_eq!(
            Selection::parse("center_largest"),
            Some(Selection::CenterLargest)
        );
        assert_eq!(Selection::parse("smallest"), None);
    }
}
