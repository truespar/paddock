//! The faces lane: detection, alignment and recognition behind InsightFace
//! Server's REST surface (`/v1/detect`, `/v1/compare`, `/v1/embeddings`,
//! `/v1/health`, `/v1/models`, `/v1/system`) - snake_case JSON, multipart
//! images, its error envelope and request ids - so its SDK and clients point
//! at a Paddock runner unchanged. The models are UniFace's commercially
//! usable set on the engine's own kernels (`paddock_engine::gpu_model::face`).
//!
//! A faces model is a bundle directory with a `faces.json` manifest naming
//! its detector and recognizer (each a safetensors directory beside it):
//!
//! ```json
//! {"format": "paddock-faces/1", "id": "uniface-adaface-ir101",
//!  "detector": {"kind": "retinaface-mnet-v2", "dir": "retinaface-mnet-v2",
//!               "model_id": "retinaface_mnet_v2", "sha256": "..."},
//!  "recognizer": {"kind": "iresnet", "layers": 100, "dir": "adaface-ir101-webface12m",
//!                 "model_id": "adaface_ir101_webface12m", "sha256": "..."}}
//! ```
//!
//! A bundle may carry other recognizers beside it (`recognizers`, see
//! [`recognizers`]); settings.json picks the one served.

pub(crate) mod addons;
pub(crate) mod api;
pub(crate) mod collections;
mod gallery;
mod live;
mod monitor;
mod monitor_db;
pub(crate) mod monitors;
pub(crate) mod mrz;
pub(crate) mod recognizers;
mod seal;
pub(crate) mod stream;
mod track;
mod worker;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use sha2::Digest as _;

pub use worker::{Obs, Pic, Selection};

/// The manifest's file name.
pub const MANIFEST: &str = "faces.json";

/// The manifest's format tag.
pub const FORMAT: &str = "paddock-faces/1";

/// The manifest's add-on sections: none of them changes an embedding.
const ADDON_SECTIONS: [&str; 8] = [
    "liveness",
    "quality",
    "attributes",
    "head_pose",
    "gaze",
    "landmarks",
    "mesh",
    "mrz",
];

/// The recognizer's input contract, named the way InsightFace Server names
/// its `preprocessing_version`: 112 x 112 crops on the ArcFace 5-point
/// template, (x - 127.5) / 127.5, in the channel order the net was trained
/// on (RGB for CVLFace's AdaFace and LVFace, BGR for HyperFace).
pub const PREPROCESSING: &str = "arcface-112-rgb-v1";
pub const PREPROCESSING_BGR: &str = "arcface-112-bgr-v1";

/// The served bundle's preprocessing tag (one faces lane a runner process).
static PREPROC: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

pub(crate) fn preprocessing() -> &'static str {
    PREPROC.get().copied().unwrap_or(PREPROCESSING)
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct Component {
    pub kind: String,
    pub dir: String,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<usize>,
    /// "bgr" when the net reads B, G, R (default RGB)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub id: String,
    pub detector: Component,
    pub recognizer: Component,
    /// other recognizers the bundle carries, `recognizer` among them as the
    /// default (settings.json `recognizer` picks one)
    #[serde(default)]
    pub recognizers: Option<recognizers::RecognizerSet>,
    /// the anti-spoofing nets, when the bundle carries them
    #[serde(default)]
    pub liveness: Option<LivenessComponent>,
    /// learned face-quality regressors, when the bundle carries them
    #[serde(default)]
    pub quality: Option<QualityComponent>,
    /// the attribute nets, when the bundle carries them
    #[serde(default)]
    pub attributes: Option<AttributesComponent>,
    /// head-pose regressors (`kind` "headpose"), when the bundle carries them
    #[serde(default)]
    pub head_pose: Option<addons::VariantSet>,
    /// gaze estimators (`kind` "gaze"), when the bundle carries them
    #[serde(default)]
    pub gaze: Option<addons::VariantSet>,
    /// PIPNet landmark regressors (`kind` "pipnet"), when the bundle carries them
    #[serde(default)]
    pub landmarks: Option<addons::VariantSet>,
    /// MediaPipe face meshes (`kind` "facemesh"), when the bundle carries them
    #[serde(default)]
    pub mesh: Option<addons::VariantSet>,
    /// the MRZ read's text detector and recognizer, when the bundle carries
    /// them
    #[serde(default)]
    pub mrz: Option<mrz::MrzComponent>,
}

/// The attributes add-on: FairFace's demography (`kind` "fairface": age
/// group and gender; its race head is never served) and / or FaceAttribNet's
/// states (`kind` "faceattribnet": eyes open, eyeglasses, sunglasses, mask).
#[derive(Debug, Clone, Deserialize)]
pub struct AttributesComponent {
    #[serde(default)]
    pub demography: Option<Component>,
    #[serde(default)]
    pub states: Option<Component>,
}

impl AttributesComponent {
    fn check(&self) -> Result<(), String> {
        if self.demography.is_none() && self.states.is_none() {
            return Err("faces attributes: name demography and / or states".into());
        }
        if let Some(d) = &self.demography
            && d.kind != "fairface"
        {
            return Err(format!(
                "faces attributes demography kind {:?} is not served",
                d.kind
            ));
        }
        if let Some(st) = &self.states
            && st.kind != "faceattribnet"
        {
            return Err(format!(
                "faces attributes states kind {:?} is not served",
                st.kind
            ));
        }
        Ok(())
    }

    /// The model ids, demography first.
    pub fn model_ids(&self) -> Vec<String> {
        self.demography
            .iter()
            .chain(&self.states)
            .map(|c| c.model_id.clone())
            .collect()
    }
}

/// One eDifFIQA regressor (an IResNet backbone of `layers` + its MLP).
#[derive(Debug, Clone, Deserialize)]
pub struct QualityVariant {
    pub id: String,
    pub dir: String,
    pub model_id: String,
    pub layers: usize,
    #[serde(default)]
    pub sha256: Option<String>,
}

fn large() -> String {
    "l".into()
}

/// The learned quality add-on: eDifFIQA's variants and the one served by
/// default (settings.json `quality.model` picks another).
#[derive(Debug, Clone, Deserialize)]
pub struct QualityComponent {
    pub kind: String,
    pub variants: Vec<QualityVariant>,
    #[serde(default = "large")]
    pub default: String,
    #[serde(default)]
    pub license: Option<String>,
}

/// One anti-spoofing net and the crop scale it was trained on.
#[derive(Debug, Clone, Deserialize)]
pub struct LiveNet {
    pub dir: String,
    pub model_id: String,
    pub scale: f64,
    #[serde(default)]
    pub sha256: Option<String>,
}

fn normal() -> String {
    "normal".into()
}
fn half() -> f64 {
    0.5
}
fn both() -> String {
    "both".into()
}

/// The liveness add-on (InsightFace Server's `[inference]` liveness
/// settings): `mode` normal blocks recognition of a face that fails,
/// observe only reports; `threshold` on the nets' averaged live
/// probability; which compare sides are checked; whether enrollment is.
#[derive(Debug, Clone, Deserialize)]
pub struct LivenessComponent {
    pub kind: String,
    pub nets: Vec<LiveNet>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default = "normal")]
    pub mode: String,
    #[serde(default = "half")]
    pub threshold: f64,
    #[serde(default = "both")]
    pub compare_scope: String,
    #[serde(default)]
    pub on_registration: bool,
}

impl LivenessComponent {
    /// Whether a failed face is blocked (normal mode) or only reported.
    pub fn blocks(&self) -> bool {
        self.mode == "normal"
    }

    fn check(&self) -> Result<(), String> {
        if !matches!(self.mode.as_str(), "normal" | "observe")
            || !matches!(self.compare_scope.as_str(), "both" | "source" | "target")
            || !(0.0..=1.0).contains(&self.threshold)
        {
            return Err("faces liveness: mode must be normal or observe, compare_scope both / source / target, threshold within 0..1".into());
        }
        Ok(())
    }
}

/// The runner's own faces settings beside the gallery (`settings.json`,
/// InsightFace Server's `[inference]` addon switches): which add-ons run and
/// their policy over the bundle's defaults. Liveness is off until enabled,
/// as InsightFace ships it - its nets judge camera captures, and a photo of
/// a photo (a scanned album, a library) is exactly what they call fake.
#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
pub struct Settings {
    #[serde(default)]
    pub addons: Vec<String>,
    /// mode / threshold / compare_scope / on_registration over the bundle's
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub liveness: Option<serde_json::Map<String, serde_json::Value>>,
    /// `model`: the eDifFIQA variant over the bundle's default
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<serde_json::Map<String, serde_json::Value>>,
    /// `model`: the head-pose variant over the bundle's default
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_pose: Option<serde_json::Map<String, serde_json::Value>>,
    /// `model`: the gaze variant over the bundle's default
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gaze: Option<serde_json::Map<String, serde_json::Value>>,
    /// `model`: the landmark variant over the bundle's default
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub landmarks: Option<serde_json::Map<String, serde_json::Value>>,
    /// `model`: the mesh variant over the bundle's default
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<serde_json::Map<String, serde_json::Value>>,
    /// the recognizer served, when not the bundle's default (a collection
    /// made under one is refused under another)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recognizer: Option<String>,
}

impl Settings {
    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        match std::fs::read(path) {
            Ok(b) => serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub(crate) fn write(&self, path: &Path) -> Result<(), String> {
        let tmp = path.with_extension("json.tmp");
        let body = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, body).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The attribute nets in force: the bundle's, when enabled.
    fn attributes(&self, bundle: Option<&AttributesComponent>) -> Option<AttributesComponent> {
        bundle
            .filter(|_| self.addons.iter().any(|a| a == "attributes"))
            .cloned()
    }

    /// The quality regressor in force: the bundle's default variant or the
    /// one these settings name, when enabled.
    fn quality(&self, bundle: Option<&QualityComponent>) -> Result<Option<QualityVariant>, String> {
        let Some(b) = bundle else { return Ok(None) };
        if !self.addons.iter().any(|a| a == "quality") {
            return Ok(None);
        }
        let want = match self.quality.as_ref().and_then(|o| o.get("model")) {
            Some(v) => v
                .as_str()
                .ok_or("faces settings: quality.model must be a string")?
                .to_ascii_lowercase(),
            None => b.default.clone(),
        };
        b.variants
            .iter()
            .find(|v| v.id == want)
            .cloned()
            .map(Some)
            .ok_or_else(|| format!("faces settings: no quality model {want:?} in the bundle"))
    }

    /// The liveness policy in force: the bundle's nets with these overrides,
    /// when enabled.
    fn liveness(
        &self,
        bundle: Option<&LivenessComponent>,
    ) -> Result<Option<LivenessComponent>, String> {
        let Some(b) = bundle else { return Ok(None) };
        if !self.addons.iter().any(|a| a == "liveness") {
            return Ok(None);
        }
        let mut l = b.clone();
        if let Some(o) = &self.liveness {
            let bad = |k: &str| format!("faces settings: liveness.{k} has the wrong type");
            for (k, v) in o {
                match k.as_str() {
                    "mode" => l.mode = v.as_str().ok_or_else(|| bad(k))?.to_owned(),
                    "threshold" => l.threshold = v.as_f64().ok_or_else(|| bad(k))?,
                    "compare_scope" => {
                        l.compare_scope = v.as_str().ok_or_else(|| bad(k))?.to_owned()
                    }
                    "on_registration" => l.on_registration = v.as_bool().ok_or_else(|| bad(k))?,
                    _ => return Err(format!("faces settings: unknown liveness.{k}")),
                }
            }
        }
        l.check()?;
        Ok(Some(l))
    }
}

/// The detection settings a request runs under (InsightFace Server's
/// detection profile: the system one, or a collection's).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Profile {
    pub threshold: f32,
    pub nms_threshold: f32,
    pub side: usize,
    pub selection: Selection,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            nms_threshold: 0.4,
            side: 640,
            selection: Selection::Largest,
        }
    }
}

/// A loaded faces bundle.
pub struct FacesModel {
    pub id: String,
    pub manifest: Manifest,
    /// sha256 of the manifest (which pins every component's weights)
    pub model_digest: String,
    pub profile: Profile,
    /// a recognition match: cosine >= this
    pub default_threshold: f32,
    pub(crate) worker: worker::Worker,
    /// the runner-local record of collections, people and samples
    pub(crate) gallery: gallery::Gallery,
    /// gallery writes and index loads run one at a time
    pub(crate) gallery_lock: tokio::sync::Mutex<()>,
    /// collections whose device index is built
    pub(crate) loaded: std::sync::Mutex<std::collections::HashSet<String>>,
    /// open camera sockets
    pub(crate) streams: Arc<tokio::sync::Semaphore>,
    /// the RTSP monitors
    pub(crate) monitors: monitors::Monitors,
    /// the liveness policy in force (None: off, or no nets in the bundle)
    pub(crate) liveness: Option<LivenessComponent>,
    /// the quality regressor in force (None: off, or none in the bundle)
    pub(crate) fiqa: Option<QualityVariant>,
    /// the attribute nets in force (None: off, or none in the bundle)
    pub(crate) attributes: Option<AttributesComponent>,
    /// the head-pose and gaze nets in force (None: off, or none in the bundle)
    pub(crate) head_pose: Option<addons::NetVariant>,
    pub(crate) gaze: Option<addons::NetVariant>,
    pub(crate) landmarks: Option<addons::NetVariant>,
    pub(crate) mesh: Option<addons::NetVariant>,
    /// whether the MRZ read's nets are loaded (the add-on in force)
    pub(crate) mrz: bool,
    /// the recognizer serving (a `recognizers` variant id, or the
    /// recognizer's model id when the bundle carries one)
    pub(crate) recognizer_id: String,
    /// the runner's faces settings (see [`Settings`])
    pub(crate) settings_path: PathBuf,
}

impl FacesModel {
    pub fn metrics(&self) -> Arc<paddock_engine::metrics::EngineMetrics> {
        self.worker.metrics()
    }

    /// The per-face add-ons every analysis runs (those in force).
    pub(crate) fn addons(&self) -> worker::Addons {
        worker::Addons {
            fiqa: self.fiqa.is_some(),
            attributes: self.attributes.is_some(),
            head_pose: self.head_pose.is_some(),
            gaze: self.gaze.is_some(),
            landmarks: self.landmarks.is_some(),
            mesh: self.mesh.is_some(),
        }
    }

    /// The embedding space's id (InsightFace Server's
    /// `embedding_contract_id`): what an embedding from this bundle can be
    /// compared with - the weights' digest and the preprocessing.
    pub fn embedding_contract_id(&self) -> String {
        let h = sha2::Sha256::digest(
            format!("{}|{}|512", self.model_digest, preprocessing()).as_bytes(),
        );
        format!(
            "ec1_{}",
            h.iter()
                .take(12)
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        )
    }

    pub fn capabilities(&self) -> serde_json::Value {
        serde_json::json!({
            "face_detection": true,
            "face_recognition": true,
            "embedding_dimension": paddock_engine::gpu_model::face::EMBED,
            "detector": self.manifest.detector.model_id,
            "recognizer": self.manifest.recognizer.model_id,
            "preprocessing_version": preprocessing(),
            "max_faces": api::MAX_FACES,
            "image_formats": ["jpeg", "png", "webp", "bmp"],
        })
    }
}

/// The manifest for a model path: the file itself or a bundle directory.
pub fn manifest_path(path: &Path) -> Option<PathBuf> {
    if path.is_dir() {
        let m = path.join(MANIFEST);
        return m.is_file().then_some(m);
    }
    (path.file_name().is_some_and(|n| n == MANIFEST) && path.is_file()).then(|| path.to_owned())
}

/// Whether `path` is a faces bundle.
pub fn is_bundle(path: &Path) -> bool {
    manifest_path(path).is_some()
}

/// Load a faces bundle onto `gpu`.
pub fn load(
    id: String,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    budget: Option<u64>,
) -> Result<FacesModel, String> {
    let mpath = manifest_path(path).ok_or("not a faces bundle (no faces.json)")?;
    let bytes = std::fs::read(&mpath).map_err(|e| format!("{}: {e}", mpath.display()))?;
    let mut manifest: Manifest =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", mpath.display()))?;
    // the gallery, the monitors' key and the settings live under the box's
    // data root, one directory per bundle id
    let safe: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let dir = paddock_admin::data_root_resolved()
        .0
        .join("faces")
        .join(safe);
    let settings_path = dir.join("settings.json");
    let settings = Settings::read(&settings_path)?;
    // the model package's digest, as InsightFace's: what makes an embedding
    // (detector + recognizer); the add-ons (liveness, quality, attributes)
    // sit outside it, so adding or swapping them leaves every collection's
    // contract as it was - and so does the list of other recognizers, until
    // one of them is the one serving
    let mut core: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", mpath.display()))?;
    if let Some(o) = core.as_object_mut() {
        for k in ADDON_SECTIONS {
            o.remove(k);
        }
        o.remove("recognizers");
    }
    let recognizer_id =
        recognizers::choose(&mut manifest, &mut core, settings.recognizer.as_deref())?;
    if manifest.format != FORMAT {
        return Err(format!(
            "{}: format {:?} (this runner reads {FORMAT})",
            mpath.display(),
            manifest.format
        ));
    }
    if manifest.detector.kind != "retinaface-mnet-v2" {
        return Err(format!(
            "faces detector kind {:?} is not served",
            manifest.detector.kind
        ));
    }
    if !matches!(manifest.recognizer.kind.as_str(), "iresnet" | "vit") {
        return Err(format!(
            "faces recognizer kind {:?} is not served",
            manifest.recognizer.kind
        ));
    }
    let rec_bgr = match manifest.recognizer.input.as_deref() {
        None | Some("rgb") => false,
        Some("bgr") => true,
        Some(o) => return Err(format!("faces recognizer input {o:?} (rgb or bgr)")),
    };
    let _ = PREPROC.set(if rec_bgr {
        PREPROCESSING_BGR
    } else {
        PREPROCESSING
    });
    if let Some(l) = &manifest.liveness {
        if l.kind != "minifasnet" || l.nets.is_empty() {
            return Err(format!("faces liveness kind {:?} is not served", l.kind));
        }
        if l.nets
            .iter()
            .any(|n| !(n.scale > 0.0 && n.scale.is_finite()))
        {
            return Err("faces liveness: every net needs a positive crop scale".into());
        }
        l.check()?;
    }
    if device != "cuda" {
        return Err(format!(
            "the faces lane needs the native cuda backend (got {device:?})"
        ));
    }
    let root = mpath.parent().unwrap_or(Path::new(".")).to_owned();
    let model_digest = format!(
        "sha256:{}",
        sha2::Sha256::digest(serde_json::to_vec(&core).unwrap_or_default())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    let liveness = settings.liveness(manifest.liveness.as_ref())?;
    if let Some(q) = &manifest.quality
        && (q.kind != "ediffiqa" || q.variants.is_empty())
    {
        return Err(format!("faces quality kind {:?} is not served", q.kind));
    }
    let fiqa = settings.quality(manifest.quality.as_ref())?;
    if let Some(a) = &manifest.attributes {
        a.check()?;
    }
    let attributes = settings.attributes(manifest.attributes.as_ref());
    for ((name, kind), set) in addons::VARIANT_ADDONS.iter().zip([
        &manifest.head_pose,
        &manifest.gaze,
        &manifest.landmarks,
        &manifest.mesh,
    ]) {
        if let Some(s) = set {
            s.check(name, kind)?;
        }
    }
    let head_pose = settings.variant("head_pose", manifest.head_pose.as_ref())?;
    let gaze = settings.variant("gaze", manifest.gaze.as_ref())?;
    let landmarks = settings.variant("landmarks", manifest.landmarks.as_ref())?;
    let mesh = settings.variant("mesh", manifest.mesh.as_ref())?;
    if let Some(z) = &manifest.mrz {
        z.check()?;
    }
    let mrz_on = manifest.mrz.is_some() && settings.addons.iter().any(|a| a == "mrz");
    let mrz_nets = manifest
        .mrz
        .as_ref()
        .filter(|_| mrz_on)
        .map(|z| (root.join(&z.detector.dir), root.join(&z.recognizer.dir)));
    // the nets load only when liveness is on (InsightFace: a restart applies it)
    let live_nets = liveness.as_ref().map(|l| {
        l.nets
            .iter()
            .map(|n| (root.join(&n.dir), n.scale))
            .collect::<Vec<_>>()
    });
    let worker = worker::Worker::spawn(
        worker::NetDirs {
            det: root.join(&manifest.detector.dir),
            rec: root.join(&manifest.recognizer.dir),
            layers: manifest.recognizer.layers.unwrap_or(100),
            rec_bgr,
            live: live_nets,
            fiqa: fiqa.as_ref().map(|v| (root.join(&v.dir), v.layers)),
            demography: attributes
                .as_ref()
                .and_then(|a| a.demography.as_ref())
                .map(|c| root.join(&c.dir)),
            states: attributes
                .as_ref()
                .and_then(|a| a.states.as_ref())
                .map(|c| root.join(&c.dir)),
            head_pose: head_pose.as_ref().map(|v| root.join(&v.dir)),
            gaze: gaze.as_ref().map(|v| root.join(&v.dir)),
            landmarks: landmarks.as_ref().map(|v| root.join(&v.dir)),
            mesh: mesh.as_ref().map(|v| root.join(&v.dir)),
            mrz: mrz_nets,
        },
        gpu,
        pack.map(Path::to_path_buf),
        budget,
    )?;
    let db = dir.join("gallery.sqlite");
    let gallery = gallery::Gallery::open(&db)
        .map_err(|e| format!("faces gallery {}: {e:?}", db.display()))?;
    tracing::info!(gallery = %db.display(), "faces gallery open");
    let monitors = monitors::Monitors::open(db.parent().unwrap_or(Path::new(".")))
        .map_err(|e| format!("faces monitors: {e}"))?;
    Ok(FacesModel {
        id,
        manifest,
        model_digest,
        profile: Profile::default(),
        default_threshold: 0.4,
        worker,
        gallery,
        gallery_lock: tokio::sync::Mutex::new(()),
        loaded: Default::default(),
        streams: Arc::new(tokio::sync::Semaphore::new(stream::MAX_STREAMS)),
        monitors,
        liveness,
        fiqa,
        attributes,
        head_pose,
        gaze,
        landmarks,
        mesh,
        mrz: mrz_on,
        recognizer_id,
        settings_path,
    })
}
