//! The faces lane's stateless endpoints, in InsightFace Server's shapes:
//! `/v1/detect`, `/v1/compare`, `/v1/embeddings` (multipart pictures in),
//! `/v1/health`, `/v1/system` and the faces half of `/v1/models`. Every
//! response carries `request_id` (also the `x-request-id` header); errors are
//! `{"error": {"code", "message", "details"}, "request_id"}`.

use std::sync::Arc;
use std::time::Instant;

use axum::extract::{FromRequest, Multipart, Request, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use super::worker::{Embed, LiveReq, Obs, Pic, WorkerError};
use super::{FacesModel, Profile, preprocessing};
use crate::routes::AppState;

/// The most faces a picture's answer lists (InsightFace Server's
/// `max_detected_faces`).
pub const MAX_FACES: usize = 100;

/// A picture's compressed and decoded limits (InsightFace Server's defaults).
pub const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_IMAGE_PIXELS: u64 = 40_000_000;

/// The whole request's body limit.
pub const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;

/// An error the envelope carries.
pub(crate) struct ApiError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
    pub details: Value,
}

impl ApiError {
    pub(crate) fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            details: json!({}),
        }
    }
    pub(crate) fn bad(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }
    pub(crate) fn with(mut self, details: Value) -> Self {
        self.details = details;
        self
    }
}

/// A request's id and clock.
pub(crate) struct Ctx {
    pub id: String,
    pub t0: Instant,
}

impl Ctx {
    pub(crate) fn new() -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            t0: Instant::now(),
        }
    }
    pub(crate) fn ms(&self) -> f64 {
        (self.t0.elapsed().as_secs_f64() * 1e6).round() / 1e3
    }
    /// `body` with the request id, as `status`.
    pub(crate) fn json(&self, status: StatusCode, mut body: Value) -> Response {
        if let Some(o) = body.as_object_mut() {
            o.insert("request_id".into(), Value::String(self.id.clone()));
        }
        let mut r = (status, axum::Json(body)).into_response();
        if let Ok(v) = HeaderValue::from_str(&self.id) {
            r.headers_mut().insert("x-request-id", v);
        }
        r
    }
    pub(crate) fn error(&self, e: ApiError) -> Response {
        self.json(
            e.status,
            json!({"error": {"code": e.code, "message": e.message, "details": e.details}}),
        )
    }
}

pub(crate) fn lane(state: &AppState) -> Result<&FacesModel, ApiError> {
    state.faces.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            "this server has no face model loaded",
        )
    })
}

pub(crate) fn worker_error(e: WorkerError) -> ApiError {
    match e {
        WorkerError::Busy => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "request_timeout",
            "the face engine's queue is full; retry with backoff",
        ),
        WorkerError::Gone => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            "the face engine has stopped",
        ),
        WorkerError::Engine(m) => {
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "inference_failed", m)
        }
    }
}

/// A multipart request's pictures (by field name, in order) and text fields.
pub(crate) struct Form {
    pub files: Vec<(String, String, Vec<u8>)>,
    pub text: Vec<(String, String)>,
}

impl Form {
    pub(crate) async fn read(req: Request, state: &Arc<AppState>) -> Result<Self, ApiError> {
        let ct = req
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !ct.starts_with("multipart/form-data") {
            return Err(ApiError::bad("the request must be multipart/form-data"));
        }
        let mut mp = Multipart::from_request(req, state)
            .await
            .map_err(|e| ApiError::bad(format!("multipart: {e}")))?;
        let mut files = Vec::new();
        let mut text = Vec::new();
        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| ApiError::bad(format!("multipart: {e}")))?
        {
            let name = field.name().unwrap_or_default().to_owned();
            if let Some(fname) = field.file_name().map(str::to_owned) {
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ApiError::bad(format!("multipart {name}: {e}")))?;
                if bytes.len() > MAX_IMAGE_BYTES {
                    return Err(ApiError::new(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "image_too_large",
                        "The image exceeds the configured byte limit.",
                    )
                    .with(json!({"filename": fname})));
                }
                files.push((name, fname, bytes.to_vec()));
            } else {
                let v = field
                    .text()
                    .await
                    .map_err(|e| ApiError::bad(format!("multipart {name}: {e}")))?;
                text.push((name, v));
            }
        }
        Ok(Self { files, text })
    }

    pub(crate) fn text(&self, name: &str) -> Option<&str> {
        self.text
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    pub(crate) fn file(&self, name: &str) -> Option<&(String, String, Vec<u8>)> {
        self.files.iter().find(|(n, _, _)| n == name)
    }

    pub(crate) fn files(&self, name: &str) -> impl Iterator<Item = &(String, String, Vec<u8>)> {
        self.files.iter().filter(move |(n, _, _)| n == name)
    }

    /// A number field within [lo, hi], or None when absent.
    pub(crate) fn number(&self, name: &str, lo: f64, hi: f64) -> Result<Option<f64>, ApiError> {
        match self.text(name) {
            None => Ok(None),
            Some(s) => {
                let v: f64 = s.trim().parse().map_err(|_| {
                    ApiError::bad(format!(
                        "Request validation failed: {name} must be a number"
                    ))
                })?;
                if !(lo..=hi).contains(&v) {
                    return Err(ApiError::bad(format!(
                        "Request validation failed: {name} must be within {lo}..{hi}"
                    )));
                }
                Ok(Some(v))
            }
        }
    }
}

/// Decode an uploaded picture (JPEG as libjpeg-turbo, upright by EXIF;
/// JPEG, PNG, WebP or BMP).
pub(crate) fn decode(bytes: &[u8]) -> Result<Pic, ApiError> {
    if bytes.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_image",
            "The image is empty.",
        ));
    }
    let ok_format = paddock_jpeg::sniff(bytes)
        || bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || (bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP")
        || bytes.starts_with(b"BM");
    if !ok_format {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_image",
            "Only JPEG, PNG, WebP, and BMP images are supported.",
        ));
    }
    match crate::reference_image::decode_bytes_reference_limited(bytes, MAX_IMAGE_PIXELS) {
        Ok((rgb, w, h)) => Ok(Pic { rgb, w, h }),
        Err(e) if e.contains("pixel budget") => Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "image_too_large",
            "The image pixel limit was exceeded.",
        )),
        Err(_) => Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_image",
            "The image could not be decoded.",
        )),
    }
}

fn r(x: f64, d: i32) -> f64 {
    let p = 10f64.powi(d);
    (x * p).round() / p
}

fn clamp01(x: f64) -> f64 {
    r(x.clamp(0.0, 1.0), 6)
}

/// InsightFace Server's bounding box: integer pixels clipped to the picture,
/// and the same box normalized by its size.
pub(crate) fn bbox(b: &[f32; 4], w: usize, h: usize) -> Value {
    let clip = |v: f32, hi: usize| (v as f64).round().clamp(0.0, hi as f64) as i64;
    let x = clip(b[0], w);
    let y = clip(b[1], h);
    let right = clip(b[2], w).max(x);
    let bottom = clip(b[3], h).max(y);
    let (bw, bh) = (right - x, bottom - y);
    json!({
        "pixels": {"x": x, "y": y, "width": bw, "height": bh},
        "normalized": {
            "left": r(x as f64 / w as f64, 8), "top": r(y as f64 / h as f64, 8),
            "width": r(bw as f64 / w as f64, 8), "height": r(bh as f64 / h as f64, 8),
        },
    })
}

/// One face as InsightFace Server presents it (`face_result`), its
/// embedding when `with_embedding`.
pub(crate) fn face_json(o: &Obs, w: usize, h: usize, with_embedding: bool) -> Value {
    let q = &o.quality;
    let pose = clamp01(1.0 - ((q.yaw.abs() + q.pitch.abs() + q.roll.abs()) / 135.0).min(1.0));
    let mut v = json!({
        "bbox": bbox(&o.det.bbox, w, h),
        "landmarks": o.det.landmarks.iter().map(|p| [r(p[0] as f64, 3), r(p[1] as f64, 3)]).collect::<Vec<_>>(),
        "detection_score": clamp01(o.det.score as f64),
        "quality": {
            "score": clamp01(q.score),
            "sharpness": clamp01(q.sharpness),
            "brightness": clamp01(q.brightness),
            "pose": pose,
        },
    });
    if let Some(f) = o.fiqa {
        v["quality"]["fiqa"] = json!(r(f as f64, 6));
    }
    if let Some(l) = &o.live {
        v["liveness"] =
            json!({"status": "ok", "is_live": l.is_live, "live_score": clamp01(l.score as f64)});
    }
    if let Some(a) = &o.attributes {
        let mut at = json!({});
        if let Some(d) = &a.demography {
            let (g, gp) = d.gender();
            let (age, ap) = d.age_group();
            at["gender"] = json!(g);
            at["gender_probability"] = json!(r(gp as f64, 6));
            at["age_group"] = json!(age);
            at["age_group_probability"] = json!(r(ap as f64, 6));
        }
        if let Some(st) = &a.state {
            for (k, p) in [
                ("left_eye_open", st.left_eye_open),
                ("right_eye_open", st.right_eye_open),
                ("eyeglasses", st.eyeglasses),
                ("sunglasses", st.sunglasses),
                ("mask", st.mask),
            ] {
                at[k] = json!(r(p as f64, 6));
            }
        }
        v["attributes"] = at;
    }
    if let Some(p) = &o.head_pose {
        v["head_pose"] = json!({
            "pitch": r(p.pitch as f64, 3), "yaw": r(p.yaw as f64, 3), "roll": r(p.roll as f64, 3),
        });
    }
    if let Some(l) = &o.landmarks {
        // the point scheme by count: WFLW's 98 or 300W's 68
        v["dense_landmarks"] = json!({
            "scheme": if l.len() == 98 { "wflw_98" } else { "300w_68" },
            "points": l.iter().map(|p| [r(p[0] as f64, 3), r(p[1] as f64, 3)]).collect::<Vec<_>>(),
        });
    }
    if let Some(me) = &o.mesh {
        v["mesh"] = json!({
            "presence": r(me.presence as f64, 6),
            "points": me.points.iter().map(|p| [r(p[0] as f64, 3), r(p[1] as f64, 3), r(p[2] as f64, 3)]).collect::<Vec<_>>(),
        });
    }
    if let Some(g) = &o.gaze {
        v["gaze"] = json!({
            "pitch": r(g.pitch.to_degrees() as f64, 3), "yaw": r(g.yaw.to_degrees() as f64, 3),
        });
    }
    if with_embedding && let Some(e) = &o.embedding {
        v["embedding"] = json!(e);
    }
    v
}

/// The liveness a job asks for: every face, or the selected one; None when
/// the bundle has no liveness nets.
pub(crate) fn live_req(m: &FacesModel, all: bool) -> Option<LiveReq> {
    m.liveness.as_ref().map(|l| LiveReq {
        all,
        threshold: l.threshold as f32,
    })
}

/// InsightFace Server's recognition gate: in normal mode a face that failed
/// liveness is a 422 `liveness_fake` with the verdict (and the compare
/// side) in the details.
pub(crate) fn require_live(m: &FacesModel, o: &Obs, side: Option<&str>) -> Result<(), ApiError> {
    let Some(policy) = &m.liveness else {
        return Ok(());
    };
    match &o.live {
        Some(l) if policy.blocks() && !l.is_live => {
            let mut d = json!({"liveness": {"status": "ok", "is_live": false, "live_score": clamp01(l.score as f64)}});
            if let Some(s) = side {
                d["side"] = json!(s);
            }
            Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "liveness_fake",
                "The face did not pass liveness detection.",
            )
            .with(d))
        }
        _ => Ok(()),
    }
}

/// The liveness nets as InsightFace's addon entries.
fn addons(m: &FacesModel) -> Vec<Value> {
    m.liveness.iter().flat_map(|l| {
        l.nets.iter().map(|n| json!({
            "model_id": n.model_id, "task": "liveness", "file": format!("{}/model.safetensors", n.dir),
            "sha256": n.sha256.clone().unwrap_or_default(), "input_size": [80, 80], "crop_scale": n.scale,
        }))
    }).collect()
}

/// The bundle's model summary (InsightFace Server's `ModelSummary`).
pub(crate) fn model_summary(m: &FacesModel) -> Value {
    let comp = |c: &super::Component, task: &str| {
        json!({
            "model_id": c.model_id, "task": task, "file": format!("{}/model.safetensors", c.dir),
            "sha256": c.sha256.clone().unwrap_or_default(),
            "input_size": if task == "recognition" { json!([112, 112]) } else { json!([m.profile.side, m.profile.side]) },
            "embedding_dimension": if task == "recognition" { json!(paddock_engine::gpu_model::face::EMBED) } else { Value::Null },
            "preprocessing_version": if task == "recognition" { json!(preprocessing()) } else { Value::Null },
        })
    };
    json!({
        "model_id": m.manifest.id,
        "model_digest": m.model_digest,
        "embedding_dimension": paddock_engine::gpu_model::face::EMBED,
        "preprocessing_version": preprocessing(),
        "provider": "cuda",
        "models": [comp(&m.manifest.detector, "detection"), comp(&m.manifest.recognizer, "recognition")],
        "license": {
            "detector": m.manifest.detector.license,
            "recognizer": m.manifest.recognizer.license,
            "liveness": m.liveness.as_ref().and_then(|l| l.license.clone()),
        },
        "addons": addons(m),
    })
}

/// The faces half of `/v1/models`: InsightFace Server's `ModelsResponse`
/// fields, merged into the OpenAI list by the router.
pub(crate) fn models_fields(m: &FacesModel) -> Value {
    let s = model_summary(m);
    json!({"models": s["models"], "execution_provider": "cuda", "license": s["license"], "addons": s["addons"]})
}

/// The detection profile a request runs under: the system profile (a
/// collection's once galleries land), refusing the deprecated per-request
/// overrides.
fn profile(m: &FacesModel, form: &Form, overrides: &[&'static str]) -> Result<Profile, ApiError> {
    for k in overrides {
        if form.text(k).is_some() {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "request_detection_override_not_supported",
                format!(
                    "{k} is no longer a request parameter; set it on the collection's detection profile"
                ),
            ));
        }
    }
    if let Some(c) = form.text("collection_id") {
        let c = super::collections::collection(m, c)?;
        return Ok(super::collections::collection_profile(m, &c));
    }
    Ok(m.profile)
}

async fn analyze(
    m: &FacesModel,
    pics: Vec<Pic>,
    p: &Profile,
    embed: Embed,
    live: Option<LiveReq>,
) -> Result<Vec<Vec<Obs>>, ApiError> {
    m.worker
        .analyze(
            pics,
            (p.threshold, p.nms_threshold),
            embed,
            live,
            m.addons(),
        )
        .await
        .map_err(worker_error)
}

fn face_not_found(side: Option<&str>) -> ApiError {
    let e = ApiError::new(
        StatusCode::UNPROCESSABLE_ENTITY,
        "face_not_found",
        "No usable face was detected.",
    );
    match side {
        Some(s) => e.with(json!({"side": s})),
        None => e,
    }
}

/// `GET /v1/health` - public (no key), 503 while not ready.
pub async fn health(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    let ready = state.faces.is_some() && !state.drain.is_draining();
    ctx.json(
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        json!({
            "status": if ready { "ready" } else { "not_ready" },
            "version": env!("CARGO_PKG_VERSION"),
            "auth_enabled": state.auth_key.is_some(),
        }),
    )
}

/// `GET /v1/system`.
pub async fn system(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    let m = match lane(&state) {
        Ok(m) => m,
        Err(e) => return ctx.error(e),
    };
    let met = m.metrics();
    let weights = met
        .weights_mem_bytes
        .load(std::sync::atomic::Ordering::Relaxed);
    ctx.json(
        StatusCode::OK,
        json!({
            "server_version": env!("CARGO_PKG_VERSION"),
            "architecture": std::env::consts::ARCH,
            "os": std::env::consts::OS,
            "cpu": {"count": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)},
            "execution_provider": "cuda",
            "model": model_summary(m),
            "models": {"active": m.manifest.id},
            "runtime": {"engine": "paddock", "weights_bytes": weights},
            "api_key": {"enabled": state.auth_key.is_some()},
            "data": {}, "database": {}, "search": {}, "stats": {}, "recent_errors": [],
            "safe_config": {
                "detection": {
                    "threshold": m.profile.threshold, "nms_threshold": m.profile.nms_threshold,
                    "input_sizes": [[m.profile.side, m.profile.side]],
                    "single_face_selection": m.profile.selection.name(),
                },
                "default_threshold": m.default_threshold,
                "addons": m.liveness.iter().map(|_| "liveness")
                    .chain(m.fiqa.iter().map(|_| "quality"))
                    .chain(m.attributes.iter().map(|_| "attributes"))
                    .chain(m.head_pose.iter().map(|_| "head_pose"))
                    .chain(m.gaze.iter().map(|_| "gaze"))
                    .chain(m.landmarks.iter().map(|_| "landmarks"))
                    .chain(m.mesh.iter().map(|_| "mesh"))
                    .chain(m.mrz.then_some("mrz"))
                    .collect::<Vec<_>>(),
                "liveness_mode": m.liveness.as_ref().map(|l| l.mode.clone()),
                "liveness_threshold": m.liveness.as_ref().map(|l| l.threshold),
                "liveness_compare_scope": m.liveness.as_ref().map(|l| l.compare_scope.clone()),
                "liveness_on_registration": m.liveness.as_ref().map(|l| l.on_registration),
                "quality_model": m.fiqa.as_ref().map(|q| q.model_id.clone()),
                "attributes_models": m.attributes.as_ref().map(|a| a.model_ids()),
                "head_pose_model": m.head_pose.as_ref().map(|v| v.model_id.clone()),
                "gaze_model": m.gaze.as_ref().map(|v| v.model_id.clone()),
                "landmarks_model": m.landmarks.as_ref().map(|v| v.model_id.clone()),
                "mesh_model": m.mesh.as_ref().map(|v| v.model_id.clone()),
                "recognizer_model": m.manifest.recognizer.model_id,
                "embedding_contract_id": m.embedding_contract_id(),
                "max_detected_faces": MAX_FACES,
                "max_image_bytes": MAX_IMAGE_BYTES, "max_image_pixels": MAX_IMAGE_PIXELS,
            },
        }),
    )
}

/// `POST /v1/detect` - every usable face, by descending area.
pub async fn detect(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let ctx = Ctx::new();
    match detect_inner(&state, req, &ctx).await {
        Ok(v) => ctx.json(StatusCode::OK, v),
        Err(e) => ctx.error(e),
    }
}

async fn detect_inner(state: &Arc<AppState>, req: Request, ctx: &Ctx) -> Result<Value, ApiError> {
    let m = lane(state)?;
    let form = Form::read(req, state).await?;
    let p = profile(m, &form, &["min_score"])?;
    let max = form
        .number("max_faces", 1.0, MAX_FACES as f64)?
        .map_or(MAX_FACES, |v| v as usize);
    let (_, _, bytes) = form
        .file("image")
        .ok_or_else(|| ApiError::bad("Request validation failed: image is required"))?;
    let pic = decode(bytes)?;
    let (w, h) = (pic.w, pic.h);
    let mut found = analyze(m, vec![pic], &p, Embed::None, live_req(m, true)).await?;
    let faces: Vec<Value> = found
        .remove(0)
        .iter()
        .take(max)
        .map(|o| face_json(o, w, h, false))
        .collect();
    Ok(json!({"faces": faces, "processing_ms": ctx.ms()}))
}

/// `POST /v1/compare` - one selected face of each picture, their cosine.
pub async fn compare(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let ctx = Ctx::new();
    match compare_inner(&state, req, &ctx).await {
        Ok(v) => ctx.json(StatusCode::OK, v),
        Err(e) => ctx.error(e),
    }
}

async fn compare_inner(state: &Arc<AppState>, req: Request, ctx: &Ctx) -> Result<Value, ApiError> {
    let m = lane(state)?;
    let form = Form::read(req, state).await?;
    let p = profile(m, &form, &[])?;
    let threshold = form
        .number("threshold", 0.0, 1.0)?
        .unwrap_or(m.default_threshold as f64);
    let mut pics = Vec::new();
    for side in ["source", "target"] {
        let (_, _, bytes) = form.file(side).ok_or_else(|| {
            ApiError::bad(format!("Request validation failed: {side} is required"))
        })?;
        pics.push(decode(bytes)?);
    }
    let dims: Vec<(usize, usize)> = pics.iter().map(|p| (p.w, p.h)).collect();
    let mut found = analyze(
        m,
        pics,
        &p,
        Embed::Selected(p.selection),
        live_req(m, false),
    )
    .await?;
    let scope = m.liveness.as_ref().map(|l| l.compare_scope.clone());
    let mut sel = Vec::new();
    for (i, side) in ["source", "target"].into_iter().enumerate() {
        let o = found[i]
            .first_mut()
            .filter(|o| o.embedding.is_some())
            .ok_or_else(|| face_not_found(Some(side)))?;
        // the configured scope picks the sides checked; an unchecked side
        // carries no verdict (InsightFace omits it)
        if scope.as_deref().is_some_and(|s| s != "both" && s != side) {
            o.live = None;
        }
        require_live(m, o, Some(side))?;
        sel.push(o.clone());
    }
    let sel: Vec<&Obs> = sel.iter().collect();
    let (a, b) = (
        sel[0].embedding.as_ref().expect("selected"),
        sel[1].embedding.as_ref().expect("selected"),
    );
    let sim: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let sim = r(sim.clamp(-1.0, 1.0), 6);
    Ok(json!({
        "matched": sim >= threshold,
        "similarity": sim,
        "threshold": threshold,
        "source_face": face_json(sel[0], dims[0].0, dims[0].1, false),
        "target_face": face_json(sel[1], dims[1].0, dims[1].1, false),
        "processing_ms": ctx.ms(),
    }))
}

/// `POST /v1/embeddings` with a picture - the selected face's unit
/// embedding. (A JSON body is the text-embeddings endpoint; the router sends
/// it there.)
pub async fn embeddings(state: Arc<AppState>, req: Request) -> Response {
    let ctx = Ctx::new();
    match embeddings_inner(&state, req, &ctx).await {
        Ok(v) => ctx.json(StatusCode::OK, v),
        Err(e) => ctx.error(e),
    }
}

async fn embeddings_inner(
    state: &Arc<AppState>,
    req: Request,
    ctx: &Ctx,
) -> Result<Value, ApiError> {
    let m = lane(state)?;
    let form = Form::read(req, state).await?;
    let p = profile(m, &form, &["face_selection"])?;
    let (_, _, bytes) = form
        .file("image")
        .ok_or_else(|| ApiError::bad("Request validation failed: image is required"))?;
    let pic = decode(bytes)?;
    let (w, h) = (pic.w, pic.h);
    let found = analyze(
        m,
        vec![pic],
        &p,
        Embed::Selected(p.selection),
        live_req(m, false),
    )
    .await?;
    let o = found[0]
        .first()
        .filter(|o| o.embedding.is_some())
        .ok_or_else(|| face_not_found(None))?;
    require_live(m, o, None)?;
    Ok(json!({
        "faces": [face_json(o, w, h, true)],
        "model": model_summary(m),
        "processing_ms": ctx.ms(),
    }))
}

fn liveness_status(m: &FacesModel) -> Value {
    let installed = m.manifest.liveness.is_some();
    let enabled = m.liveness.is_some();
    let settings = super::Settings::read(&m.settings_path).unwrap_or_default();
    let configured = settings.addons.iter().any(|a| a == "liveness");
    // the policy in force, and the one the next start applies (the
    // settings over the bundle's defaults)
    let now = m.liveness.as_ref();
    let next = settings
        .liveness(m.manifest.liveness.as_ref())
        .ok()
        .flatten();
    let same = match (now, next.as_ref()) {
        (Some(a), Some(b)) => {
            a.mode == b.mode
                && a.threshold == b.threshold
                && a.compare_scope == b.compare_scope
                && a.on_registration == b.on_registration
        }
        (None, None) => true,
        _ => false,
    };
    let paths: Vec<String> = m
        .manifest
        .liveness
        .iter()
        .flat_map(|l| {
            l.nets
                .iter()
                .map(|n| format!("{}/model.safetensors", n.dir))
        })
        .collect();
    json!({
        "enabled": enabled, "installed": installed,
        "configured_enabled": installed && configured,
        "restart_required": installed && (configured != enabled || !same),
        // normal refuses a face that fails; observe only reports its score
        "mode": now.map(|l| l.mode.clone()),
        "threshold": now.map(|l| l.threshold),
        "compare_scope": now.map(|l| l.compare_scope.clone()),
        "on_registration": now.map(|l| l.on_registration),
        "configured_mode": next.as_ref().map(|l| l.mode.clone()),
        // the nets ship inside the faces bundle: enabling only flips the setting
        "can_enable": installed,
        "unavailable_code": if installed { Value::Null } else { json!("addon_not_in_bundle") },
        "unavailable_reason": if installed { Value::Null } else { json!("This faces bundle carries no liveness nets; serve a bundle that does.") },
        "state": if installed { "ready" } else { "idle" },
        "error": null,
        "model_path": paths.join(", "),
        "config_file": m.settings_path.display().to_string(),
    })
}

/// `GET /v1/addons/liveness` - InsightFace Server's addon status.
pub async fn addon_liveness(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, liveness_status(m)),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/liveness/enable` - an empty JSON object; with the nets
/// in the bundle liveness is already active (202 and the status), without
/// them there is nothing to fetch (409).
pub async fn addon_liveness_enable(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let ok = matches!(&req, Ok(j) if j.0.as_object().is_some_and(|o| o.is_empty()));
        if !ok {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_addon_request",
                "Provide an empty JSON object.",
            ));
        }
        if m.manifest.liveness.is_none() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "addon_not_in_bundle",
                "This faces bundle carries no liveness nets; serve a bundle that does.",
            ));
        }
        // InsightFace's enable: saved for the next start, the running lane
        // untouched (the status says a restart is due)
        let internal =
            |e: String| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e);
        let mut s = super::Settings::read(&m.settings_path).map_err(internal)?;
        if !s.addons.iter().any(|a| a == "liveness") {
            s.addons.push("liveness".into());
            s.write(&m.settings_path).map_err(internal)?;
        }
        Ok(liveness_status(m))
    })();
    match r {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}

fn quality_status(m: &FacesModel) -> Value {
    let installed = m.manifest.quality.is_some();
    let s = super::Settings::read(&m.settings_path).unwrap_or_default();
    let configured = s.addons.iter().any(|a| a == "quality");
    let model = s
        .quality
        .as_ref()
        .and_then(|o| o.get("model"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| m.manifest.quality.as_ref().map(|q| q.default.clone()));
    json!({
        "enabled": m.fiqa.is_some(), "installed": installed,
        "configured_enabled": installed && configured,
        "restart_required": installed && (configured != m.fiqa.is_some()
            || m.fiqa.as_ref().is_some_and(|f| Some(&f.id) != model.as_ref())),
        "can_enable": installed,
        "active_model": m.fiqa.as_ref().map(|f| f.model_id.clone()),
        "configured_model": model,
        "models": m.manifest.quality.iter().flat_map(|q| q.variants.iter().map(|v| json!({"id": v.id, "model_id": v.model_id, "layers": v.layers}))).collect::<Vec<_>>(),
        "unavailable_code": if installed { Value::Null } else { json!("addon_not_in_bundle") },
        "state": if installed { "ready" } else { "idle" },
        "error": null,
        "config_file": m.settings_path.display().to_string(),
    })
}

/// `GET /v1/addons/quality` - the learned quality add-on's status.
pub async fn addon_quality(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, quality_status(m)),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/quality/enable` - `{}` or `{"model": "l" | "m" | "s"}`,
/// saved for the next start like the liveness add-on.
pub async fn addon_quality_enable(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let bad = || {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_addon_request",
                "Provide {} or {\"model\": <one of the bundle's quality models>}.",
            )
        };
        let body = req.map_err(|_| bad())?.0;
        let o = body.as_object().ok_or_else(bad)?;
        let Some(q) = &m.manifest.quality else {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "addon_not_in_bundle",
                "This faces bundle carries no quality models; serve a bundle that does.",
            ));
        };
        let model = match o.get("model") {
            None if o.is_empty() => None,
            Some(Value::String(s)) if o.len() == 1 && q.variants.iter().any(|v| v.id == *s) => {
                Some(s.clone())
            }
            _ => return Err(bad()),
        };
        let internal =
            |e: String| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e);
        let mut s = super::Settings::read(&m.settings_path).map_err(internal)?;
        if !s.addons.iter().any(|a| a == "quality") {
            s.addons.push("quality".into());
        }
        if let Some(mm) = model {
            s.quality
                .get_or_insert_with(Default::default)
                .insert("model".into(), json!(mm));
        }
        s.write(&m.settings_path).map_err(internal)?;
        Ok(quality_status(m))
    })();
    match r {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}

fn attributes_status(m: &FacesModel) -> Value {
    let installed = m.manifest.attributes.is_some();
    let s = super::Settings::read(&m.settings_path).unwrap_or_default();
    let configured = s.addons.iter().any(|a| a == "attributes");
    json!({
        "enabled": m.attributes.is_some(), "installed": installed,
        "configured_enabled": installed && configured,
        "restart_required": installed && configured != m.attributes.is_some(),
        "can_enable": installed,
        "models": m.manifest.attributes.as_ref().map(|a| a.model_ids()).unwrap_or_default(),
        // FairFace's race head is never served: inferring race from a face
        // is biometric categorisation the EU AI Act bans (Art. 5(1)(g))
        "fields": m.manifest.attributes.as_ref().map(|a| {
            let mut f = Vec::new();
            if a.demography.is_some() {
                f.extend(["gender", "age_group"]);
            }
            if a.states.is_some() {
                f.extend(["left_eye_open", "right_eye_open", "eyeglasses", "sunglasses", "mask"]);
            }
            f
        }).unwrap_or_default(),
        "unavailable_code": if installed { Value::Null } else { json!("addon_not_in_bundle") },
        "state": if installed { "ready" } else { "idle" },
        "error": null,
        "config_file": m.settings_path.display().to_string(),
    })
}

/// `GET /v1/addons/attributes` - the attributes add-on's status.
pub async fn addon_attributes(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, attributes_status(m)),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/attributes/enable` - an empty JSON object, saved for the
/// next start like the other add-ons.
pub async fn addon_attributes_enable(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let ok = matches!(&req, Ok(j) if j.0.as_object().is_some_and(|o| o.is_empty()));
        if !ok {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_addon_request",
                "Provide an empty JSON object.",
            ));
        }
        if m.manifest.attributes.is_none() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "addon_not_in_bundle",
                "This faces bundle carries no attribute nets; serve a bundle that does.",
            ));
        }
        let internal =
            |e: String| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e);
        let mut s = super::Settings::read(&m.settings_path).map_err(internal)?;
        if !s.addons.iter().any(|a| a == "attributes") {
            s.addons.push("attributes".into());
            s.write(&m.settings_path).map_err(internal)?;
        }
        Ok(attributes_status(m))
    })();
    match r {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/{name}/disable` - turns an add-on off for the next start
/// (the runner keeps serving it until then, as enabling takes effect then);
/// answers with the add-on's status.
pub async fn addon_disable(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let status = |m: &FacesModel| match name.as_str() {
            "liveness" => Some(liveness_status(m)),
            "quality" => Some(quality_status(m)),
            "attributes" => Some(attributes_status(m)),
            "head_pose" | "gaze" | "landmarks" | "mesh" => Some(super::addons::status(m, &name)),
            "mrz" => Some(super::mrz::api::status(m)),
            _ => None,
        };
        if status(m).is_none() {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "addon_not_found",
                format!("No add-on named {name:?}."),
            ));
        }
        let internal =
            |e: String| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e);
        let mut s = super::Settings::read(&m.settings_path).map_err(internal)?;
        if s.addons.contains(&name) {
            s.addons.retain(|a| *a != name);
            s.write(&m.settings_path).map_err(internal)?;
        }
        Ok(status(m).unwrap_or_default())
    })();
    match r {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}
