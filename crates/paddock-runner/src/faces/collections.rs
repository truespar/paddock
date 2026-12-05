//! The faces lane's galleries in InsightFace Server's shapes: collections
//! (`/v1/collections`), the people enrolled in them (`.../persons`, a
//! multipart enrollment of one or more pictures) and their face samples
//! (`.../faces`, `.../faces/{id}/image`), and 1:N search (`.../search`).
//!
//! Enrollment follows the server's review modes: `off` registers each
//! picture's selected face; `standard` wants exactly one face that is big
//! enough (40 px), confident (0.6), frontal (|yaw|, |pitch|, |roll| <= 45) and
//! of quality (score >= 0.35); `strict` adds the class-in / class-out check -
//! a sample is refused when it is at least as close to another person's best
//! sample as to this person's own. SQLite is the record; each collection's
//! device index is built from it on first search and kept in step after.

use std::sync::Arc;

use axum::extract::{Path as UrlPath, Query, Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use super::api::{ApiError, Ctx, Form, decode, face_json, lane};
use super::gallery::{CollectionRow, GalleryError, NewFace, PersonRow, now};
use super::worker::{Embed, IndexOp, Obs, Pic, Selection, WorkerError};
use super::{FacesModel, Profile};
use crate::routes::AppState;

/// The most pictures one enrollment carries (the server's default).
const MAX_REGISTRATION_IMAGES: usize = 20;
const DEFAULT_MAX_FACES_PER_PERSON: i64 = 20;
const DEFAULT_CAPACITY_ROWS: i64 = 100_000;
const MAX_CAPACITY_ROWS: i64 = 10_000_000;

pub(crate) fn gallery_error(e: GalleryError) -> ApiError {
    match e {
        GalleryError::NotFound(what, id) => {
            let code: &'static str = match what {
                "collection" => "collection_not_found",
                "person" => "person_not_found",
                "monitor" => "monitor_not_found",
                _ => "face_not_found",
            };
            let title = match what {
                "collection" => "Collection",
                "person" => "Person",
                "monitor" => "Monitor",
                _ => "Face",
            };
            ApiError::new(
                StatusCode::NOT_FOUND,
                code,
                format!("{title} '{id}' was not found."),
            )
        }
        GalleryError::Conflict(code, m) => ApiError::new(StatusCode::CONFLICT, code, m),
        GalleryError::Db(m) => {
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "database_error", m)
        }
    }
}

fn worker_error(e: WorkerError) -> ApiError {
    match e {
        WorkerError::Busy => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "request_timeout",
            "the face engine's queue is full",
        ),
        WorkerError::Gone => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            "the face engine has stopped",
        ),
        WorkerError::Engine(m) => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "search_index_unavailable",
            m,
        ),
    }
}

pub(crate) fn not_found(what: &'static str, id: &str) -> ApiError {
    gallery_error(GalleryError::NotFound(what, id.to_owned()))
}

/// An id the server accepts: 1-64 characters, a letter or digit first, then
/// letters, digits, `.`, `_`, `-`.
pub(crate) fn valid_id(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 64
        && b[0].is_ascii_alphanumeric()
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

/// Opaque page cursors: base64url of the last id listed.
fn cursor_out(last: Option<&str>) -> Value {
    use base64::Engine as _;
    last.map_or(Value::Null, |id| {
        Value::String(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(format!("v1:{id}")))
    })
}

fn cursor_in(c: Option<&str>) -> Result<Option<String>, ApiError> {
    use base64::Engine as _;
    let Some(c) = c else { return Ok(None) };
    let bad = || {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_cursor",
            "The cursor is invalid.",
        )
    };
    let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(c)
        .map_err(|_| bad())?;
    let s = String::from_utf8(raw).map_err(|_| bad())?;
    s.strip_prefix("v1:")
        .map(|id| Some(id.to_owned()))
        .ok_or_else(bad)
}

#[derive(Deserialize)]
pub struct Page {
    limit: Option<usize>,
    cursor: Option<String>,
}

fn page_limit(p: &Page) -> Result<usize, ApiError> {
    let l = p.limit.unwrap_or(50);
    if !(1..=100).contains(&l) {
        return Err(ApiError::bad(
            "Request validation failed: limit must be within 1..100",
        ));
    }
    Ok(l)
}

/// A collection's detection profile.
pub(crate) fn collection_profile(m: &FacesModel, c: &CollectionRow) -> Profile {
    Profile {
        threshold: c.det_threshold as f32,
        nms_threshold: c.det_nms as f32,
        side: m.profile.side,
        selection: Selection::parse(&c.det_selection).unwrap_or(Selection::Largest),
    }
}

/// The collection's row, or 404.
pub(crate) fn collection(m: &FacesModel, cid: &str) -> Result<CollectionRow, ApiError> {
    m.gallery
        .collection(cid)
        .map_err(gallery_error)?
        .ok_or_else(|| not_found("collection", cid))
}

/// A collection's embeddings come from the recognizer it was made under (its
/// `embedding_contract_id`); under another one enrollment and search refuse
/// it, as InsightFace Server does, rather than compare two models' vectors.
pub(crate) fn usable(m: &FacesModel, c: &CollectionRow) -> Result<(), ApiError> {
    let now = m.embedding_contract_id();
    if c.embedding_contract_id == now {
        return Ok(());
    }
    Err(ApiError::new(
        StatusCode::CONFLICT,
        "collection_model_mismatch",
        format!(
            "Collection {:?} was made with {} ({}); this endpoint serves {} ({}). Serve that recognizer again, or use a collection made under this one.",
            c.id, c.model_id, c.embedding_contract_id, m.manifest.id, now
        ),
    ))
}

pub(crate) fn ok(ctx: &Ctx, status: StatusCode, v: Result<Value, ApiError>) -> Response {
    match v {
        Ok(v) => ctx.json(status, v),
        Err(e) => ctx.error(e),
    }
}

pub(crate) fn no_content(ctx: &Ctx, v: Result<(), ApiError>) -> Response {
    match v {
        Ok(()) => {
            let mut r = StatusCode::NO_CONTENT.into_response();
            if let Ok(h) = axum::http::HeaderValue::from_str(&ctx.id) {
                r.headers_mut().insert("x-request-id", h);
            }
            r
        }
        Err(e) => ctx.error(e),
    }
}

/// JSON body, or the envelope's 400.
pub(crate) fn body(
    v: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Result<Value, ApiError> {
    v.map(|j| j.0)
        .map_err(|e| ApiError::bad(format!("Request validation failed: {e}")))
}

pub(crate) fn f64_in(v: &Value, key: &str, lo: f64, hi: f64) -> Result<Option<f64>, ApiError> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x
            .as_f64()
            .filter(|f| (lo..=hi).contains(f))
            .map(Some)
            .ok_or_else(|| {
                ApiError::bad(format!(
                    "Request validation failed: {key} must be a number in {lo}..{hi}"
                ))
            }),
    }
}

/// The detection section of a create / patch body, onto `c`.
fn apply_detection(c: &mut CollectionRow, d: &Value) -> Result<bool, ApiError> {
    let mut changed = false;
    if let Some(t) = f64_in(d, "threshold", 0.0, 1.0)? {
        c.det_threshold = t;
        changed = true;
    }
    if let Some(t) = f64_in(d, "nms_threshold", 0.0, 1.0)? {
        c.det_nms = t;
        changed = true;
    }
    if let Some(s) = d.get("single_face_selection").and_then(Value::as_str) {
        let sel = Selection::parse(s)
            .ok_or_else(|| ApiError::bad("Request validation failed: single_face_selection must be largest or center_largest"))?;
        c.det_selection = sel.name().into();
        changed = true;
    }
    if let Some(sizes) = d.get("input_sizes").filter(|v| !v.is_null()) {
        let ok = sizes.as_array().is_some_and(|a| {
            a.iter().all(|s| {
                s.as_array()
                    .is_some_and(|p| p.len() == 2 && p.iter().all(|x| x.as_u64() == Some(640)))
            })
        });
        if !ok {
            return Err(ApiError::bad(
                "Request validation failed: this detector serves input_sizes [[640, 640]] only",
            ));
        }
    }
    Ok(changed)
}

fn apply_search(c: &mut CollectionRow, s: &Value, create: bool) -> Result<(), ApiError> {
    if let Some(p) = s.get("profile").and_then(Value::as_str) {
        if !create {
            return Err(ApiError::bad(
                "Request validation failed: the search profile is fixed at creation",
            ));
        }
        if p != "fp32_v1" {
            return Err(ApiError::bad(
                "Request validation failed: this server searches in fp32_v1",
            ));
        }
    }
    if let Some(l) = s.get("load_policy").and_then(Value::as_str) {
        if !matches!(l, "eager" | "lazy") {
            return Err(ApiError::bad(
                "Request validation failed: load_policy must be eager or lazy",
            ));
        }
        c.load_policy = l.into();
    }
    if let Some(n) = s.get("capacity_rows").and_then(Value::as_i64) {
        if !(1..=MAX_CAPACITY_ROWS).contains(&n) {
            return Err(ApiError::bad(format!(
                "Request validation failed: capacity_rows must be within 1..{MAX_CAPACITY_ROWS}"
            )));
        }
        c.capacity_rows = n;
    }
    if let Some(n) = s.get("max_faces_per_person").and_then(Value::as_i64) {
        if !(1..=1000).contains(&n) {
            return Err(ApiError::bad(
                "Request validation failed: max_faces_per_person must be within 1..1000",
            ));
        }
        c.max_faces_per_person = n;
    }
    Ok(())
}

/// `POST /v1/collections`.
pub async fn create(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let b = body(req)?;
        let id = b.get("id").and_then(Value::as_str).unwrap_or_default();
        if !valid_id(id) && id != "_default" {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_collection_id",
                "must be 1-64 characters starting with a letter or digit and containing only letters, digits, dot, underscore, or hyphen",
            ));
        }
        let name = b
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
            .ok_or_else(|| ApiError::bad("Request validation failed: name is required"))?;
        let mut c = CollectionRow {
            id: id.into(),
            name: name.into(),
            description: b
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .into(),
            default_threshold: f64_in(&b, "threshold", 0.0, 1.0)?
                .unwrap_or(m.default_threshold as f64),
            metadata: b
                .get("metadata")
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or_else(|| json!({})),
            // the f32 defaults as their decimal (0.4, not 0.4000000059604645)
            det_threshold: (m.profile.threshold as f64 * 1e6).round() / 1e6,
            det_nms: (m.profile.nms_threshold as f64 * 1e6).round() / 1e6,
            det_selection: m.profile.selection.name().into(),
            detection_revision: 1,
            search_profile: "fp32_v1".into(),
            search_revision: 1,
            save_face_crops: b
                .get("save_face_crops")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            max_faces_per_person: DEFAULT_MAX_FACES_PER_PERSON,
            capacity_rows: DEFAULT_CAPACITY_ROWS,
            load_policy: "lazy".into(),
            model_id: m.manifest.id.clone(),
            model_digest: m.model_digest.clone(),
            embedding_contract_id: m.embedding_contract_id(),
            created_at: String::new(),
            updated_at: String::new(),
            person_count: 0,
            face_count: 0,
        };
        if let Some(d) = b.get("detection").filter(|v| v.is_object()) {
            apply_detection(&mut c, d)?;
        }
        if let Some(s) = b.get("search").filter(|v| v.is_object()) {
            apply_search(&mut c, s, true)?;
        }
        let c = m.gallery.create_collection(&c).map_err(gallery_error)?;
        Ok(json!({"collection": c.json()}))
    })();
    ok(&ctx, StatusCode::CREATED, r)
}

/// `GET /v1/collections`.
pub async fn list(State(state): State<Arc<AppState>>, Query(p): Query<Page>) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let limit = page_limit(&p)?;
        let after = cursor_in(p.cursor.as_deref())?;
        let mut rows = m
            .gallery
            .collections(after.as_deref(), limit + 1)
            .map_err(gallery_error)?;
        let more = rows.len() > limit;
        rows.truncate(limit);
        let next = if more {
            cursor_out(rows.last().map(|c| c.id.as_str()))
        } else {
            Value::Null
        };
        Ok(
            json!({"collections": rows.iter().map(CollectionRow::json).collect::<Vec<_>>(), "next_cursor": next}),
        )
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `GET /v1/collections/{id}`.
pub async fn get(State(state): State<Arc<AppState>>, UrlPath(cid): UrlPath<String>) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        Ok(json!({"collection": collection(m, &cid)?.json()}))
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `PATCH /v1/collections/{id}`.
pub async fn patch(
    State(state): State<Arc<AppState>>,
    UrlPath(cid): UrlPath<String>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let b = body(req)?;
        let mut c = collection(m, &cid)?;
        if let Some(n) = b.get("name").and_then(Value::as_str) {
            c.name = n.into();
        }
        if let Some(d) = b.get("description").and_then(Value::as_str) {
            c.description = d.into();
        }
        if let Some(t) = f64_in(&b, "threshold", 0.0, 1.0)? {
            c.default_threshold = t;
        }
        if let Some(md) = b.get("metadata").filter(|v| v.is_object()) {
            c.metadata = md.clone();
        }
        if let Some(s) = b.get("save_face_crops").and_then(Value::as_bool) {
            c.save_face_crops = s;
        }
        if let Some(d) = b.get("detection").filter(|v| v.is_object())
            && apply_detection(&mut c, d)?
        {
            c.detection_revision += 1;
        }
        if let Some(s) = b.get("search").filter(|v| v.is_object()) {
            apply_search(&mut c, s, false)?;
            c.search_revision += 1;
        }
        let c = m.gallery.update_collection(&c).map_err(gallery_error)?;
        Ok(json!({"collection": c.json()}))
    })();
    ok(&ctx, StatusCode::OK, r)
}

#[derive(Deserialize)]
pub struct Force {
    #[serde(default)]
    force: bool,
}

/// `DELETE /v1/collections/{id}` - a non-empty one only with `force=true`.
pub async fn delete(
    State(state): State<Arc<AppState>>,
    UrlPath(cid): UrlPath<String>,
    Query(f): Query<Force>,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let _g = m.gallery_lock.lock().await;
        let c = collection(m, &cid)?;
        if m.gallery.monitors_using(&cid).map_err(gallery_error)? > 0 {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "collection_in_use",
                "The Collection is used by one or more Monitors; update or delete those Monitors first.",
            ));
        }
        if c.person_count > 0 && !f.force {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "collection_not_empty",
                "The Collection still has People; pass force=true to delete it with them.",
            ));
        }
        m.gallery.delete_collection(&cid).map_err(gallery_error)?;
        m.worker
            .index(&cid, IndexOp::Drop)
            .await
            .map_err(worker_error)?;
        m.loaded
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&cid);
        Ok(())
    }
    .await;
    no_content(&ctx, r)
}

/// Make sure the collection's device index exists (built from SQLite).
pub(crate) async fn ensure_index(m: &FacesModel, cid: &str) -> Result<(), ApiError> {
    if m.loaded
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .contains(cid)
    {
        return Ok(());
    }
    let rows = m.gallery.embeddings(cid).map_err(gallery_error)?;
    m.worker
        .index(cid, IndexOp::Load(rows))
        .await
        .map_err(worker_error)?;
    m.loaded
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(cid.to_owned());
    Ok(())
}

fn person_json(p: &PersonRow) -> Value {
    p.json()
}

/// What a registration's review decided for one picture.
enum Verdict {
    Accept(Box<Obs>),
    Reject(&'static str),
}

/// Review one picture's faces (ordered with the selected first).
fn review(faces: Vec<Obs>, mode: &str, live_blocks: bool) -> Verdict {
    if faces.is_empty() {
        return Verdict::Reject("face_not_found");
    }
    if mode != "off" && faces.len() != 1 {
        return Verdict::Reject("multiple_faces");
    }
    let Some(o) = faces.into_iter().next() else {
        return Verdict::Reject("face_not_found");
    };
    if live_blocks && o.live.is_some_and(|l| !l.is_live) {
        return Verdict::Reject("liveness_fake");
    }
    let Some(e) = &o.embedding else {
        return Verdict::Reject("invalid_embedding");
    };
    let norm: f64 = e
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    if e.len() != paddock_engine::gpu_model::face::EMBED || (norm - 1.0).abs() > 2e-4 {
        return Verdict::Reject("invalid_embedding");
    }
    if mode == "off" {
        return Verdict::Accept(Box::new(o));
    }
    let (w, h) = (o.det.bbox[2] - o.det.bbox[0], o.det.bbox[3] - o.det.bbox[1]);
    if w.min(h) < 40.0 {
        return Verdict::Reject("face_too_small");
    }
    if (o.det.score as f64) < 0.6 {
        return Verdict::Reject("low_detection_score");
    }
    let q = &o.quality;
    if q.yaw.abs() > 45.0 || q.pitch.abs() > 45.0 || q.roll.abs() > 45.0 {
        return Verdict::Reject("extreme_pose");
    }
    if q.score.clamp(0.0, 1.0) < 0.35 {
        return Verdict::Reject("low_quality");
    }
    Verdict::Accept(Box::new(o))
}

fn crop_jpeg(pic: &Pic, b: &[f32; 4]) -> Option<Vec<u8>> {
    let x1 = (b[0].floor().max(0.0) as usize).min(pic.w);
    let y1 = (b[1].floor().max(0.0) as usize).min(pic.h);
    let x2 = (b[2].ceil().max(0.0) as usize).min(pic.w);
    let y2 = (b[3].ceil().max(0.0) as usize).min(pic.h);
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    let mut rgb = Vec::with_capacity((x2 - x1) * (y2 - y1) * 3);
    for y in y1..y2 {
        rgb.extend_from_slice(&pic.rgb[(y * pic.w + x1) * 3..(y * pic.w + x2) * 3]);
    }
    let img = image::RgbImage::from_raw((x2 - x1) as u32, (y2 - y1) as u32, rgb)?;
    let mut out = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
        .encode_image(&img)
        .ok()?;
    Some(out.into_inner())
}

/// Detect, review and (strict) identity-check an enrollment's pictures:
/// the accepted samples and the rejected pictures.
async fn register(
    m: &FacesModel,
    c: &CollectionRow,
    person_id: &str,
    form: &Form,
    mode: &str,
) -> Result<(Vec<NewFace>, Vec<Value>), ApiError> {
    usable(m, c)?;
    let uploads: Vec<&(String, String, Vec<u8>)> = form.files("images").collect();
    if uploads.is_empty() {
        return Err(ApiError::bad("At least one image is required."));
    }
    if uploads.len() > MAX_REGISTRATION_IMAGES {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "too_many_images",
            format!("At most {MAX_REGISTRATION_IMAGES} images may be registered at once."),
        ));
    }
    let mut rejected = Vec::new();
    let mut pics = Vec::new();
    let mut idx = Vec::new();
    for (i, (_, fname, bytes)) in uploads.iter().enumerate() {
        match decode(bytes) {
            Ok(p) => {
                pics.push(p);
                idx.push((i, fname.clone()));
            }
            Err(e) => rejected.push(json!({"index": i, "filename": fname, "reason": e.code})),
        }
    }
    if pics.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "registration_failed",
            "None of the uploaded images were valid.",
        )
        .with(json!({"rejected_images": rejected})));
    }
    let p = collection_profile(m, c);
    // enrollment checks liveness only when the policy says so
    let live = m
        .manifest
        .liveness
        .as_ref()
        .filter(|l| l.on_registration)
        .and_then(|_| super::api::live_req(m, false));
    let blocks = live.is_some() && m.liveness.as_ref().is_some_and(|l| l.blocks());
    let found = m
        .worker
        .analyze(
            pics_clone(&pics),
            (p.threshold, p.nms_threshold),
            Embed::Selected(p.selection),
            live,
            m.addons(),
        )
        .await
        .map_err(|e| match e {
            WorkerError::Busy => ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "request_timeout",
                "the face engine's queue is full",
            ),
            WorkerError::Gone => ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_unavailable",
                "the face engine has stopped",
            ),
            WorkerError::Engine(m) => {
                ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "inference_failed", m)
            }
        })?;
    // class-in references for strict review: the person's samples so far
    let mut same: Vec<Vec<f32>> = if mode == "strict" {
        m.gallery
            .embeddings(&c.id)
            .map_err(gallery_error)?
            .into_iter()
            .filter(|(_, p, _)| p == person_id)
            .map(|(_, _, e)| e)
            .collect()
    } else {
        Vec::new()
    };
    if mode == "strict" {
        ensure_index(m, &c.id).await?;
    }
    let mut accepted = Vec::new();
    for ((faces, pic), (i, fname)) in found.into_iter().zip(&pics).zip(idx) {
        let o = match review(faces, mode, blocks) {
            Verdict::Accept(o) => *o,
            Verdict::Reject(reason) => {
                rejected.push(json!({"index": i, "filename": fname, "reason": reason}));
                continue;
            }
        };
        let e = o.embedding.clone().expect("reviewed");
        if mode == "strict" && !same.is_empty() {
            let cos = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| *x as f64 * *y as f64)
                    .sum::<f64>()
            };
            let max_same = same.iter().map(|s| cos(&e, s)).fold(f64::MIN, f64::max);
            let other = m
                .worker
                .index(
                    &c.id,
                    IndexOp::Search {
                        query: e.clone(),
                        limit: 1,
                        threshold: f32::MIN,
                        exclude: Some(person_id.to_owned()),
                    },
                )
                .await
                .map_err(worker_error)?
                .unwrap_or_default();
            if let Some((op, rowid, sim)) = other.first()
                && max_same <= *sim as f64
            {
                let fid = m
                    .gallery
                    .face_ids(&[*rowid])
                    .map_err(gallery_error)?
                    .pop()
                    .unwrap_or_default();
                rejected.push(json!({
                    "index": i, "filename": fname, "reason": "identity_similarity_conflict",
                    "same_person_similarity": max_same, "other_person_similarity": sim,
                    "other_person_id": op, "matched_face_id": fid,
                }));
                continue;
            }
        }
        if mode == "strict" {
            same.push(e.clone());
        }
        let bbox = super::api::bbox(&o.det.bbox, pic.w, pic.h);
        let fj = face_json(&o, pic.w, pic.h, false);
        accepted.push(NewFace {
            id: uuid::Uuid::new_v4().to_string(),
            embedding: e,
            bbox,
            landmarks: json!(
                o.det
                    .landmarks
                    .iter()
                    .map(|p| [p[0] as f64, p[1] as f64])
                    .collect::<Vec<_>>()
            ),
            detection_score: fj["detection_score"].as_f64().unwrap_or(0.0),
            quality: fj["quality"].clone(),
            crop: if c.save_face_crops {
                crop_jpeg(pic, &o.det.bbox)
            } else {
                None
            },
        });
    }
    Ok((accepted, rejected))
}

/// The pictures again (the worker takes ownership; the crops read them after).
fn pics_clone(pics: &[Pic]) -> Vec<Pic> {
    pics.iter()
        .map(|p| Pic {
            rgb: p.rgb.clone(),
            w: p.w,
            h: p.h,
        })
        .collect()
}

/// The person's remaining room and the collection's.
fn check_capacity(
    c: &CollectionRow,
    person_faces: i64,
    accepted: &mut Vec<NewFace>,
    rejected: &mut Vec<Value>,
) -> Result<(), ApiError> {
    let room = (c.max_faces_per_person - person_faces).max(0) as usize;
    if accepted.len() > room {
        for f in accepted.drain(room..) {
            rejected.push(json!({"face_id": f.id, "reason": "max_faces_per_person"}));
        }
    }
    if c.face_count + accepted.len() as i64 > c.capacity_rows {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "collection_capacity_exceeded",
            "The Collection's search capacity would be exceeded.",
        ));
    }
    Ok(())
}

fn review_mode(form: &Form) -> Result<String, ApiError> {
    let mode = form.text("review_mode").unwrap_or("off");
    if !matches!(mode, "off" | "standard" | "strict") {
        return Err(ApiError::bad(
            "Request validation failed: review_mode must be off, standard or strict",
        ));
    }
    if form.text("embedding_mode").is_some_and(|e| e != "server") {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "embedding_mode_not_supported",
            "This server computes every enrolled embedding itself (embedding_mode=server).",
        ));
    }
    Ok(mode.to_owned())
}

/// `POST /v1/collections/{id}/persons` - a new person and their samples.
pub async fn create_person(
    State(state): State<Arc<AppState>>,
    UrlPath(cid): UrlPath<String>,
    req: Request,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let form = Form::read(req, &state).await?;
        let pid = match form.text("id") {
            Some(id) if valid_id(id) => id.to_owned(),
            Some(_) => return Err(ApiError::new(StatusCode::BAD_REQUEST, "invalid_person_id", "must be 1-64 characters starting with a letter or digit and containing only letters, digits, dot, underscore, or hyphen")),
            None => uuid::Uuid::new_v4().to_string(),
        };
        let metadata: Value = serde_json::from_str(form.text("metadata").unwrap_or("{}"))
            .ok()
            .filter(Value::is_object)
            .ok_or_else(|| ApiError::bad("Request validation failed: metadata must be a JSON object"))?;
        let mode = review_mode(&form)?;
        let _g = m.gallery_lock.lock().await;
        let c = collection(m, &cid)?;
        if m.gallery.person(&cid, &pid).map_err(gallery_error)?.is_some() {
            return Err(ApiError::new(StatusCode::CONFLICT, "person_exists", format!("Person '{pid}' already exists.")));
        }
        let (mut accepted, mut rejected) = register(m, &c, &pid, &form, &mode).await?;
        check_capacity(&c, 0, &mut accepted, &mut rejected)?;
        if accepted.is_empty() {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "registration_failed",
                "None of the uploaded images contained one registrable face.",
            )
            .with(json!({"rejected_images": rejected})));
        }
        let person = PersonRow {
            id: pid.clone(),
            name: form.text("name").map(str::to_owned),
            external_id: form.text("external_id").map(str::to_owned),
            metadata,
            face_count: 0,
            created_at: now(),
            updated_at: now(),
        };
        let (person, rows) = m.gallery.create_person(&cid, &person, &accepted).map_err(gallery_error)?;
        index_added(m, &cid, &rows, &accepted).await?;
        Ok(json!({
            "person": person_json(&person),
            "faces": rows.iter().map(|f| f.json(&c)).collect::<Vec<_>>(),
            "rejected_images": rejected,
        }))
    }
    .await;
    ok(&ctx, StatusCode::CREATED, r)
}

async fn index_added(
    m: &FacesModel,
    cid: &str,
    rows: &[super::gallery::FaceRow],
    faces: &[NewFace],
) -> Result<(), ApiError> {
    if !m
        .loaded
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .contains(cid)
    {
        return Ok(());
    }
    let add = rows
        .iter()
        .zip(faces)
        .map(|(r, f)| (r.rowid, r.person_id.clone(), f.embedding.clone()))
        .collect();
    m.worker
        .index(cid, IndexOp::Add(add))
        .await
        .map_err(worker_error)?;
    Ok(())
}

/// `GET /v1/collections/{id}/persons`.
pub async fn list_persons(
    State(state): State<Arc<AppState>>,
    UrlPath(cid): UrlPath<String>,
    Query(p): Query<Page>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        collection(m, &cid)?;
        let limit = page_limit(&p)?;
        let after = cursor_in(p.cursor.as_deref())?;
        let mut rows = m
            .gallery
            .persons(&cid, after.as_deref(), limit + 1)
            .map_err(gallery_error)?;
        let more = rows.len() > limit;
        rows.truncate(limit);
        let next = if more {
            cursor_out(rows.last().map(|p| p.id.as_str()))
        } else {
            Value::Null
        };
        Ok(
            json!({"persons": rows.iter().map(person_json).collect::<Vec<_>>(), "next_cursor": next}),
        )
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `GET /v1/collections/{id}/persons/{person}`.
pub async fn get_person(
    State(state): State<Arc<AppState>>,
    UrlPath((cid, pid)): UrlPath<(String, String)>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        collection(m, &cid)?;
        let p = m
            .gallery
            .person(&cid, &pid)
            .map_err(gallery_error)?
            .ok_or_else(|| not_found("person", &pid))?;
        Ok(json!({"person": person_json(&p)}))
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `PATCH /v1/collections/{id}/persons/{person}`.
pub async fn patch_person(
    State(state): State<Arc<AppState>>,
    UrlPath((cid, pid)): UrlPath<(String, String)>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let b = body(req)?;
        collection(m, &cid)?;
        let mut p = m
            .gallery
            .person(&cid, &pid)
            .map_err(gallery_error)?
            .ok_or_else(|| not_found("person", &pid))?;
        if let Some(v) = b.get("name") {
            p.name = v.as_str().map(str::to_owned);
        }
        if let Some(v) = b.get("external_id") {
            p.external_id = v.as_str().map(str::to_owned);
        }
        if let Some(v) = b.get("metadata").filter(|v| v.is_object()) {
            p.metadata = v.clone();
        }
        let p = m.gallery.update_person(&cid, &p).map_err(gallery_error)?;
        Ok(json!({"person": person_json(&p)}))
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `DELETE /v1/collections/{id}/persons/{person}` - with their samples.
pub async fn delete_person(
    State(state): State<Arc<AppState>>,
    UrlPath((cid, pid)): UrlPath<(String, String)>,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let _g = m.gallery_lock.lock().await;
        collection(m, &cid)?;
        let rowids = m
            .gallery
            .delete_person(&cid, &pid)
            .map_err(gallery_error)?
            .ok_or_else(|| not_found("person", &pid))?;
        if m.loaded
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&cid)
        {
            m.worker
                .index(&cid, IndexOp::Remove(rowids))
                .await
                .map_err(worker_error)?;
        }
        Ok(())
    }
    .await;
    no_content(&ctx, r)
}

/// `POST /v1/collections/{id}/persons/{person}/faces` - more samples.
pub async fn add_faces(
    State(state): State<Arc<AppState>>,
    UrlPath((cid, pid)): UrlPath<(String, String)>,
    req: Request,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let form = Form::read(req, &state).await?;
        let mode = review_mode(&form)?;
        let _g = m.gallery_lock.lock().await;
        let c = collection(m, &cid)?;
        m.gallery.person(&cid, &pid).map_err(gallery_error)?.ok_or_else(|| not_found("person", &pid))?;
        let (mut accepted, mut rejected) = register(m, &c, &pid, &form, &mode).await?;
        let have = m.gallery.person_face_count(&cid, &pid).map_err(gallery_error)?;
        check_capacity(&c, have, &mut accepted, &mut rejected)?;
        if accepted.is_empty() {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "registration_failed",
                "None of the uploaded images contained one registrable face.",
            )
            .with(json!({"rejected_images": rejected})));
        }
        let rows = m.gallery.add_faces(&cid, &pid, &accepted).map_err(gallery_error)?;
        index_added(m, &cid, &rows, &accepted).await?;
        Ok(json!({"faces": rows.iter().map(|f| f.json(&c)).collect::<Vec<_>>(), "rejected_images": rejected}))
    }
    .await;
    ok(&ctx, StatusCode::CREATED, r)
}

/// `GET /v1/collections/{id}/persons/{person}/faces`.
pub async fn list_faces(
    State(state): State<Arc<AppState>>,
    UrlPath((cid, pid)): UrlPath<(String, String)>,
    Query(p): Query<Page>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let c = collection(m, &cid)?;
        m.gallery
            .person(&cid, &pid)
            .map_err(gallery_error)?
            .ok_or_else(|| not_found("person", &pid))?;
        let limit = page_limit(&p)?;
        let after = cursor_in(p.cursor.as_deref())?;
        let mut rows = m
            .gallery
            .faces(&cid, &pid, after.as_deref(), limit + 1)
            .map_err(gallery_error)?;
        let more = rows.len() > limit;
        rows.truncate(limit);
        let next = if more {
            cursor_out(rows.last().map(|f| f.id.as_str()))
        } else {
            Value::Null
        };
        Ok(
            json!({"faces": rows.iter().map(|f| f.json(&c)).collect::<Vec<_>>(), "next_cursor": next}),
        )
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `GET /v1/collections/{id}/persons/{person}/faces/{face}/image` - the
/// saved crop (JPEG), 404 when the collection does not keep crops.
pub async fn face_image(
    State(state): State<Arc<AppState>>,
    UrlPath((cid, pid, fid)): UrlPath<(String, String, String)>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        collection(m, &cid)?;
        match m
            .gallery
            .face_crop(&cid, &pid, &fid)
            .map_err(gallery_error)?
        {
            None => Err(not_found("face", &fid)),
            Some(None) => Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "face_crop_not_found",
                "This FaceSample has no saved crop.",
            )),
            Some(Some(jpeg)) => Ok(jpeg),
        }
    })();
    match r {
        Ok(jpeg) => {
            let mut resp =
                ([(axum::http::header::CONTENT_TYPE, "image/jpeg")], jpeg).into_response();
            if let Ok(h) = axum::http::HeaderValue::from_str(&ctx.id) {
                resp.headers_mut().insert("x-request-id", h);
            }
            resp
        }
        Err(e) => ctx.error(e),
    }
}

/// `DELETE /v1/collections/{id}/persons/{person}/faces/{face}`.
pub async fn delete_face(
    State(state): State<Arc<AppState>>,
    UrlPath((cid, pid, fid)): UrlPath<(String, String, String)>,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let _g = m.gallery_lock.lock().await;
        collection(m, &cid)?;
        let rowid = m
            .gallery
            .delete_face(&cid, &pid, &fid)
            .map_err(gallery_error)?
            .ok_or_else(|| not_found("face", &fid))?;
        if m.loaded
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&cid)
        {
            m.worker
                .index(&cid, IndexOp::Remove(vec![rowid]))
                .await
                .map_err(worker_error)?;
        }
        Ok(())
    }
    .await;
    no_content(&ctx, r)
}

/// `POST /v1/collections/{id}/search` - the selected face against every
/// sample; each person scored by their best sample.
pub async fn search(
    State(state): State<Arc<AppState>>,
    UrlPath(cid): UrlPath<String>,
    req: Request,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let form = Form::read(req, &state).await?;
        if form.text("face_selection").is_some() {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "request_detection_override_not_supported",
                "face_selection is no longer a request parameter; set it on the collection's detection profile",
            ));
        }
        let limit = form.number("limit", 1.0, 100.0)?.map_or(5, |v| v as usize);
        let c = collection(m, &cid)?;
        usable(m, &c)?;
        let threshold = form.number("threshold", 0.0, 1.0)?.unwrap_or(c.default_threshold);
        let (_, _, bytes) = form
            .file("image")
            .ok_or_else(|| ApiError::bad("Request validation failed: image is required"))?;
        let pic = decode(bytes)?;
        let (w, h) = (pic.w, pic.h);
        let p = collection_profile(m, &c);
        let found = m
            .worker
            .analyze(
                vec![pic],
                (p.threshold, p.nms_threshold),
                Embed::Selected(p.selection),
                super::api::live_req(m, false),
                m.addons(),
            )
            .await
            .map_err(worker_error)?;
        let face = found
            .first()
            .and_then(|f| f.first())
            .filter(|o| o.embedding.is_some())
            .ok_or_else(|| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "face_not_found", "No usable face was detected."))?;
        super::api::require_live(m, face, None)?;
        ensure_index(m, &cid).await?;
        let hits = m
            .worker
            .index(
                &cid,
                IndexOp::Search {
                    query: face.embedding.clone().expect("selected"),
                    limit,
                    threshold: threshold as f32,
                    exclude: None,
                },
            )
            .await
            .map_err(worker_error)?
            .unwrap_or_default();
        let fids = m.gallery.face_ids(&hits.iter().map(|h| h.1).collect::<Vec<_>>()).map_err(gallery_error)?;
        let mut matches = Vec::new();
        for ((pid, _, sim), fid) in hits.iter().zip(fids) {
            if let Some(person) = m.gallery.person(&cid, pid).map_err(gallery_error)? {
                let s = ((*sim as f64).clamp(-1.0, 1.0) * 1e6).round() / 1e6;
                matches.push(json!({"person": person_json(&person), "similarity": s, "matched_face_id": fid}));
            }
        }
        Ok(json!({
            "searched_face": face_json(face, w, h, false),
            "matches": matches,
            "threshold": threshold,
            "processing_ms": ctx.ms(),
        }))
    }
    .await;
    ok(&ctx, StatusCode::OK, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursors_round_trip_and_refuse_tampering() {
        let c = cursor_out(Some("einstein"));
        let c = c.as_str().expect("a cursor");
        assert_eq!(
            cursor_in(Some(c)).ok().flatten().as_deref(),
            Some("einstein")
        );
        assert!(cursor_in(Some("not-a-cursor!")).is_err());
        assert!(cursor_in(None).is_ok_and(|v| v.is_none()));
        assert!(cursor_out(None).is_null());
    }

    #[test]
    fn ids_follow_the_servers_pattern() {
        assert!(valid_id("alice") && valid_id("emp-001.a_b") && valid_id("9lives"));
        assert!(!valid_id("") && !valid_id("-x") && !valid_id("a b") && !valid_id(&"x".repeat(65)));
    }
}
