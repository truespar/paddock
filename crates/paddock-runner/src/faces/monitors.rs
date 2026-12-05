//! `/v1/monitors` - InsightFace Server's RTSP monitors: a camera URL bound to
//! a collection, watched continuously (see `monitor`), with its state, the
//! enter / exit events and a Motion JPEG preview. Configuration persists in
//! the gallery's SQLite (camera URLs sealed, see `seal`); enabled monitors
//! come back when the runner starts. At most [`MAX_MONITORS`] run at once.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::FacesModel;
use super::api::{ApiError, Ctx, lane};
use super::collections::{
    body, collection, gallery_error, no_content, not_found, ok, usable, valid_id,
};
use super::monitor::{Config, MonitorSession};
use super::monitor_db::MonitorRow;
use super::seal::Seal;
use super::track::Policy;
use crate::routes::AppState;

/// Enabled monitors a runner runs at once (InsightFace Server's
/// `rtsp_max_streams`).
pub(crate) const MAX_MONITORS: usize = 4;

pub(crate) struct Monitors {
    seal: Seal,
    sessions: Mutex<HashMap<String, Arc<MonitorSession>>>,
    startup_errors: Mutex<HashMap<String, String>>,
    /// lifecycle changes run one at a time (capacity, the row and the
    /// session move together)
    mutation: tokio::sync::Mutex<()>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn scope(id: &str) -> String {
    format!("monitor:{id}")
}

impl Monitors {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        Ok(Self {
            seal: Seal::open(&dir.join("monitor-credentials.key"))?,
            sessions: Mutex::new(HashMap::new()),
            startup_errors: Mutex::new(HashMap::new()),
            mutation: tokio::sync::Mutex::new(()),
        })
    }

    fn session(&self, id: &str) -> Option<Arc<MonitorSession>> {
        lock(&self.sessions).get(id).cloned()
    }

    fn running(&self, excluding: Option<&str>) -> usize {
        lock(&self.sessions)
            .iter()
            .filter(|(id, s)| !s.is_stopped() && Some(id.as_str()) != excluding)
            .count()
    }

    fn config(&self, r: &MonitorRow) -> Result<Config, String> {
        Ok(Config {
            id: r.id.clone(),
            url: self.seal.open_value(&r.url_sealed, &scope(&r.id))?,
            collection_id: r.collection_id.clone(),
            inference_fps: r.inference_fps,
            match_threshold: r.match_threshold,
            policy: Policy {
                confirm_frames: r.confirm_frames as u32,
                absence_timeout: r.absence_timeout,
                cooldown: r.cooldown,
                emit_unknown: r.emit_unknown,
            },
        })
    }

    fn launch(&self, state: &Arc<AppState>, m: &FacesModel, r: &MonitorRow) -> Result<(), String> {
        let cfg = self.config(r)?;
        let s = MonitorSession::start(
            cfg,
            r.preview_enabled,
            r.event_buffer_size as usize,
            Arc::downgrade(state),
            m.worker.exec.clone(),
        );
        let old = lock(&self.sessions).insert(r.id.clone(), s);
        lock(&self.startup_errors).remove(&r.id);
        if let Some(o) = old {
            tokio::spawn(async move { o.stop().await });
        }
        Ok(())
    }

    async fn halt(&self, id: &str) {
        let s = lock(&self.sessions).remove(id);
        if let Some(s) = s {
            s.stop().await;
        }
    }

    /// Bring the enabled monitors back (at startup).
    pub(crate) async fn restore(state: Arc<AppState>) {
        let Some(m) = state.faces.as_ref() else {
            return;
        };
        let _g = m.monitors.mutation.lock().await;
        let rows = match m.gallery.enabled_monitors() {
            Ok(r) => r,
            Err(e) => {
                tracing::error!(error = ?e, "monitors: could not read the stored monitors");
                return;
            }
        };
        for r in rows {
            let started = if m.monitors.running(None) >= MAX_MONITORS {
                Err("The maximum number of enabled Monitors is already running.".to_string())
            } else {
                m.monitors.launch(&state, m, &r)
            };
            match started {
                Ok(()) => tracing::info!(monitor = %r.id, "monitor restored"),
                Err(e) => {
                    tracing::error!(monitor = %r.id, error = %e, "monitor not restored");
                    lock(&m.monitors.startup_errors).insert(
                        r.id.clone(),
                        "The Monitor could not be restored at startup.".into(),
                    );
                }
            }
        }
    }

    /// Stop every session (at shutdown).
    pub(crate) async fn close(&self) {
        let all: Vec<_> = lock(&self.sessions).drain().map(|(_, s)| s).collect();
        for s in all {
            s.stop().await;
        }
    }

    fn public(&self, r: &MonitorRow) -> Value {
        let url = self
            .seal
            .open_value(&r.url_sealed, &scope(&r.id))
            .map(|u| crate::rtsp::redacted(&u))
            .unwrap_or_else(|_| "rtsp://unknown/".into());
        let runtime = match self.session(&r.id) {
            Some(s) => s.summary(),
            None => {
                let err = lock(&self.startup_errors).get(&r.id).cloned();
                json!({"status": if err.is_some() { "error" } else { "stopped" }, "connected": false,
                    "stream_epoch": null, "last_frame_at": null, "last_error": err,
                    "preview_active": false, "preview_viewers": 0})
            }
        };
        json!({
            "id": r.id, "name": r.name, "description": r.description, "enabled": r.enabled,
            "source": {"type": "rtsp", "url": url},
            "collection_id": r.collection_id, "inference_fps": r.inference_fps,
            "match_threshold": r.match_threshold, "event_buffer_size": r.event_buffer_size,
            "event_policy": {
                "confirm_frames": r.confirm_frames, "absence_timeout_seconds": r.absence_timeout,
                "cooldown_seconds": r.cooldown, "emit_unknown": r.emit_unknown,
            },
            "preview_enabled": r.preview_enabled, "runtime": runtime,
            "created_at": r.created_at, "updated_at": r.updated_at,
        })
    }
}

fn invalid(msg: impl Into<String>) -> ApiError {
    ApiError::bad(format!("Request validation failed: {}", msg.into()))
}

fn limit_error() -> ApiError {
    ApiError::new(
        StatusCode::TOO_MANY_REQUESTS,
        "monitor_limit_exceeded",
        "The maximum number of enabled Monitors is already running.",
    )
    .with(json!({"max_monitors": MAX_MONITORS}))
}

/// InsightFace's source check: rtsp:// or rtsps://, a host, no fragment, a
/// valid port, 8-2048 characters.
fn source_url(v: &Value) -> Result<String, ApiError> {
    let o = v
        .as_object()
        .ok_or_else(|| invalid("source must be an object"))?;
    for k in o.keys() {
        if k != "type" && k != "url" {
            return Err(invalid(format!(
                "source.{k}: Extra inputs are not permitted"
            )));
        }
    }
    if o.get("type").is_some_and(|t| t != "rtsp") {
        return Err(invalid("source.type must be 'rtsp'"));
    }
    let url = o
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("source.url is required"))?
        .trim()
        .to_owned();
    if !(8..=2048).contains(&url.len()) {
        return Err(invalid("source.url must be 8-2048 characters"));
    }
    if url.contains('#') {
        return Err(invalid("url must not include a fragment"));
    }
    match crate::rtsp::parse_url(&url) {
        Ok(_) => Ok(url),
        Err(e) if e.message.contains("scheme") || e.message.contains("rtsp://") => {
            Err(invalid("url must use the rtsp:// or rtsps:// scheme"))
        }
        Err(e) if e.message.contains("host") => Err(invalid("url must include a host")),
        Err(_) => Err(invalid("url contains an invalid port")),
    }
}

fn num(o: &Map<String, Value>, k: &str, lo: f64, hi: f64) -> Result<Option<f64>, ApiError> {
    match o.get(k) {
        None => Ok(None),
        Some(Value::Null) => Err(invalid(format!("{k} cannot be null"))),
        Some(v) => v
            .as_f64()
            .filter(|x| (lo..=hi).contains(x))
            .map(Some)
            .ok_or_else(|| invalid(format!("{k} must be a number in {lo}..{hi}"))),
    }
}

fn int(o: &Map<String, Value>, k: &str, lo: i64, hi: i64) -> Result<Option<i64>, ApiError> {
    match o.get(k) {
        None => Ok(None),
        Some(Value::Null) => Err(invalid(format!("{k} cannot be null"))),
        Some(v) => v
            .as_i64()
            .filter(|x| (lo..=hi).contains(x))
            .map(Some)
            .ok_or_else(|| invalid(format!("{k} must be an integer in {lo}..{hi}"))),
    }
}

fn flag(o: &Map<String, Value>, k: &str) -> Result<Option<bool>, ApiError> {
    match o.get(k) {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(invalid(format!("{k} must be a boolean"))),
    }
}

fn text(o: &Map<String, Value>, k: &str, lo: usize, hi: usize) -> Result<Option<String>, ApiError> {
    match o.get(k) {
        None => Ok(None),
        Some(Value::String(s)) if (lo..=hi).contains(&s.chars().count()) => Ok(Some(s.clone())),
        Some(_) => Err(invalid(format!(
            "{k} must be a string of {lo}-{hi} characters"
        ))),
    }
}

const FIELDS: &[&str] = &[
    "id",
    "name",
    "description",
    "enabled",
    "source",
    "collection_id",
    "inference_fps",
    "match_threshold",
    "event_buffer_size",
    "event_policy",
    "preview_enabled",
];
const POLICY: &[&str] = &[
    "confirm_frames",
    "absence_timeout_seconds",
    "cooldown_seconds",
    "emit_unknown",
];

fn strict<'a>(
    v: &'a Value,
    allowed: &[&str],
    what: &str,
) -> Result<&'a Map<String, Value>, ApiError> {
    let o = v
        .as_object()
        .ok_or_else(|| invalid(format!("{what} must be an object")))?;
    if let Some(k) = o.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(invalid(format!("{k}: Extra inputs are not permitted")));
    }
    Ok(o)
}

/// Apply a body's fields onto `r` (create: onto the defaults; patch: onto
/// the stored row). Returns the plain URL when the body set one.
fn apply(
    r: &mut MonitorRow,
    o: &Map<String, Value>,
    patch: bool,
) -> Result<Option<String>, ApiError> {
    if let Some(v) = text(o, "name", 1, 200)? {
        r.name = v;
    }
    if let Some(v) = text(o, "description", 0, 2000)? {
        r.description = v;
    }
    if let Some(v) = flag(o, "enabled")? {
        r.enabled = v;
    }
    if let Some(v) = flag(o, "preview_enabled")? {
        r.preview_enabled = v;
    }
    if let Some(v) = num(o, "inference_fps", 0.1, 30.0)? {
        r.inference_fps = v;
    }
    match o.get("match_threshold") {
        None => {}
        Some(Value::Null) => r.match_threshold = None,
        Some(v) => {
            r.match_threshold = Some(
                v.as_f64()
                    .filter(|x| (0.0..=1.0).contains(x))
                    .ok_or_else(|| invalid("match_threshold must be a number in 0..1"))?,
            )
        }
    }
    if let Some(v) = int(o, "event_buffer_size", 10, 10_000)? {
        r.event_buffer_size = v;
    }
    if let Some(cid) = o.get("collection_id") {
        let cid = cid
            .as_str()
            .ok_or_else(|| invalid("collection_id must be a string"))?;
        if !valid_id(cid) {
            return Err(invalid(
                "collection_id must be 1-64 letters, digits, '.', '_' or '-'",
            ));
        }
        r.collection_id = cid.to_owned();
    }
    if let Some(p) = o.get("event_policy") {
        if patch && p.is_null() {
            return Err(invalid("event_policy cannot be null"));
        }
        let p = strict(p, POLICY, "event_policy")?;
        if patch && p.is_empty() {
            return Err(invalid("at least one event policy field must be supplied"));
        }
        if let Some(v) = int(p, "confirm_frames", 1, 100)? {
            r.confirm_frames = v;
        }
        if let Some(v) = num(p, "absence_timeout_seconds", 0.1, 300.0)? {
            r.absence_timeout = v;
        }
        if let Some(v) = num(p, "cooldown_seconds", 0.0, 3600.0)? {
            r.cooldown = v;
        }
        if let Some(v) = flag(p, "emit_unknown")? {
            r.emit_unknown = v;
        }
    }
    match o.get("source") {
        None => Ok(None),
        Some(Value::Null) if patch => Err(invalid("source cannot be null")),
        Some(s) => source_url(s).map(Some),
    }
}

/// `POST /v1/monitors`
pub async fn create(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let b = body(req)?;
        let o = strict(&b, FIELDS, "the body")?;
        let id = o
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !valid_id(&id) {
            return Err(invalid(
                "id must be 1-64 letters, digits, '.', '_' or '-', starting with a letter or digit",
            ));
        }
        for k in ["name", "source", "collection_id"] {
            if !o.contains_key(k) {
                return Err(invalid(format!("{k} is required")));
            }
        }
        let mut row = MonitorRow {
            id: id.clone(),
            name: String::new(),
            description: String::new(),
            enabled: true,
            url_sealed: String::new(),
            collection_id: String::new(),
            inference_fps: 2.0,
            match_threshold: None,
            event_buffer_size: 1000,
            confirm_frames: 3,
            absence_timeout: 3.0,
            cooldown: 10.0,
            emit_unknown: true,
            preview_enabled: false,
            created_at: String::new(),
            updated_at: String::new(),
        };
        let url = apply(&mut row, o, false)?.expect("source is required");
        let _g = m.monitors.mutation.lock().await;
        usable(m, &collection(m, &row.collection_id)?)?;
        if m.gallery.monitor(&id).map_err(gallery_error)?.is_some() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "monitor_exists",
                "The Monitor already exists.",
            ));
        }
        if row.enabled && m.monitors.running(None) >= MAX_MONITORS {
            return Err(limit_error());
        }
        row.url_sealed =
            m.monitors.seal.seal(&url, &scope(&id)).map_err(|e| {
                ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e)
            })?;
        let row = m.gallery.create_monitor(&row).map_err(gallery_error)?;
        if row.enabled
            && let Err(e) = m.monitors.launch(&state, m, &row)
        {
            let _ = m.gallery.delete_monitor(&id);
            return Err(ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                e,
            ));
        }
        Ok(json!({"monitor": m.monitors.public(&row)}))
    }
    .await;
    ok(&ctx, StatusCode::CREATED, r)
}

#[derive(Deserialize)]
pub struct Page {
    limit: Option<i64>,
    cursor: Option<String>,
}

fn cursor_out(scope: &str, v: &str) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(format!("v1:{scope}:{v}"))
}

fn cursor_in(scope: &str, c: &str) -> Result<String, ApiError> {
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
    s.strip_prefix(&format!("v1:{scope}:"))
        .map(str::to_owned)
        .ok_or_else(bad)
}

/// `GET /v1/monitors`
pub async fn list(State(state): State<Arc<AppState>>, Query(p): Query<Page>) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let limit = p.limit.unwrap_or(50);
        if !(1..=100).contains(&limit) {
            return Err(invalid("limit must be within 1..100"));
        }
        let after = p
            .cursor
            .as_deref()
            .map(|c| cursor_in("monitors", c))
            .transpose()?;
        let mut rows = m
            .gallery
            .monitors(after.as_deref(), limit as usize + 1)
            .map_err(gallery_error)?;
        let more = rows.len() > limit as usize;
        rows.truncate(limit as usize);
        let next = if more {
            rows.last().map(|r| cursor_out("monitors", &r.id))
        } else {
            None
        };
        Ok(
            json!({"monitors": rows.iter().map(|r| m.monitors.public(r)).collect::<Vec<_>>(), "next_cursor": next}),
        )
    })();
    ok(&ctx, StatusCode::OK, r)
}

fn row(m: &FacesModel, id: &str) -> Result<MonitorRow, ApiError> {
    m.gallery
        .monitor(id)
        .map_err(gallery_error)?
        .ok_or_else(|| not_found("monitor", id))
}

/// `GET /v1/monitors/{id}`
pub async fn get(State(state): State<Arc<AppState>>, UrlPath(id): UrlPath<String>) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        Ok(json!({"monitor": m.monitors.public(&row(m, &id)?)}))
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `PATCH /v1/monitors/{id}`
pub async fn patch(
    State(state): State<Arc<AppState>>,
    UrlPath(id): UrlPath<String>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let b = body(req)?;
        let o = strict(&b, &FIELDS[1..], "the body")?;
        if o.is_empty() {
            return Err(invalid("at least one field must be supplied"));
        }
        let _g = m.monitors.mutation.lock().await;
        let old = row(m, &id)?;
        let mut new = old.clone();
        let url = apply(&mut new, o, true)?;
        if new.collection_id != old.collection_id {
            usable(m, &collection(m, &new.collection_id)?)?;
        }
        if let Some(u) = &url {
            new.url_sealed = m.monitors.seal.seal(u, &scope(&id)).map_err(|e| {
                ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e)
            })?;
        }
        let restart = url.is_some()
            || new.collection_id != old.collection_id
            || new.inference_fps != old.inference_fps
            || new.match_threshold != old.match_threshold
            || new.confirm_frames != old.confirm_frames
            || new.absence_timeout != old.absence_timeout
            || new.cooldown != old.cooldown
            || new.emit_unknown != old.emit_unknown;
        let session = m.monitors.session(&id).filter(|s| !s.is_stopped());
        let start = new.enabled && (session.is_none() || restart);
        if start && m.monitors.running(Some(&id)) >= MAX_MONITORS {
            return Err(limit_error());
        }
        let stored = m.gallery.update_monitor(&new).map_err(gallery_error)?;
        if !stored.enabled {
            m.monitors.halt(&id).await;
        } else if start {
            m.monitors.launch(&state, m, &stored).map_err(|e| {
                ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e)
            })?;
        } else if let Some(s) = session {
            s.apply_live(
                o.contains_key("preview_enabled")
                    .then_some(stored.preview_enabled),
                o.contains_key("event_buffer_size")
                    .then_some(stored.event_buffer_size as usize),
            );
        }
        lock(&m.monitors.startup_errors).remove(&id);
        Ok(json!({"monitor": m.monitors.public(&stored)}))
    }
    .await;
    ok(&ctx, StatusCode::OK, r)
}

/// `DELETE /v1/monitors/{id}`
pub async fn delete(State(state): State<Arc<AppState>>, UrlPath(id): UrlPath<String>) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let m = lane(&state)?;
        let _g = m.monitors.mutation.lock().await;
        row(m, &id)?;
        if !m.gallery.delete_monitor(&id).map_err(gallery_error)? {
            return Err(not_found("monitor", &id));
        }
        lock(&m.monitors.startup_errors).remove(&id);
        m.monitors.halt(&id).await;
        Ok(())
    }
    .await;
    no_content(&ctx, r)
}

/// `GET /v1/monitors/{id}/state`
pub async fn state(State(state): State<Arc<AppState>>, UrlPath(id): UrlPath<String>) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let row = row(m, &id)?;
        if let Some(s) = m.monitors.session(&id) {
            return Ok(json!({"state": s.state()}));
        }
        let err = lock(&m.monitors.startup_errors).get(&id).cloned();
        Ok(json!({"state": {
            "monitor_id": id, "stream_epoch": null,
            "status": if err.is_some() { "error" } else { "stopped" }, "connected": false,
            "source": {"width": null, "height": null, "source_fps": null},
            "inference": {"configured_fps": row.inference_fps, "actual_fps": 0.0, "processing_ms": null,
                "last_frame_at": null, "last_inference_at": null, "frame_sequence": 0, "decoded_frames": 0,
                "processed_frames": 0, "dropped_frames": 0, "capacity_limited": false},
            "threshold": row.match_threshold, "faces": [], "matched_faces": 0, "unknown_faces": 0,
            "liveness_blocked_faces": 0,
            "preview": {"enabled": row.preview_enabled, "active": false, "viewers": 0, "frames": 0},
            "reconnects": 0, "inference_errors": 0, "last_error": err, "started_at": null,
        }}))
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `GET /v1/monitors/{id}/events`
pub async fn events(
    State(state): State<Arc<AppState>>,
    UrlPath(id): UrlPath<String>,
    Query(p): Query<Page>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        row(m, &id)?;
        let limit = p.limit.unwrap_or(100);
        if !(1..=1000).contains(&limit) {
            return Err(invalid("limit must be within 1..1000"));
        }
        let sc = format!("monitor-events:{id}");
        let cursor = match &p.cursor {
            Some(c) => {
                let raw = cursor_in(&sc, c)?;
                let (ep, seq) = raw
                    .rsplit_once(':')
                    .and_then(|(e, s)| Some((e.to_owned(), s.parse::<u64>().ok()?)))
                    .filter(|(e, _)| !e.is_empty())
                    .ok_or_else(|| {
                        ApiError::new(
                            StatusCode::BAD_REQUEST,
                            "invalid_cursor",
                            "The cursor is invalid.",
                        )
                    })?;
                Some((ep, seq))
            }
            None => None,
        };
        let (mut page, epoch, next) = match m.monitors.session(&id) {
            Some(s) => {
                let (page, next) = s.events(cursor, limit as usize);
                (page, s.stream_epoch.clone(), next)
            }
            None => (
                json!({"monitor_id": id, "stream_epoch": null, "events": [], "oldest_sequence": null,
                    "latest_sequence": 0, "has_more": false, "truncated": false,
                    "stream_reset": cursor.is_some()}),
                "stopped".to_owned(),
                0,
            ),
        };
        page["next_cursor"] = json!(cursor_out(&sc, &format!("{epoch}:{next}")));
        Ok(page)
    })();
    ok(&ctx, StatusCode::OK, r)
}

/// `GET /v1/monitors/{id}/preview.mjpeg`
pub async fn preview(State(state): State<Arc<AppState>>, UrlPath(id): UrlPath<String>) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let row = row(m, &id)?;
        if !row.preview_enabled {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "preview_disabled",
                "Web preview is disabled for this Monitor.",
            ));
        }
        match m.monitors.session(&id) {
            Some(s) if !s.is_stopped() && s.connected() => Ok(s),
            _ => Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "stream_unavailable",
                "The Monitor does not currently have an RTSP frame to preview.",
            )),
        }
    })();
    match r {
        Ok(s) => {
            let mut resp = axum::body::Body::from_stream(s.preview_stream()).into_response();
            let h = resp.headers_mut();
            h.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("multipart/x-mixed-replace; boundary=frame"),
            );
            h.insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("no-store, no-cache, must-revalidate"),
            );
            h.insert(header::PRAGMA, HeaderValue::from_static("no-cache"));
            h.insert("x-accel-buffering", HeaderValue::from_static("no"));
            if let Ok(v) = HeaderValue::from_str(&ctx.id) {
                h.insert("x-request-id", v);
            }
            resp
        }
        Err(e) => ctx.error(e),
    }
}
