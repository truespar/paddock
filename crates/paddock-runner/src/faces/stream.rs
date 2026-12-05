//! `GET /v1/detect/stream` - a camera over a WebSocket.
//!
//! Binary messages are pictures, one a frame (JPEG, PNG, WebP or BMP - what a
//! browser canvas encodes). Every frame the engine gets to is answered with
//! its faces, each on a track (see `track`), and the events the tracks
//! raise: InsightFace Server's monitor events, numbered per session. Frames
//! arriving while one is in flight replace each other - the newest wins and
//! the answer counts the dropped ones - so a camera faster than the engine
//! never builds up latency. With `collection_id` the faces are searched
//! against that collection (under its detection profile and, unless
//! `threshold` is given, its default threshold); without one they are
//! tracked but unnamed. `{"type": "finish"}` ends the session: confirmed
//! tracks exit, `session.done` follows, the socket closes.
//!
//! With `mrz=true` (the faces bundle's `mrz` add-on) the newest frame's
//! machine readable zone is read too, at most `mrz_fps` times a second
//! (default 4), after its faces: that frame's message carries `mrz`, the
//! zone as `POST /v1/mrz` answers it - so a client can take the picture the
//! moment `mrz.valid` holds. A busy engine skips a frame's read, never its
//! faces. Nothing of the zone is logged.
//!
//! Server messages: `session.created`, `frame`, `events` (exits raised while
//! no frame arrives), `error` (with `fatal`), `session.done`.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message, WebSocket};
use axum::extract::{Query, State, WebSocketUpgrade};
use axum::http::StatusCode;
use axum::response::Response;
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};

use super::api::{ApiError, Ctx, MAX_FACES, MAX_IMAGE_BYTES, decode, lane};
use super::live::{Live, Miss, event_json};
use super::track::Policy;
use super::worker::Frame;
use crate::routes::AppState;

/// Concurrent camera sockets a runner takes.
pub(crate) const MAX_STREAMS: usize = 8;
/// How often tracks are checked for absence while no frame arrives.
const TICK: Duration = Duration::from_millis(250);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    model: Option<String>,
    collection_id: Option<String>,
    threshold: Option<f64>,
    max_faces: Option<usize>,
    confirm_frames: Option<u32>,
    absence_timeout_seconds: Option<f64>,
    cooldown_seconds: Option<f64>,
    emit_unknown: Option<bool>,
    #[serde(default)]
    embeddings: bool,
    /// process at most this many frames a second (newest wins)
    max_fps: Option<f64>,
    /// read the document's MRZ too (the `mrz` add-on)
    #[serde(default)]
    mrz: bool,
    /// at most this many MRZ reads a second
    mrz_fps: Option<f64>,
}

/// MRZ reads a second on a camera socket when not given.
const MRZ_FPS: f64 = 4.0;

fn in_range(v: Option<f64>, lo: f64, hi: f64, name: &str) -> Result<(), ApiError> {
    match v {
        Some(x) if !(lo..=hi).contains(&x) => Err(ApiError::bad(format!(
            "Request validation failed: {name} must be within {lo}..{hi}"
        ))),
        _ => Ok(()),
    }
}

impl Options {
    fn policy(&self) -> Result<Policy, ApiError> {
        in_range(
            self.confirm_frames.map(f64::from),
            1.0,
            100.0,
            "confirm_frames",
        )?;
        in_range(
            self.absence_timeout_seconds,
            0.1,
            300.0,
            "absence_timeout_seconds",
        )?;
        in_range(self.cooldown_seconds, 0.0, 3600.0, "cooldown_seconds")?;
        in_range(self.threshold, 0.0, 1.0, "threshold")?;
        in_range(
            self.max_faces.map(|v| v as f64),
            1.0,
            MAX_FACES as f64,
            "max_faces",
        )?;
        in_range(self.max_fps, 0.1, 120.0, "max_fps")?;
        in_range(self.mrz_fps, 0.2, 30.0, "mrz_fps")?;
        let d = Policy::default();
        Ok(Policy {
            confirm_frames: self.confirm_frames.unwrap_or(d.confirm_frames),
            absence_timeout: self.absence_timeout_seconds.unwrap_or(d.absence_timeout),
            cooldown: self.cooldown_seconds.unwrap_or(d.cooldown),
            emit_unknown: self.emit_unknown.unwrap_or(d.emit_unknown),
        })
    }
}

/// What the reader hands the processing loop.
#[derive(Default)]
struct Inbox {
    /// the newest frame not yet taken: (its number, bytes, arrival)
    frame: Option<(u64, Vec<u8>, Instant)>,
    received: u64,
    dropped: u64,
    finish: bool,
    closed: bool,
    /// a message the protocol refuses
    refused: Option<String>,
}

pub async fn route(
    State(state): State<Arc<AppState>>,
    query: Result<Query<Options>, axum::extract::rejection::QueryRejection>,
    ws: WebSocketUpgrade,
) -> Response {
    let ctx = Ctx::new();
    let r = async {
        let Query(opts) =
            query.map_err(|e| ApiError::bad(format!("Request validation failed: {e}")))?;
        let m = lane(&state)?;
        if opts.model.as_ref().is_some_and(|id| id != &m.id) {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "model_not_found",
                "The requested model is not served by this endpoint.",
            ));
        }
        let policy = opts.policy()?;
        if opts.mrz && !m.mrz {
            return Err(super::mrz::api::off(m));
        }
        let max_faces = opts.max_faces.unwrap_or(MAX_FACES);
        let mut live = Live::new(policy, max_faces);
        live.embeddings = opts.embeddings;
        live.use_liveness(m);
        if let Some(cid) = &opts.collection_id {
            live.bind(m, cid, opts.threshold).await?;
        } else if let Some(t) = opts.threshold {
            live.threshold = t;
        }
        let permit = m.streams.clone().try_acquire_owned().map_err(|_| {
            ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "stream_limit_exceeded",
                "The maximum number of camera streams is already open.",
            )
            .with(json!({"max_streams": MAX_STREAMS}))
        })?;
        Ok((live, permit, opts))
    }
    .await;
    let (live, permit, opts) = match r {
        Ok(v) => v,
        Err(e) => return ctx.error(e),
    };
    // registered before returning, so shutdown never misses the socket
    let guard = state.drain.guard();
    if state.drain.is_draining() {
        return ctx.error(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_draining",
            "This endpoint is draining.",
        ));
    }
    ws.max_message_size(MAX_IMAGE_BYTES)
        .max_frame_size(MAX_IMAGE_BYTES)
        .on_upgrade(move |socket| async move {
            let (_permit, _guard) = (permit, guard);
            let mrz = opts
                .mrz
                .then(|| Duration::from_secs_f64(1.0 / opts.mrz_fps.unwrap_or(MRZ_FPS)));
            run(socket, state, live, (opts.max_fps, mrz), opts.collection_id).await;
        })
}

async fn run(
    socket: WebSocket,
    state: Arc<AppState>,
    mut live: Live,
    (max_fps, mrz_every): (Option<f64>, Option<Duration>),
    collection: Option<String>,
) {
    let Some(m) = state.faces.as_ref() else {
        return;
    };
    let (mut tx, mut rx) = socket.split();
    let inbox = Arc::new(Mutex::new(Inbox::default()));
    let wake = Arc::new(tokio::sync::Notify::new());
    let reader = {
        let (inbox, wake) = (inbox.clone(), wake.clone());
        tokio::spawn(async move {
            while let Some(msg) = rx.next().await {
                let mut b = inbox.lock().unwrap_or_else(|p| p.into_inner());
                match msg {
                    Ok(Message::Binary(bytes)) => {
                        b.received += 1;
                        let n = b.received;
                        if b.frame
                            .replace((n, bytes.to_vec(), Instant::now()))
                            .is_some()
                        {
                            b.dropped += 1;
                        }
                    }
                    Ok(Message::Text(t))
                        if serde_json::from_str::<Value>(&t)
                            .is_ok_and(|v| v["type"] == "finish") =>
                    {
                        b.finish = true;
                    }
                    Ok(Message::Ping(_) | Message::Pong(_)) => continue,
                    Ok(Message::Text(_)) => {
                        b.refused = Some(
                            "Send pictures as binary messages, or {\"type\":\"finish\"}".into(),
                        );
                    }
                    Ok(Message::Close(_)) | Err(_) => b.closed = true,
                }
                let stop = b.finish || b.closed || b.refused.is_some();
                drop(b);
                wake.notify_one();
                if stop {
                    break;
                }
            }
            inbox.lock().unwrap_or_else(|p| p.into_inner()).closed = true;
            wake.notify_one();
        })
    };
    let session = uuid::Uuid::new_v4().to_string();
    let send = |v: Value| Message::Text(v.to_string().into());
    let hello = json!({
        "type": "session.created", "session_id": session, "model": m.id,
        "collection_id": collection, "threshold": live.threshold,
        "detection": {"threshold": live.conf, "nms_threshold": live.nms},
        "event_policy": {
            "confirm_frames": live.tracker.policy.confirm_frames,
            "absence_timeout_seconds": live.tracker.policy.absence_timeout,
            "cooldown_seconds": live.tracker.policy.cooldown,
            "emit_unknown": live.tracker.policy.emit_unknown,
        },
        "max_faces": live.max_faces, "max_message_bytes": MAX_IMAGE_BYTES,
        "image_formats": ["jpeg", "png", "webp", "bmp"],
        "mrz": mrz_every.map(|d| json!({"max_fps": 1.0 / d.as_secs_f64()})),
    });
    if tx.send(send(hello)).await.is_err() {
        reader.abort();
        return;
    }
    let t0 = Instant::now();
    let interval = max_fps.map(|f| Duration::from_secs_f64(1.0 / f));
    let mut next_allowed = t0;
    let mut next_mrz = t0;
    let mut events = 0u64;
    let mut processed = 0u64;
    let number = |events: &mut u64, r: &super::track::Raised, th: f64| {
        *events += 1;
        let mut e = event_json(*events, r, th);
        e["session_id"] = json!(session);
        e
    };
    let mut tick = tokio::time::interval(TICK);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let ended = loop {
        tokio::select! {
            _ = wake.notified() => {}
            _ = tick.tick() => {
                let mut raised = Vec::new();
                live.tracker.expire(t0.elapsed().as_secs_f64(), &mut raised);
                if !raised.is_empty() {
                    let ev: Vec<Value> = raised.iter().map(|r| number(&mut events, r, live.threshold)).collect();
                    if tx.send(send(json!({"type": "events", "events": ev}))).await.is_err() {
                        break false;
                    }
                }
            }
        }
        if interval.is_some() {
            let now = Instant::now();
            if now < next_allowed {
                tokio::time::sleep(next_allowed - now).await;
            }
        }
        let (frame, received, dropped, finish, closed, refused) = {
            let mut b = inbox.lock().unwrap_or_else(|p| p.into_inner());
            (
                b.frame.take(),
                b.received,
                b.dropped,
                b.finish,
                b.closed,
                b.refused.take(),
            )
        };
        if let Some(msg) = refused {
            let _ = tx
                .send(send(json!({"type": "error", "fatal": true,
                    "error": {"code": "invalid_message", "message": msg}})))
                .await;
            break false;
        }
        let Some((seq, bytes, arrived)) = frame else {
            if finish {
                break true;
            }
            if closed {
                break false;
            }
            continue;
        };
        let pic = match tokio::task::spawn_blocking(move || decode(&bytes)).await {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => {
                let msg = json!({"type": "error", "fatal": false, "frame": seq,
                    "error": {"code": e.code, "message": e.message}});
                if tx.send(send(msg)).await.is_err() {
                    break false;
                }
                continue;
            }
            Err(_) => break false,
        };
        let started = Instant::now();
        let now = t0.elapsed().as_secs_f64();
        // the zone's read takes this frame when its turn has come
        let mrz_pic = mrz_every
            .filter(|_| started >= next_mrz)
            .map(|_| pic.clone());
        let answer = match live.step(m, Frame::Host(pic), now).await {
            Ok(a) => a,
            Err(Miss::Busy) => {
                inbox.lock().unwrap_or_else(|p| p.into_inner()).dropped += 1;
                continue;
            }
            Err(Miss::Failed(e)) => {
                let _ = tx
                    .send(send(json!({"type": "error", "fatal": true, "frame": seq,
                        "error": {"code": e.code, "message": e.message}})))
                    .await;
                break false;
            }
        };
        if let Some(i) = interval {
            next_allowed = started + i;
        }
        let faces_ms = started.elapsed();
        let mrz = match (mrz_pic, mrz_every) {
            (Some(p), Some(every)) => {
                next_mrz = started + every;
                let t = Instant::now();
                match m.worker.mrz(p).await {
                    Ok(r) => {
                        let mut v = super::mrz::api::read_json(r.as_ref());
                        v["processing_ms"] = json!((t.elapsed().as_secs_f64() * 1e6).round() / 1e3);
                        Some(v)
                    }
                    // a busy engine skips the read, never the faces
                    Err(super::worker::WorkerError::Busy) => None,
                    Err(e) => {
                        let e = super::api::worker_error(e);
                        let _ = tx
                            .send(send(json!({"type": "error", "fatal": true, "frame": seq,
                                "error": {"code": e.code, "message": e.message}})))
                            .await;
                        break false;
                    }
                }
            }
            _ => None,
        };
        processed += 1;
        let ev: Vec<Value> = answer
            .raised
            .iter()
            .map(|r| number(&mut events, r, live.threshold))
            .collect();
        let ms = |d: Duration| (d.as_secs_f64() * 1e6).round() / 1e3;
        let mut msg = json!({
            "type": "frame", "frame": seq, "received": received, "processed": processed,
            "dropped": dropped, "width": answer.width, "height": answer.height,
            "faces": answer.faces, "matched_faces": answer.matched, "unknown_faces": answer.unknown,
            "events": ev, "processing_ms": ms(faces_ms), "latency_ms": ms(arrived.elapsed()),
        });
        if let Some(z) = mrz {
            msg["mrz"] = z;
        }
        if tx.send(send(msg)).await.is_err() {
            break false;
        }
    };
    reader.abort();
    if ended {
        let raised = live.tracker.finish(t0.elapsed().as_secs_f64());
        let ev: Vec<Value> = raised
            .iter()
            .map(|r| number(&mut events, r, live.threshold))
            .collect();
        let _ = tx
            .send(send(
                json!({"type": "session.done", "processed": processed, "events": ev}),
            ))
            .await;
    }
    let _ = tokio::time::timeout(Duration::from_secs(1), tx.send(Message::Close(None))).await;
}
