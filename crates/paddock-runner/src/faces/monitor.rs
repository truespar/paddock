//! One RTSP monitor at run time (InsightFace Server's `MonitorSession`):
//!
//! - a reader task: the RTSP client, reconnecting with backoff (1 s doubling
//!   to 30 s), access units out to
//! - a decode thread: NVDEC, every unit decoded (inter frames need their
//!   references), the newest picture kept on the device; JPEGs for the
//!   preview only while someone watches, at the preview rate. A picture a
//!   packet loss tainted - the damaged unit and everything decoded after it
//!   up to the next intact keyframe - is shown in the preview but never
//!   searched: the decoder conceals the hole by smearing old blocks forward,
//!   and a face smeared to where it no longer is would be a false identity
//! - an inference task: at `inference_fps`, never catching up, the newest
//!   picture straight from the decoder's memory through detection,
//!   embedding, the collection's search and the tracker (`live`)
//!
//! plus the state, the numbered event ring and the error / recovery events
//! InsightFace's monitors report.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu::video::{self, VideoDecoder};
use paddock_engine::gpu_model::face::DevPicture;
use serde_json::{Value, json};

use super::api::MAX_FACES;
use super::live::{Live, Miss, event_json, utc_now};
use super::track::{Policy, Raised};
use super::worker::Frame;
use crate::routes::AppState;
use crate::rtsp::{self, Session, Timeouts};

/// What a session runs with (a change to any of it restarts the session).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Config {
    pub id: String,
    pub url: String,
    pub collection_id: String,
    pub inference_fps: f64,
    pub match_threshold: Option<f64>,
    pub policy: Policy,
}

/// InsightFace Server's monitor defaults.
pub(crate) const PREVIEW_FPS: f64 = 5.0;
pub(crate) const JPEG_QUALITY: u8 = 82;
const RECONNECT_MIN: Duration = Duration::from_secs(1);
const RECONNECT_MAX: Duration = Duration::from_secs(30);

enum DecMsg {
    Start(rtsp::Codec),
    /// (Annex-B unit, pts, keyframe, damaged)
    Unit(Vec<u8>, i64, bool, bool),
}

#[derive(Default)]
struct St {
    status: &'static str,
    connected: bool,
    connection_error: Option<String>,
    inference_error: Option<String>,
    latest: Option<DevPicture>,
    latest_seq: u64,
    processed_seq: u64,
    decoded: u64,
    processed: u64,
    dropped: u64,
    preview_frames: u64,
    reconnects: u64,
    inference_errors: u64,
    last_processing_ms: Option<f64>,
    last_frame_at: Option<String>,
    last_inference_at: Option<String>,
    source_fps: Option<f64>,
    width: Option<usize>,
    height: Option<usize>,
    times: VecDeque<Instant>,
    faces: Vec<Value>,
    matched: usize,
    unknown: usize,
    blocked: usize,
    threshold: Option<f64>,
    events: VecDeque<Value>,
    event_seq: u64,
    event_cap: usize,
    active_errors: HashSet<&'static str>,
    codec: Option<&'static str>,
    transport: rtsp::Stats,
    /// decoded pictures a loss tainted (not searched)
    tainted: u64,
    /// when the last untainted picture came
    last_clean: Option<Instant>,
    viewers: usize,
    preview_enabled: bool,
    jpeg: Option<axum::body::Bytes>,
}

pub(crate) struct MonitorSession {
    pub cfg: Config,
    pub stream_epoch: String,
    pub started_at: String,
    st: Mutex<St>,
    frame: tokio::sync::Notify,
    preview: tokio::sync::watch::Sender<u64>,
    stop: tokio::sync::watch::Sender<bool>,
    stopped: AtomicBool,
    encoding: AtomicBool,
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    decoder: Mutex<Option<std::thread::JoinHandle<()>>>,
}

fn st(s: &Mutex<St>) -> std::sync::MutexGuard<'_, St> {
    s.lock().unwrap_or_else(|p| p.into_inner())
}

impl MonitorSession {
    /// Start a session (its tasks run until [`Self::stop`]).
    pub(crate) fn start(
        cfg: Config,
        preview_enabled: bool,
        event_buffer_size: usize,
        state: Weak<AppState>,
        exec: Arc<GpuExecutor>,
    ) -> Arc<Self> {
        let s = Arc::new(Self {
            cfg,
            stream_epoch: uuid::Uuid::new_v4().to_string(),
            started_at: utc_now(),
            st: Mutex::new(St {
                status: "starting",
                event_cap: event_buffer_size,
                preview_enabled,
                ..Default::default()
            }),
            frame: tokio::sync::Notify::new(),
            preview: tokio::sync::watch::channel(0).0,
            stop: tokio::sync::watch::channel(false).0,
            stopped: AtomicBool::new(false),
            encoding: AtomicBool::new(false),
            tasks: Mutex::new(Vec::new()),
            decoder: Mutex::new(None),
        });
        let (tx, rx) = tokio::sync::mpsc::channel::<DecMsg>(64);
        let rt = tokio::runtime::Handle::current();
        let dec = {
            let s = s.clone();
            std::thread::Builder::new()
                .name(format!("monitor-{}", s.cfg.id))
                .spawn(move || s.decode_loop(rx, exec, rt))
                .ok()
        };
        *s.decoder.lock().unwrap_or_else(|p| p.into_inner()) = dec;
        let reader = tokio::spawn(s.clone().read_loop(tx));
        let infer = tokio::spawn(s.clone().infer_loop(state));
        s.tasks
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend([reader, infer]);
        s
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    /// Stop every task and wait for them (the camera gets a TEARDOWN).
    pub(crate) async fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
        let _ = self.stop.send(true);
        self.frame.notify_waiters();
        let tasks: Vec<_> =
            std::mem::take(&mut *self.tasks.lock().unwrap_or_else(|p| p.into_inner()));
        for t in tasks {
            let _ = tokio::time::timeout(Duration::from_secs(3), t).await;
        }
        // the reader's end closed the decoder's channel
        let dec = self
            .decoder
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(d) = dec {
            let _ = tokio::task::spawn_blocking(move || d.join()).await;
        }
        let mut g = st(&self.st);
        g.connected = false;
        g.status = "stopped";
        g.jpeg = None;
        g.latest = None;
        drop(g);
        self.preview.send_modify(|v| *v += 1);
    }

    /// The options that change without a restart.
    pub(crate) fn apply_live(
        &self,
        preview_enabled: Option<bool>,
        event_buffer_size: Option<usize>,
    ) {
        let mut g = st(&self.st);
        if let Some(p) = preview_enabled {
            g.preview_enabled = p;
            if !p {
                g.jpeg = None;
            }
        }
        if let Some(n) = event_buffer_size {
            g.event_cap = n;
            while g.events.len() > n {
                g.events.pop_front();
            }
        }
        drop(g);
        self.preview.send_modify(|v| *v += 1);
    }

    fn push_event(
        &self,
        g: &mut St,
        kind: &'static str,
        track: Option<&Raised>,
        error: Option<Value>,
    ) {
        g.event_seq += 1;
        let mut e = match track {
            Some(r) => event_json(g.event_seq, r, g.threshold.unwrap_or(0.0)),
            None => json!({"id": uuid::Uuid::new_v4().to_string(), "sequence": g.event_seq,
                "type": kind, "occurred_at": utc_now()}),
        };
        e["monitor_id"] = json!(self.cfg.id);
        e["stream_epoch"] = json!(self.stream_epoch);
        if let Some(err) = error {
            e["error"] = err;
        }
        g.events.push_back(e);
        while g.events.len() > g.event_cap.max(1) {
            g.events.pop_front();
        }
    }

    fn mark_error(&self, source: &'static str, code: &str, message: &str) {
        let mut g = st(&self.st);
        if g.active_errors.insert(source) {
            self.push_event(
                &mut g,
                "monitor_error",
                None,
                Some(json!({"code": code, "message": message})),
            );
        }
    }

    fn mark_recovered(&self, source: &'static str) {
        let mut g = st(&self.st);
        if g.active_errors.remove(source) && g.active_errors.is_empty() {
            self.push_event(&mut g, "monitor_recovered", None, None);
        }
    }

    async fn read_loop(self: Arc<Self>, tx: tokio::sync::mpsc::Sender<DecMsg>) {
        let mut stop = self.stop.subscribe();
        let mut delay = RECONNECT_MIN;
        while !*stop.borrow() {
            {
                let mut g = st(&self.st);
                g.status = if g.decoded == 0 {
                    "starting"
                } else {
                    "reconnecting"
                };
                g.connected = false;
            }
            let opened = tokio::select! {
                r = Session::open(&self.cfg.url, Timeouts::default()) => r,
                _ = stop.changed() => break,
            };
            let mut s = match opened {
                Ok(s) => s,
                Err(e) => {
                    self.source_down(&e);
                    tokio::select! {
                        _ = tokio::time::sleep(delay) => {}
                        _ = stop.changed() => break,
                    }
                    delay = (delay * 2).min(RECONNECT_MAX);
                    continue;
                }
            };
            delay = RECONNECT_MIN;
            st(&self.st).codec = Some(match s.described.codec {
                rtsp::Codec::H264 => "h264",
                rtsp::Codec::H265 => "h265",
            });
            if tx.send(DecMsg::Start(s.described.codec)).await.is_err() {
                break;
            }
            let mut ts = rtsp::Unwrap::default();
            let ended = loop {
                tokio::select! {
                    au = s.next() => match au {
                        Ok(au) => {
                            let pts = ts.next(au.timestamp);
                            st(&self.st).transport = s.stats();
                            if tx.send(DecMsg::Unit(au.data, pts, au.keyframe, au.damaged)).await.is_err() {
                                break None;
                            }
                        }
                        Err(e) => break Some(e),
                    },
                    _ = stop.changed() => break None,
                }
            };
            match ended {
                Some(e) => self.source_down(&e),
                None => {
                    s.teardown().await;
                    break;
                }
            }
            tokio::select! {
                _ = tokio::time::sleep(delay) => {}
                _ = stop.changed() => break,
            }
        }
    }

    fn source_down(&self, e: &rtsp::RtspError) {
        tracing::warn!(monitor = %self.cfg.id, source = %rtsp::redacted(&self.cfg.url), error = %e, "monitor source unavailable");
        let message = format!("The RTSP source is unavailable ({e}); reconnecting.");
        {
            let mut g = st(&self.st);
            g.connected = false;
            g.connection_error = Some(message.clone());
            g.status = "reconnecting";
            g.reconnects += 1;
            g.latest = None;
        }
        self.mark_error("source", "rtsp_source_unavailable", &message);
    }

    fn decode_loop(
        self: Arc<Self>,
        mut rx: tokio::sync::mpsc::Receiver<DecMsg>,
        exec: Arc<GpuExecutor>,
        rt: tokio::runtime::Handle,
    ) {
        let mut dec: Option<VideoDecoder> = None;
        let mut next_preview = Instant::now();
        // the units in flight and whether each is tainted (pictures come out
        // in display order, matched back by their pts)
        let mut taint: std::collections::HashMap<i64, bool> = Default::default();
        let mut chain_tainted = false;
        while let Some(msg) = rx.blocking_recv() {
            match msg {
                DecMsg::Start(codec) => {
                    let c = match codec {
                        rtsp::Codec::H264 => video::Codec::H264,
                        rtsp::Codec::H265 => video::Codec::Hevc,
                    };
                    taint.clear();
                    chain_tainted = false;
                    dec = match VideoDecoder::new(exec.clone(), c) {
                        Ok(d) => Some(d),
                        Err(e) => {
                            self.mark_error("decoder", "video_decoder_unavailable", &e.to_string());
                            None
                        }
                    };
                }
                DecMsg::Unit(data, pts, keyframe, damaged) => {
                    let Some(d) = dec.as_mut() else { continue };
                    // an intact keyframe heals the chain; a damaged unit
                    // taints it until the next one
                    if keyframe && !damaged {
                        chain_tainted = false;
                    }
                    chain_tainted |= damaged;
                    taint.insert(pts, chain_tainted);
                    if taint.len() > 256 {
                        let lo = pts - 256 * 90_000;
                        taint.retain(|&p, _| p >= lo);
                    }
                    let frames = match d.decode(&data, pts) {
                        Ok(f) => f,
                        Err(e) => {
                            // a stream the decoder cannot take (10-bit, too
                            // big): nothing more until the next connection
                            self.mark_error("decoder", "video_decode_failed", &e.to_string());
                            dec = None;
                            continue;
                        }
                    };
                    let fps = d.info().and_then(|i| i.fps);
                    for f in frames {
                        let tainted = taint.remove(&f.pts).unwrap_or(false);
                        let now = Instant::now();
                        let want_preview = {
                            let g = st(&self.st);
                            g.preview_enabled && g.viewers > 0 && now >= next_preview
                        };
                        if want_preview && !self.encoding.swap(true, Ordering::AcqRel) {
                            next_preview = now + Duration::from_secs_f64(1.0 / PREVIEW_FPS);
                            match d.download(&f) {
                                Ok(rgb) => {
                                    let (s, w, h) = (self.clone(), f.width, f.height);
                                    rt.spawn_blocking(move || s.encode_preview(rgb, w, h));
                                }
                                Err(_) => self.encoding.store(false, Ordering::Release),
                            }
                        }
                        let mut g = st(&self.st);
                        g.decoded += 1;
                        g.latest_seq += 1;
                        g.width = Some(f.width);
                        g.height = Some(f.height);
                        g.source_fps = fps.map(|v| (v * 1e3).round() / 1e3);
                        g.last_frame_at = Some(utc_now());
                        g.connected = true;
                        g.status = "running";
                        g.connection_error = None;
                        if tainted {
                            g.tainted += 1;
                            drop(g);
                            continue;
                        }
                        g.last_clean = Some(now);
                        g.latest = Some(DevPicture {
                            width: f.width,
                            height: f.height,
                            pitch: f.width * 3,
                            bgr: false,
                            data: f.rgb,
                        });
                        drop(g);
                        self.mark_recovered("source");
                        self.mark_recovered("decoder");
                        self.frame.notify_one();
                    }
                }
            }
        }
    }

    fn encode_preview(&self, rgb: Vec<u8>, w: usize, h: usize) {
        let mut out = Vec::with_capacity(w * h / 4);
        let ok = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY)
            .encode(&rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8)
            .is_ok();
        self.encoding.store(false, Ordering::Release);
        if !ok {
            return;
        }
        let mut g = st(&self.st);
        if !g.preview_enabled || g.viewers == 0 {
            return;
        }
        g.jpeg = Some(axum::body::Bytes::from(out));
        g.preview_frames += 1;
        drop(g);
        self.preview.send_modify(|v| *v += 1);
    }

    async fn infer_loop(self: Arc<Self>, state: Weak<AppState>) {
        let mut stop = self.stop.subscribe();
        let t0 = Instant::now();
        let mut live = Live::new(self.cfg.policy, MAX_FACES);
        let mut bound = false;
        let mut next_allowed = Instant::now();
        let interval = Duration::from_secs_f64(1.0 / self.cfg.inference_fps);
        loop {
            if *stop.borrow() {
                break;
            }
            let fresh = {
                let g = st(&self.st);
                g.latest.is_some() && g.latest_seq != g.processed_seq
            };
            let now = Instant::now();
            if !fresh || now < next_allowed {
                let wait = if fresh {
                    next_allowed - now
                } else {
                    Duration::from_millis(500)
                };
                tokio::select! {
                    _ = self.frame.notified(), if !fresh => {}
                    _ = tokio::time::sleep(wait) => {}
                    _ = stop.changed() => break,
                }
                let mut raised = Vec::new();
                live.tracker.expire(t0.elapsed().as_secs_f64(), &mut raised);
                self.publish_events(&raised);
                continue;
            }
            let Some(app) = state.upgrade() else { break };
            let Some(m) = app.faces.as_ref() else { break };
            if !bound {
                match live
                    .bind(m, &self.cfg.collection_id, self.cfg.match_threshold)
                    .await
                {
                    Ok(()) => {
                        bound = true;
                        live.use_liveness(m);
                        st(&self.st).threshold = Some(live.threshold);
                    }
                    Err(e) => {
                        self.inference_failed(&format!("{}: {}", e.code, e.message));
                        next_allowed = Instant::now() + Duration::from_secs(1);
                        continue;
                    }
                }
            }
            let (pic, seq) = {
                let mut g = st(&self.st);
                (g.latest.take(), g.latest_seq)
            };
            let Some(pic) = pic else { continue };
            let started = Instant::now();
            let r = live
                .step(m, Frame::Device(pic), t0.elapsed().as_secs_f64())
                .await;
            let finished = Instant::now();
            let ms = (finished - started).as_secs_f64() * 1e3;
            {
                let mut g = st(&self.st);
                let prev = g.processed_seq;
                g.processed_seq = seq;
                g.dropped += seq.saturating_sub(prev + 1);
                g.processed += 1;
                g.last_processing_ms = Some(ms);
                g.last_inference_at = Some(utc_now());
                g.times.push_back(started);
                if g.times.len() > 120 {
                    g.times.pop_front();
                }
            }
            match r {
                Ok(a) => {
                    {
                        let mut g = st(&self.st);
                        g.faces = a.faces;
                        g.matched = a.matched;
                        g.unknown = a.unknown;
                        g.blocked = a.blocked;
                        g.inference_error = None;
                    }
                    self.publish_events(&a.raised);
                    if st(&self.st).connected {
                        self.mark_recovered("inference");
                    }
                }
                Err(Miss::Busy) => {}
                Err(Miss::Failed(e)) => {
                    self.inference_failed(&format!("{}: {}", e.code, e.message));
                    if e.code == "collection_not_found" {
                        bound = false;
                    }
                }
            }
            next_allowed = (started + interval).max(finished);
        }
        // the session ends: confirmed tracks are gone with it
        let raised = live.tracker.finish(t0.elapsed().as_secs_f64());
        self.publish_events(&raised);
    }

    fn inference_failed(&self, msg: &str) {
        {
            let mut g = st(&self.st);
            g.inference_errors += 1;
            g.inference_error = Some(msg.to_owned());
        }
        self.mark_error("inference", "monitor_inference_failed", msg);
    }

    fn publish_events(&self, raised: &[Raised]) {
        if raised.is_empty() {
            return;
        }
        let mut g = st(&self.st);
        for r in raised {
            self.push_event(&mut g, r.kind, Some(r), None);
        }
    }

    /// The runtime summary a monitor listing carries.
    pub(crate) fn summary(&self) -> Value {
        let s = self.state();
        json!({
            "status": s["status"], "connected": s["connected"], "stream_epoch": s["stream_epoch"],
            "last_frame_at": s["inference"]["last_frame_at"], "last_error": s["last_error"],
            "preview_active": s["preview"]["active"], "preview_viewers": s["preview"]["viewers"],
        })
    }

    /// `GET /v1/monitors/{id}/state`.
    pub(crate) fn state(&self) -> Value {
        let g = st(&self.st);
        let fps = match (g.times.front(), g.times.back()) {
            (Some(a), Some(b)) if g.times.len() > 1 && b > a => {
                (g.times.len() - 1) as f64 / (*b - *a).as_secs_f64()
            }
            _ => 0.0,
        };
        let mut status = g.status;
        if g.connected && g.inference_error.is_some() {
            status = "degraded";
        }
        // connected, but every recent picture was damaged by packet loss: say
        // so, instead of a quiet monitor that searches nothing
        let starved = g.connected
            && g.tainted > 0
            && g.last_clean
                .is_none_or(|t| t.elapsed() > Duration::from_secs(5));
        let mut last_error = g
            .inference_error
            .clone()
            .or_else(|| g.connection_error.clone());
        if starved {
            status = "degraded";
            last_error.get_or_insert_with(|| {
                format!(
                    "The RTSP stream is losing packets ({} of {} lost); pictures the losses damaged are not searched.",
                    g.transport.lost, g.transport.packets
                )
            });
        }
        let r3 = |x: f64| (x * 1e3).round() / 1e3;
        json!({
            "monitor_id": self.cfg.id,
            "stream_epoch": self.stream_epoch,
            "status": status,
            "connected": g.connected,
            "source": {"width": g.width, "height": g.height, "source_fps": g.source_fps},
            "inference": {
                "configured_fps": self.cfg.inference_fps,
                "actual_fps": r3(fps),
                "processing_ms": g.last_processing_ms.map(r3),
                "last_frame_at": g.last_frame_at,
                "last_inference_at": g.last_inference_at,
                "frame_sequence": g.latest_seq,
                "decoded_frames": g.decoded,
                "processed_frames": g.processed,
                "dropped_frames": g.dropped,
                "capacity_limited": g.last_processing_ms.is_some_and(|ms| ms > 1e3 / self.cfg.inference_fps),
            },
            "threshold": g.threshold.or(self.cfg.match_threshold),
            "faces": g.faces,
            "matched_faces": g.matched,
            "unknown_faces": g.unknown,
            "liveness_blocked_faces": g.blocked,
            "preview": {
                "enabled": g.preview_enabled,
                "active": g.preview_enabled && g.viewers > 0,
                "viewers": g.viewers,
                "frames": g.preview_frames,
            },
            "transport": {
                "protocol": "rtsp/tcp", "codec": g.codec, "packets": g.transport.packets,
                "lost_packets": g.transport.lost, "damaged_units": g.transport.damaged,
                "tainted_frames": g.tainted,
            },
            "reconnects": g.reconnects,
            "inference_errors": g.inference_errors,
            "last_error": last_error,
            "started_at": self.started_at,
        })
    }

    /// The events after `(epoch, sequence)` (InsightFace's `event_page`):
    /// from another epoch (a restarted stream) or none, the newest `limit`.
    pub(crate) fn events(&self, cursor: Option<(String, u64)>, limit: usize) -> (Value, u64) {
        let g = st(&self.st);
        let latest = g.event_seq;
        let oldest = g.events.front().and_then(|e| e["sequence"].as_u64());
        let reset = cursor
            .as_ref()
            .is_some_and(|(ep, _)| *ep != self.stream_epoch);
        let mut truncated = false;
        let selected: Vec<Value> = match &cursor {
            Some((_, after)) if !reset => {
                truncated = oldest.is_some_and(|o| *after + 1 < o);
                g.events
                    .iter()
                    .filter(|e| e["sequence"].as_u64().is_some_and(|s| s > *after))
                    .take(limit)
                    .cloned()
                    .collect()
            }
            _ => {
                let skip = g.events.len().saturating_sub(limit);
                g.events.iter().skip(skip).cloned().collect()
            }
        };
        let next = match (selected.last(), &cursor) {
            (Some(e), _) => e["sequence"].as_u64().unwrap_or(latest),
            (None, Some((ep, after))) if *ep == self.stream_epoch => (*after).min(latest),
            _ => latest,
        };
        let more = g
            .events
            .iter()
            .any(|e| e["sequence"].as_u64().is_some_and(|s| s > next));
        (
            json!({
                "monitor_id": self.cfg.id, "stream_epoch": self.stream_epoch, "events": selected,
                "oldest_sequence": oldest, "latest_sequence": latest, "has_more": more,
                "truncated": truncated, "stream_reset": reset,
            }),
            next,
        )
    }

    pub(crate) fn connected(&self) -> bool {
        st(&self.st).connected
    }

    pub(crate) fn preview_enabled(&self) -> bool {
        st(&self.st).preview_enabled
    }

    /// The Motion JPEG preview (multipart/x-mixed-replace, boundary `frame`).
    pub(crate) fn preview_stream(
        self: Arc<Self>,
    ) -> impl futures::Stream<Item = Result<axum::body::Bytes, std::convert::Infallible>> + Send
    {
        st(&self.st).viewers += 1;
        let guard = Viewer(self.clone());
        let mut rx = self.preview.subscribe();
        async_stream::stream! {
            let _g = guard;
            let mut last: Option<axum::body::Bytes> = None;
            loop {
                if self.is_stopped() || !self.preview_enabled() {
                    break;
                }
                let jpeg = st(&self.st).jpeg.clone();
                if let Some(j) = jpeg && last.as_ref().is_none_or(|l| !std::ptr::eq(l.as_ptr(), j.as_ptr())) {
                    let head = format!("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", j.len());
                    yield Ok(axum::body::Bytes::from(head));
                    yield Ok(j.clone());
                    yield Ok(axum::body::Bytes::from_static(b"\r\n"));
                    last = Some(j);
                }
                if let Ok(Err(_)) = tokio::time::timeout(Duration::from_secs(5), rx.changed()).await {
                    break;
                }
            }
        }
    }
}

/// A preview viewer; counted out when its stream is dropped.
struct Viewer(Arc<MonitorSession>);

impl Drop for Viewer {
    fn drop(&mut self) {
        let mut g = st(&self.0.st);
        g.viewers = g.viewers.saturating_sub(1);
        if g.viewers == 0 {
            g.jpeg = None;
        }
    }
}
