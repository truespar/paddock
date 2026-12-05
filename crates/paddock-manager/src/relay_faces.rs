//! The Studio's Faces page reaches its runner through these relays, as every
//! Studio page does: the browser never opens a runner port, so runner keys
//! stay server-side and there is no cross-origin question. This is the
//! manager acting as its own API client for its UI, not a general proxy.
//!
//! The faces lane serves InsightFace Server's `/v1` surface, which is wide
//! (pictures, galleries, monitors, add-ons) and uses every method, so it gets
//! one relay over an allowlist of its top-level paths rather than a route per
//! endpoint: the caller's method, query and content type go through (detect
//! and enrollment are multipart), the answer streams back (a monitor's MJPEG
//! preview included). The camera socket has its own relay.

use std::sync::Arc;

use axum::extract::ws::WebSocketUpgrade;
use axum::extract::{Path, RawQuery, State};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::{IntoResponse, Response};

use crate::routes::{AppState, realtime_ws, relay_method};

/// The faces lane's top-level `/v1` paths the Studio may reach.
const PATHS: [&str; 8] = [
    "detect",
    "compare",
    "embeddings",
    "collections",
    "monitors",
    "addons",
    "system",
    "mrz",
];

/// One camera frame's largest picture - the runner's own cap on an image.
const FRAME_BYTES: usize = 10 * 1024 * 1024;

fn not_relayed() -> Response {
    (
        StatusCode::NOT_FOUND,
        axum::Json(serde_json::json!({
            "error": {"code": "not_found", "message": "not a faces endpoint"},
        })),
    )
        .into_response()
}

/// `/api/runners/{port}/faces/{*path}` -> the runner's `/v1/{path}`.
pub(crate) async fn relay_faces(
    State(state): State<Arc<AppState>>,
    Path((port, path)): Path<(u16, String)>,
    RawQuery(q): RawQuery,
    method: Method,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let first = path.split('/').next().unwrap_or("");
    if !PATHS.contains(&first) || path.split('/').any(|s| s == ".." || s.is_empty()) {
        return not_relayed();
    }
    let Ok(method) = reqwest::Method::from_bytes(method.as_str().as_bytes()) else {
        return not_relayed();
    };
    let query = q
        .filter(|s| !s.is_empty())
        .map(|s| format!("?{s}"))
        .unwrap_or_default();
    let ct = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_owned();
    relay_method(state, port, method, &format!("v1/{path}{query}"), &ct, body).await
}

/// `/api/runners/{port}/faces/detect/stream` -> the runner's camera socket:
/// JPEG frames up, faces and events down, passed through unread.
pub(crate) async fn relay_faces_stream(
    State(state): State<Arc<AppState>>,
    Path(port): Path<u16>,
    RawQuery(q): RawQuery,
    ws: WebSocketUpgrade,
) -> Response {
    let key = state.supervisor.runner_key(port).await;
    let query = q
        .filter(|s| !s.is_empty())
        .map(|s| format!("?{s}"))
        .unwrap_or_default();
    let url = format!("ws://127.0.0.1:{port}/v1/detect/stream{query}");
    ws.max_message_size(FRAME_BYTES)
        .max_frame_size(FRAME_BYTES)
        .on_upgrade(move |socket| realtime_ws(socket, url, key))
}
