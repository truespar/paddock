//! The variant add-ons: one net of a set the bundle carries, the default or
//! the one settings.json names (`<addon>.model`), applied at start - head
//! pose (`head_pose`, yakhyo's 6-D regressors), gaze (`gaze`, Gaze360 bins),
//! dense landmarks (`landmarks`, PIPNet 98 / 68) and the face mesh (`mesh`,
//! MediaPipe 468 / 478). Their status and enable endpoints behave as
//! quality's.

use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::Response;
use serde::Deserialize;
use serde_json::{Value, json};

use super::api::{ApiError, Ctx, lane};
use super::{FacesModel, Settings};
use crate::routes::AppState;

/// One net of a variant set.
#[derive(Debug, Clone, Deserialize)]
pub struct NetVariant {
    pub id: String,
    pub dir: String,
    pub model_id: String,
    #[serde(default)]
    pub sha256: Option<String>,
}

/// A variant add-on's nets and the one served by default.
#[derive(Debug, Clone, Deserialize)]
pub struct VariantSet {
    pub kind: String,
    pub variants: Vec<NetVariant>,
    pub default: String,
    #[serde(default)]
    pub license: Option<String>,
}

/// The variant add-ons: (settings / endpoint name, manifest kind).
pub(crate) const VARIANT_ADDONS: [(&str, &str); 4] = [
    ("head_pose", "headpose"),
    ("gaze", "gaze"),
    ("landmarks", "pipnet"),
    ("mesh", "facemesh"),
];

impl VariantSet {
    pub(crate) fn check(&self, name: &str, kind: &str) -> Result<(), String> {
        if self.kind != kind || self.variants.is_empty() {
            return Err(format!("faces {name} kind {:?} is not served", self.kind));
        }
        if !self.variants.iter().any(|v| v.id == self.default) {
            return Err(format!(
                "faces {name}: no default variant {:?}",
                self.default
            ));
        }
        Ok(())
    }
}

impl Settings {
    /// The variant of add-on `name` in force: the bundle's default or the
    /// one these settings name, when enabled.
    pub(crate) fn variant(
        &self,
        name: &str,
        set: Option<&VariantSet>,
    ) -> Result<Option<NetVariant>, String> {
        let Some(set) = set else { return Ok(None) };
        if !self.addons.iter().any(|a| a == name) {
            return Ok(None);
        }
        let want = match self.options(name).and_then(|o| o.get("model")) {
            Some(v) => v
                .as_str()
                .ok_or_else(|| format!("faces settings: {name}.model must be a string"))?
                .to_ascii_lowercase(),
            None => set.default.clone(),
        };
        set.variants
            .iter()
            .find(|v| v.id == want)
            .cloned()
            .map(Some)
            .ok_or_else(|| format!("faces settings: no {name} model {want:?} in the bundle"))
    }

    fn options(&self, name: &str) -> Option<&serde_json::Map<String, Value>> {
        match name {
            "head_pose" => self.head_pose.as_ref(),
            "gaze" => self.gaze.as_ref(),
            "landmarks" => self.landmarks.as_ref(),
            "mesh" => self.mesh.as_ref(),
            _ => None,
        }
    }

    fn options_mut(&mut self, name: &str) -> &mut serde_json::Map<String, Value> {
        match name {
            "gaze" => self.gaze.get_or_insert_with(Default::default),
            "landmarks" => self.landmarks.get_or_insert_with(Default::default),
            "mesh" => self.mesh.get_or_insert_with(Default::default),
            _ => self.head_pose.get_or_insert_with(Default::default),
        }
    }
}

impl FacesModel {
    /// The manifest's set and the variant in force for add-on `name`.
    fn variant_addon(&self, name: &str) -> (Option<&VariantSet>, Option<&NetVariant>) {
        match name {
            "head_pose" => (self.manifest.head_pose.as_ref(), self.head_pose.as_ref()),
            "landmarks" => (self.manifest.landmarks.as_ref(), self.landmarks.as_ref()),
            "mesh" => (self.manifest.mesh.as_ref(), self.mesh.as_ref()),
            _ => (self.manifest.gaze.as_ref(), self.gaze.as_ref()),
        }
    }
}

pub(crate) fn status(m: &FacesModel, name: &str) -> Value {
    let (set, active) = m.variant_addon(name);
    let installed = set.is_some();
    let s = Settings::read(&m.settings_path).unwrap_or_default();
    let configured = s.addons.iter().any(|a| a == name);
    let model = s
        .options(name)
        .and_then(|o| o.get("model"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| set.map(|q| q.default.clone()));
    json!({
        "enabled": active.is_some(), "installed": installed,
        "configured_enabled": installed && configured,
        "restart_required": installed && (configured != active.is_some()
            || active.is_some_and(|f| Some(&f.id) != model.as_ref())),
        "can_enable": installed,
        "active_model": active.map(|f| f.model_id.clone()),
        "configured_model": model,
        "models": set.iter().flat_map(|q| q.variants.iter().map(|v| json!({"id": v.id, "model_id": v.model_id}))).collect::<Vec<_>>(),
        "unavailable_code": if installed { Value::Null } else { json!("addon_not_in_bundle") },
        "state": if installed { "ready" } else { "idle" },
        "error": null,
        "config_file": m.settings_path.display().to_string(),
    })
}

fn enable(
    state: &AppState,
    name: &str,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Result<Value, ApiError> {
    let m = lane(state)?;
    let bad = || {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_addon_request",
            format!("Provide {{}} or {{\"model\": <one of the bundle's {name} models>}}."),
        )
    };
    let body = req.map_err(|_| bad())?.0;
    let o = body.as_object().ok_or_else(bad)?;
    let (Some(set), _) = m.variant_addon(name) else {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "addon_not_in_bundle",
            format!("This faces bundle carries no {name} models; serve a bundle that does."),
        ));
    };
    let model = match o.get("model") {
        None if o.is_empty() => None,
        Some(Value::String(s)) if o.len() == 1 && set.variants.iter().any(|v| v.id == *s) => {
            Some(s.clone())
        }
        _ => return Err(bad()),
    };
    let internal =
        |e: String| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e);
    let mut s = Settings::read(&m.settings_path).map_err(internal)?;
    if !s.addons.iter().any(|a| a == name) {
        s.addons.push(name.into());
    }
    if let Some(mm) = model {
        s.options_mut(name).insert("model".into(), json!(mm));
    }
    s.write(&m.settings_path).map_err(internal)?;
    Ok(status(m, name))
}

/// `GET /v1/addons/head_pose` - the head-pose add-on's status.
pub async fn addon_head_pose(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, status(m, "head_pose")),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/head_pose/enable` - `{}` or `{"model": <variant id>}`,
/// saved for the next start.
pub async fn addon_head_pose_enable(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    match enable(&state, "head_pose", req) {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}

/// `GET /v1/addons/gaze` - the gaze add-on's status.
pub async fn addon_gaze(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, status(m, "gaze")),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/gaze/enable` - `{}` or `{"model": <variant id>}`, saved
/// for the next start.
pub async fn addon_gaze_enable(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    match enable(&state, "gaze", req) {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}

/// `GET /v1/addons/landmarks` - the dense-landmark add-on's status.
pub async fn addon_landmarks(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, status(m, "landmarks")),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/landmarks/enable` - `{}` or `{"model": <variant id>}`,
/// saved for the next start.
pub async fn addon_landmarks_enable(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    match enable(&state, "landmarks", req) {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}

/// `GET /v1/addons/mesh` - the face-mesh add-on's status.
pub async fn addon_mesh(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, status(m, "mesh")),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/mesh/enable` - `{}` or `{"model": <variant id>}`, saved
/// for the next start.
pub async fn addon_mesh_enable(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    match enable(&state, "mesh", req) {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}
