//! `POST /v1/mrz` and the `mrz` add-on's switches. The response carries the
//! zone as read (`lines`, each character's `confidence`), where it is
//! (`region`, `rotation`), its check digits, the corrections Doc 9303's own
//! redundancy allowed (`corrected`) and the fields read through them. No
//! line, field or picture reaches a log: errors name what failed, never what
//! was read.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::{Value, json};

use super::read::Reading;
use crate::faces::FacesModel;
use crate::faces::api::{ApiError, Ctx, Form, decode, lane, worker_error};
use crate::routes::AppState;

fn r4(x: f32) -> f64 {
    (x as f64 * 1e4).round() / 1e4
}

/// A reading as the response's fields.
fn reading_json(r: &Reading) -> Value {
    let p = &r.parsed;
    json!({
        "found": true,
        "format": p.format,
        "lines": r.lines,
        "confidence": r.conf.iter().map(|l| l.iter().map(|&c| r4(c)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "region": r.region.iter().map(|q| [q[0].round() as i64, q[1].round() as i64]).collect::<Vec<_>>(),
        "rotation": r.rotation,
        "check_digits": p.checks,
        "valid": p.valid,
        "corrected": p.corrected,
        "fields": p.fields,
    })
}

/// `found: false` with every other field empty (one shape for the caller).
fn not_found() -> Value {
    json!({
        "found": false, "format": null, "lines": [], "confidence": [], "region": null,
        "rotation": null, "check_digits": null, "valid": false, "corrected": [], "fields": null,
    })
}

/// A read as the response's fields: the zone, or `found: false`.
pub(crate) fn read_json(r: Option<&Reading>) -> Value {
    r.map_or_else(not_found, reading_json)
}

/// Why the add-on cannot answer: not in the bundle, or off.
pub(crate) fn off(m: &FacesModel) -> ApiError {
    if m.manifest.mrz.is_none() {
        ApiError::new(
            StatusCode::CONFLICT,
            "addon_not_in_bundle",
            "This faces bundle carries no MRZ models; serve a bundle that does.",
        )
    } else {
        ApiError::new(
            StatusCode::CONFLICT,
            "addon_disabled",
            "The MRZ add-on is off: enable it (POST /v1/addons/mrz/enable) and restart the runner.",
        )
    }
}

/// `POST /v1/mrz` - multipart `image`: the document's MRZ.
pub async fn mrz(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let ctx = Ctx::new();
    match mrz_inner(&state, req).await {
        Ok(mut v) => {
            if let Some(o) = v.as_object_mut() {
                o.insert("processing_ms".into(), json!(ctx.ms()));
            }
            ctx.json(StatusCode::OK, v)
        }
        Err(e) => ctx.error(e),
    }
}

async fn mrz_inner(state: &Arc<AppState>, req: Request) -> Result<Value, ApiError> {
    let m = lane(state)?;
    if !m.mrz {
        return Err(off(m));
    }
    let form = Form::read(req, state).await?;
    let (_, _, bytes) = form
        .file("image")
        .ok_or_else(|| ApiError::bad("Request validation failed: image is required"))?;
    let pic = decode(bytes)?;
    drop(form);
    let read = m.worker.mrz(pic).await.map_err(worker_error)?;
    Ok(read_json(read.as_ref()))
}

pub(crate) fn status(m: &FacesModel) -> Value {
    let installed = m.manifest.mrz.is_some();
    let s = super::super::Settings::read(&m.settings_path).unwrap_or_default();
    let configured = installed && s.addons.iter().any(|a| a == "mrz");
    let z = m.manifest.mrz.as_ref();
    json!({
        "enabled": m.mrz, "installed": installed,
        "configured_enabled": configured,
        "restart_required": installed && configured != m.mrz,
        "can_enable": installed,
        "detector_model": z.map(|z| z.detector.model_id.clone()),
        "recognizer_model": z.map(|z| z.recognizer.model_id.clone()),
        "license": z.and_then(|z| z.license.clone()),
    })
}

/// `GET /v1/addons/mrz`
pub async fn addon_mrz(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, status(m)),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/mrz/enable` - `{}`, saved for the next start like the
/// other add-ons.
pub async fn addon_mrz_enable(
    State(state): State<Arc<AppState>>,
    req: Result<axum::Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let ctx = Ctx::new();
    let r = (|| {
        let m = lane(&state)?;
        let body = req.map_err(|_| ApiError::bad("Provide {}."))?.0;
        if !body.as_object().is_some_and(|o| o.is_empty()) {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_addon_request",
                "Provide {}.",
            ));
        }
        if m.manifest.mrz.is_none() {
            return Err(off(m));
        }
        let internal =
            |e: String| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e);
        let mut s = super::super::Settings::read(&m.settings_path).map_err(internal)?;
        if !s.addons.iter().any(|a| a == "mrz") {
            s.addons.push("mrz".into());
            s.write(&m.settings_path).map_err(internal)?;
        }
        Ok(status(m))
    })();
    match r {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}
