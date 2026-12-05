//! The recognizer choice. A bundle may carry more recognizers than the one
//! its manifest names (`recognizers`: AdaFace IR-101 / IR-50 / IR-18, LVFace
//! T / S / B / L, HyperFace), and settings.json's `recognizer` picks the one
//! served from the next start - one recognizer an endpoint, as InsightFace
//! Server runs one model package a deployment.
//!
//! A collection belongs to the recognizer that made its embeddings (its
//! `embedding_contract_id`): under another one, enrollment and search answer
//! 409 `collection_model_mismatch` rather than compare embeddings from two
//! models. The manifest's own `recognizer` stays the default, and serving it
//! leaves the digest - so every collection's contract - exactly as a bundle
//! without the set has it.

use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::Response;
use serde::Deserialize;
use serde_json::{Value, json};

use super::api::{ApiError, Ctx, lane};
use super::{Component, FacesModel, Manifest, Settings};
use crate::routes::AppState;

/// One recognizer a bundle carries.
#[derive(Debug, Clone, Deserialize)]
pub struct RecognizerVariant {
    pub id: String,
    /// how a person picks it ("LVFace-L (ViT, Glint360K)")
    #[serde(default)]
    pub label: Option<String>,
    /// the model package's id while it serves (`model_id` on collections and
    /// /v1/models); the manifest's id and the variant's when absent
    #[serde(default)]
    pub package_id: Option<String>,
    #[serde(flatten)]
    pub net: Component,
}

/// The recognizers a bundle carries and the default (the manifest's own).
#[derive(Debug, Clone, Deserialize)]
pub struct RecognizerSet {
    pub default: String,
    pub variants: Vec<RecognizerVariant>,
}

impl RecognizerSet {
    /// The default is in the set and is the manifest's own recognizer.
    fn check(&self, own: &Component) -> Result<(), String> {
        let d = self
            .variants
            .iter()
            .find(|v| v.id == self.default)
            .ok_or_else(|| format!("faces recognizers: no default variant {:?}", self.default))?;
        if d.net.dir != own.dir || d.net.model_id != own.model_id {
            return Err(format!(
                "faces recognizers: the default {:?} is not the manifest's recognizer",
                self.default
            ));
        }
        for (i, v) in self.variants.iter().enumerate() {
            if self.variants[..i].iter().any(|w| w.id == v.id) {
                return Err(format!("faces recognizers: {:?} listed twice", v.id));
            }
        }
        Ok(())
    }
}

/// The variant id serving when settings name none.
pub(crate) fn default_id(m: &Manifest) -> String {
    m.recognizers
        .as_ref()
        .map_or_else(|| m.recognizer.model_id.clone(), |s| s.default.clone())
}

/// Put the recognizer settings name in the manifest's place - and in the
/// digest's `core`, with the package id it serves under - and say which it
/// is. The default (or no choice) leaves both untouched.
pub(crate) fn choose(
    manifest: &mut Manifest,
    core: &mut Value,
    want: Option<&str>,
) -> Result<String, String> {
    if let Some(set) = &manifest.recognizers {
        set.check(&manifest.recognizer)?;
    }
    let Some(want) = want else {
        return Ok(default_id(manifest));
    };
    let set = manifest
        .recognizers
        .as_ref()
        .ok_or("faces settings: a recognizer is chosen, but this bundle carries no others")?;
    if want == set.default {
        return Ok(want.to_owned());
    }
    let v = set
        .variants
        .iter()
        .find(|v| v.id == want)
        .ok_or_else(|| format!("faces settings: no recognizer {want:?} in the bundle"))?
        .clone();
    let package = v
        .package_id
        .clone()
        .unwrap_or_else(|| format!("{}-{}", manifest.id, v.id));
    if let Some(o) = core.as_object_mut() {
        o.insert(
            "recognizer".into(),
            serde_json::to_value(&v.net).map_err(|e| e.to_string())?,
        );
        o.insert("id".into(), json!(package));
    }
    manifest.recognizer = v.net;
    manifest.id = package;
    Ok(v.id)
}

pub(crate) fn status(m: &FacesModel) -> Value {
    let set = m.manifest.recognizers.as_ref();
    let s = Settings::read(&m.settings_path).unwrap_or_default();
    let configured = s
        .recognizer
        .clone()
        .unwrap_or_else(|| default_id(&m.manifest));
    json!({
        "installed": set.is_some_and(|s| s.variants.len() > 1),
        "active_model": m.recognizer_id,
        "configured_model": configured,
        "default_model": default_id(&m.manifest),
        "restart_required": configured != m.recognizer_id,
        "model_id": m.manifest.id,
        "embedding_contract_id": m.embedding_contract_id(),
        "models": set.iter().flat_map(|s| s.variants.iter().map(|v| json!({
            "id": v.id, "model_id": v.net.model_id, "label": v.label, "kind": v.net.kind,
            "license": v.net.license, "package_id": v.package_id,
        }))).collect::<Vec<_>>(),
        "config_file": m.settings_path.display().to_string(),
    })
}

/// `GET /v1/addons/recognizer` - the recognizers the bundle carries, the
/// one serving and the one the next start serves.
pub async fn recognizer(State(state): State<Arc<AppState>>) -> Response {
    let ctx = Ctx::new();
    match lane(&state) {
        Ok(m) => ctx.json(StatusCode::OK, status(m)),
        Err(e) => ctx.error(e),
    }
}

/// `POST /v1/addons/recognizer/enable` - `{"model": <variant id>}`, served
/// from the next start. Collections made with another recognizer are
/// refused under it (409 `collection_model_mismatch`) until it is chosen
/// again.
pub async fn recognizer_enable(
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
                "Provide {\"model\": <one of the bundle's recognizers>}.",
            )
        };
        let Some(set) = m.manifest.recognizers.as_ref() else {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "addon_not_in_bundle",
                "This faces bundle carries one recognizer; serve a bundle that carries others.",
            ));
        };
        let body = req.map_err(|_| bad())?.0;
        let model = match body.as_object().map(|o| (o.len(), o.get("model"))) {
            Some((1, Some(Value::String(s)))) if set.variants.iter().any(|v| v.id == *s) => {
                s.clone()
            }
            _ => return Err(bad()),
        };
        let internal =
            |e: String| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", e);
        let mut s = Settings::read(&m.settings_path).map_err(internal)?;
        // the default is no choice at all: the file reads as one without it
        s.recognizer = (model != set.default).then_some(model);
        s.write(&m.settings_path).map_err(internal)?;
        Ok(status(m))
    })();
    match r {
        Ok(v) => ctx.json(StatusCode::ACCEPTED, v),
        Err(e) => ctx.error(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUNDLE: &str = r#"{"format": "paddock-faces/1", "id": "uniface-adaface-ir101",
      "detector": {"kind": "retinaface-mnet-v2", "dir": "det", "model_id": "retinaface_mnet_v2"},
      "recognizer": {"kind": "iresnet", "layers": 100, "dir": "ir101", "model_id": "adaface_ir101"},
      "recognizers": {"default": "ir101", "variants": [
        {"id": "ir101", "label": "AdaFace IR-101", "kind": "iresnet", "layers": 100, "dir": "ir101", "model_id": "adaface_ir101"},
        {"id": "lvface_l", "label": "LVFace-L", "package_id": "uniface-lvface-l", "kind": "vit", "dir": "lvl", "model_id": "lvface_l"},
        {"id": "hyperface", "kind": "iresnet", "layers": 50, "input": "bgr", "dir": "hf", "model_id": "hyperface"}
      ]}}"#;

    fn parts(json: &str) -> (Manifest, Value) {
        let m: Manifest = serde_json::from_str(json).unwrap();
        let mut core: Value = serde_json::from_str(json).unwrap();
        core.as_object_mut().unwrap().remove("recognizers");
        (m, core)
    }

    #[test]
    fn the_default_leaves_the_digest_core_as_a_bundle_without_the_set() {
        let (mut m, mut core) = parts(BUNDLE);
        let before = core.clone();
        assert_eq!(choose(&mut m, &mut core, None).unwrap(), "ir101");
        assert_eq!(core, before);
        assert_eq!(choose(&mut m, &mut core, Some("ir101")).unwrap(), "ir101");
        assert_eq!(core, before);
        assert_eq!(m.id, "uniface-adaface-ir101");
        assert_eq!(m.recognizer.dir, "ir101");
    }

    #[test]
    fn a_chosen_recognizer_serves_under_its_package_and_changes_the_digest_core() {
        let (mut m, mut core) = parts(BUNDLE);
        let before = core.clone();
        assert_eq!(
            choose(&mut m, &mut core, Some("lvface_l")).unwrap(),
            "lvface_l"
        );
        assert_ne!(core, before);
        assert_eq!(m.id, "uniface-lvface-l");
        assert_eq!(m.recognizer.kind, "vit");
        assert_eq!(core["recognizer"]["dir"], "lvl");
        assert_eq!(core["id"], "uniface-lvface-l");
        // no package id: the manifest's and the variant's
        let (mut m, mut core) = parts(BUNDLE);
        choose(&mut m, &mut core, Some("hyperface")).unwrap();
        assert_eq!(m.id, "uniface-adaface-ir101-hyperface");
        assert_eq!(m.recognizer.input.as_deref(), Some("bgr"));
    }

    #[test]
    fn refuses_what_the_bundle_does_not_carry() {
        let (mut m, mut core) = parts(BUNDLE);
        assert!(choose(&mut m, &mut core, Some("nope")).is_err());
        let mut one: Value = serde_json::from_str(BUNDLE).unwrap();
        one.as_object_mut().unwrap().remove("recognizers");
        let one = one.to_string();
        let (mut m, mut core) = parts(&one);
        assert!(m.recognizers.is_none());
        assert_eq!(choose(&mut m, &mut core, None).unwrap(), "adaface_ir101");
        assert!(choose(&mut m, &mut core, Some("lvface_l")).is_err());
    }

    #[test]
    fn the_default_must_be_the_manifests_recognizer() {
        let bad = BUNDLE.replace(r#""default": "ir101""#, r#""default": "lvface_l""#);
        let (mut m, mut core) = parts(&bad);
        assert!(choose(&mut m, &mut core, None).is_err());
    }
}
