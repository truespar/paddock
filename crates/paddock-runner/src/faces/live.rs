//! One live source's recognition, shared by the camera socket and the RTSP
//! monitors: a frame in; out come its faces - each on a track, with this
//! frame's own match and the track's settled identity - and the events the
//! tracks raise.

use std::collections::HashMap;

use axum::http::StatusCode;
use serde_json::{Value, json};

use super::api::{ApiError, face_json};
use super::track::{Identity, Placed, Policy, Raised, Seen, Tracker};
use super::worker::{Frame, WorkerError};
use super::{FacesModel, collections};

/// A frame's answer.
pub(crate) struct Answer {
    pub width: usize,
    pub height: usize,
    /// InsightFace Server's monitor face results plus `track_id` and `track`
    pub faces: Vec<Value>,
    pub raised: Vec<Raised>,
    pub matched: usize,
    pub unknown: usize,
    /// faces normal-mode liveness blocked
    pub blocked: usize,
}

/// Why a frame got no answer.
pub(crate) enum Miss {
    /// the engine's queue was full - skip the frame, it is not an error
    Busy,
    Failed(ApiError),
}

pub(crate) struct Live {
    pub tracker: Tracker,
    /// the collection searched, if any
    pub collection: Option<String>,
    pub threshold: f64,
    pub conf: f32,
    pub nms: f32,
    pub max_faces: usize,
    /// each face's embedding rides in its answer
    pub embeddings: bool,
    /// the liveness policy, when the bundle has the nets: (threshold, a
    /// failed face is blocked)
    pub liveness: Option<(f32, bool)>,
}

impl Live {
    pub(crate) fn new(policy: Policy, max_faces: usize) -> Self {
        let p = super::Profile::default();
        Self {
            tracker: Tracker::new(policy, 2 * max_faces.max(1)),
            collection: None,
            threshold: 0.4,
            conf: p.threshold,
            nms: p.nms_threshold,
            max_faces,
            embeddings: false,
            liveness: None,
        }
    }

    /// Score liveness as the bundle's policy says (InsightFace's monitors:
    /// in normal mode a failed face is `liveness_blocked`).
    pub(crate) fn use_liveness(&mut self, m: &FacesModel) {
        self.liveness = m
            .manifest
            .liveness
            .as_ref()
            .map(|l| (l.threshold as f32, l.blocks()));
    }

    /// Search `cid` under its detection profile and (unless given) its
    /// default threshold; loads its index.
    pub(crate) async fn bind(
        &mut self,
        m: &FacesModel,
        cid: &str,
        threshold: Option<f64>,
    ) -> Result<(), ApiError> {
        let c = collections::collection(m, cid)?;
        collections::usable(m, &c)?;
        let p = collections::collection_profile(m, &c);
        self.conf = p.threshold;
        self.nms = p.nms_threshold;
        self.threshold = threshold.unwrap_or(c.default_threshold);
        self.collection = Some(cid.to_owned());
        collections::ensure_index(m, cid).await
    }

    /// Run one frame at `now` (seconds on the source's clock).
    pub(crate) async fn step(
        &mut self,
        m: &FacesModel,
        frame: Frame,
        now: f64,
    ) -> Result<Answer, Miss> {
        let (w, h) = frame.size();
        let search = self
            .collection
            .as_ref()
            .map(|c| (c.clone(), self.threshold as f32));
        let scene = match m
            .worker
            .scene(
                frame,
                (self.conf, self.nms),
                self.max_faces,
                search,
                self.liveness.map(|l| l.0),
                m.addons(),
            )
            .await
        {
            Ok(s) => s,
            Err(WorkerError::Busy) => return Err(Miss::Busy),
            Err(WorkerError::Gone) => {
                return Err(Miss::Failed(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "model_unavailable",
                    "the face engine has stopped",
                )));
            }
            Err(WorkerError::Engine(e)) => {
                return Err(Miss::Failed(ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "inference_failed",
                    e,
                )));
            }
        };
        if let Some(cid) = &self.collection
            && !scene.searched
        {
            // the index went away (a deleted collection, or one rebuilt):
            // reload it for the next frame, or report the collection gone
            let cid = cid.clone();
            collections::ensure_index(m, &cid)
                .await
                .map_err(Miss::Failed)?;
        }
        let mut idents = self.identities(m, &scene.faces).map_err(Miss::Failed)?;
        if self.liveness.is_some_and(|l| l.1) {
            for ((o, _), id) in scene.faces.iter().zip(idents.iter_mut()) {
                if o.live.is_some_and(|l| !l.is_live) {
                    *id = Identity::Blocked;
                }
            }
        }
        let (fw, fh) = (w as f32, h as f32);
        let norm = |b: &[f32; 4]| [b[0] / fw, b[1] / fh, b[2] / fw, b[3] / fh];
        let mut seen = Vec::with_capacity(scene.faces.len() + scene.weak.len());
        for ((o, _), ident) in scene.faces.iter().zip(&idents) {
            seen.push(Seen {
                bbox: norm(&o.det.bbox),
                score: o.det.score,
                strong: Some((o.embedding.clone().unwrap_or_default(), ident.clone())),
                face: face_json(o, w, h, false),
            });
        }
        for d in &scene.weak {
            seen.push(Seen {
                bbox: norm(&d.bbox),
                score: d.score,
                strong: None,
                face: Value::Null,
            });
        }
        let (placed, raised) = self.tracker.step(&seen, now);
        let mut faces = Vec::with_capacity(scene.faces.len());
        let (mut matched, mut unknown, mut blocked) = (0, 0, 0);
        for (i, ((o, _), ident)) in scene.faces.iter().zip(&idents).enumerate() {
            let face = if self.embeddings {
                face_json(o, w, h, true)
            } else {
                seen[i].face.clone()
            };
            let p = placed[i].as_ref().expect("a strong face is placed");
            match ident {
                Identity::Person { .. } => matched += 1,
                Identity::Unknown => unknown += 1,
                Identity::Blocked => blocked += 1,
            }
            faces.push(entry(face, ident, p));
        }
        Ok(Answer {
            width: w,
            height: h,
            faces,
            raised,
            matched,
            unknown,
            blocked,
        })
    }

    /// Each face's identity from its best hit (people and sample ids read
    /// back from the gallery).
    fn identities(
        &self,
        m: &FacesModel,
        faces: &[(super::worker::Obs, Option<super::worker::Hit>)],
    ) -> Result<Vec<Identity>, ApiError> {
        let Some(cid) = &self.collection else {
            return Ok(vec![Identity::Unknown; faces.len()]);
        };
        let rows: Vec<i64> = faces
            .iter()
            .filter_map(|(_, h)| h.as_ref().map(|h| h.1))
            .collect();
        if rows.is_empty() {
            return Ok(vec![Identity::Unknown; faces.len()]);
        }
        let db = |e| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "database_unavailable",
                format!("{e:?}"),
            )
        };
        let fids: HashMap<i64, String> = rows
            .iter()
            .copied()
            .zip(m.gallery.face_ids(&rows).map_err(db)?)
            .collect();
        let mut people: HashMap<String, Option<Value>> = HashMap::new();
        let mut out = Vec::with_capacity(faces.len());
        for (_, hit) in faces {
            let Some((pid, row, sim)) = hit else {
                out.push(Identity::Unknown);
                continue;
            };
            if !people.contains_key(pid) {
                let p = m.gallery.person(cid, pid).map_err(db)?.map(|p| {
                    json!({"id": p.id, "name": p.name.unwrap_or_default(),
                        "external_id": p.external_id.unwrap_or_default()})
                });
                people.insert(pid.clone(), p);
            }
            // a person deleted since the index was read is no match
            match (&people[pid], fids.get(row)) {
                (Some(person), Some(fid)) => out.push(Identity::Person {
                    person: person.clone(),
                    id: pid.clone(),
                    similarity: ((*sim as f64).clamp(-1.0, 1.0) * 1e6).round() / 1e6,
                    matched_face_id: fid.clone(),
                }),
                _ => out.push(Identity::Unknown),
            }
        }
        Ok(out)
    }
}

fn parts(ident: &Identity) -> (Value, Value, Value) {
    match ident {
        Identity::Unknown | Identity::Blocked => (Value::Null, Value::Null, Value::Null),
        Identity::Person {
            person,
            similarity,
            matched_face_id,
            ..
        } => (person.clone(), json!(similarity), json!(matched_face_id)),
    }
}

/// One face of a frame: this frame's match (InsightFace Server's monitor
/// result), its track, and the track's settled identity.
fn entry(face: Value, ident: &Identity, p: &Placed) -> Value {
    let (person, sim, fid) = parts(ident);
    let (tperson, _, _) = parts(&p.identity);
    json!({
        "status": ident.status(), "face": face, "person": person, "similarity": sim,
        "matched_face_id": fid, "track_id": p.track_id,
        "track": {"status": p.identity.status(), "person": tperson, "confirmed": p.confirmed},
    })
}

/// A raised event as InsightFace Server numbers it: id, sequence, type, the
/// time, and the track's fields (the caller adds where it came from).
pub(crate) fn event_json(sequence: u64, r: &Raised, threshold: f64) -> Value {
    let mut v = json!({
        "id": uuid::Uuid::new_v4().to_string(), "sequence": sequence, "type": r.kind,
        "occurred_at": utc_now(),
    });
    if let (Some(o), Value::Object(f)) = (v.as_object_mut(), r.fields(threshold)) {
        o.extend(f);
    }
    v
}

/// InsightFace Server's timestamps: UTC, milliseconds, `Z`.
pub(crate) fn utc_now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}
