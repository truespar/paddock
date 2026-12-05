//! Face tracks across a stream's frames, and the events they raise.
//!
//! Association is ByteTrack's two stages (Zhang et al. 2022) with BoT-SORT's
//! appearance fusion (Aharon et al. 2022), the face embedding standing in for
//! the re-id feature:
//!
//!   1. every track (followed or lost) against the frame's strong faces - the
//!      ones at the detection profile's threshold, which carry an embedding.
//!      The cost is the smaller of 1 - IoU (box vs the track's Kalman
//!      prediction) and the halved cosine distance to the track's smoothed
//!      embedding when that is close (cos >= 0.4), so a face that turned away
//!      and came back elsewhere inside the absence timeout keeps its track;
//!      a pair whose embeddings disagree outright (cos < 0.15) never
//!      associates, which is what keeps two people who cross from swapping.
//!   2. tracks still unclaimed that were followed last frame against the weak
//!      detections (under the threshold, down to `WEAK`) by IoU alone. A weak
//!      face only keeps its track alive - it is neither reported nor searched.
//!
//! Both stages solve the assignment exactly (Hungarian), not greedily.
//! Strong faces left over open new tracks.
//!
//! The events are InsightFace Server's monitor events (`person_enter`,
//! `person_exit`, `unknown_enter`, `unknown_exit`) under its event policy:
//! a track is confirmed once one identity is seen `confirm_frames` frames in
//! a row, it exits when unseen for `absence_timeout_seconds`, and an event
//! repeating within `cooldown_seconds` (per type and person, or track when
//! unknown) is dropped. One deliberate difference: a confirmed track changes
//! identity only after the new one has itself been seen `confirm_frames`
//! frames in a row (exit then enter at once), where InsightFace resets the
//! track on the first frame whose top match differs - so one blurred frame
//! under the match threshold no longer turns a known person into an exit and
//! an unknown.

use std::collections::HashMap;

use serde_json::{Value, json};

/// The weakest detection that still extends a track (ByteTrack's low bound).
pub(crate) const WEAK: f32 = 0.1;
/// Stage 1 accepts a pair at cost <= this (IoU >= 0.2, or a close embedding).
const STRONG_GATE: f64 = 0.8;
/// Stage 2 accepts a pair at IoU >= 0.5.
const WEAK_GATE: f64 = 0.5;
/// cosine at or above which the embedding alone can carry an association
const APPEARANCE_MATCH: f32 = 0.4;
/// cosine under which a pair never associates
const APPEARANCE_VETO: f32 = 0.15;
/// the track embedding's moving average (BoT-SORT's 0.9 is for 30 fps video;
/// a monitor samples a couple of frames a second)
const EMB_KEEP: f32 = 0.8;

/// InsightFace Server's monitor event policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Policy {
    pub confirm_frames: u32,
    pub absence_timeout: f64,
    pub cooldown: f64,
    pub emit_unknown: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            confirm_frames: 3,
            absence_timeout: 3.0,
            cooldown: 10.0,
            emit_unknown: true,
        }
    }
}

/// Who a face is, by one frame's search (or a track's settled view).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Identity {
    Unknown,
    /// failed liveness in normal mode: not searched, raises no events
    Blocked,
    Person {
        /// {"id", "name", "external_id"}
        person: Value,
        id: String,
        similarity: f64,
        matched_face_id: String,
    },
}

impl Identity {
    fn same(&self, o: &Identity) -> bool {
        match (self, o) {
            (Identity::Unknown, Identity::Unknown) => true,
            (Identity::Blocked, Identity::Blocked) => true,
            (Identity::Person { id: a, .. }, Identity::Person { id: b, .. }) => a == b,
            _ => false,
        }
    }
    pub(crate) fn status(&self) -> &'static str {
        match self {
            Identity::Unknown => "unknown",
            Identity::Blocked => "liveness_blocked",
            Identity::Person { .. } => "matched",
        }
    }
}

/// One detection of a frame.
pub(crate) struct Seen {
    /// x1, y1, x2, y2 over the frame's width and height
    pub bbox: [f32; 4],
    pub score: f32,
    /// strong faces only: the unit embedding and this frame's search
    pub strong: Option<(Vec<f32>, Identity)>,
    /// what state and events show of the face
    pub face: Value,
}

/// A raised event, before the session numbers it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Raised {
    pub kind: &'static str,
    pub track_id: String,
    pub identity: Identity,
    pub face: Value,
}

impl Raised {
    /// The event body InsightFace Server writes for a track event (the
    /// session adds id, sequence, monitor and timestamps).
    pub(crate) fn fields(&self, threshold: f64) -> Value {
        let (person, sim, fid) = match &self.identity {
            Identity::Unknown | Identity::Blocked => (Value::Null, Value::Null, Value::Null),
            Identity::Person {
                person,
                similarity,
                matched_face_id,
                ..
            } => (person.clone(), json!(similarity), json!(matched_face_id)),
        };
        json!({"track_id": self.track_id, "person": person, "similarity": sim,
            "threshold": threshold, "matched_face_id": fid, "face": self.face})
    }
}

/// A strong face's place in the frame's answer.
#[derive(Clone, Debug)]
pub(crate) struct Placed {
    pub track_id: String,
    /// the track's settled identity and whether it is confirmed
    pub identity: Identity,
    pub confirmed: bool,
}

/// The constant-velocity Kalman filter over (centre x, centre y, aspect,
/// height) that ByteTrack and DeepSORT run, noise scaled by the height.
#[derive(Clone, Debug)]
struct Kalman {
    x: [f64; 8],
    p: [[f64; 8]; 8],
}

const W_POS: f64 = 1.0 / 20.0;
const W_VEL: f64 = 1.0 / 160.0;

fn xyah(b: &[f32; 4]) -> [f64; 4] {
    let w = (b[2] - b[0]).max(1e-6) as f64;
    let h = (b[3] - b[1]).max(1e-6) as f64;
    [b[0] as f64 + w / 2.0, b[1] as f64 + h / 2.0, w / h, h]
}

// the filter is 8 x 8 / 4 x 4 matrix algebra: indices read as the math does
#[allow(clippy::needless_range_loop)]
impl Kalman {
    fn new(z: [f64; 4]) -> Self {
        let h = z[3];
        let std = [
            2.0 * W_POS * h,
            2.0 * W_POS * h,
            1e-2,
            2.0 * W_POS * h,
            10.0 * W_VEL * h,
            10.0 * W_VEL * h,
            1e-5,
            10.0 * W_VEL * h,
        ];
        let mut p = [[0.0; 8]; 8];
        for i in 0..8 {
            p[i][i] = std[i] * std[i];
        }
        let mut x = [0.0; 8];
        x[..4].copy_from_slice(&z);
        Self { x, p }
    }

    fn predict(&mut self) {
        let h = self.x[3];
        let q = [
            W_POS * h,
            W_POS * h,
            1e-2,
            W_POS * h,
            W_VEL * h,
            W_VEL * h,
            1e-5,
            W_VEL * h,
        ];
        for i in 0..4 {
            self.x[i] += self.x[i + 4];
        }
        // P = F P F^T with F = [[I, I], [0, I]]: rows then columns
        let mut fp = self.p;
        for i in 0..4 {
            for j in 0..8 {
                fp[i][j] += self.p[i + 4][j];
            }
        }
        let mut n = fp;
        for i in 0..8 {
            for j in 0..4 {
                n[i][j] += fp[i][j + 4];
            }
        }
        for (i, qi) in q.iter().enumerate() {
            n[i][i] += qi * qi;
        }
        self.p = n;
    }

    fn update(&mut self, z: [f64; 4]) {
        let h = self.x[3];
        let r = [W_POS * h, W_POS * h, 1e-1, W_POS * h];
        let mut s = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s[i][j] = self.p[i][j];
            }
            s[i][i] += r[i] * r[i];
        }
        let Some(si) = inv4(&s) else { return };
        // K = P[:, :4] S^-1
        let mut k = [[0.0; 4]; 8];
        for i in 0..8 {
            for j in 0..4 {
                k[i][j] = (0..4).map(|l| self.p[i][l] * si[l][j]).sum();
            }
        }
        let y: Vec<f64> = (0..4).map(|i| z[i] - self.x[i]).collect();
        for (i, ki) in k.iter().enumerate() {
            self.x[i] += (0..4).map(|j| ki[j] * y[j]).sum::<f64>();
        }
        // P -= K H P (H P = the first four rows)
        let old = self.p;
        for i in 0..8 {
            for j in 0..8 {
                self.p[i][j] -= (0..4).map(|l| k[i][l] * old[l][j]).sum::<f64>();
            }
        }
    }

    fn bbox(&self) -> [f32; 4] {
        let (cx, cy, a, h) = (self.x[0], self.x[1], self.x[2], self.x[3].max(1e-6));
        let w = a * h;
        [
            (cx - w / 2.0) as f32,
            (cy - h / 2.0) as f32,
            (cx + w / 2.0) as f32,
            (cy + h / 2.0) as f32,
        ]
    }
}

/// Gauss-Jordan with partial pivoting; S is symmetric positive definite.
fn inv4(m: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut a = *m;
    let mut inv = [[0.0; 4]; 4];
    for (i, r) in inv.iter_mut().enumerate() {
        r[i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        for j in 0..4 {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for i in 0..4 {
            if i != c {
                let f = a[i][c];
                for j in 0..4 {
                    a[i][j] -= f * a[c][j];
                    inv[i][j] -= f * inv[c][j];
                }
            }
        }
    }
    Some(inv)
}

pub(crate) fn iou(a: &[f32; 4], b: &[f32; 4]) -> f64 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) as f64;
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0) as f64;
    let i = iw * ih;
    let u = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) as f64 - i;
    if u > 0.0 { i / u } else { 0.0 }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The minimum-cost assignment of rows to columns (the Hungarian method with
/// potentials, O(n^2 m)); a row gets None when there are fewer columns.
fn assign(cost: &[Vec<f64>]) -> Vec<Option<usize>> {
    let n = cost.len();
    let m = cost.first().map_or(0, Vec::len);
    if n == 0 || m == 0 {
        return vec![None; n];
    }
    if n > m {
        let t: Vec<Vec<f64>> = (0..m)
            .map(|j| (0..n).map(|i| cost[i][j]).collect())
            .collect();
        let cols = assign(&t);
        let mut rows = vec![None; n];
        for (j, i) in cols.into_iter().enumerate() {
            if let Some(i) = i {
                rows[i] = Some(j);
            }
        }
        return rows;
    }
    // 1-based, row 0 / column 0 are the sentinels
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; m + 1]);
    let (mut p, mut way) = (vec![0usize; m + 1], vec![0usize; m + 1]);
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let (mut delta, mut j1) = (f64::INFINITY, 0);
            for j in 1..=m {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut rows = vec![None; n];
    for j in 1..=m {
        if p[j] != 0 {
            rows[p[j] - 1] = Some(j - 1);
        }
    }
    rows
}

/// Pairs (row, column) the gated assignment keeps.
fn matched(cost: &[Vec<f64>], gate: f64) -> Vec<(usize, usize)> {
    // gated pairs cost more than any whole feasible assignment, so the
    // solver uses them only where nothing else is left
    let big = 1e6;
    let c: Vec<Vec<f64>> = cost
        .iter()
        .map(|r| r.iter().map(|&x| if x <= gate { x } else { big }).collect())
        .collect();
    assign(&c)
        .into_iter()
        .enumerate()
        .filter_map(|(i, j)| j.filter(|&j| cost[i][j] <= gate).map(|j| (i, j)))
        .collect()
}

struct Track {
    id: String,
    kf: Kalman,
    emb: Option<Vec<f32>>,
    last_seen: f64,
    /// associated in the last frame
    followed: bool,
    identity: Identity,
    confirmed: bool,
    candidate: Identity,
    streak: u32,
    face: Value,
}

/// A stream's tracks and its event cooldowns.
pub(crate) struct Tracker {
    pub policy: Policy,
    tracks: Vec<Track>,
    last_emitted: HashMap<(&'static str, String), f64>,
    /// tracks kept past this many are dropped oldest-unseen first
    cap: usize,
    next: Box<dyn FnMut() -> String + Send>,
}

impl Tracker {
    pub(crate) fn new(policy: Policy, cap: usize) -> Self {
        Self::with_ids(policy, cap, Box::new(|| uuid::Uuid::new_v4().to_string()))
    }

    fn with_ids(policy: Policy, cap: usize, next: Box<dyn FnMut() -> String + Send>) -> Self {
        Self {
            policy,
            tracks: Vec::new(),
            last_emitted: HashMap::new(),
            cap: cap.max(1),
            next,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.tracks.len()
    }

    /// Fold one frame in. Returns, per entry of `seen`, the strong face's
    /// placement (None for weak detections), and the events raised.
    pub(crate) fn step(&mut self, seen: &[Seen], now: f64) -> (Vec<Option<Placed>>, Vec<Raised>) {
        let mut raised = Vec::new();
        for t in &mut self.tracks {
            t.kf.predict();
        }
        let strong: Vec<usize> = (0..seen.len())
            .filter(|&i| seen[i].strong.is_some())
            .collect();
        let weak: Vec<usize> = (0..seen.len())
            .filter(|&i| seen[i].strong.is_none() && seen[i].score >= WEAK)
            .collect();
        let preds: Vec<[f32; 4]> = self.tracks.iter().map(|t| t.kf.bbox()).collect();
        let mut claimed = vec![false; self.tracks.len()];
        let mut placed: Vec<Option<Placed>> = vec![None; seen.len()];

        // stage 1: every track x strong faces
        let cost: Vec<Vec<f64>> = self
            .tracks
            .iter()
            .zip(&preds)
            .map(|(t, pb)| {
                strong
                    .iter()
                    .map(|&d| {
                        let s = &seen[d];
                        let d_iou = 1.0 - iou(pb, &s.bbox);
                        let cos = match (&t.emb, &s.strong) {
                            (Some(a), Some((b, _))) => Some(cosine(a, b)),
                            _ => None,
                        };
                        match cos {
                            Some(c) if c < APPEARANCE_VETO => f64::INFINITY,
                            Some(c) if c >= APPEARANCE_MATCH => d_iou.min((1.0 - c as f64) / 2.0),
                            _ => d_iou,
                        }
                    })
                    .collect()
            })
            .collect();
        let mut used = vec![false; strong.len()];
        for (ti, k) in matched(&cost, STRONG_GATE) {
            let d = strong[k];
            claimed[ti] = true;
            used[k] = true;
            self.observe(ti, &seen[d], now, &mut raised);
            placed[d] = Some(self.place(ti));
        }

        // stage 2: tracks followed last frame and still unclaimed x weak
        let open: Vec<usize> = (0..self.tracks.len())
            .filter(|&t| !claimed[t] && self.tracks[t].followed)
            .collect();
        let cost: Vec<Vec<f64>> = open
            .iter()
            .map(|&t| {
                weak.iter()
                    .map(|&d| 1.0 - iou(&preds[t], &seen[d].bbox))
                    .collect()
            })
            .collect();
        for (k, w) in matched(&cost, 1.0 - WEAK_GATE) {
            let t = open[k];
            claimed[t] = true;
            let tr = &mut self.tracks[t];
            tr.kf.update(xyah(&seen[weak[w]].bbox));
            tr.last_seen = now;
        }

        for (t, c) in self.tracks.iter_mut().zip(&claimed) {
            t.followed = *c;
        }
        // new tracks for the strong faces left over
        for (k, &d) in strong.iter().enumerate() {
            if used[k] {
                continue;
            }
            let s = &seen[d];
            let (emb, ident) = s.strong.as_ref().expect("strong");
            self.tracks.push(Track {
                id: (self.next)(),
                kf: Kalman::new(xyah(&s.bbox)),
                emb: Some(emb.clone()),
                last_seen: now,
                followed: true,
                identity: ident.clone(),
                confirmed: false,
                candidate: ident.clone(),
                streak: 1,
                face: s.face.clone(),
            });
            let ti = self.tracks.len() - 1;
            self.settle(ti, now, &mut raised);
            placed[d] = Some(self.place(ti));
        }
        self.expire(now, &mut raised);
        (placed, raised)
    }

    /// Retire the tracks unseen for the absence timeout (also between frames,
    /// so a stalled stream still raises its exits).
    pub(crate) fn expire(&mut self, now: f64, raised: &mut Vec<Raised>) {
        let timeout = self.policy.absence_timeout;
        let mut gone = Vec::new();
        self.tracks.retain(|t| {
            let keep = now - t.last_seen < timeout;
            if !keep && t.confirmed {
                gone.push((t.id.clone(), t.identity.clone(), t.face.clone()));
            }
            keep
        });
        for (id, ident, face) in gone {
            self.emit(false, id, ident, face, now, raised);
        }
        if self.tracks.len() > self.cap {
            self.tracks
                .sort_by(|a, b| b.last_seen.total_cmp(&a.last_seen));
            self.tracks.truncate(self.cap);
        }
    }

    /// End the stream: every confirmed track exits now.
    pub(crate) fn finish(&mut self, now: f64) -> Vec<Raised> {
        let mut raised = Vec::new();
        for t in &mut self.tracks {
            t.last_seen = f64::NEG_INFINITY;
        }
        self.expire(now, &mut raised);
        raised
    }

    fn place(&self, ti: usize) -> Placed {
        let t = &self.tracks[ti];
        Placed {
            track_id: t.id.clone(),
            identity: t.identity.clone(),
            confirmed: t.confirmed,
        }
    }

    fn observe(&mut self, ti: usize, s: &Seen, now: f64, raised: &mut Vec<Raised>) {
        let (emb, ident) = s.strong.as_ref().expect("strong");
        let t = &mut self.tracks[ti];
        t.kf.update(xyah(&s.bbox));
        t.last_seen = now;
        t.face = s.face.clone();
        t.emb = Some(match t.emb.take() {
            Some(mut e) => {
                for (a, b) in e.iter_mut().zip(emb) {
                    *a = EMB_KEEP * *a + (1.0 - EMB_KEEP) * b;
                }
                let n = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                e.iter_mut().for_each(|v| *v /= n);
                e
            }
            None => emb.clone(),
        });
        if t.candidate.same(ident) {
            t.streak += 1;
        } else {
            t.streak = 1;
        }
        t.candidate = ident.clone();
        self.settle(ti, now, raised);
    }

    /// Apply the identity rules after an observation.
    fn settle(&mut self, ti: usize, now: f64, raised: &mut Vec<Raised>) {
        let n = self.policy.confirm_frames.max(1);
        let t = &mut self.tracks[ti];
        if !t.confirmed {
            t.identity = t.candidate.clone();
            if t.streak >= n {
                t.confirmed = true;
                let (id, ident, face) = (t.id.clone(), t.identity.clone(), t.face.clone());
                self.emit(true, id, ident, face, now, raised);
            }
        } else if t.identity.same(&t.candidate) {
            // the latest similarity and sample of the same person
            t.identity = t.candidate.clone();
        } else if t.streak >= n {
            let old = std::mem::replace(&mut t.identity, t.candidate.clone());
            let (id, ident, face) = (t.id.clone(), t.identity.clone(), t.face.clone());
            self.emit(false, id.clone(), old, face.clone(), now, raised);
            self.emit(true, id, ident, face, now, raised);
        }
    }

    fn emit(
        &mut self,
        enter: bool,
        track_id: String,
        identity: Identity,
        face: Value,
        now: f64,
        raised: &mut Vec<Raised>,
    ) {
        let kind = match (&identity, enter) {
            (Identity::Person { .. }, true) => "person_enter",
            (Identity::Person { .. }, false) => "person_exit",
            (Identity::Unknown, true) => "unknown_enter",
            (Identity::Unknown, false) => "unknown_exit",
            // a blocked face is neither a person nor an unknown visitor
            (Identity::Blocked, _) => return,
        };
        if matches!(identity, Identity::Unknown) && !self.policy.emit_unknown {
            return;
        }
        let who = match &identity {
            Identity::Person { id, .. } => id.clone(),
            Identity::Unknown | Identity::Blocked => track_id.clone(),
        };
        let key = (kind, who);
        if let Some(&last) = self.last_emitted.get(&key)
            && self.policy.cooldown > 0.0
            && now - last < self.policy.cooldown
        {
            return;
        }
        self.last_emitted.insert(key, now);
        // forget cooldowns long past, so the map stays bounded
        if self.last_emitted.len() > 4096 {
            let cd = self.policy.cooldown;
            self.last_emitted.retain(|_, &mut t| now - t < cd);
        }
        raised.push(Raised {
            kind,
            track_id,
            identity,
            face,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracker(policy: Policy) -> Tracker {
        let mut n = 0;
        Tracker::with_ids(
            policy,
            64,
            Box::new(move || {
                n += 1;
                format!("t{n}")
            }),
        )
    }

    fn unit(seed: usize) -> Vec<f32> {
        // well-separated unit vectors: one-hot plus a little shared mass
        let mut v = vec![0.01f32; 512];
        v[seed] = 1.0;
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }

    fn person(id: &str, sim: f64) -> Identity {
        Identity::Person {
            person: json!({"id": id, "name": id, "external_id": ""}),
            id: id.into(),
            similarity: sim,
            matched_face_id: format!("f-{id}"),
        }
    }

    fn strong(b: [f32; 4], emb: usize, who: Identity) -> Seen {
        Seen {
            bbox: b,
            score: 0.9,
            strong: Some((unit(emb), who)),
            face: json!({"x": b[0]}),
        }
    }

    fn weak(b: [f32; 4]) -> Seen {
        Seen {
            bbox: b,
            score: 0.3,
            strong: None,
            face: Value::Null,
        }
    }

    fn kinds(r: &[Raised]) -> Vec<&'static str> {
        r.iter().map(|e| e.kind).collect()
    }

    #[test]
    fn hungarian_is_optimal_on_rectangles() {
        // greedy would take (1, 1) at 0 and then (0, 2) at 3; the optimum is 2
        let c = vec![vec![4.0, 1.0, 3.0], vec![1.0, 0.0, 5.0]];
        assert_eq!(assign(&c), vec![Some(1), Some(0)]);
        // 3 rows, 2 columns: rows 2 and 1 together cost 1.5, the least
        let t = vec![vec![1.0, 9.0], vec![9.0, 1.0], vec![0.5, 0.6]];
        assert_eq!(assign(&t), vec![None, Some(1), Some(0)]);
    }

    #[test]
    fn a_moving_face_keeps_its_track_and_confirms_once() {
        let mut t = tracker(Policy::default());
        let mut ids = Vec::new();
        let mut events = Vec::new();
        for f in 0..8 {
            // a face drifting right by 60% of its width a frame: IoU with
            // the last box alone would be 0.25, the prediction keeps it high
            let x = 0.1 + 0.03 * f as f32;
            let (p, r) = t.step(
                &[strong([x, 0.2, x + 0.05, 0.28], 1, person("ada", 0.6))],
                f as f64,
            );
            ids.push(p[0].as_ref().expect("placed").track_id.clone());
            events.extend(r);
        }
        assert!(ids.iter().all(|i| i == "t1"), "{ids:?}");
        assert_eq!(kinds(&events), vec!["person_enter"]);
        // absent past the timeout: one exit
        let (_, r) = t.step(&[], 20.0);
        assert_eq!(kinds(&r), vec!["person_exit"]);
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn crossing_faces_do_not_swap() {
        let mut t = tracker(Policy::default());
        let mut first = None;
        for f in 0..10 {
            // two faces walking through each other
            let a = 0.1 + 0.08 * f as f32;
            let b = 0.82 - 0.08 * f as f32;
            let (p, _) = t.step(
                &[
                    strong([a, 0.3, a + 0.1, 0.42], 1, Identity::Unknown),
                    strong([b, 0.3, b + 0.1, 0.42], 2, Identity::Unknown),
                ],
                f as f64 * 0.5,
            );
            let pair = (
                p[0].clone().expect("a").track_id,
                p[1].clone().expect("b").track_id,
            );
            assert_ne!(pair.0, pair.1);
            if let Some(f0) = &first {
                assert_eq!(&pair, f0, "frame {f}");
            } else {
                first = Some(pair);
            }
        }
    }

    #[test]
    fn a_face_back_elsewhere_inside_the_timeout_keeps_its_track() {
        let mut t = tracker(Policy::default());
        for f in 0..3 {
            t.step(
                &[strong([0.1, 0.1, 0.2, 0.22], 3, person("bo", 0.5))],
                f as f64 * 0.5,
            );
        }
        // gone for a second, then back across the frame
        t.step(&[], 1.5);
        let (p, r) = t.step(&[strong([0.7, 0.6, 0.8, 0.72], 3, person("bo", 0.5))], 2.0);
        assert_eq!(p[0].as_ref().expect("placed").track_id, "t1");
        assert!(r.is_empty());
    }

    #[test]
    fn weak_detections_hold_a_track_without_reports() {
        let p = Policy {
            absence_timeout: 1.0,
            ..Policy::default()
        };
        let mut t = tracker(p);
        for f in 0..3 {
            t.step(
                &[strong([0.4, 0.4, 0.5, 0.52], 4, person("cy", 0.7))],
                f as f64 * 0.5,
            );
        }
        // the score dips under the threshold for longer than the timeout
        for f in 3..8 {
            let (placed, r) = t.step(&[weak([0.4, 0.4, 0.5, 0.52])], f as f64 * 0.5);
            assert!(placed[0].is_none() && r.is_empty(), "frame {f}");
        }
        let (p, r) = t.step(&[strong([0.4, 0.4, 0.5, 0.52], 4, person("cy", 0.7))], 4.0);
        assert_eq!(p[0].as_ref().expect("placed").track_id, "t1");
        assert!(r.is_empty());
    }

    #[test]
    fn one_frame_under_the_match_threshold_is_not_an_exit() {
        let mut t = tracker(Policy::default());
        let b = [0.3, 0.3, 0.4, 0.42];
        let mut ev = Vec::new();
        for (f, who) in [
            person("di", 0.6),
            person("di", 0.6),
            person("di", 0.6),
            Identity::Unknown,
            person("di", 0.6),
        ]
        .into_iter()
        .enumerate()
        {
            ev.extend(t.step(&[strong(b, 5, who)], f as f64 * 0.5).1);
        }
        assert_eq!(kinds(&ev), vec!["person_enter"]);
        // a sustained change of identity is: exit and enter together
        let mut ev = Vec::new();
        for f in 5..8 {
            ev.extend(t.step(&[strong(b, 5, person("ed", 0.5))], f as f64 * 0.5).1);
        }
        assert_eq!(kinds(&ev), vec!["person_exit", "person_enter"]);
    }

    #[test]
    fn cooldown_and_emit_unknown() {
        let p = Policy {
            confirm_frames: 1,
            absence_timeout: 0.5,
            cooldown: 10.0,
            emit_unknown: false,
        };
        let mut t = tracker(p);
        let b = [0.1, 0.1, 0.2, 0.22];
        let (_, r) = t.step(&[strong(b, 6, Identity::Unknown)], 0.0);
        assert!(r.is_empty(), "emit_unknown = false");
        t.step(&[], 1.0);
        let (_, r) = t.step(&[strong(b, 7, person("fa", 0.8))], 2.0);
        assert_eq!(kinds(&r), vec!["person_enter"]);
        let (_, r) = t.step(&[], 3.0);
        assert_eq!(kinds(&r), vec!["person_exit"]);
        // back within the cooldown: both events are dropped
        let (_, r) = t.step(&[strong(b, 7, person("fa", 0.8))], 4.0);
        assert!(r.is_empty());
        let (_, r) = t.step(&[], 5.0);
        assert!(r.is_empty());
        let (_, r) = t.step(&[strong(b, 7, person("fa", 0.8))], 13.0);
        assert_eq!(kinds(&r), vec!["person_enter"]);
    }

    #[test]
    fn kalman_follows_constant_velocity() {
        let mut k = Kalman::new(xyah(&[0.0, 0.0, 0.1, 0.1]));
        for f in 1..20 {
            k.predict();
            let x = 0.01 * f as f32;
            k.update(xyah(&[x, 0.0, x + 0.1, 0.1]));
        }
        k.predict();
        let b = k.bbox();
        assert!((b[0] - 0.2).abs() < 2e-3, "{b:?}");
    }
}
