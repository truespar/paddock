//! Finding the zone in the detector's probability map. The text lines are
//! PaddleOCR's DB post-process: the map binarized at 0.3, each connected
//! region's minimum-area rectangle (rotating calipers over its convex hull),
//! kept when the map's mean inside it reaches 0.6, then grown by the DB
//! unclip (each side by area * 1.5 / perimeter). The zone is two or three of
//! those lines: long and thin, parallel, of one length, stacked at a steady
//! pitch - the shape Doc 9303 gives it whatever the page around it holds.

/// A text line: a rectangle in picture pixels, corners p0 -> p1 along its
/// long side, p3 across from p0 (p0 p1 p2 p3 run round it).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Quad {
    pub p: [[f64; 2]; 4],
    pub score: f32,
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn norm(a: [f64; 2]) -> f64 {
    dot(a, a).sqrt()
}

impl Quad {
    pub(crate) fn len(&self) -> f64 {
        norm(sub(self.p[1], self.p[0]))
    }
    pub(crate) fn thick(&self) -> f64 {
        norm(sub(self.p[3], self.p[0]))
    }
    pub(crate) fn center(&self) -> [f64; 2] {
        [
            (self.p[0][0] + self.p[2][0]) * 0.5,
            (self.p[0][1] + self.p[2][1]) * 0.5,
        ]
    }
    /// The unit vector along the line (p0 -> p1).
    pub(crate) fn axis(&self) -> [f64; 2] {
        let d = sub(self.p[1], self.p[0]);
        let n = norm(d).max(1e-9);
        [d[0] / n, d[1] / n]
    }
    /// The same rectangle read the other way up.
    pub(crate) fn flipped(&self) -> Quad {
        Quad {
            p: [self.p[2], self.p[3], self.p[0], self.p[1]],
            score: self.score,
        }
    }
}

/// The convex hull of `pts` (Andrew's monotone chain), counter-clockwise.
fn hull(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut h: Vec<[f64; 2]> = Vec::with_capacity(2 * pts.len());
    for &p in pts.iter().chain(pts.iter().rev().skip(1)) {
        // the lower chain on the way out, the upper on the way back
        while h.len() >= 2 && cross(h[h.len() - 2], h[h.len() - 1], p) <= 0.0 {
            h.pop();
        }
        h.push(p);
    }
    h.pop();
    h
}

/// The minimum-area rectangle around `pts`: (center, along, across, unit
/// axis) with along >= across.
fn min_rect(pts: Vec<[f64; 2]>) -> Option<([f64; 2], f64, f64, [f64; 2])> {
    let h = hull(pts);
    if h.is_empty() {
        return None;
    }
    if h.len() < 3 {
        // a dot or a segment
        let a = h[0];
        let b = *h.last().unwrap_or(&a);
        let d = sub(b, a);
        let n = norm(d);
        let u = if n > 0.0 {
            [d[0] / n, d[1] / n]
        } else {
            [1.0, 0.0]
        };
        return Some(([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5], n, 0.0, u));
    }
    let mut best: Option<(f64, [f64; 2], f64, f64, [f64; 2])> = None;
    for i in 0..h.len() {
        let e = sub(h[(i + 1) % h.len()], h[i]);
        let n = norm(e);
        if n == 0.0 {
            continue;
        }
        let u = [e[0] / n, e[1] / n];
        let v = [-u[1], u[0]];
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &p in &h {
            let (a, b) = (dot(p, u), dot(p, v));
            (u0, u1, v0, v1) = (u0.min(a), u1.max(a), v0.min(b), v1.max(b));
        }
        let area = (u1 - u0) * (v1 - v0);
        if best.as_ref().is_none_or(|b| area < b.0) {
            let (cu, cv) = ((u0 + u1) * 0.5, (v0 + v1) * 0.5);
            let c = [cu * u[0] + cv * v[0], cu * u[1] + cv * v[1]];
            best = Some((area, c, u1 - u0, v1 - v0, u));
        }
    }
    let (_, c, a, b, u) = best?;
    Some(if a >= b {
        (c, a, b, u)
    } else {
        (c, b, a, [-u[1], u[0]])
    })
}

/// The rectangle's corners, its axis pointed rightwards (downwards when
/// vertical): p0 p1 along the top in the axis' frame.
fn corners(c: [f64; 2], along: f64, across: f64, mut u: [f64; 2]) -> [[f64; 2]; 4] {
    if u[0] < -1e-9 || (u[0].abs() <= 1e-9 && u[1] < 0.0) {
        u = [-u[0], -u[1]];
    }
    let v = [-u[1], u[0]];
    let (a, b) = (along * 0.5, across * 0.5);
    let at = |s: f64, t: f64| [c[0] + u[0] * s + v[0] * t, c[1] + u[1] * s + v[1] * t];
    [at(-a, -b), at(a, -b), at(a, b), at(-a, b)]
}

const BIN: f32 = 0.3;
const BOX: f32 = 0.6;
const UNCLIP: f64 = 1.5;
const MIN_SIDE: f64 = 3.0;

/// The text lines of a probability map `prob` [h][w], in picture pixels
/// (`sx`, `sy`: picture pixels a map pixel).
pub(crate) fn lines(prob: &[f32], w: usize, h: usize, (sx, sy): (f64, f64)) -> Vec<Quad> {
    // 8-connected regions by union-find, one pass over the rows
    let mut parent: Vec<u32> = Vec::new();
    let mut label = vec![u32::MAX; w * h];
    fn find(p: &mut [u32], mut a: u32) -> u32 {
        while p[a as usize] != a {
            p[a as usize] = p[p[a as usize] as usize];
            a = p[a as usize];
        }
        a
    }
    for y in 0..h {
        for x in 0..w {
            if prob[y * w + x] <= BIN {
                continue;
            }
            let mut l = u32::MAX;
            let join = |l: &mut u32, n: u32, parent: &mut Vec<u32>| {
                if n == u32::MAX {
                    return;
                }
                if *l == u32::MAX {
                    *l = find(parent, n);
                } else {
                    let (a, b) = (find(parent, *l), find(parent, n));
                    if a != b {
                        parent[a.max(b) as usize] = a.min(b);
                        *l = a.min(b);
                    }
                }
            };
            if x > 0 {
                join(&mut l, label[y * w + x - 1], &mut parent);
            }
            if y > 0 {
                for dx in [-1i64, 0, 1] {
                    let xx = x as i64 + dx;
                    if xx >= 0 && (xx as usize) < w {
                        join(&mut l, label[(y - 1) * w + xx as usize], &mut parent);
                    }
                }
            }
            if l == u32::MAX {
                l = parent.len() as u32;
                parent.push(l);
            }
            label[y * w + x] = l;
        }
    }
    // each region's row extremes (its hull's points) and pixel count
    let mut root: Vec<u32> = (0..parent.len() as u32).collect();
    for i in 0..parent.len() as u32 {
        root[i as usize] = find(&mut parent, i);
    }
    let mut regions: std::collections::HashMap<u32, Vec<(usize, usize, usize)>> =
        std::collections::HashMap::new();
    for y in 0..h {
        for x in 0..w {
            let l = label[y * w + x];
            if l == u32::MAX {
                continue;
            }
            let r = regions.entry(root[l as usize]).or_default();
            match r.last_mut() {
                Some(e) if e.0 == y => {
                    e.1 = e.1.min(x);
                    e.2 = e.2.max(x);
                }
                _ => r.push((y, x, x)),
            }
        }
    }
    let mut out = Vec::new();
    for rows in regions.into_values() {
        let pts: Vec<[f64; 2]> = rows
            .iter()
            .flat_map(|&(y, a, b)| [[a as f64, y as f64], [b as f64, y as f64]])
            .collect();
        let Some((c, along, across, u)) = min_rect(pts) else {
            continue;
        };
        if across < MIN_SIDE {
            continue;
        }
        // the map's mean inside the rectangle (box_score_fast's region)
        let v = [-u[1], u[0]];
        let (y0, y1) = (
            rows.first().map_or(0, |r| r.0),
            rows.last().map_or(0, |r| r.0),
        );
        let (x0, x1) = rows
            .iter()
            .fold((usize::MAX, 0), |(a, b), r| (a.min(r.1), b.max(r.2)));
        let (mut sum, mut n) = (0f64, 0usize);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d = sub([x as f64, y as f64], c);
                if dot(d, u).abs() <= along * 0.5 + 0.5 && dot(d, v).abs() <= across * 0.5 + 0.5 {
                    sum += prob[y * w + x] as f64;
                    n += 1;
                }
            }
        }
        let score = if n == 0 { 0.0 } else { (sum / n as f64) as f32 };
        if score < BOX {
            continue;
        }
        // the unclip: each side out by area * ratio / perimeter
        let d = along * across * UNCLIP / (2.0 * (along + across));
        let (along, across) = (along + 2.0 * d, across + 2.0 * d);
        if across < MIN_SIDE + 2.0 {
            continue;
        }
        let mut p = corners(c, along, across, u);
        for q in &mut p {
            // map pixel centers to picture pixels
            *q = [(q[0] + 0.5) * sx - 0.5, (q[1] + 0.5) * sy - 0.5];
        }
        out.push(Quad { p, score });
    }
    out.sort_by(|a, b| b.len().total_cmp(&a.len()));
    out
}

/// Two or three lines that can be a zone, top to bottom in their own frame.
#[derive(Clone, Debug)]
pub(crate) struct Zone {
    pub lines: Vec<Quad>,
}

impl Zone {
    /// The zone's corners: its first line's top edge, its last line's
    /// bottom edge.
    pub(crate) fn region(&self) -> [[f64; 2]; 4] {
        let (a, b) = (&self.lines[0], &self.lines[self.lines.len() - 1]);
        [a.p[0], a.p[1], b.p[2], b.p[3]]
    }

    /// The zone read the other way up: the lines in reverse, each flipped.
    pub(crate) fn flipped(&self) -> Zone {
        Zone {
            lines: self.lines.iter().rev().map(Quad::flipped).collect(),
        }
    }
}

/// A line's least length / thickness to be a zone line (TD1's 30
/// characters run about 20 thicknesses).
const MIN_ASPECT: f64 = 8.0;

/// A rectangle's frame: center, unit axis, the across vector.
fn frame(q: &Quad) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let u = q.axis();
    (q.center(), u, [-u[1], u[0]])
}

/// `q`'s extent along `u` from `o`: (start, end).
fn span(q: &Quad, o: [f64; 2], u: [f64; 2]) -> (f64, f64) {
    let a = dot(sub(q.p[0], o), u);
    let b = dot(sub(q.p[1], o), u);
    (a.min(b), a.max(b))
}

/// Pieces of one line joined: parallel rectangles on one row (across
/// offsets within 0.4 thicknesses) with a gap along it under 2.5
/// thicknesses - a line the map broke at glare, a fold or a faint run of
/// fillers.
fn join_pieces(mut lines: Vec<Quad>) -> Vec<Quad> {
    let cos5 = 5f64.to_radians().cos();
    loop {
        let mut merged = None;
        'pairs: for i in 0..lines.len() {
            for j in i + 1..lines.len() {
                let (a, b) = (&lines[i], &lines[j]);
                let (c, u, v) = frame(a);
                if dot(u, b.axis()).abs() < cos5 {
                    continue;
                }
                let t = 0.5 * (a.thick() + b.thick());
                let r = b.thick() / a.thick();
                if !(0.6..=1.0 / 0.6).contains(&r) || dot(sub(b.center(), c), v).abs() > 0.4 * t {
                    continue;
                }
                let (a0, a1) = span(a, c, u);
                let (b0, b1) = span(b, c, u);
                if (b0 - a1).max(a0 - b1) > 2.5 * t {
                    continue;
                }
                // the union along a's axis, across at the longer one's
                let (lo, hi) = (a0.min(b0), a1.max(b1));
                let (keep, other) = if a.len() >= b.len() { (a, b) } else { (b, a) };
                let off = dot(sub(keep.center(), c), v);
                let mid = (lo + hi) * 0.5;
                let cc = [
                    c[0] + u[0] * mid + v[0] * off,
                    c[1] + u[1] * mid + v[1] * off,
                ];
                let q = Quad {
                    p: corners(cc, hi - lo, keep.thick().max(other.thick()), u),
                    score: keep.score.max(other.score),
                };
                merged = Some((i, j, q));
                break 'pairs;
            }
        }
        match merged {
            Some((i, j, q)) => {
                lines.swap_remove(j);
                lines[i] = q;
            }
            None => return lines,
        }
    }
}

/// The zone's lines over one common extent along the first line's axis
/// (the lines of a zone are one length; the map often loses a line's
/// trailing fillers).
fn even(lines: Vec<Quad>) -> Vec<Quad> {
    let (c, u, v) = frame(&lines[0]);
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for q in &lines {
        let (a, b) = span(q, c, u);
        (lo, hi) = (lo.min(a), hi.max(b));
    }
    let mid = (lo + hi) * 0.5;
    lines
        .iter()
        .map(|q| {
            let off = dot(sub(q.center(), c), v);
            let cc = [
                c[0] + u[0] * mid + v[0] * off,
                c[1] + u[1] * mid + v[1] * off,
            ];
            Quad {
                p: corners(cc, hi - lo, q.thick(), u),
                score: q.score,
            }
        })
        .collect()
}

/// `q` cut across into `k` equal lines (a zone the map ran together).
fn split(q: &Quad, k: usize) -> Vec<Quad> {
    let (c, u, v) = frame(q);
    let t = q.thick() / k as f64;
    (0..k)
        .map(|i| {
            let off = (i as f64 + 0.5) * t - q.thick() * 0.5;
            Quad {
                p: corners([c[0] + v[0] * off, c[1] + v[1] * off], q.len(), t, u),
                score: q.score,
            }
        })
        .collect()
}

/// The zones `lines` can form, the likeliest first: pieces of a line joined,
/// then two or three long lines parallel within 5 degrees, lengths within
/// 0.6 - 1.67 of one another, overlapping along the lines and 0.5 - 3.5
/// thicknesses apart across them, at an even pitch when three - each zone's
/// lines evened to one extent. After those, the long lines the map may have
/// run two or three zone lines into, cut across.
pub(crate) fn zones(lines: &[Quad]) -> Vec<Zone> {
    let lines = join_pieces(lines.to_vec());
    let cand: Vec<&Quad> = lines
        .iter()
        .filter(|q| q.thick() > 0.0 && q.len() / q.thick() >= MIN_ASPECT)
        .collect();
    let cos5 = 5f64.to_radians().cos();
    // j follows i (across, in i's frame): the pitch, or None
    let next = |i: &Quad, j: &Quad| -> Option<f64> {
        let (c, u, v) = frame(i);
        if dot(u, j.axis()).abs() < cos5 {
            return None;
        }
        let r = j.len() / i.len();
        if !(0.6..=1.0 / 0.6).contains(&r) {
            return None;
        }
        let t = 0.5 * (i.thick() + j.thick());
        let across = dot(sub(j.center(), c), v);
        // the two overlap along the line by most of the shorter one
        let (a0, a1) = span(i, c, u);
        let (b0, b1) = span(j, c, u);
        let overlap = a1.min(b1) - a0.max(b0);
        (overlap >= 0.6 * i.len().min(j.len()) && across >= 0.5 * t && across <= 3.5 * t)
            .then_some(across)
    };
    let mut out: Vec<(f64, Zone)> = Vec::new();
    for (a, i) in cand.iter().enumerate() {
        for (b, j) in cand.iter().enumerate() {
            if a == b {
                continue;
            }
            let Some(p1) = next(i, j) else { continue };
            let len = i.len() + j.len();
            let mut three = None;
            for (c, k) in cand.iter().enumerate() {
                if c == a || c == b {
                    continue;
                }
                if let Some(p2) = next(j, k)
                    && (p2 - p1).abs() <= 0.3 * p1
                {
                    three = Some(*k);
                }
            }
            let (score, set) = match three {
                Some(k) => (len + k.len(), vec![(*i).clone(), (*j).clone(), k.clone()]),
                None => (len, vec![(*i).clone(), (*j).clone()]),
            };
            out.push((score, Zone { lines: set }));
        }
    }
    // longer zones first; a pair inside a found triple goes
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<Zone> = Vec::new();
    for (_, z) in out {
        let inside = kept
            .iter()
            .any(|k| k.lines.len() == 3 && z.lines.iter().all(|l| k.lines.iter().any(|m| m == l)));
        if !inside {
            kept.push(z);
        }
    }
    let mut zones: Vec<Zone> = kept
        .into_iter()
        .map(|z| Zone {
            lines: even(z.lines),
        })
        .collect();
    // a zone run together: a long line too thick for one (aspect 5 - 16)
    let mut thick: Vec<&Quad> = cand
        .iter()
        .copied()
        .chain(lines.iter().filter(|q| {
            let a = q.len() / q.thick().max(1e-9);
            (5.0..MIN_ASPECT).contains(&a)
        }))
        .filter(|q| q.len() / q.thick() <= 16.0)
        .collect();
    thick.sort_by(|a, b| b.len().total_cmp(&a.len()));
    for q in thick {
        for k in [2, 3] {
            zones.push(Zone { lines: split(q, k) });
        }
    }
    zones
}

/// The forward affine map (OpenCV's convention) that takes `q` onto a
/// `w` x `h` rectangle: p0 to its top-left, p1 top-right, p3 bottom-left.
pub(crate) fn affine(q: &Quad, w: f64, h: f64) -> [f64; 6] {
    // dst = A src + t; A's columns from the quad's edges
    let (p0, p1, p3) = (q.p[0], q.p[1], q.p[3]);
    let e1 = sub(p1, p0);
    let e2 = sub(p3, p0);
    // [e1 e2]^-1 scaled: src = p0 + e1 * (x / w) + e2 * (y / h)
    let det = e1[0] * e2[1] - e1[1] * e2[0];
    let inv = [e2[1] / det, -e2[0] / det, -e1[1] / det, e1[0] / det];
    let a = [inv[0] * w, inv[1] * w, inv[2] * h, inv[3] * h];
    let t = [
        -(a[0] * p0[0] + a[1] * p0[1]),
        -(a[2] * p0[0] + a[3] * p0[1]),
    ];
    [a[0], a[1], t[0], a[2], a[3], t[1]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a map with filled rectangles (x0, y0, x1, y1) at 0.9
    fn map(w: usize, h: usize, rects: &[(usize, usize, usize, usize)]) -> Vec<f32> {
        let mut m = vec![0f32; w * h];
        for &(x0, y0, x1, y1) in rects {
            for y in y0..y1 {
                for x in x0..x1 {
                    m[y * w + x] = 0.9;
                }
            }
        }
        m
    }

    #[test]
    fn a_rectangle_comes_back_grown() {
        let m = map(200, 100, &[(20, 40, 180, 50)]);
        let l = lines(&m, 200, 100, (1.0, 1.0));
        assert_eq!(l.len(), 1);
        let q = &l[0];
        // 159 x 9 between pixel centers, each side out by d
        let d = 159.0 * 9.0 * 1.5 / (2.0 * 168.0);
        assert!((q.len() - (159.0 + 2.0 * d)).abs() < 1e-6, "{}", q.len());
        assert!((q.thick() - (9.0 + 2.0 * d)).abs() < 1e-6);
        assert!(q.p[0][0] < q.p[1][0] && q.p[0][1] < q.p[3][1]);
    }

    #[test]
    fn two_stacked_lines_are_a_zone() {
        let m = map(
            400,
            200,
            &[(40, 100, 360, 110), (40, 125, 360, 135), (60, 20, 150, 30)],
        );
        let l = lines(&m, 400, 200, (2.0, 2.0));
        assert_eq!(l.len(), 3);
        let z = zones(&l);
        assert!(!z.is_empty());
        assert_eq!(z[0].lines.len(), 2);
        assert!(z[0].lines[0].center()[1] < z[0].lines[1].center()[1]);
        let f = z[0].flipped();
        assert!(f.lines[0].center()[1] > f.lines[1].center()[1]);
    }

    #[test]
    fn three_lines_at_one_pitch() {
        let m = map(
            400,
            200,
            &[(50, 60, 330, 70), (50, 85, 330, 95), (50, 110, 330, 120)],
        );
        let l = lines(&m, 400, 200, (1.0, 1.0));
        let z = zones(&l);
        assert_eq!(z[0].lines.len(), 3);
        // pairs inside the triple are dropped (what follows are cuts of
        // single lines)
        let t = l[0].thick();
        assert!(
            z[1..]
                .iter()
                .all(|z| z.lines.iter().all(|q| q.thick() < 0.6 * t))
        );
    }

    #[test]
    fn a_tilted_line_keeps_its_angle() {
        let (w, h) = (300, 300);
        let mut m = vec![0f32; w * h];
        let a = 30f64.to_radians();
        for y in 0..h {
            for x in 0..w {
                let d = [x as f64 - 150.0, y as f64 - 150.0];
                let (s, t) = (
                    d[0] * a.cos() + d[1] * a.sin(),
                    -d[0] * a.sin() + d[1] * a.cos(),
                );
                if s.abs() <= 100.0 && t.abs() <= 6.0 {
                    m[y * w + x] = 0.95;
                }
            }
        }
        let l = lines(&m, w, h, (1.0, 1.0));
        assert_eq!(l.len(), 1);
        let u = l[0].axis();
        assert!((u[1].atan2(u[0]) - a).abs() < 0.02, "{:?}", u);
    }

    #[test]
    fn a_broken_line_is_joined_and_a_short_one_evened() {
        // line 1 in two pieces with a gap, line 2 shorter at its end
        let m = map(
            400,
            200,
            &[
                (40, 100, 200, 110),
                (215, 100, 360, 110),
                (40, 125, 300, 135),
            ],
        );
        let l = lines(&m, 400, 200, (1.0, 1.0));
        assert_eq!(l.len(), 3);
        let z = zones(&l);
        assert_eq!(z[0].lines.len(), 2);
        let (a, b) = (&z[0].lines[0], &z[0].lines[1]);
        assert!((a.len() - b.len()).abs() < 1e-6);
        assert!(a.len() > 320.0, "{}", a.len());
    }

    #[test]
    fn a_run_together_zone_is_offered_cut() {
        let m = map(400, 200, &[(40, 100, 360, 128)]);
        let l = lines(&m, 400, 200, (1.0, 1.0));
        let z = zones(&l);
        assert!(z.iter().any(|z| z.lines.len() == 2));
        assert!(z.iter().any(|z| z.lines.len() == 3));
    }

    #[test]
    fn the_affine_takes_corners_to_corners() {
        let q = Quad {
            p: [[10.0, 20.0], [110.0, 30.0], [109.0, 40.0], [9.0, 30.0]],
            score: 1.0,
        };
        let m = affine(&q, 480.0, 48.0);
        let ap = |p: [f64; 2]| {
            [
                m[0] * p[0] + m[1] * p[1] + m[2],
                m[3] * p[0] + m[4] * p[1] + m[5],
            ]
        };
        let close =
            |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9;
        assert!(close(ap(q.p[0]), [0.0, 0.0]));
        assert!(close(ap(q.p[1]), [480.0, 0.0]));
        assert!(close(ap(q.p[3]), [0.0, 48.0]));
    }
}
