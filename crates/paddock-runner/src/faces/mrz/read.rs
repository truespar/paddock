//! One picture's zone, read: PP-OCRv6's detector over the picture (its long
//! side at [`DET_SIDE`]), the text lines and the zones they can form, each
//! candidate zone's lines warped out of the full picture onto the
//! recognizer's 48-pixel rows - both ways up, in one batch - and read
//! against each format the line count allows, the reading whose check
//! digits hold best winning. Runs on the faces worker's thread; nothing here
//! logs (the zone is personal data).

use std::path::Path;
use std::sync::Arc;

use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::face::{
    Class, DevPicture, FacePool, REC_HEIGHT, TextDetector, TextRecognizer,
};

use super::ctc::{self, Grammar};
use super::parse::{self, Format, Parsed};
use super::zone::{self, Quad, Zone};

/// The detector's input: the picture's long side scaled to this (sides
/// rounded to multiples of 32). MRZ lines are the page's largest text.
pub(crate) const DET_SIDE: usize = 1280;
/// The recognizer's class: f16 reads the synthetic set exactly as the
/// F32 class does (every frame's argmax the reference's) at half the time.
const REC_CLASS: Class = Class::F16;
/// The candidate zones read before giving up.
const MAX_ZONES: usize = 3;
/// The recognizer's widest line (PaddleOCR's own cap).
const MAX_W: usize = 3200;

/// The MRZ read's nets: the detector in the f16 class (its map is only
/// thresholded), the recognizer in the F32 class (its probabilities are the
/// confidences the portal decides on).
pub(crate) struct MrzNets {
    det: TextDetector,
    rec: TextRecognizer,
    /// the recognizer's classes the decoder reads: blank, then the
    /// grammar's characters
    idx: Vec<u32>,
    grammar: Grammar,
    /// the probability map's host buffer, kept across reads
    prob: std::sync::Mutex<Vec<f32>>,
}

impl MrzNets {
    pub(crate) fn load(exec: Arc<GpuExecutor>, det: &Path, rec: &Path) -> Result<Self, String> {
        Self::load_in(exec, (det, Class::F16), (rec, REC_CLASS))
    }

    pub(crate) fn load_in(
        exec: Arc<GpuExecutor>,
        (det, dc): (&Path, Class),
        (rec, rc): (&Path, Class),
    ) -> Result<Self, String> {
        let det =
            TextDetector::load(exec.clone(), det, dc).map_err(|e| format!("MRZ detector: {e}"))?;
        let rec =
            TextRecognizer::load(exec, rec, rc).map_err(|e| format!("MRZ recognizer: {e}"))?;
        // the characters the grammar sums that the dictionary holds
        let mut idx = vec![0u32];
        let mut chars = Vec::new();
        for c in ctc::wanted() {
            if let Some(i) = rec.class_of(c) {
                idx.push(i);
                chars.push(c);
            }
        }
        let grammar =
            Grammar::new(&chars).ok_or("MRZ recognizer: its dictionary lacks MRZ characters")?;
        Ok(Self {
            det,
            rec,
            idx,
            grammar,
            prob: Default::default(),
        })
    }

    pub(crate) fn weight_bytes(&self) -> u64 {
        self.det.weight_bytes + self.rec.weight_bytes
    }

    pub(crate) fn share_pool(&mut self, pool: &FacePool) {
        self.det.share_pool(pool);
        self.rec.share_pool(pool);
    }
}

/// A zone read.
#[derive(Debug, Clone)]
pub(crate) struct Reading {
    /// the lines as read, and each character's probability
    pub lines: Vec<String>,
    pub conf: Vec<Vec<f32>>,
    /// the zone's corners in picture pixels, upright: top-left, top-right,
    /// bottom-right, bottom-left
    pub region: [[f64; 2]; 4],
    /// degrees clockwise the picture was turned to read the zone upright
    pub rotation: u32,
    pub parsed: Parsed,
}

/// Where a read's time and candidates went (the benchmark's view; nothing
/// in it is the zone's content).
#[derive(Debug, Clone, Default)]
pub(crate) struct Trace {
    pub det_ms: f64,
    pub lines_ms: f64,
    pub rec_ms: f64,
    pub lines: usize,
    pub zones: usize,
    /// the best reading's rank, found or not
    pub best: Option<(usize, f64)>,
}

/// The det canvas for a `w` x `h` picture: its long side at `side`, both
/// sides multiples of 32.
pub(crate) fn det_size(w: usize, h: usize, side: usize) -> (usize, usize) {
    let s = side as f64 / w.max(h) as f64;
    let r = |x: usize| (((x as f64 * s) / 32.0).round() as usize).max(1) * 32;
    (r(w), r(h))
}

/// How a reading ranks: check digits holding, then the mean log-probability
/// of its characters.
fn rank(p: &Parsed, conf: &[Vec<f32>]) -> (usize, f64) {
    let c = &p.checks;
    let held = [
        c.document_number,
        c.birth_date,
        c.expiry_date,
        c.optional_data.unwrap_or(false),
        c.composite,
    ]
    .iter()
    .filter(|&&b| b)
    .count();
    let (mut s, mut n) = (0f64, 0usize);
    for l in conf {
        for &p in l {
            s += (p.max(1e-9) as f64).ln();
            n += 1;
        }
    }
    (
        held,
        if n == 0 {
            f64::NEG_INFINITY
        } else {
            s / n as f64
        },
    )
}

/// The rotation (clockwise, a multiple of 90) that brings a line running
/// along `u` (picture pixels, y down) upright.
fn rotation_of(u: [f64; 2]) -> u32 {
    // the text's own angle, clockwise from +x
    let a = u[1].atan2(u[0]).to_degrees();
    let q = ((a / 90.0).round() as i64).rem_euclid(4) as u32;
    (360 - q * 90) % 360
}

/// Whether a reading is a zone at all: a check digit holding and the
/// characters read with some conviction, or every character read firmly.
/// (A line of other text read through the format's grammar holds one check
/// digit by chance one time in ten, and reads weakly.)
fn is_zone(held: usize, mean_ln: f64) -> bool {
    (held >= 1 && mean_ln >= 0.5f64.ln()) || mean_ln >= 0.85f64.ln()
}

/// The zone of `pic`, or None when it holds none.
pub(crate) fn read(nets: &MrzNets, pic: &DevPicture) -> Result<Option<Reading>, String> {
    read_at(nets, pic, DET_SIDE)
}

/// [`read`] with the detector's long side at `side`.
pub(crate) fn read_at(
    nets: &MrzNets,
    pic: &DevPicture,
    side: usize,
) -> Result<Option<Reading>, String> {
    read_traced(nets, pic, side, &mut Trace::default())
}

pub(crate) fn read_traced(
    nets: &MrzNets,
    pic: &DevPicture,
    side: usize,
    tr: &mut Trace,
) -> Result<Option<Reading>, String> {
    let t0 = std::time::Instant::now();
    let (dw, dh) = det_size(pic.width, pic.height, side);
    let mut prob = nets.prob.lock().map_err(|_| "MRZ: a poisoned map buffer")?;
    nets.det
        .prob_map(pic, (dw, dh), &mut prob)
        .map_err(|e| format!("MRZ detector: {e}"))?;
    let t1 = std::time::Instant::now();
    let sx = pic.width as f64 / dw as f64;
    let sy = pic.height as f64 / dh as f64;
    let lines = zone::lines(&prob, dw, dh, (sx, sy));
    drop(prob);
    let zones = zone::zones(&lines);
    let t2 = std::time::Instant::now();
    #[cfg(test)]
    if std::env::var_os("MRZ_DEBUG").is_some() {
        for q in &lines {
            let c = q.center();
            let u = q.axis();
            eprintln!(
                "    line c ({:.0},{:.0}) len {:.0} thick {:.1} aspect {:.1} angle {:.1} score {:.2}",
                c[0],
                c[1],
                q.len(),
                q.thick(),
                q.len() / q.thick(),
                u[1].atan2(u[0]).to_degrees(),
                q.score
            );
        }
    }
    (tr.lines, tr.zones) = (lines.len(), zones.len());
    let mut best: Option<((usize, f64), Reading)> = None;
    for z in zones.into_iter().take(MAX_ZONES) {
        if let Some((r, reading)) = read_zone(nets, pic, &z)?
            && best.as_ref().is_none_or(|(b, _)| r > *b)
        {
            best = Some((r, reading));
        }
        // a zone whose every check digit holds ends the search
        if best.as_ref().is_some_and(|(_, b)| b.parsed.valid) {
            break;
        }
    }
    let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
    tr.det_ms = ms(t0, t1);
    tr.lines_ms = ms(t1, t2);
    tr.rec_ms = ms(t2, std::time::Instant::now());
    tr.best = best.as_ref().map(|(r, _)| *r);
    Ok(best.filter(|(r, _)| is_zone(r.0, r.1)).map(|(_, b)| b))
}

/// The best reading of one candidate zone, both ways up, over each format
/// its line count allows.
fn read_zone(
    nets: &MrzNets,
    pic: &DevPicture,
    z: &Zone,
) -> Result<Option<((usize, f64), Reading)>, String> {
    let n = z.lines.len();
    let formats: &[Format] = if n == 3 {
        &[Format::TD1]
    } else {
        &[Format::TD3, Format::TD2]
    };
    // one width for the zone's lines: 48 rows at their mean aspect
    let aspect = z.lines.iter().map(|q| q.len() / q.thick()).sum::<f64>() / n as f64;
    let w = ((REC_HEIGHT as f64 * aspect).round() as usize).clamp(REC_HEIGHT, MAX_W);
    let ways = [z.clone(), z.flipped()];
    let quads: Vec<&Quad> = ways.iter().flat_map(|z| z.lines.iter()).collect();
    let m: Vec<[f64; 6]> = quads
        .iter()
        .map(|q| zone::affine(q, w as f64, REC_HEIGHT as f64))
        .collect();
    let (lp, t) = nets
        .rec
        .read_lines(pic, &m, w, &nets.idx)
        .map_err(|e| format!("MRZ recognizer: {e}"))?;
    let k = nets.idx.len();
    // the way up and the format whose CTC paths explain the frames best:
    // on the same frames a wrong length or a line read upside down pays
    // for every character it drops or invents
    let mut best: Option<(f32, Reading)> = None;
    for (wi, way) in ways.iter().enumerate() {
        for &f in formats {
            let classes = ctc::classes(f);
            let mut lines = Vec::with_capacity(n);
            let mut conf = Vec::with_capacity(n);
            let mut score = 0f32;
            for (li, cl) in classes.iter().enumerate() {
                let at = (wi * n + li) * t * k;
                let Some(r) = ctc::decode(&lp[at..at + t * k], t, cl, &nets.grammar) else {
                    break;
                };
                lines.push(r.text);
                conf.push(r.conf);
                score += r.score;
            }
            if lines.len() != n {
                continue;
            }
            let Some(parsed) = parse::parse(&lines) else {
                continue;
            };
            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                let reading = Reading {
                    region: way.region(),
                    rotation: rotation_of(way.lines[0].axis()),
                    lines,
                    conf,
                    parsed,
                };
                best = Some((score, reading));
            }
        }
    }
    Ok(best.map(|(_, r)| (rank(&r.parsed, &r.conf), r)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_canvas_keeps_the_aspect() {
        assert_eq!(det_size(1600, 1200, 1280), (1280, 960));
        assert_eq!(det_size(1200, 1600, 1280), (960, 1280));
        assert_eq!(det_size(100, 20, 1280), (1280, 256));
    }

    /// The synthetic set end to end (`MRZ_BENCH` = its directory, with
    /// truth.json; `MRZ_MODELS` = the faces models directory; `MRZ_SIDE` =
    /// detector sides to sweep, comma-separated): per picture whether the
    /// zone was found, its format and rotation, the lines exact as read and
    /// after the corrections, every check digit holding, the time.
    #[test]
    fn synthetic_benchmark() {
        let Ok(dir) = std::env::var("MRZ_BENCH") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let models = std::path::PathBuf::from(
            std::env::var("MRZ_MODELS").expect("MRZ_MODELS: the faces models directory"),
        );
        let exec = Arc::new(GpuExecutor::with_pack(0, None).expect("a built-in pack"));
        exec.keep_mem_pool(1 << 30);
        let rc = match std::env::var("MRZ_REC_CLASS").as_deref() {
            Ok("f16") => Class::F16,
            Ok("tf32") => Class::Tf32,
            _ => REC_CLASS,
        };
        let nets = MrzNets::load_in(
            exec.clone(),
            (&models.join("ppocrv6-medium-det"), Class::F16),
            (&models.join("ppocrv6-medium-rec"), rc),
        )
        .expect("MRZ nets");
        let truth: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(dir.join("truth.json")).unwrap()).unwrap();
        let sides: Vec<usize> = std::env::var("MRZ_SIDE")
            .unwrap_or_else(|_| DET_SIDE.to_string())
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect();
        for side in sides {
            let (mut found, mut fmt, mut raw, mut fixed, mut valid, mut ok) = (0, 0, 0, 0, 0, 0);
            let mut by_level: std::collections::BTreeMap<String, (usize, usize)> =
                Default::default();
            let mut times = Vec::new();
            let only = std::env::var("MRZ_DEBUG").ok();
            for m in &truth {
                let file = m["file"].as_str().unwrap();
                if only
                    .as_deref()
                    .is_some_and(|o| !o.split(',').any(|f| f == file))
                {
                    continue;
                }
                if only.is_some() {
                    eprintln!("  truth region {}", m["region"]);
                }
                let bytes = std::fs::read(dir.join(file)).unwrap();
                let pic = crate::faces::api::decode(&bytes)
                    .map_err(|e| e.message)
                    .unwrap();
                let host = paddock_engine::gpu_model::face::Picture {
                    data: &pic.rgb,
                    width: pic.w,
                    height: pic.h,
                    bgr: false,
                };
                let dev = DevPicture::upload(&exec, &host).unwrap();
                let _ = read_at(&nets, &dev, side).unwrap();
                let t0 = std::time::Instant::now();
                let mut tr = Trace::default();
                let r = read_traced(&nets, &dev, side, &mut tr).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                times.push(ms);
                let want: Vec<String> = m["lines"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|l| l.as_str().unwrap().to_string())
                    .collect();
                let tf = m["format"].as_str().unwrap();
                by_level
                    .entry(m["level"].as_str().unwrap().to_string())
                    .or_default()
                    .1 += 1;
                let trot = m["rotation"].as_u64().unwrap();
                let line = match &r {
                    None => format!(
                        "not found ({} lines, {} zones, best {:?})",
                        tr.lines, tr.zones, tr.best
                    ),
                    Some(r) => {
                        found += 1;
                        let f = format!("{:?}", r.parsed.format);
                        fmt += (f == tf) as usize;
                        let e_raw = r.lines == want;
                        let e_fix = r.parsed.lines == want;
                        raw += e_raw as usize;
                        fixed += e_fix as usize;
                        valid += r.parsed.valid as usize;
                        ok += (e_fix && r.parsed.valid) as usize;
                        by_level
                            .entry(m["level"].as_str().unwrap().to_string())
                            .or_default()
                            .0 += (e_fix && r.parsed.valid) as usize;
                        let bad: Vec<String> = r
                            .parsed
                            .lines
                            .iter()
                            .zip(&want)
                            .flat_map(|(a, b)| {
                                a.chars()
                                    .zip(b.chars())
                                    .enumerate()
                                    .filter(|(_, (x, y))| x != y)
                                    .map(|(i, (x, y))| format!("{i}:{x}/{y}"))
                                    .collect::<Vec<_>>()
                            })
                            .collect();
                        let mut low = (1.0f32, 0, 0);
                        for (li, l) in r.conf.iter().enumerate() {
                            for (ci, &c) in l.iter().enumerate() {
                                if c < low.0 {
                                    low = (c, li, ci);
                                }
                            }
                        }
                        format!(
                            "{f} rot {} raw {} fixed {} valid {} fixes {} min conf {:.2} at {}:{} {}",
                            r.rotation,
                            e_raw as u8,
                            e_fix as u8,
                            r.parsed.valid as u8,
                            r.parsed.corrected.len(),
                            low.0,
                            low.1,
                            low.2,
                            bad.join(" ")
                        )
                    }
                };
                if only.is_some()
                    && let Some(r) = &r
                {
                    // synthetic zones only: the benchmark's own data
                    eprintln!("    read  {:?}", r.lines);
                    eprintln!("    truth {:?}", want);
                    eprintln!(
                        "    checks {:?} corrected {:?}",
                        r.parsed.checks, r.parsed.corrected
                    );
                }
                eprintln!(
                    "{file} {:5} {tf} r{trot:<3} | {line} | {ms:.1} ms (det {:.1} lines {:.1} rec {:.1})",
                    m["level"].as_str().unwrap(),
                    tr.det_ms,
                    tr.lines_ms,
                    tr.rec_ms
                );
            }
            times.sort_by(f64::total_cmp);
            let n = times.len();
            for (l, (o, t)) in &by_level {
                eprintln!("  {l}: exact+valid {o}/{t}");
            }
            eprintln!(
                "side {side}: found {found}/{n}, format {fmt}, exact as read {raw}, exact after corrections {fixed}, valid {valid}, exact+valid {ok}/{n}; ms median {:.1} p90 {:.1} max {:.1}",
                times[n / 2],
                times[n * 9 / 10],
                times[n - 1]
            );
        }
    }

    #[test]
    fn rotations() {
        assert_eq!(rotation_of([1.0, 0.0]), 0);
        // text running down the picture: turned 90 clockwise, read after
        // a quarter turn back (270 clockwise)
        assert_eq!(rotation_of([0.0, 1.0]), 270);
        assert_eq!(rotation_of([-1.0, 0.0]), 180);
        assert_eq!(rotation_of([0.0, -1.0]), 90);
        assert_eq!(rotation_of([0.99, 0.1]), 0);
    }
}
