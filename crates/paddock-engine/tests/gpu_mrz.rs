//! The MRZ read's networks - PP-OCRv6 medium's detector and recognizer -
//! against transformers 5.24.1's PyTorch code (f32, CPU), on the goldens its
//! reference run wrote from the synthetic MRZ set:
//!
//!   <models>/mrz-eval/goldens/manifest.json, det-<n>.safetensors (input,
//!   prob, stage1..4), rec-<n>.safetensors (input, probs, stage4, neck)
//!
//! and the weights `<models>/faces/ppocrv6-medium-{det,rec}` (PaddlePaddle's
//! safetensors as shipped). PaddlePaddle's own ONNX exports sit 4-8e-5
//! (detector probability) and 3.5e-4 (recognizer probabilities) from that
//! reference - the floor any port is read against. Gated on a CUDA device, a
//! built pack, the weights and the goldens. `MRZ_CLASS` = f16 / tf32 / f32
//! (the default) picks the networks' class.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use paddock_engine::gpu_model::face::{Class, TextDetector, TextRecognizer};
use paddock_models::safetensors::{SafetensorsFile, StDtype};

fn class() -> Class {
    match std::env::var("MRZ_CLASS").as_deref() {
        Ok("f16") => Class::F16,
        Ok("tf32") => Class::Tf32,
        _ => Class::F32,
    }
}

fn goldens() -> Option<PathBuf> {
    common::model_roots()
        .iter()
        .map(|r| r.join("mrz-eval").join("goldens"))
        .find(|p| p.join("manifest.json").exists())
}

fn weights(name: &str) -> Option<PathBuf> {
    common::model_roots()
        .iter()
        .map(|r| r.join("faces").join(name))
        .find(|p| p.join("model.safetensors").exists())
}

fn arr(f: &SafetensorsFile, name: &str) -> (Vec<f32>, Vec<usize>) {
    let (t, b) = f
        .bytes(name)
        .unwrap_or_else(|| panic!("golden array {name}"));
    assert_eq!(t.dtype, StDtype::F32, "{name}");
    let v = b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    (v, t.shape.clone())
}

/// (1, c, h, w) -> [h][w][c]
fn nhwc(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut o = vec![0f32; c * h * w];
    for ch in 0..c {
        for i in 0..h * w {
            o[i * c + ch] = x[ch * h * w + i];
        }
    }
    o
}

/// max |a - b| and that over max |b|
fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut d = 0f32;
    let mut m = 0f32;
    for (x, y) in a.iter().zip(b) {
        d = d.max((x - y).abs());
        m = m.max(y.abs());
    }
    (d, d / m.max(1e-12))
}

#[test]
fn mrz_detector_matches_reference() {
    let (Some(g), Some(wd)) = (goldens(), weights("ppocrv6-medium-det")) else {
        common::missing("no MRZ goldens / PP-OCRv6 det weights");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let cl = class();
    let det = TextDetector::load(exec, &wd, cl).expect("det load");
    eprintln!(
        "det weights {:.1} MB, class {cl:?}",
        det.weight_bytes as f64 / 1e6
    );
    let man: serde_json::Value =
        serde_json::from_slice(&std::fs::read(g.join("manifest.json")).unwrap()).unwrap();
    let mut worst = 0f32;
    for case in man["det"].as_array().expect("det cases") {
        let name = case["name"].as_str().unwrap();
        let f = SafetensorsFile::open(&g.join(format!("{name}.safetensors"))).unwrap();
        let (x, s) = arr(&f, "input");
        let (h, w) = (s[2], s[3]);
        let x = nhwc(&x, 3, h, w);
        let _ = det.planes(&x, (1, h, w)).expect("det warm");
        let t0 = Instant::now();
        let out = det.planes(&x, (1, h, w)).expect("det run");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        for (k, (v, sh)) in out.stages.iter().enumerate() {
            let (r, rs) = arr(&f, &format!("stage{}", k + 1));
            assert_eq!(rs, vec![1, sh[3], sh[1], sh[2]], "{name} stage{}", k + 1);
            let (d, rel) = diff(v, &nhwc(&r, sh[3], sh[1], sh[2]));
            eprintln!(
                "  {name} stage{}: {sh:?} max|d| {d:.3e} rel {rel:.3e}",
                k + 1
            );
        }
        let (p, _) = arr(&f, "prob");
        let (d, _) = diff(&out.prob, &p);
        // the DB post-process binarizes at 0.3
        let flips = out
            .prob
            .iter()
            .zip(&p)
            .filter(|(a, b)| (**a > 0.3) != (**b > 0.3))
            .count();
        eprintln!(
            "{name} {w}x{h}: prob max|d| {d:.3e}, {flips} of {} pixels flip at 0.3, {ms:.1} ms",
            p.len()
        );
        worst = worst.max(d);
    }
    let bound = if cl == Class::F16 { 5e-2 } else { 2e-3 };
    assert!(
        worst <= bound,
        "detector prob max|d| {worst:.3e} > {bound:.0e}"
    );
}

#[test]
fn mrz_recognizer_matches_reference() {
    let (Some(g), Some(wd)) = (goldens(), weights("ppocrv6-medium-rec")) else {
        common::missing("no MRZ goldens / PP-OCRv6 rec weights");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let cl = class();
    let rec = TextRecognizer::load(exec, &wd, cl).expect("rec load");
    eprintln!(
        "rec weights {:.1} MB, {} classes, class {cl:?}",
        rec.weight_bytes as f64 / 1e6,
        rec.classes
    );
    let man: serde_json::Value =
        serde_json::from_slice(&std::fs::read(g.join("manifest.json")).unwrap()).unwrap();
    let nc = rec.classes;
    let (mut worst, mut flips) = (0f32, 0usize);
    for case in man["rec"].as_array().expect("rec cases") {
        let name = case["name"].as_str().unwrap();
        let f = SafetensorsFile::open(&g.join(format!("{name}.safetensors"))).unwrap();
        let (x, s) = arr(&f, "input");
        let w = s[3];
        let x = nhwc(&x, 3, 48, w);
        let _ = rec.planes(&x, (1, w)).expect("rec warm");
        let t0 = Instant::now();
        let out = rec.planes(&x, (1, w)).expect("rec run");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let (s4, s4s) = arr(&f, "stage4");
        let sh = out.stage4.1;
        assert_eq!(s4s, vec![1, sh[3], sh[1], sh[2]], "{name} stage4");
        let (d4, r4) = diff(&out.stage4.0, &nhwc(&s4, sh[3], sh[1], sh[2]));
        let (neck, _) = arr(&f, "neck");
        let (dn, rn) = diff(&out.neck, &neck);
        let (p, ps) = arr(&f, "probs");
        assert_eq!(ps, vec![out.frames, nc], "{name} frames");
        assert_eq!(TextRecognizer::frames(w), out.frames);
        // the engine's softmax on the host from its logits
        let mut probs = vec![0f32; out.frames * nc];
        let mut mism = 0;
        for t in 0..out.frames {
            let l = &out.logits[t * nc..(t + 1) * nc];
            let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f64 = l.iter().map(|v| ((v - m) as f64).exp()).sum();
            for c in 0..nc {
                probs[t * nc + c] = (((l[c] - m) as f64).exp() / z) as f32;
            }
            let am = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|x| x.0)
                    .unwrap()
            };
            if am(l) != am(&p[t * nc..(t + 1) * nc]) {
                mism += 1;
            }
        }
        let (dp, _) = diff(&probs, &p);
        eprintln!(
            "{name} w {w} ({} frames): stage4 max|d| {d4:.3e} rel {r4:.3e}; neck {dn:.3e} rel {rn:.3e}; probs max|d| {dp:.3e}; {mism} frame argmax differ; {ms:.1} ms",
            out.frames
        );
        // slot 1046: the subset's log-probabilities against the reference's
        let idx: Vec<u32> = (0..40u32).chain([nc as u32 - 1]).collect();
        let (lp, t) = rec.log_probs(&x, (1, w), &idx).expect("ctc subset");
        assert_eq!(t, out.frames);
        let mut dl = 0f32;
        for f in 0..t {
            for (j, &c) in idx.iter().enumerate() {
                let r = p[f * nc + c as usize];
                // compare in probability: log of a tiny probability is noise
                dl = dl.max((lp[f * idx.len() + j].exp() - r).abs());
            }
        }
        eprintln!("  subset probs max|d| {dl:.3e}");
        worst = worst.max(dp).max(dl);
        flips += mism;
    }
    // the F32 class holds the reference within its own ONNX export's
    // distance (3.5e-4); the f16 and TF32 classes within a few hundredths
    let bound = if cl == Class::F32 { 5e-4 } else { 5e-2 };
    assert!(
        worst <= bound,
        "recognizer probs max|d| {worst:.3e} > {bound:.0e}"
    );
    assert_eq!(flips, 0, "frames whose argmax differs");
}

/// The detector's time per picture size and class (`MRZ_SPEED=1`): the
/// probability map from a device picture, nothing downloaded but the map.
#[test]
fn mrz_detector_speed() {
    if std::env::var_os("MRZ_SPEED").is_none() {
        return;
    }
    let Some(wd) = weights("ppocrv6-medium-det") else {
        common::missing("no PP-OCRv6 det weights");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    use paddock_engine::gpu_model::face::{DevPicture, Picture};
    let (pw, ph) = (1600usize, 1200usize);
    let data: Vec<u8> = (0..pw * ph * 3)
        .map(|i| ((i * 2654435761usize) >> 13) as u8)
        .collect();
    let pic = DevPicture::upload(
        &exec,
        &Picture {
            data: &data,
            width: pw,
            height: ph,
            bgr: false,
        },
    )
    .unwrap();
    for cl in [Class::F16, Class::Tf32, Class::F32] {
        let det = TextDetector::load(exec.clone(), &wd, cl).expect("det load");
        for side in [1600usize, 1280, 960, 736, 640] {
            let w = side / 32 * 32;
            let h = (side * ph / pw).div_ceil(32) * 32;
            let mut out = Vec::new();
            det.prob_map(&pic, (w, h), &mut out).unwrap();
            let t0 = Instant::now();
            for _ in 0..5 {
                det.prob_map(&pic, (w, h), &mut out).unwrap();
            }
            eprintln!(
                "{cl:?} {w}x{h}: {:.1} ms",
                t0.elapsed().as_secs_f64() * 1e3 / 5.0
            );
        }
    }
}
