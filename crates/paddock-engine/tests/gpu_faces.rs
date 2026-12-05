//! The faces lane against UniFace (4.3.0, onnxruntime f32 on the CPU
//! provider), stage by stage, on its goldens:
//!
//!   <models>/faces-eval/goldens/MNET_V2/<image>/manifest.json + taps
//!   (the reference run's taps: bgr, canvas, loc / conf / landmarks,
//!   faces, warp_m, crops, embeddings)
//!
//! and the weights `<models>/faces/retinaface-mnet-v2` (our cut of yakhyo's
//! release) and `<models>/faces/adaface-ir101-webface12m` (the CVLFace
//! safetensors as shipped). Gated on a CUDA device, a built pack and both.

mod common;

use std::path::{Path, PathBuf};

use paddock_engine::gpu_model::face::{
    CROP, Class, Detection, EMBED, FaceDetector, FaceRecognizer, Picture,
};

/// Whether the strict bounds apply: the canonical-resize golden set (the
/// letterbox OpenCV's own algorithm defines, which the engine implements)
/// and the detector in its F32 class.
fn strict() -> bool {
    std::env::var("FACES_GOLDENS").is_err() && det_class() == Class::F32
}

/// `FACES_DET_CLASS` = f16 / tf32 / f32 (the default)
fn det_class() -> Class {
    match std::env::var("FACES_DET_CLASS").as_deref() {
        Ok("f16") => Class::F16,
        Ok("tf32") => Class::Tf32,
        _ => Class::F32,
    }
}

fn golden_dirs() -> Vec<PathBuf> {
    let Some(root) = common::model_roots()
        .iter()
        .map(|r| {
            // FACES_GOLDENS picks another golden set (e.g. the reference run
            // with OpenCV's canonical resize in place of its Arm HAL's)
            let set = std::env::var("FACES_GOLDENS").unwrap_or_else(|_| "goldens".into());
            r.join("faces-eval").join(set).join("MNET_V2")
        })
        .find(|p| p.is_dir())
    else {
        return Vec::new();
    };
    let mut v: Vec<PathBuf> = std::fs::read_dir(root)
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.retain(|p| p.join("manifest.json").exists());
    v.sort();
    v
}

fn weights(name: &str) -> Option<PathBuf> {
    common::model_roots()
        .iter()
        .map(|r| r.join("faces").join(name))
        .find(|p| p.join("model.safetensors").exists())
}

struct Golden {
    dir: PathBuf,
    man: serde_json::Value,
}

impl Golden {
    fn open(dir: &Path) -> Self {
        let man =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).expect("golden"))
                .expect("golden");
        Self {
            dir: dir.to_path_buf(),
            man,
        }
    }
    fn name(&self) -> String {
        self.dir
            .file_name()
            .expect("golden")
            .to_string_lossy()
            .into_owned()
    }
    fn shape(&self, tap: &str) -> Vec<usize> {
        self.man["taps"][tap]["shape"]
            .as_array()
            .expect("golden")
            .iter()
            .map(|v| v.as_u64().expect("golden") as usize)
            .collect()
    }
    fn bytes(&self, tap: &str) -> Vec<u8> {
        std::fs::read(
            self.dir
                .join(self.man["taps"][tap]["file"].as_str().expect("golden")),
        )
        .expect("golden")
    }
    fn f32s(&self, tap: &str) -> Vec<f32> {
        self.bytes(tap)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
    fn f64s(&self, tap: &str) -> Vec<f64> {
        self.bytes(tap)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    }
    fn faces(&self) -> Vec<Detection> {
        let n = self.shape("faces")[0];
        let v = self.f32s("faces");
        (0..n)
            .map(|i| {
                let r = &v[i * 15..][..15];
                Detection {
                    bbox: [r[0], r[1], r[2], r[3]],
                    score: r[4],
                    landmarks: [
                        [r[5], r[6]],
                        [r[7], r[8]],
                        [r[9], r[10]],
                        [r[11], r[12]],
                        [r[13], r[14]],
                    ],
                }
            })
            .collect()
    }
    /// the source picture as the reference read it (cv2.imread, BGR)
    fn picture(&self) -> (Vec<u8>, usize, usize) {
        let s = self.shape("bgr");
        (self.bytes("bgr"), s[1], s[0])
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = w * h;
    i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += *x as f64 * *y as f64;
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    d / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn bgr_to_rgb(v: &[u8]) -> Vec<u8> {
    v.as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[2], p[1], p[0]])
        .collect()
}

struct Lane {
    det: FaceDetector,
    rec: FaceRecognizer,
}

fn lane() -> Option<(Lane, Vec<PathBuf>)> {
    let dirs = golden_dirs();
    if dirs.is_empty() {
        common::missing("no faces goldens");
        return None;
    }
    let (Some(dw), Some(rw)) = (
        weights("retinaface-mnet-v2"),
        weights("adaface-ir101-webface12m"),
    ) else {
        common::missing("no face weights under <models>/faces");
        return None;
    };
    let exec = common::gpu_arc()?;
    let det = FaceDetector::load(exec.clone(), &dw, det_class()).expect("detector");
    let rec = FaceRecognizer::load(exec, &rw, 100, Class::F16).expect("recognizer");
    eprintln!(
        "weights: detector {:.1} MB, recognizer {:.1} MB",
        det.weight_bytes as f64 / 1e6,
        rec.weight_bytes as f64 / 1e6
    );
    Some((Lane { det, rec }, dirs))
}

/// cv2.imread's pixels from the source JPEG (the decoder is part of the model).
#[test]
fn faces_jpeg_decode_is_opencv() {
    let dirs = golden_dirs();
    if dirs.is_empty() {
        common::missing("no faces goldens");
        return;
    }
    // cv2.imread uprights by EXIF orientation; the runner's picture path does
    // that step, so a picture whose geometry the reference rotated is counted
    // apart here
    let (mut same, mut n, mut turned) = (0, 0, 0);
    for d in &dirs {
        let g = Golden::open(d);
        let src = PathBuf::from(g.man["image"].as_str().expect("golden"));
        let Ok(data) = std::fs::read(&src) else {
            continue;
        };
        let im = paddock_jpeg::decode_rgb(&data, 1 << 28).expect("decodes");
        let (bgr, w, h) = g.picture();
        if (im.width, im.height) == (h, w) && w != h && im.exif.is_some() {
            turned += 1;
            continue;
        }
        n += 1;
        if (im.width, im.height) == (w, h) && bgr_to_rgb(&bgr) == im.rgb {
            same += 1;
        } else {
            eprintln!(
                "{}: decode differs ({}x{} vs {w}x{h})",
                g.name(),
                im.width,
                im.height
            );
        }
    }
    eprintln!(
        "jpeg: {same}/{n} pictures bit-identical to cv2.imread ({turned} EXIF-rotated apart)"
    );
    assert_eq!(same, n);
}

/// The crop warp is OpenCV 5's, bit for bit, given the reference's matrix;
/// our own similarity fit lands within float noise of it.
#[test]
fn faces_warp_and_fit_are_opencv() {
    let Some((l, dirs)) = lane() else { return };
    let (mut faces, mut diff_ref, mut diff_fit, mut vals) = (0usize, 0usize, 0usize, 0usize);
    for d in &dirs {
        let g = Golden::open(d);
        let det = g.faces();
        if det.is_empty() {
            continue;
        }
        let (bgr, w, h) = g.picture();
        let pic = Picture {
            data: &bgr,
            width: w,
            height: h,
            bgr: true,
        };
        let m = g.f64s("warp_m");
        let mats: Vec<[f64; 6]> = m.as_chunks::<6>().0.to_vec();
        let want = bgr_to_rgb(&g.bytes("crops"));
        let got = l.rec.crops(&pic, &det, Some(&mats)).expect("crops");
        let ours = l.rec.crops(&pic, &det, None).expect("crops");
        diff_ref += got.iter().zip(&want).filter(|(a, b)| a != b).count();
        diff_fit += ours.iter().zip(&want).filter(|(a, b)| a != b).count();
        vals += want.len();
        faces += det.len();
    }
    eprintln!(
        "warp: {faces} faces, reference matrix {diff_ref}/{vals} values differ; own fit {diff_fit} ({:.3}%)",
        100.0 * diff_fit as f64 / vals.max(1) as f64
    );
    assert_eq!(diff_ref, 0, "the warp is not OpenCV's");
    assert!(
        (diff_fit as f64) < 0.002 * vals as f64,
        "the fit drifts from skimage's"
    );
}

/// The letterbox: OpenCV's INTER_LINEAR, bit for bit (the reference box's
/// cv2 routes it through KleidiCV, which rounds its own way - within one
/// level - so the `goldens-opencv` set is held to that).
#[test]
fn faces_letterbox_is_inter_linear() {
    let Some((l, dirs)) = lane() else { return };
    let (mut diff, mut worst, mut vals) = (0usize, 0u8, 0usize);
    for d in &dirs {
        let g = Golden::open(d);
        let (bgr, w, h) = g.picture();
        let (got, _) = l
            .det
            .canvases(&[Picture {
                data: &bgr,
                width: w,
                height: h,
                bgr: true,
            }])
            .expect("canvas");
        let want = g.bytes("canvas");
        for (a, b) in got.iter().zip(&want) {
            if a != b {
                diff += 1;
                worst = worst.max(a.abs_diff(*b));
            }
        }
        vals += want.len();
    }
    eprintln!(
        "letterbox: {diff}/{vals} values differ ({:.2}%), max {worst}",
        100.0 * diff as f64 / vals as f64
    );
    if std::env::var("FACES_GOLDENS").is_err() {
        assert_eq!(diff, 0, "the letterbox is not OpenCV's INTER_LINEAR");
    } else {
        assert!(worst <= 1);
    }
}

/// The detector network on the reference's own canvas: loc / conf /
/// landmarks against onnxruntime's.
#[test]
fn faces_retinaface_heads_match() {
    let Some((l, dirs)) = lane() else { return };
    let side = l.det.config.side;
    let lv: Vec<usize> = [8, 16, 32].iter().map(|s| side.div_ceil(*s)).collect();
    for d in dirs.iter().step_by(4) {
        let g = Golden::open(d);
        let head = l.det.heads(&g.bytes("canvas"), 1).expect("heads");
        // level-major [level][cells][32] -> the reference's prior-major tables
        let (mut loc, mut conf, mut lmk) = (Vec::new(), Vec::new(), Vec::new());
        let mut base = 0;
        for s in &lv {
            for cell in 0..s * s {
                let r = &head[(base + cell) * 32..][..32];
                for a in 0..2 {
                    let (l0, l1) = (r[2 * a], r[2 * a + 1]);
                    let m = l0.max(l1);
                    let (e0, e1) = ((l0 - m).exp(), (l1 - m).exp());
                    conf.extend([e0 / (e0 + e1), e1 / (e0 + e1)]);
                    loc.extend_from_slice(&r[4 + 4 * a..][..4]);
                    lmk.extend_from_slice(&r[12 + 10 * a..][..10]);
                }
            }
            base += s * s;
        }
        let rel = |got: &[f32], want: &[f32]| {
            let (mut num, mut den, mut mx) = (0f64, 0f64, 0f32);
            for (a, b) in got.iter().zip(want) {
                num += ((a - b) as f64).powi(2);
                den += (*b as f64).powi(2);
                mx = mx.max((a - b).abs());
            }
            ((num / den).sqrt(), mx)
        };
        let (rl, ml) = rel(&loc, &g.f32s("loc"));
        let (rc, mc) = rel(&conf, &g.f32s("conf"));
        let (rk, mk) = rel(&lmk, &g.f32s("landmarks"));
        eprintln!(
            "{}: loc {rl:.1e} (max {ml:.3}), conf {rc:.1e} (max {mc:.4}), landmarks {rk:.1e} (max {mk:.3})",
            g.name()
        );
        assert!(rl < 1e-2 && rk < 1e-2 && mc < 2e-2, "{}", g.name());
    }
}

/// Detection end to end from the reference's decoded picture: the same faces,
/// boxes and landmarks within a fraction of a pixel.
#[test]
fn faces_detect_vs_reference() {
    let Some((l, dirs)) = lane() else { return };
    let (mut want_n, mut got_n, mut matched, mut worst) = (0, 0, 0, 0f32);
    let mut shifts: Vec<f32> = Vec::new();
    for d in &dirs {
        let g = Golden::open(d);
        let (bgr, w, h) = g.picture();
        let got = l
            .det
            .detect(&[Picture {
                data: &bgr,
                width: w,
                height: h,
                bgr: true,
            }])
            .expect("detect")
            .remove(0);
        let want = g.faces();
        want_n += want.len();
        got_n += got.len();
        for wf in &want {
            if let Some(gf) = got
                .iter()
                .max_by(|a, b| iou(&a.bbox, &wf.bbox).total_cmp(&iou(&b.bbox, &wf.bbox)))
                && iou(&gf.bbox, &wf.bbox) > 0.9
            {
                matched += 1;
                for k in 0..4 {
                    worst = worst.max((gf.bbox[k] - wf.bbox[k]).abs());
                }
                let mut sh = 0f32;
                for k in 0..5 {
                    for c in 0..2 {
                        sh = sh.max((gf.landmarks[k][c] - wf.landmarks[k][c]).abs());
                    }
                }
                worst = worst.max(sh);
                shifts.push(sh);
            } else {
                eprintln!(
                    "{}: reference face {:?} score {:.3} not found",
                    g.name(),
                    wf.bbox,
                    wf.score
                );
            }
        }
        if got.len() != want.len() {
            eprintln!(
                "{}: {} faces vs reference {}",
                g.name(),
                got.len(),
                want.len()
            );
        }
    }
    shifts.sort_by(f32::total_cmp);
    let med = shifts.get(shifts.len() / 2).copied().unwrap_or(0.0);
    eprintln!(
        "detect: {got_n} faces vs reference {want_n}, {matched} matched, worst coordinate {worst:.3} px, median landmark shift {med:.4} px"
    );
    assert!(matched as f64 >= 0.99 * want_n as f64);
    if strict() {
        assert_eq!(matched, want_n);
        assert!(worst < 0.05, "landmarks / boxes drift {worst} px");
    }
}

/// AdaFace IR-101 on the reference's own crops.
#[test]
fn faces_adaface_embeddings_match() {
    let Some((l, dirs)) = lane() else { return };
    let (mut n, mut worst) = (0, 1f64);
    for d in &dirs {
        let g = Golden::open(d);
        let nf = g.shape("crops")[0];
        if nf == 0 {
            continue;
        }
        let crops = bgr_to_rgb(&g.bytes("crops"));
        let got = l.rec.embed_crops(&crops, nf).expect("embed");
        let want = g.f32s("embeddings");
        for i in 0..nf {
            let c = cos(&got[i], &want[i * EMBED..][..EMBED]);
            worst = worst.min(c);
            n += 1;
        }
    }
    eprintln!("adaface: {n} crops, worst cosine to the reference {worst:.6}");
    assert!(worst >= 0.9999);
    let _ = CROP;
}

/// The whole pipeline (detect, fit, warp, embed) against the reference's
/// embeddings, faces paired by box.
#[test]
fn faces_pipeline_vs_reference() {
    let Some((l, dirs)) = lane() else { return };
    let (mut n, mut worst, mut sum) = (0, 1f64, 0f64);
    for d in &dirs {
        let g = Golden::open(d);
        let want = g.faces();
        if want.is_empty() {
            continue;
        }
        let (bgr, w, h) = g.picture();
        let pic = Picture {
            data: &bgr,
            width: w,
            height: h,
            bgr: true,
        };
        let got = l.det.detect(&[pic]).expect("detect").remove(0);
        let emb = l.rec.embed(&pic, &got).expect("embed");
        let wemb = g.f32s("embeddings");
        for (i, wf) in want.iter().enumerate() {
            let Some((j, _)) = got
                .iter()
                .enumerate()
                .map(|(j, f)| (j, iou(&f.bbox, &wf.bbox)))
                .filter(|(_, v)| *v > 0.9)
                .max_by(|a, b| a.1.total_cmp(&b.1))
            else {
                continue;
            };
            let c = cos(&emb[j], &wemb[i * EMBED..][..EMBED]);
            let side = (wf.bbox[2] - wf.bbox[0]).min(wf.bbox[3] - wf.bbox[1]);
            let lm = (0..5)
                .map(|k| {
                    ((got[j].landmarks[k][0] - wf.landmarks[k][0]).powi(2)
                        + (got[j].landmarks[k][1] - wf.landmarks[k][1]).powi(2))
                    .sqrt()
                })
                .fold(0f32, f32::max);
            if c < 0.99 {
                eprintln!(
                    "{}: face {i} side {side:.0} px score {:.3}: cosine {c:.4}, landmark shift {lm:.2} px",
                    g.name(),
                    wf.score
                );
                if let Some(dump) = std::env::var_os("FACES_DUMP") {
                    let crop = l.rec.crops(&pic, &got[j..j + 1], None).expect("crop");
                    let lmk: Vec<u8> = got[j]
                        .landmarks
                        .iter()
                        .flatten()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    std::fs::write(
                        PathBuf::from(&dump).join(format!("{}_{i}.crop", g.name())),
                        crop,
                    )
                    .expect("golden");
                    std::fs::write(
                        PathBuf::from(&dump).join(format!("{}_{i}.lmk", g.name())),
                        lmk,
                    )
                    .expect("golden");
                }
            }
            worst = worst.min(c);
            sum += c;
            n += 1;
        }
    }
    eprintln!(
        "pipeline: {n} faces, cosine to the reference worst {worst:.5}, mean {:.6}",
        sum / n.max(1) as f64
    );
    assert!(worst >= if strict() { 0.9999 } else { 0.97 });
}

fn liveness_nets() -> Option<Vec<(PathBuf, f64)>> {
    let v2 = weights("minifasnet-v2")?;
    let v1se = weights("minifasnet-v1se")?;
    Some(vec![(v2, 2.7), (v1se, 4.0)])
}

/// MiniFASNet V2 + V1SE against onnxruntime f32 on the reference's own faces
/// (the WIDER goldens and Silent-Face's spoof samples): the crop boxes and
/// pixels exact, the logits within f32 noise, the same decisions.
#[test]
fn faces_liveness_matches_reference() {
    use paddock_engine::gpu_model::face::{DevPicture, FaceLiveness, liveness_crop};
    let Some(nets) = liveness_nets() else {
        common::missing("no MiniFASNet weights under <models>/faces");
        return;
    };
    let mut dirs = golden_dirs();
    if let Some(root) = common::model_roots()
        .iter()
        .map(|r| r.join("faces-eval").join("goldens-liveness"))
        .find(|p| p.is_dir())
    {
        let mut s: Vec<PathBuf> = std::fs::read_dir(root)
            .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        s.retain(|p| p.join("manifest.json").exists());
        s.sort();
        dirs.extend(s);
    }
    dirs.retain(|d| Golden::open(d).man["taps"].get("live_logits_v2").is_some());
    if dirs.is_empty() {
        common::missing("no liveness goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let live = FaceLiveness::load(exec.clone(), &nets, Class::F32).expect("liveness");
    eprintln!("weights: liveness {:.2} MB", live.weight_bytes as f64 / 1e6);
    let (mut faces_n, mut box_diff, mut px_diff, mut px_n) = (0usize, 0usize, 0usize, 0usize);
    let (mut worst_logit, mut worst_live, mut flips) = (0f32, 0f32, 0usize);
    for d in &dirs {
        let g = Golden::open(d);
        let det = g.faces();
        if det.is_empty() {
            continue;
        }
        let (bgr, w, h) = g.picture();
        let pic = DevPicture::upload(
            &exec,
            &Picture {
                data: &bgr,
                width: w,
                height: h,
                bgr: true,
            },
        )
        .expect("upload");
        let crops = live.crops(&pic, &det).expect("crops");
        let logits = live.logits(&pic, &det).expect("logits");
        let scores = live.score(&pic, &det).expect("score");
        let mut ref_live = vec![0f32; det.len()];
        for (k, (key, scale)) in [("v2", 2.7), ("v1se", 4.0)].into_iter().enumerate() {
            let boxes: Vec<i32> = g
                .bytes(&format!("live_box_{key}"))
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect();
            for (i, f) in det.iter().enumerate() {
                let b = liveness_crop(f.bbox, w, h, scale).expect("box");
                let want = [
                    boxes[i * 4],
                    boxes[i * 4 + 1],
                    boxes[i * 4 + 2],
                    boxes[i * 4 + 3],
                ];
                if [b.0 as i32, b.1 as i32, b.2 as i32, b.3 as i32] != want {
                    box_diff += 1;
                }
            }
            let want = g.bytes(&format!("live_crop_{key}"));
            px_diff += crops[k].iter().zip(&want).filter(|(a, b)| a != b).count();
            px_n += want.len();
            let wl = g.f32s(&format!("live_logits_{key}"));
            for (i, l) in logits[k].iter().enumerate() {
                let r = &wl[i * 3..i * 3 + 3];
                for j in 0..3 {
                    worst_logit = worst_logit.max((l[j] - r[j]).abs());
                }
                let m = r[0].max(r[1]).max(r[2]);
                let e: Vec<f32> = r.iter().map(|v| (v - m).exp()).collect();
                ref_live[i] += e[1] / (e[0] + e[1] + e[2]) / 2.0;
            }
        }
        for (s, r) in scores.iter().zip(&ref_live) {
            worst_live = worst_live.max((s.live - r).abs());
            if (s.live >= 0.5) != (*r >= 0.5) {
                flips += 1;
            }
        }
        faces_n += det.len();
    }
    eprintln!(
        "liveness: {faces_n} faces, boxes {box_diff} differ, crops {px_diff}/{px_n} values differ, \
         worst logit {worst_logit:.2e}, worst live probability {worst_live:.2e}, {flips} decisions flip"
    );
    assert_eq!(box_diff, 0);
    assert_eq!(px_diff, 0, "the crops are not OpenCV's");
    assert!(worst_logit < 1e-3 && worst_live < 1e-4 && flips == 0);
}

/// eDifFIQA L / M / S against onnxruntime f32 on the reference's own aligned
/// crops, and end to end through our alignment.
#[test]
fn faces_ediffiqa_matches_reference() {
    use paddock_engine::gpu_model::face::{DevPicture, FaceQualityNet};
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| Golden::open(d).man["taps"].get("fiqa_l").is_some())
        .collect();
    if dirs.is_empty() {
        common::missing("no eDifFIQA goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    // FACES_FIQA_CLASS = f16 / f32 (the default)
    let class = match std::env::var("FACES_FIQA_CLASS").as_deref() {
        Ok("f16") => Class::F16,
        _ => Class::F32,
    };
    for (key, dir, layers) in [
        ("l", "ediffiqa-l", 100),
        ("m", "ediffiqa-m", 50),
        ("s", "ediffiqa-s", 18),
        // MobileFaceNet: the depth is read off the file
        ("t", "ediffiqa-t", 0),
    ] {
        let Some(w) = weights(dir) else {
            common::missing("no eDifFIQA weights under <models>/faces");
            continue;
        };
        let net = FaceQualityNet::load(exec.clone(), &w, layers, class).expect("ediffiqa");
        let (mut n, mut worst, mut worst_e2e, mut sum) = (0usize, 0f32, 0f32, 0f64);
        for d in &dirs {
            let g = Golden::open(d);
            let nf = g.shape("crops")[0];
            if nf == 0 {
                continue;
            }
            let want = g.f32s(&format!("fiqa_{key}"));
            let got = net
                .score_crops(&bgr_to_rgb(&g.bytes("crops")), nf)
                .expect("score");
            let (bgr, wd, ht) = g.picture();
            let pic = DevPicture::upload(
                &exec,
                &Picture {
                    data: &bgr,
                    width: wd,
                    height: ht,
                    bgr: true,
                },
            )
            .expect("upload");
            let e2e = net.score(&pic, &g.faces()).expect("score");
            for i in 0..nf {
                worst = worst.max((got[i] - want[i]).abs());
                worst_e2e = worst_e2e.max((e2e[i] - want[i]).abs());
                sum += (got[i] - want[i]).abs() as f64;
                n += 1;
            }
        }
        eprintln!(
            "ediffiqa-{key} ({class:?}, {:.0} MB): {n} faces, reference crops worst |d| {worst:.2e} mean {:.2e}, \
             own alignment worst {worst_e2e:.2e}",
            net.weight_bytes as f64 / 1e6,
            sum / n.max(1) as f64
        );
        assert!(worst < if class == Class::F32 { 1e-4 } else { 5e-3 });
    }
}

/// The other recognizers against their references on the reference's own
/// crops: AdaFace IR-18 / IR-50 (CVLFace, WebFace4M), LVFace T / S / B / L
/// (ByteDance's ONNX), HyperFace (Idiap; AdaFace's code, BGR in).
#[test]
fn faces_more_recognizers_match_reference() {
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| Golden::open(d).man["taps"].get("emb_lvface_b").is_some())
        .collect();
    if dirs.is_empty() {
        common::missing("no recognizer goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    // (golden, weights, depth, BGR input, the worst cosine allowed): the
    // f16 class rounds every block's activations; ViT-L's 24 x 768 deep
    // stream leaves one hard face at ~0.9996 (mean 0.999998)
    for (key, dir, layers, bgr, bound) in [
        ("adaface_ir18", "adaface-ir18-webface4m", 18, false, 0.9999),
        ("adaface_ir50", "adaface-ir50-webface4m", 50, false, 0.9999),
        ("lvface_t", "lvface-t-glint360k", 0, false, 0.9999),
        ("lvface_s", "lvface-s-glint360k", 0, false, 0.9999),
        ("lvface_b", "lvface-b-glint360k", 0, false, 0.9999),
        ("lvface_l", "lvface-l-glint360k", 0, false, 0.999),
        (
            "hyperface_50k_stylegan",
            "hyperface-50k-stylegan",
            50,
            true,
            0.9999,
        ),
    ] {
        let Some(w) = weights(dir) else {
            common::missing("recognizer weights under <models>/faces");
            continue;
        };
        let mut rec =
            FaceRecognizer::load(exec.clone(), &w, layers, Class::F16).expect("recognizer");
        if bgr {
            rec = rec.with_bgr_input().expect("bgr");
        }
        let (mut n, mut worst, mut sum) = (0usize, 1f64, 0f64);
        let t0 = std::time::Instant::now();
        for d in &dirs {
            let g = Golden::open(d);
            let nf = g.shape("crops")[0];
            if nf == 0 {
                continue;
            }
            let got = rec
                .embed_crops(&bgr_to_rgb(&g.bytes("crops")), nf)
                .expect("embed");
            let want = g.f32s(&format!("emb_{key}"));
            for i in 0..nf {
                let c = cos(&got[i], &want[i * EMBED..][..EMBED]);
                worst = worst.min(c);
                sum += c;
                n += 1;
            }
        }
        eprintln!(
            "{key} ({:.0} MB f16): {n} faces, cosine worst {worst:.6} mean {:.7}, {:.2} ms a face",
            rec.weight_bytes as f64 / 1e6,
            sum / n as f64,
            t0.elapsed().as_secs_f64() * 1e3 / n as f64
        );
        assert!(worst >= bound && sum / n as f64 >= 0.99999, "{key}");
    }
}

/// FairFace (ResNet-34) against onnxruntime f32 on the reference's own
/// faces: the crop boxes and pixels exact, the logits close, every argmax
/// (race, gender, age group) the same.
#[test]
fn faces_fairface_matches_reference() {
    use paddock_engine::gpu_model::face::{DevPicture, FaceDemography, demography_crop};
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| Golden::open(d).man["taps"].get("demo_logits").is_some())
        .collect();
    let Some(w) = weights("fairface-res34") else {
        common::missing("no FairFace weights under <models>/faces");
        return;
    };
    if dirs.is_empty() {
        common::missing("no FairFace goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    // FACES_DEMO_CLASS = f32 / f16 (the default)
    let class = match std::env::var("FACES_DEMO_CLASS").as_deref() {
        Ok("f32") => Class::F32,
        _ => Class::F16,
    };
    let net = FaceDemography::load(exec.clone(), &w, class).expect("fairface");
    let (mut n, mut box_diff, mut px_diff, mut px_n, mut worst, mut flips) =
        (0, 0, 0usize, 0usize, 0f32, 0);
    let t0 = std::time::Instant::now();
    for d in &dirs {
        let g = Golden::open(d);
        let det = g.faces();
        if det.is_empty() {
            continue;
        }
        let (bgr, wd, ht) = g.picture();
        let pic = DevPicture::upload(
            &exec,
            &Picture {
                data: &bgr,
                width: wd,
                height: ht,
                bgr: true,
            },
        )
        .expect("upload");
        let boxes: Vec<i32> = g
            .bytes("demo_box")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        for (i, f) in det.iter().enumerate() {
            let b = demography_crop(f.bbox, wd, ht).expect("box");
            if [b.0 as i32, b.1 as i32, b.2 as i32, b.3 as i32] != boxes[i * 4..i * 4 + 4] {
                box_diff += 1;
            }
        }
        let crops = net.crops(&pic, &det).expect("crops");
        let want = g.bytes("demo_crop");
        px_diff += crops.iter().zip(&want).filter(|(a, b)| a != b).count();
        px_n += want.len();
        let got = net.logits(&pic, &det).expect("logits");
        let wl = g.f32s("demo_logits");
        let am = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|x| x.0)
        };
        for (i, l) in got.iter().enumerate() {
            let r = &wl[i * 18..i * 18 + 18];
            for j in 0..18 {
                worst = worst.max((l[j] - r[j]).abs());
            }
            for (a, b) in [(0, 7), (7, 9), (9, 18)] {
                if am(&l[a..b]) != am(&r[a..b]) {
                    flips += 1;
                }
            }
            n += 1;
        }
    }
    eprintln!(
        "fairface ({class:?}, {:.0} MB): {n} faces, boxes {box_diff} differ, crops {px_diff}/{px_n} differ, \
         worst logit {worst:.2e}, {flips} argmax flips, {:.2} ms a face",
        net.weight_bytes as f64 / 1e6,
        t0.elapsed().as_secs_f64() * 1e3 / n as f64
    );
    assert_eq!(box_diff, 0);
    assert_eq!(px_diff, 0);
    assert!(flips == 0 && worst < if class == Class::F32 { 1e-3 } else { 5e-2 });
}

/// FaceAttribNet against PyTorch f32 on Qualcomm's checkpoint, on the
/// reference's own faces: the crop boxes and letterbox pixels exact, the
/// logits close, no head's decision (p > 0.5) flipped unless the reference
/// itself sits on the fence (its two logits within the class's tie band -
/// f16 activations move a logit by up to ~1e-2).
#[test]
fn faces_faceattribnet_matches_reference() {
    use paddock_engine::gpu_model::face::{DevPicture, FaceAttributes, attribute_crop};
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| Golden::open(d).man["taps"].get("attr_logits").is_some())
        .collect();
    let Some(w) = weights("faceattribnet") else {
        common::missing("no FaceAttribNet weights under <models>/faces");
        return;
    };
    if dirs.is_empty() {
        common::missing("no FaceAttribNet goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    // FACES_ATTR_CLASS = f32 / f16 (the default)
    let class = match std::env::var("FACES_ATTR_CLASS").as_deref() {
        Ok("f32") => Class::F32,
        _ => Class::F16,
    };
    let net = FaceAttributes::load(exec.clone(), &w, class).expect("faceattribnet");
    let (mut n, mut box_diff, mut px_diff, mut px_n, mut worst, mut flips) =
        (0, 0, 0usize, 0usize, 0f32, 0);
    let tie = if class == Class::F32 { 1e-4 } else { 2e-2 };
    let mut ties = 0;
    let t0 = std::time::Instant::now();
    for d in &dirs {
        let g = Golden::open(d);
        let det = g.faces();
        if det.is_empty() {
            continue;
        }
        let (bgr, wd, ht) = g.picture();
        let pic = DevPicture::upload(
            &exec,
            &Picture {
                data: &bgr,
                width: wd,
                height: ht,
                bgr: true,
            },
        )
        .expect("upload");
        let boxes: Vec<i32> = g
            .bytes("attr_box")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        for (i, f) in det.iter().enumerate() {
            let b = attribute_crop(f.bbox, wd, ht).expect("box");
            if [b.0 as i32, b.1 as i32, b.2 as i32, b.3 as i32] != boxes[i * 4..i * 4 + 4] {
                box_diff += 1;
            }
        }
        let crops = net.crops(&pic, &det).expect("crops");
        let want = g.bytes("attr_crop");
        px_diff += crops.iter().zip(&want).filter(|(a, b)| a != b).count();
        px_n += want.len();
        let got = net.logits(&pic, &det).expect("logits");
        let wl = g.f32s("attr_logits");
        for (i, l) in got.iter().enumerate() {
            for (h, lh) in l.iter().enumerate() {
                let r = &wl[(i * 5 + h) * 2..(i * 5 + h) * 2 + 2];
                worst = worst.max((lh[0] - r[0]).abs()).max((lh[1] - r[1]).abs());
                if (lh[1] > lh[0]) != (r[1] > r[0]) {
                    if (r[1] - r[0]).abs() > tie {
                        eprintln!("flip: head {h}, got {lh:?}, reference {r:?}");
                        flips += 1;
                    } else {
                        ties += 1;
                    }
                }
            }
            n += 1;
        }
    }
    eprintln!(
        "faceattribnet ({class:?}, {:.0} MB): {n} faces, boxes {box_diff} differ, crops {px_diff}/{px_n} differ, \
         worst logit {worst:.2e}, {flips} decision flips (+{ties} on a reference tie), {:.2} ms a face",
        net.weight_bytes as f64 / 1e6,
        t0.elapsed().as_secs_f64() * 1e3 / n as f64
    );
    assert_eq!(box_diff, 0);
    assert_eq!(px_diff, 0);
    assert!(flips == 0 && worst < if class == Class::F32 { 1e-3 } else { 5e-2 });
}

/// `FACES_POSE_CLASS` = f16 / tf32 / f32 (the default, the class they serve in):
/// the head-pose and gaze nets.
fn pose_class() -> Class {
    match std::env::var("FACES_POSE_CLASS").as_deref() {
        Ok("f16") => Class::F16,
        Ok("tf32") => Class::Tf32,
        _ => Class::F32,
    }
}

/// Head pose (yakhyo's 6-D regressors, every backbone) against PyTorch f32
/// on the upstream checkpoints: crop boxes and pixels exact, the 6-D
/// outputs close, the Euler angles within a fraction of a degree.
#[test]
fn faces_head_pose_matches_reference() {
    use paddock_engine::gpu_model::face::{DevPicture, FaceHeadPose, HeadPose, head_pose_crop};
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| Golden::open(d).man["taps"].get("pose6d_resnet18").is_some())
        .collect();
    if dirs.is_empty() {
        common::missing("no head-pose goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let class = pose_class();
    let mut ran = 0;
    for arch in [
        "resnet18",
        "resnet34",
        "resnet50",
        "mobilenetv2",
        "mobilenetv3_small",
        "mobilenetv3_large",
    ] {
        let Some(w) = weights(&format!("headpose-{}", arch.replace('_', "-"))) else {
            common::missing(&format!("no head-pose {arch} weights"));
            continue;
        };
        let net = FaceHeadPose::load(exec.clone(), &w, class).expect("headpose");
        let (mut n, mut box_diff, mut px_diff, mut worst, mut worst_deg) =
            (0, 0, 0usize, 0f32, 0f32);
        let t0 = std::time::Instant::now();
        for d in &dirs {
            let g = Golden::open(d);
            let det = g.faces();
            if det.is_empty() {
                continue;
            }
            let (bgr, wd, ht) = g.picture();
            let pic = DevPicture::upload(
                &exec,
                &Picture {
                    data: &bgr,
                    width: wd,
                    height: ht,
                    bgr: true,
                },
            )
            .expect("upload");
            if ran == 0 {
                let boxes: Vec<i32> = g
                    .bytes("pose_box")
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                for (i, f) in det.iter().enumerate() {
                    let b = head_pose_crop(f.bbox, wd, ht).expect("box");
                    if [b.0 as i32, b.1 as i32, b.2 as i32, b.3 as i32] != boxes[i * 4..i * 4 + 4] {
                        box_diff += 1;
                    }
                }
                let crops = net.crops(&pic, &det).expect("crops");
                px_diff += crops
                    .iter()
                    .zip(&g.bytes("pose_crop"))
                    .filter(|(a, b)| a != b)
                    .count();
            }
            let got = net.raw(&pic, &det).expect("pose");
            let want = g.f32s(&format!("pose6d_{arch}"));
            for (i, v) in got.iter().enumerate() {
                let r = &want[i * 6..i * 6 + 6];
                for j in 0..6 {
                    worst = worst.max((v[j] - r[j]).abs());
                }
                let (a, b) = (HeadPose::from_6d(v), HeadPose::from_6d(r));
                worst_deg = worst_deg
                    .max((a.pitch - b.pitch).abs())
                    .max((a.yaw - b.yaw).abs())
                    .max((a.roll - b.roll).abs());
                n += 1;
            }
        }
        eprintln!(
            "headpose {arch} ({class:?}, {:.0} MB): {n} faces, boxes {box_diff} differ, crops {px_diff} values differ, \
             worst 6-D {worst:.2e}, worst angle {worst_deg:.3} deg, {:.2} ms a face",
            net.weight_bytes as f64 / 1e6,
            t0.elapsed().as_secs_f64() * 1e3 / n as f64
        );
        assert_eq!(box_diff, 0);
        assert_eq!(px_diff, 0);
        // the F32 class is what serves these nets: f16 activations move the
        // light backbones' angles by degrees (reported, not gated)
        assert!(class != Class::F32 || worst_deg < 0.01, "{arch}");
        ran += 1;
    }
}

/// Gaze (yakhyo's Gaze360 bin classifiers, every backbone) against PyTorch
/// f32 on the upstream checkpoints: crop boxes and pixels exact, the logits
/// close, the angles within a fraction of a degree.
#[test]
fn faces_gaze_matches_reference() {
    use paddock_engine::gpu_model::face::{DevPicture, FaceGaze, Gaze, gaze_crop};
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| Golden::open(d).man["taps"].get("gaze_resnet18").is_some())
        .collect();
    if dirs.is_empty() {
        common::missing("no gaze goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let class = pose_class();
    let mut ran = 0;
    for arch in [
        "resnet18",
        "resnet34",
        "resnet50",
        "mobilenetv2",
        "mobileone_s0",
    ] {
        let Some(w) = weights(&format!("gaze-{}", arch.replace('_', "-"))) else {
            common::missing(&format!("no gaze {arch} weights"));
            continue;
        };
        let net = FaceGaze::load(exec.clone(), &w, class).expect("gaze");
        let (mut n, mut box_diff, mut px_diff, mut worst, mut worst_deg) =
            (0, 0, 0usize, 0f32, 0f32);
        let t0 = std::time::Instant::now();
        for d in &dirs {
            let g = Golden::open(d);
            let det = g.faces();
            if det.is_empty() {
                continue;
            }
            let (bgr, wd, ht) = g.picture();
            let pic = DevPicture::upload(
                &exec,
                &Picture {
                    data: &bgr,
                    width: wd,
                    height: ht,
                    bgr: true,
                },
            )
            .expect("upload");
            if ran == 0 {
                let boxes: Vec<i32> = g
                    .bytes("gaze_box")
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                for (i, f) in det.iter().enumerate() {
                    let b = gaze_crop(f.bbox, wd, ht).expect("box");
                    if [b.0 as i32, b.1 as i32, b.2 as i32, b.3 as i32] != boxes[i * 4..i * 4 + 4] {
                        box_diff += 1;
                    }
                }
                let crops = net.crops(&pic, &det).expect("crops");
                px_diff += crops
                    .iter()
                    .zip(&g.bytes("gaze_crop"))
                    .filter(|(a, b)| a != b)
                    .count();
            }
            let got = net.logits(&pic, &det).expect("gaze");
            let want = g.f32s(&format!("gaze_{arch}"));
            for (i, v) in got.iter().enumerate() {
                let r = &want[i * 180..i * 180 + 180];
                for j in 0..180 {
                    worst = worst.max((v[j] - r[j]).abs());
                }
                let (a, b) = (Gaze::from_logits(v), Gaze::from_logits(r));
                worst_deg = worst_deg
                    .max((a.pitch - b.pitch).abs().to_degrees())
                    .max((a.yaw - b.yaw).abs().to_degrees());
                n += 1;
            }
        }
        eprintln!(
            "gaze {arch} ({class:?}, {:.0} MB): {n} faces, boxes {box_diff} differ, crops {px_diff} values differ, \
             worst logit {worst:.2e}, worst angle {worst_deg:.3} deg, {:.2} ms a face",
            net.weight_bytes as f64 / 1e6,
            t0.elapsed().as_secs_f64() * 1e3 / n as f64
        );
        assert_eq!(box_diff, 0);
        assert_eq!(px_diff, 0);
        // the F32 class is what serves these nets: f16 activations move the
        // light backbones' angles by degrees (reported, not gated)
        assert!(class != Class::F32 || worst_deg < 0.01, "{arch}");
        ran += 1;
    }
}

/// PIPNet (WFLW-98, 300W+CelebA-68) against PyTorch f32 on the checkpoints,
/// decoded through the cut's own table: crop boxes and pixels exact, every
/// landmark's argmax cell the reference's (a flipped cell moves a landmark
/// by an eighth of the crop), the landmarks within a hundredth of a pixel.
#[test]
fn faces_pipnet_matches_reference() {
    use paddock_engine::gpu_model::face::{DevPicture, FaceLandmarks, landmark_crop};
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| Golden::open(d).man["taps"].get("pip98").is_some())
        .collect();
    if dirs.is_empty() {
        common::missing("no PIPNet goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let class = pose_class();
    for (lms, name) in [
        (98, "pipnet-r18-wflw-98"),
        (68, "pipnet-r18-300w-celeba-68"),
    ] {
        let Some(w) = weights(name) else {
            common::missing(&format!("no {name} weights"));
            continue;
        };
        let net = FaceLandmarks::load(exec.clone(), &w, class).expect("pipnet");
        assert_eq!(net.points, lms);
        let (mut n, mut box_diff, mut px_diff, mut worst) = (0, 0, 0usize, 0f32);
        let t0 = std::time::Instant::now();
        for d in &dirs {
            let g = Golden::open(d);
            let det = g.faces();
            if det.is_empty() {
                continue;
            }
            let (bgr, wd, ht) = g.picture();
            let pic = DevPicture::upload(
                &exec,
                &Picture {
                    data: &bgr,
                    width: wd,
                    height: ht,
                    bgr: true,
                },
            )
            .expect("upload");
            if lms == 98 {
                let boxes: Vec<i32> = g
                    .bytes("pip_box")
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                for (i, f) in det.iter().enumerate() {
                    let b = landmark_crop(f.bbox, wd, ht).expect("box");
                    if [b.0 as i32, b.1 as i32, b.2 as i32, b.3 as i32] != boxes[i * 4..i * 4 + 4] {
                        box_diff += 1;
                    }
                }
                let crops = net.crops(&pic, &det).expect("crops");
                px_diff += crops
                    .iter()
                    .zip(&g.bytes("pip_crop"))
                    .filter(|(a, b)| a != b)
                    .count();
            }
            let got = net.landmarks(&pic, &det).expect("landmarks");
            let want = g.f32s(&format!("pip{lms}"));
            for (i, pts) in got.iter().enumerate() {
                for (p, xy) in pts.iter().enumerate() {
                    let b = (i * lms + p) * 2;
                    worst = worst
                        .max((xy[0] - want[b]).abs())
                        .max((xy[1] - want[b + 1]).abs());
                }
                n += 1;
            }
        }
        eprintln!(
            "pipnet {lms} ({class:?}, {:.0} MB): {n} faces, boxes {box_diff} differ, crops {px_diff} values differ, \
             worst landmark {worst:.4} px, {:.2} ms a face",
            net.weight_bytes as f64 / 1e6,
            t0.elapsed().as_secs_f64() * 1e3 / n as f64
        );
        assert_eq!(box_diff, 0);
        assert_eq!(px_diff, 0);
        assert!(class != Class::F32 || worst < 0.01, "pipnet {lms}");
    }
}

/// MediaPipe Face Mesh (468) and Face Landmarker (478) against yakhyo's
/// PyTorch ports, f32, on UniFace's ROI: the ROI matrices equal to the
/// last bit (cv2's getRotationMatrix2D), the warped crops bit-identical,
/// the points within a hundredth of a crop pixel, the presence logit close.
#[test]
fn faces_mesh_matches_reference() {
    use paddock_engine::gpu_model::face::{DevPicture, FaceMesh, mesh_matrix, mesh_roi};
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| Golden::open(d).man["taps"].get("mesh468").is_some())
        .collect();
    if dirs.is_empty() {
        common::missing("no face-mesh goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let class = pose_class();
    for (pts, side, name) in [
        (468, 192, "facemesh-468"),
        (478, 256, "face-landmarker-478"),
    ] {
        let Some(w) = weights(name) else {
            common::missing(&format!("no {name} weights"));
            continue;
        };
        let net = FaceMesh::load(exec.clone(), &w, class).expect("face mesh");
        assert_eq!(net.points, pts);
        let (mut n, mut m_diff, mut px_diff, mut worst, mut worst_score) =
            (0, 0, 0usize, 0f32, 0f32);
        let t0 = std::time::Instant::now();
        for d in &dirs {
            let g = Golden::open(d);
            let det = g.faces();
            if det.is_empty() {
                continue;
            }
            let (bgr, wd, ht) = g.picture();
            let pic = DevPicture::upload(
                &exec,
                &Picture {
                    data: &bgr,
                    width: wd,
                    height: ht,
                    bgr: true,
                },
            )
            .expect("upload");
            let want_m = g.f64s(&format!("mesh_m{side}"));
            for (i, f) in det.iter().enumerate() {
                if mesh_matrix(mesh_roi(f), side) != want_m[i * 6..i * 6 + 6] {
                    m_diff += 1;
                }
            }
            let crops = net.crops(&pic, &det).expect("crops");
            px_diff += crops
                .iter()
                .zip(&g.bytes(&format!("mesh_crop{side}")))
                .filter(|(a, b)| a != b)
                .count();
            let got = net.raw(&pic, &det).expect("mesh");
            let want = g.f32s(&format!("mesh{pts}"));
            let row = 3 * pts + 1;
            for (i, (p, s)) in got.iter().enumerate() {
                let r = &want[i * row..(i + 1) * row];
                for j in 0..3 * pts {
                    // x and y; z is relative depth on the same scale
                    worst = worst.max((p[j] - r[j]).abs());
                }
                worst_score = worst_score.max((s - r[3 * pts]).abs());
                n += 1;
            }
        }
        eprintln!(
            "mesh {pts} ({class:?}, {:.0} MB): {n} faces, matrices {m_diff} differ, crops {px_diff} values differ, \
             worst point {worst:.4} crop px, worst score logit {worst_score:.2e}, {:.2} ms a face",
            net.weight_bytes as f64 / 1e6,
            t0.elapsed().as_secs_f64() * 1e3 / n as f64
        );
        assert_eq!(m_diff, 0);
        assert_eq!(px_diff, 0);
        assert!(
            class != Class::F32 || (worst < 0.01 && worst_score < 1e-3),
            "mesh {pts}"
        );
    }
}

/// BiSeNet face parsing (ResNet-18 / 34, CelebAMask-HQ) against PyTorch f32
/// on the checkpoints: the ROI matrices equal, the crops bit-identical, the
/// head's logits close, the 512 x 512 class masks equal but for pixels on a
/// class boundary where the reference's own top two logits nearly tie.
#[test]
fn faces_parsing_matches_reference() {
    use paddock_engine::gpu_model::face::{
        DevPicture, FaceParsing, PARSE_SIDE, mesh_matrix, parsing_roi,
    };
    let dirs: Vec<PathBuf> = golden_dirs()
        .into_iter()
        .filter(|d| {
            Golden::open(d).man["taps"]
                .get("parse_mask_resnet18")
                .is_some()
        })
        .collect();
    if dirs.is_empty() {
        common::missing("no parsing goldens");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let class = pose_class();
    let px = PARSE_SIDE * PARSE_SIDE;
    for arch in ["resnet18", "resnet34"] {
        let Some(w) = weights(&format!("parsing-bisenet-{arch}")) else {
            common::missing(&format!("no parsing {arch} weights"));
            continue;
        };
        let net = FaceParsing::load(exec.clone(), &w, class).expect("bisenet");
        let (mut n, mut m_diff, mut crop_diff, mut mask_diff) = (0, 0, 0usize, 0usize);
        let t0 = std::time::Instant::now();
        for d in &dirs {
            let g = Golden::open(d);
            let det = g.faces();
            if det.is_empty() {
                continue;
            }
            let (bgr, wd, ht) = g.picture();
            let pic = DevPicture::upload(
                &exec,
                &Picture {
                    data: &bgr,
                    width: wd,
                    height: ht,
                    bgr: true,
                },
            )
            .expect("upload");
            if arch == "resnet18" {
                let want_m = g.f64s("parse_m");
                for (i, f) in det.iter().enumerate() {
                    let (cx, cy, side) = parsing_roi(f);
                    if mesh_matrix((cx, cy, side, 0.0), PARSE_SIDE) != want_m[i * 6..i * 6 + 6] {
                        m_diff += 1;
                    }
                }
                let crops = net.crops(&pic, &det).expect("crops");
                crop_diff += crops
                    .iter()
                    .zip(&g.bytes("parse_crop"))
                    .filter(|(a, b)| a != b)
                    .count();
            }
            let got = net.parse(&pic, &det).expect("parse");
            let want = g.bytes(&format!("parse_mask_{arch}"));
            for (i, p) in got.iter().enumerate() {
                mask_diff += p
                    .mask
                    .iter()
                    .zip(&want[i * px..(i + 1) * px])
                    .filter(|(a, b)| a != b)
                    .count();
                n += 1;
            }
        }
        let frac = mask_diff as f64 / (n * px) as f64;
        eprintln!(
            "parsing {arch} ({class:?}, {:.0} MB): {n} faces, matrices {m_diff} differ, crops {crop_diff} values differ, \
             mask pixels {mask_diff} differ ({:.1e}), {:.2} ms a face",
            net.weight_bytes as f64 / 1e6,
            frac,
            t0.elapsed().as_secs_f64() * 1e3 / n as f64
        );
        assert_eq!(m_diff, 0);
        assert_eq!(crop_diff, 0);
        // the reference's own ONNX export differs on ~3e-7 of the pixels
        assert!(class != Class::F32 || frac < 1e-5, "parsing {arch}");
    }
}
