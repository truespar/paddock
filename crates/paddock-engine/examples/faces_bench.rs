//! The faces lane's timing over a picture list, the same scope as the rival
//! script's (decoding outside the clock, results back on the host):
//!
//!   detect     one picture a call
//!   detect@N   every picture in one call
//!   embed      every face of a picture in one call (crops batched)
//!   analyze    detect + embed a picture at a time
//!
//! `cargo run --release -p paddock-engine --features static-pack --example
//! faces_bench -- <list> <retinaface dir> <adaface dir>`

use std::path::PathBuf;
use std::time::Instant;

use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::face::{Class, FaceDetector, FaceRecognizer, Picture};

/// `FACES_DET_CLASS` = f16 / tf32 / f32 (the default)
fn det_class() -> Class {
    match std::env::var("FACES_DET_CLASS").as_deref() {
        Ok("f16") => Class::F16,
        Ok("tf32") => Class::Tf32,
        _ => Class::F32,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let list = std::fs::read_to_string(&args[1]).expect("list");
    let pack = std::env::var_os("PADDOCK_PACK").map(PathBuf::from);
    let exec = std::sync::Arc::new(GpuExecutor::with_pack(0, pack.as_deref()).expect("gpu"));
    let det =
        FaceDetector::load(exec.clone(), &PathBuf::from(&args[2]), det_class()).expect("detector");
    let rec = FaceRecognizer::load(exec.clone(), &PathBuf::from(&args[3]), 100, Class::F16)
        .expect("recognizer");
    let pics: Vec<(Vec<u8>, usize, usize)> = list
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|p| {
            let im = paddock_jpeg::decode_rgb(&std::fs::read(p.trim()).ok()?, 1 << 28).ok()?;
            Some((im.rgb, im.width, im.height))
        })
        .collect();
    let views: Vec<Picture<'_>> = pics
        .iter()
        .map(|(d, w, h)| Picture {
            data: d,
            width: *w,
            height: *h,
            bgr: false,
        })
        .collect();
    let reps = 3;
    let clock = |f: &mut dyn FnMut()| {
        f();
        (0..reps)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let faces: Vec<_> = views
        .iter()
        .map(|p| {
            det.detect(std::slice::from_ref(p))
                .expect("detect")
                .remove(0)
        })
        .collect();
    let nf: usize = faces.iter().map(Vec::len).sum();
    let t_det = clock(&mut || {
        for p in &views {
            det.detect(std::slice::from_ref(p)).expect("detect");
        }
    });
    let t_batch = clock(&mut || {
        for c in views.chunks(16) {
            det.detect(c).expect("detect");
        }
    });
    let t_emb = clock(&mut || {
        for (p, f) in views.iter().zip(&faces) {
            rec.embed(p, f).expect("embed");
        }
    });
    let t_all = clock(&mut || {
        for p in &views {
            let f = det
                .detect(std::slice::from_ref(p))
                .expect("detect")
                .remove(0);
            rec.embed(p, &f).expect("embed");
        }
    });
    let n = views.len() as f64;
    println!(
        "{{\"pictures\": {}, \"faces\": {nf}, \"detect_ms_per_picture\": {:.3}, \"detect@16_ms_per_picture\": {:.3}, \"embed_ms_per_face\": {:.3}, \"analyze_ms_per_picture\": {:.3}}}",
        views.len(),
        1e3 * t_det / n,
        1e3 * t_batch / n,
        1e3 * t_emb / nf as f64,
        1e3 * t_all / n
    );
}
