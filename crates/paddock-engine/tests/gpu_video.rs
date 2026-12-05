//! NVDEC + slot 1034 against libavcodec, on the goldens
//! `<models>/faces-eval/video/<clip>/` (stream, its access units, every
//! picture as RGB - libavcodec's planes through an f32 replica of the
//! conversion): H.264 and H.265, I/P and B-frame GOPs, 360p to 1080p
//! (1088-row coded pictures cropped), BT.601 / BT.709 / unsignalled, limited
//! and full range. The decode is exact by the codec spec and the conversion
//! by construction, so the bar is bit-identical. Gated on a CUDA device with
//! NVDEC, a built pack and the goldens.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use paddock_engine::gpu::video::{Codec, Matrix, VideoDecoder, available};

fn clips() -> Vec<PathBuf> {
    let Some(root) = common::model_roots()
        .iter()
        .map(|r| r.join("faces-eval").join("video"))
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

/// This process's CPU time (user + system) in ms, from /proc (Linux only).
fn cpu_ms() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/stat").ok()?;
    let f: Vec<&str> = s.rsplit_once(')')?.1.split_whitespace().collect();
    let ticks: f64 = f.get(11)?.parse::<f64>().ok()? + f.get(12)?.parse::<f64>().ok()?;
    // USER_HZ is 100 on every Linux the engine runs on
    Some(ticks * 10.0)
}

fn packets(bytes: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut at = 0;
    while at + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("len")) as usize;
        out.push(&bytes[at + 4..at + 4 + n]);
        at += 4 + n;
    }
    out
}

#[test]
fn nvdec_frames_match_libavcodec() {
    let clips = clips();
    if clips.is_empty() {
        common::missing("no video goldens");
        return;
    }
    if !available() {
        common::missing("no NVDEC on this machine");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let mut failed = Vec::new();
    for dir in &clips {
        let name = dir
            .file_name()
            .expect("clip")
            .to_string_lossy()
            .into_owned();
        let man: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).expect("clip"))
                .expect("clip");
        let codec = match man["codec"].as_str() {
            Some("h264") => Codec::H264,
            _ => Codec::Hevc,
        };
        let (w, h) = (
            man["width"].as_u64().expect("clip") as usize,
            man["height"].as_u64().expect("clip") as usize,
        );
        let n = man["frames"].as_u64().expect("clip") as usize;
        let want = std::fs::read(dir.join("frames.rgb")).expect("clip");
        let data = std::fs::read(dir.join("packets.bin")).expect("clip");
        let aus = packets(&data);
        let mut dec = VideoDecoder::new(exec.clone(), codec).expect("decoder");
        let t0 = Instant::now();
        let c0 = cpu_ms();
        let mut frames = Vec::new();
        for (i, au) in aus.iter().enumerate() {
            frames.extend(dec.decode(au, i as i64).expect("decode"));
        }
        frames.extend(dec.flush().expect("flush"));
        let secs = t0.elapsed().as_secs_f64();
        let cpu = c0
            .zip(cpu_ms())
            .map(|(a, b)| (b - a) / frames.len().max(1) as f64);
        // each picture carries the pts its unit was fed with (callers match
        // pictures back to units by it)
        let mut pts: Vec<i64> = frames.iter().map(|f| f.pts).collect();
        pts.sort_unstable();
        pts.dedup();
        let pts_ok =
            pts.len() == frames.len() && pts.iter().all(|&p| p >= 0 && (p as usize) < aus.len());
        let info = dec.info().expect("a sequence");
        let full = man["full_range"].as_bool().expect("clip");
        let matrix = Matrix::from_vui(man["matrix_code"].as_u64().expect("clip") as u8, h);
        let mut diff = 0usize;
        let mut worst = 0u8;
        for (k, f) in frames.iter().enumerate() {
            let got = exec.to_host_u8_len(&f.rgb, w * h * 3).expect("readback");
            let exp = &want[k * w * h * 3..][..w * h * 3];
            for (a, b) in got.iter().zip(exp) {
                if a != b {
                    diff += 1;
                    worst = worst.max(a.abs_diff(*b));
                }
            }
        }
        eprintln!(
            "{name}: {}/{n} frames {}x{} ({:?}, {:?} {}), {diff} values differ (max {worst}), {:.0} frames/s, {} CPU-ms/frame",
            frames.len(),
            info.width,
            info.height,
            info.codec,
            info.matrix,
            if info.full_range { "full" } else { "limited" },
            frames.len() as f64 / secs,
            cpu.map_or("-".into(), |c| format!("{c:.2}"))
        );
        if frames.len() != n
            || (info.width, info.height) != (w, h)
            || info.full_range != full
            || info.matrix != matrix
            || diff != 0
            || !pts_ok
        {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "clips off: {failed:?}");
}
