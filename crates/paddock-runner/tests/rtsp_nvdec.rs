//! A camera end to end: the RTSP client against a live stream, its access
//! units through NVDEC, every picture bit-identical to libavcodec's decode of
//! the same clip (the NVDEC goldens, `<models>/faces-eval/video`). The camera
//! is `PADDOCK_RTSP_FIXTURE` (e.g. `rtsp://viewer:secret@127.0.0.1:8554`, a
//! stand-in camera serving those goldens); gated on it, a CUDA
//! device with NVDEC and a pack with slot 1034.

use std::path::PathBuf;
use std::sync::Arc;

use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu::video::{Codec, VideoDecoder, available};
use paddock_runner::rtsp::{self, Session, Timeouts};

fn goldens() -> Option<PathBuf> {
    let root = std::env::var_os("PADDOCK_MODELS")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("paddock/models")))?;
    let d = root.join("faces-eval").join("video");
    d.is_dir().then_some(d)
}

#[tokio::test(flavor = "multi_thread")]
async fn rtsp_frames_decode_bit_identical() {
    let (Some(base), Some(dir)) = (std::env::var("PADDOCK_RTSP_FIXTURE").ok(), goldens()) else {
        eprintln!("SKIP: no PADDOCK_RTSP_FIXTURE / video goldens");
        return;
    };
    if !available() {
        eprintln!("SKIP: no NVDEC");
        return;
    }
    let exec = Arc::new(GpuExecutor::with_pack(0, None).expect("gpu"));
    let mut clips: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("goldens")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("manifest.json").exists())
        .collect();
    clips.sort();
    let mut failed = Vec::new();
    for c in clips {
        let name = c.file_name().expect("clip").to_string_lossy().into_owned();
        let man: serde_json::Value =
            serde_json::from_slice(&std::fs::read(c.join("manifest.json")).expect("clip"))
                .expect("clip");
        let (w, h, n) = (
            man["width"].as_u64().expect("w") as usize,
            man["height"].as_u64().expect("h") as usize,
            man["frames"].as_u64().expect("n") as usize,
        );
        let want = std::fs::read(c.join("frames.rgb")).expect("clip");
        let t0 = std::time::Instant::now();
        let mut s = Session::open(&format!("{base}/{name}"), Timeouts::default())
            .await
            .expect("open");
        let opened = t0.elapsed();
        let codec = match s.described.codec {
            rtsp::Codec::H264 => Codec::H264,
            rtsp::Codec::H265 => Codec::Hevc,
        };
        let mut dec = VideoDecoder::new(exec.clone(), codec).expect("decoder");
        let mut frames = Vec::new();
        let mut ts = rtsp::Unwrap::default();
        while frames.len() < n {
            let au = s.next().await.expect("unit");
            let pts = ts.next(au.timestamp);
            frames.extend(dec.decode(&au.data, pts).expect("decode"));
        }
        let unwrap = s.stats();
        s.teardown().await;
        let mut diff = 0usize;
        for (k, f) in frames.iter().take(n).enumerate() {
            let got = exec.to_host_u8_len(&f.rgb, w * h * 3).expect("readback");
            diff += got
                .iter()
                .zip(&want[k * w * h * 3..][..w * h * 3])
                .filter(|(a, b)| a != b)
                .count();
        }
        eprintln!(
            "{name}: opened in {:.0} ms, {n} frames, {} packets, {} lost, {diff} values differ",
            opened.as_secs_f64() * 1e3,
            unwrap.packets,
            unwrap.lost
        );
        if diff != 0 {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
