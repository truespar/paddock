//! Video content parts on a tower that embeds frame PAIRS (Muse Glimmer
//! 1.5), in three spellings: decoded frames (`input_video.frames`, the
//! embedding lane's transport), an MP4 / QuickTime file (`video_url` or
//! `video` with a data URL - what Meta's own client and vLLM send; decoded
//! on the GPU's video engine, `crate::video_mp4`), and vLLM's frame list
//! (`data:video/jpeg;base64,<frame>,<frame>,...`). Everything after the
//! source is the checkpoint processor's: which frames it samples, the size
//! each pair is stretched to, and the prompt it lays out around the pairs.
//!
//! Reference: transformers' `MuseGlimmerVideoProcessor.sample_frames` and
//! `MuseGlimmerProcessor.replace_video_token`; Meta's own runtime samples
//! and stamps the same frames (`muse_glimmer_video_sampling.h`).
//!
//! A video's `<|video|>` slot expands to
//!
//!   <|vid_start|> Time: 0.0s [pair 0] <|vid_frame_separator|> Time: 1.0s
//!   [pair 1] ... Time: T.Ts [pair n-1] <|vid_end|>
//!
//! with each pair's rows spliced by the engine (`MmChunk::VideoPair`) and the
//! rest real tokens the model reads.

use std::sync::Arc;

use paddock_engine::generator::VideoBudget;
use paddock_engine::service::{MmChunk, PairRef, PairSource, video_pair_key};

use crate::video_mp4::PairPlace;
use serde::Deserialize;

/// The processor's markers and stamp (`processing_muse_glimmer.py`,
/// `video_processor.frame_timestamp_format`).
const VID_START: &str = "<|vid_start|>";
const VID_SEP: &str = "<|vid_frame_separator|>";
const VID_END: &str = "<|vid_end|>";
/// The token the chat template renders once per video part.
pub(crate) const VIDEO_PAD: &str = "<|video|>";

/// Frames one request may list - a whole movie at its own rate is welcome
/// (only the sampled ones are decoded), but not an unbounded list. Meta's
/// runtime caps the source scan at the same 18,000.
const MAX_SOURCE_FRAMES: usize = 18_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Video {
    frames: Vec<Frame>,
    /// the frames' own rate; when absent it comes from the timestamps, and
    /// frames with neither are taken as already sampled at the processor's
    /// rate
    #[serde(default)]
    fps: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    image_url: String,
    #[serde(default)]
    timestamp: Option<f64>,
}

/// The refusal of a video source this server does not read.
pub(crate) const NO_VIDEO_FILES: &str = "a video comes as a data: URL of an MP4 / QuickTime \
     file (H.264 or H.265), as vLLM's data:video/jpeg frame list, or as decoded frames in an \
     input_video part ({\"type\": \"input_video\", \"input_video\": {\"frames\": \
     [{\"image_url\": \"data:image/jpeg;base64,...\", \"timestamp\": 0.0}, ...]}}) - \
     the server does not fetch remote URLs";

/// The refusal on an endpoint whose tower takes no video.
pub(crate) const NO_VIDEO: &str = "this model takes no video input (Muse Glimmer 1.5 with its \
     vision companion does: sampled frames as an input_video part)";

/// Every video part of a request, expanded: the `<|video|>` pad and one
/// group per part, in render order - or None when there are none.
pub(crate) fn expand_all(
    model: &crate::serving::ServingModel,
    messages: &[serde_json::Value],
) -> Result<Option<(u32, Vec<Vec<MmChunk>>)>, String> {
    let parts = find_videos(messages);
    if parts.is_empty() {
        return Ok(None);
    }
    let budget = model.engine.video_budget().ok_or(NO_VIDEO)?;
    let pad = model
        .tokenizer
        .token_to_id(VIDEO_PAD)
        .ok_or("the vocab has no <|video|> token")?;
    let tok = |s: &str| model.tokenizer.encode(s).map_err(|e| e.to_string());
    let run = || {
        parts
            .iter()
            .map(|p| expand(p, budget, &tok))
            .collect::<Result<Vec<_>, _>>()
    };
    // a clip decodes for seconds: off the async worker's back
    let groups = if tokio::runtime::Handle::try_current().is_ok() {
        tokio::task::block_in_place(run)?
    } else {
        run()?
    };
    Ok(Some((pad, groups)))
}

/// True when a content part is a video: `input_video`, `video_url` or
/// `video`, by type or by key (the chat template's own condition).
pub(crate) fn is_video_part(p: &serde_json::Value) -> bool {
    ["input_video", "video_url", "video"]
        .iter()
        .any(|k| p.get(k).is_some() || p.get("type").and_then(|t| t.as_str()) == Some(k))
}

/// The video parts of a request, in render order.
pub(crate) fn find_videos(messages: &[serde_json::Value]) -> Vec<&serde_json::Value> {
    messages
        .iter()
        .filter_map(|m| m.get("content").and_then(|c| c.as_array()))
        .flatten()
        .filter(|p| is_video_part(p))
        .collect()
}

/// A `video_url` / `video` part's URL (the string itself or `{url}`).
fn video_url(part: &serde_json::Value) -> Option<&str> {
    ["video_url", "video"]
        .iter()
        .find_map(|k| part.get(k))
        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
}

fn parse(part: &serde_json::Value) -> Result<Video, String> {
    let value = part
        .get("input_video")
        .ok_or("an input_video part needs input_video.frames")?;
    let video: Video =
        serde_json::from_value(value.clone()).map_err(|e| format!("input_video: {e}"))?;
    if video.frames.is_empty() || video.frames.len() > MAX_SOURCE_FRAMES {
        return Err(format!("input_video needs 1..={MAX_SOURCE_FRAMES} frames"));
    }
    if let Some(f) = video.fps
        && !(f.is_finite() && f > 0.0 && f <= 1000.0)
    {
        return Err("input_video.fps must be a frame rate in (0, 1000]".into());
    }
    let stamped = video
        .frames
        .iter()
        .filter(|f| f.timestamp.is_some())
        .count();
    if stamped != 0 && stamped != video.frames.len() {
        return Err("supply a timestamp for every input_video frame or for none".into());
    }
    let mut prev: Option<f64> = None;
    for t in video.frames.iter().filter_map(|f| f.timestamp) {
        if !t.is_finite() || !(0.0..86_400.0).contains(&t) || prev.is_some_and(|p| t <= p) {
            return Err(
                "input_video timestamps must be finite, increasing seconds in [0, 86400)".into(),
            );
        }
        prev = Some(t);
    }
    Ok(video)
}

/// One video part's expansion: the chunks that replace its `<|video|>` slot.
/// `tok` encodes text with the model's special tokens.
pub(crate) fn expand(
    part: &serde_json::Value,
    budget: VideoBudget,
    tok: &dyn Fn(&str) -> Result<Vec<u32>, String>,
) -> Result<Vec<MmChunk>, String> {
    if part.get("input_video").is_some() {
        return lay_out(frames_pairs(parse(part)?, budget)?, tok);
    }
    let url = video_url(part).ok_or(NO_VIDEO_FILES)?;
    let (meta, data) = url
        .strip_prefix("data:")
        .and_then(|r| r.split_once(','))
        .ok_or(NO_VIDEO_FILES)?;
    let mime = meta.strip_suffix(";base64").ok_or(NO_VIDEO_FILES)?;
    match mime {
        // vLLM's frame list: each comma-separated piece one JPEG, taken as
        // the processor's own samples
        "video/jpeg" => {
            let frames = data
                .split(',')
                .map(|b| Frame {
                    image_url: format!("data:image/jpeg;base64,{b}"),
                    timestamp: None,
                })
                .collect::<Vec<_>>();
            if frames.len() > MAX_SOURCE_FRAMES {
                return Err(format!("a video takes at most {MAX_SOURCE_FRAMES} frames"));
            }
            lay_out(frames_pairs(Video { frames, fps: None }, budget)?, tok)
        }
        "video/mp4" | "video/quicktime" | "video/x-m4v" | "application/mp4" => {
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data)
                .map_err(|e| format!("video data URL: {e}"))?;
            // streamed: the layout from the container, the frames decoded
            // while the tower works (and not at all for rows the cache holds)
            let clip = crate::video_mp4::open(bytes, budget)?;
            let source: Arc<dyn PairSource> = clip.source;
            lay_out_keyed(&clip.places, &source, tok)
        }
        _ => Err(NO_VIDEO_FILES.into()),
    }
}

/// The processor's prompt around a clip's pairs (each pair's frames, its
/// size and its timestamp). Each pair goes with its store key, digested
/// here rather than on the engine thread.
fn lay_out(
    pairs: crate::video_mp4::Pairs,
    tok: &dyn Fn(&str) -> Result<Vec<u32>, String>,
) -> Result<Vec<MmChunk>, String> {
    let mut out = Vec::with_capacity(2 * pairs.len() + 1);
    for (g, (frames, w, h, t)) in pairs.into_iter().enumerate() {
        out.push(MmChunk::Text(tok(&stamp(g, t))?));
        let key = Some(video_pair_key(&frames[0], &frames[1], w, h));
        out.push(MmChunk::VideoPair {
            frames,
            w,
            h,
            key,
            source: None,
        });
    }
    out.push(MmChunk::Text(tok(VID_END)?));
    Ok(out)
}

/// A pair's lead-in: the opening marker or the separator, then its time.
fn stamp(g: usize, t: f64) -> String {
    let lead = if g == 0 { VID_START } else { VID_SEP };
    format!("{lead}Time: {t:.1}s")
}

/// [`lay_out`] for a streamed clip: the same prompt, each pair by its key,
/// its frames left to `source`.
fn lay_out_keyed(
    places: &[PairPlace],
    source: &Arc<dyn PairSource>,
    tok: &dyn Fn(&str) -> Result<Vec<u32>, String>,
) -> Result<Vec<MmChunk>, String> {
    let mut out = Vec::with_capacity(2 * places.len() + 1);
    for (g, p) in places.iter().enumerate() {
        out.push(MmChunk::Text(tok(&stamp(g, p.t))?));
        out.push(MmChunk::VideoPair {
            frames: [Vec::new(), Vec::new()],
            w: p.w,
            h: p.h,
            key: Some(p.key),
            source: Some(PairRef {
                source: source.clone(),
                index: g,
            }),
        });
    }
    out.push(MmChunk::Text(tok(VID_END)?));
    Ok(out)
}

/// The decoded-frames source: the processor's plan over the frames given,
/// decoded and sized.
fn frames_pairs(video: Video, budget: VideoBudget) -> Result<crate::video_mp4::Pairs, String> {
    let n = video.frames.len();
    // the source rate: given, else what the timestamps say, else the frames
    // are the processor's own samples
    let src_fps = video.fps.unwrap_or_else(|| {
        match (video.frames[0].timestamp, video.frames[n - 1].timestamp) {
            (Some(a), Some(b)) if n > 1 && b > a => (n - 1) as f64 / (b - a),
            _ => budget.fps,
        }
    });
    let idx = frame_plan(n, src_fps, budget);
    let time = |i: usize| video.frames[i].timestamp.unwrap_or(i as f64 / src_fps);

    // decode the sampled frames only, each straight to the pair size (the
    // processor's LANCZOS from the decoded frame - the engine's own resize
    // is then the identity), so a long video never holds its full-size
    // frames at once
    let mut uniq: Vec<usize> = idx.clone();
    uniq.dedup();
    let decoded = decode_frames(&video, &uniq, budget)?;
    let frame = |i: usize| -> &(Vec<u8>, usize, usize) {
        &decoded[uniq.binary_search(&i).expect("sampled frame decoded")]
    };

    Ok(idx
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[i0, i1]| {
            let (a, w, h) = frame(i0);
            let (b, ..) = frame(i1);
            ([a.clone(), b.clone()], *w, *h, time(i0))
        })
        .collect())
}

/// Which of `n` frames at `src_fps` become the pairs. Frames already at (or
/// under) the processor's rate are its samples: every one is kept and an odd
/// count gets its last frame again - the processor's own pad when it samples
/// nothing. Denser frames (a movie at its own rate) go through the
/// processor's sampler.
fn frame_plan(n: usize, src_fps: f64, budget: VideoBudget) -> Vec<usize> {
    let want = (n as f64 * budget.fps / src_fps) as usize;
    if want >= n && n <= budget.max_frames as usize {
        let mut v: Vec<usize> = (0..n).collect();
        if n % 2 == 1 {
            v.push(n - 1);
        }
        v
    } else {
        budget.sample(n, src_fps)
    }
}

/// Decode frames `uniq` (sorted) and stretch each onto the pair grid, on a
/// few scoped threads - JPEG decode and the resize are host work that would
/// otherwise run frame after frame on the request.
fn decode_frames(
    video: &Video,
    uniq: &[usize],
    budget: VideoBudget,
) -> Result<Vec<(Vec<u8>, usize, usize)>, String> {
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 8)
        .min(uniq.len().max(1));
    let per = uniq.len().div_ceil(workers);
    let parts: Vec<Result<Vec<(Vec<u8>, usize, usize, usize, usize)>, String>> =
        std::thread::scope(|s| {
            let hs: Vec<_> = uniq
                .chunks(per.max(1))
                .map(|chunk| {
                    s.spawn(move || {
                        chunk
                            .iter()
                            .map(|&i| {
                                let (rgb, w, h) =
                                    crate::reference_image::decode_image_url_reference_limited(
                                        &video.frames[i].image_url,
                                        u64::MAX,
                                    )
                                    .map_err(|e| format!("input_video frame {i}: {e}"))?;
                                let (tw, th) = budget.frame_px(w as u32, h as u32);
                                let (tw, th) = (tw as usize, th as usize);
                                let rgb = paddock_engine::pillow::resize_rgb8(
                                    &rgb,
                                    w,
                                    h,
                                    tw,
                                    th,
                                    paddock_engine::pillow::Filter::Lanczos3,
                                );
                                Ok((rgb, tw, th, w, h))
                            })
                            .collect()
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().expect("frame decode panicked"))
                .collect()
        });
    let mut out = Vec::with_capacity(uniq.len());
    let mut src: Option<(usize, usize)> = None;
    for part in parts {
        for (rgb, tw, th, w, h) in part? {
            // one grid a video: the reference resizes the whole clip at once
            if src.is_some_and(|s| s != (w, h)) {
                return Err("input_video frames must all be the same size".into());
            }
            src = Some((w, h));
            out.push((rgb, tw, th));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn budget() -> VideoBudget {
        VideoBudget {
            cell_px: 56,
            pair_tokens: 256,
            fps: 2.0,
            max_frames: 600,
        }
    }

    #[test]
    fn the_contract_refuses_ambiguous_frames() {
        let f = |t: Option<f64>| match t {
            Some(t) => json!({"image_url": "x", "timestamp": t}),
            None => json!({"image_url": "x"}),
        };
        for frames in [
            json!([]),
            json!([f(Some(0.0)), f(None)]),
            json!([f(Some(1.0)), f(Some(0.5))]),
            json!([f(Some(-1.0))]),
        ] {
            assert!(parse(&json!({"input_video": {"frames": frames}})).is_err());
        }
        assert!(parse(&json!({"input_video": {"frames": [f(None)], "audio": true}})).is_err());
        assert!(parse(&json!({"input_video": {"frames": [f(None)], "fps": 0.0}})).is_err());
        assert!(parse(&json!({"input_video": {"frames": [f(Some(0.0)), f(Some(0.5))]}})).is_ok());
    }

    /// The reference's own numbers: 10 s at 30 fps samples 20 frames, a
    /// 1-frame clip one pair of the same frame, and 11 pre-sampled frames
    /// round down to 10 (frame 9 skipped, as linspace has it).
    #[test]
    fn sampling_follows_the_processor() {
        let b = budget();
        let s = b.sample(300, 30.0);
        assert_eq!(s.len(), 20);
        assert_eq!((s[0], s[1], s[19]), (0, 15, 299));
        assert_eq!(b.sample(1, 30.0), vec![0, 0]);
        assert_eq!(b.sample(11, 2.0), vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 10]);
        // the cap: 20 minutes at 2 fps is 2400 frames, sampled to 600
        assert_eq!(b.sample(2400, 2.0).len(), 600);
    }

    /// A streamed clip lays out the prompt its decoded frames would: the
    /// same tokens, each pair the size and time it had - by key, with no
    /// frames, every pair pointing at its place in the clip's source.
    #[test]
    fn a_streamed_clip_lays_out_the_decoded_prompt() {
        struct NoFrames;
        impl PairSource for NoFrames {
            fn start(&self) {}
            fn pair(&self, _: usize) -> Option<Result<[Vec<u8>; 2], String>> {
                None
            }
        }
        let tok = |s: &str| Ok(s.bytes().map(u32::from).collect::<Vec<u32>>());
        let frame = |seed: u8| {
            (0..12 * 8 * 3)
                .map(|i| (i as u8) ^ seed)
                .collect::<Vec<u8>>()
        };
        let pairs: crate::video_mp4::Pairs = (0..3u8)
            .map(|g| ([frame(2 * g), frame(2 * g + 1)], 12, 8, f64::from(g) * 1.04))
            .collect();
        let places: Vec<PairPlace> = pairs
            .iter()
            .enumerate()
            .map(|(g, (_, w, h, t))| PairPlace {
                key: [g as u8; 32],
                w: *w,
                h: *h,
                t: *t,
            })
            .collect();
        let decoded = lay_out(pairs, &tok).expect("lay out");
        let source: Arc<dyn PairSource> = Arc::new(NoFrames);
        let streamed = lay_out_keyed(&places, &source, &tok).expect("lay out by key");
        assert_eq!(decoded.len(), streamed.len());
        for (i, (a, b)) in decoded.iter().zip(&streamed).enumerate() {
            match (a, b) {
                (MmChunk::Text(x), MmChunk::Text(y)) => assert_eq!(x, y, "chunk {i}"),
                (
                    MmChunk::VideoPair {
                        frames, w, h, key, ..
                    },
                    MmChunk::VideoPair {
                        frames: none,
                        w: w2,
                        h: h2,
                        key: key2,
                        source,
                    },
                ) => {
                    assert_eq!((w, h), (w2, h2), "chunk {i}");
                    assert_eq!(*key, Some(video_pair_key(&frames[0], &frames[1], *w, *h)));
                    assert_eq!(*key2, Some([(i / 2) as u8; 32]), "chunk {i}");
                    assert!(none.iter().all(|f| f.is_empty()), "chunk {i}");
                    assert_eq!(source.as_ref().map(|r| r.index), Some(i / 2), "chunk {i}");
                }
                _ => panic!("chunk {i}: kinds differ"),
            }
        }
    }

    /// The layout against the reference processor: `MUSE_VIDEO_PROMPT_REF`
    /// holds cases (frame files and timestamps, or an MP4 decoded here on
    /// NVDEC, and the ids transformers' MuseGlimmerProcessor gives a bare
    /// `<|video|>` for them), and
    /// `MUSE_TOKENIZER` the checkpoint dir. Our expansion, each pair counted
    /// as its soft-token rows of `<|video|>`, must be those ids exactly.
    #[test]
    fn layout_matches_the_processor() {
        use base64::Engine as _;
        let (Some(reference), Some(dir)) = (
            std::env::var_os("MUSE_VIDEO_PROMPT_REF"),
            std::env::var_os("MUSE_TOKENIZER"),
        ) else {
            eprintln!("skipped: MUSE_VIDEO_PROMPT_REF / MUSE_TOKENIZER unset");
            return;
        };
        let reference = std::path::PathBuf::from(reference);
        let cases: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(&reference).expect("reference")).expect("json");
        let tokz = paddock_tokenizer::GgufTokenizer::from_hf_dir(std::path::Path::new(&dir))
            .expect("tokenizer");
        let pad = tokz.token_to_id(VIDEO_PAD).expect("<|video|>");
        let tok = |s: &str| tokz.encode(s).map_err(|e| e.to_string());
        let b = budget();
        for (c, case) in cases.iter().enumerate() {
            // an MP4 case: the file itself as a video_url data URL
            let part = if let Some(mp4) = case["mp4"].as_str() {
                let b64 = base64::engine::general_purpose::STANDARD
                    .encode(std::fs::read(mp4).expect("clip"));
                json!({"type": "video_url",
                    "video_url": {"url": format!("data:video/mp4;base64,{b64}")}})
            } else {
                let files = case["frames"].as_array().expect("frames");
                let times = case["timestamps"].as_array().expect("timestamps");
                let frames: Vec<serde_json::Value> = files
                    .iter()
                    .zip(times)
                    .map(|(f, t)| {
                        let path = reference.with_file_name(f.as_str().expect("file"));
                        let b64 = base64::engine::general_purpose::STANDARD
                            .encode(std::fs::read(path).expect("frame"));
                        json!({"image_url": format!("data:image/jpeg;base64,{b64}"), "timestamp": t})
                    })
                    .collect();
                json!({"type": "input_video", "input_video": {"frames": frames}})
            };
            let mut ids = Vec::new();
            for ch in expand(&part, b, &tok).expect("expand") {
                match ch {
                    MmChunk::Text(t) => ids.extend(t),
                    MmChunk::VideoPair { w, h, .. } => {
                        let n = b.tokens_for(w as u32, h as u32) as usize;
                        ids.extend(std::iter::repeat_n(pad, n));
                    }
                    _ => unreachable!(),
                }
            }
            let want: Vec<u32> = case["expected"]
                .as_array()
                .expect("expected")
                .iter()
                .map(|v| v.as_u64().expect("id") as u32)
                .skip(1) // the processor's BOS
                .collect();
            assert_eq!(
                ids, want,
                "case {c}: the expansion differs from the processor's"
            );
            println!("case {c}: {} ids, identical", ids.len());
        }
    }

    /// Samples in, samples out: frames at the processor's rate are kept, an
    /// odd count padded with its last; a movie at its own rate is sampled.
    #[test]
    fn presampled_frames_are_kept() {
        let b = budget();
        assert_eq!(frame_plan(5, 2.0, b), vec![0, 1, 2, 3, 4, 4]);
        assert_eq!(frame_plan(4, 1.9, b), vec![0, 1, 2, 3]);
        assert_eq!(frame_plan(1, 2.0, b), vec![0, 0]);
        assert_eq!(frame_plan(300, 30.0, b).len(), 20);
        assert_eq!(frame_plan(2400, 2.0, b).len(), 600);
    }
}
