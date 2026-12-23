//! MP4 / QuickTime video parts (`video_url` / `video` data URLs) for a tower
//! that embeds frame pairs: the container read here, the pictures decoded on
//! the GPU's own video engine (NVDEC, `paddock_engine::gpu::video`) - no codec
//! runs on the host - and the frames chosen, stamped and sized the way the
//! model's reference loader does it.
//!
//! References: Meta's Muse Glimmer runtime (ExecuTorch
//! `muse_glimmer_video_ffmpeg.cpp` + `muse_glimmer_video_sampling.h`) for the
//! container rules - visible frames only (edit lists), the track's display
//! size and rotation, `samples = max(2, int(min(600, frames, 2 * seconds)))`
//! rounded to pairs, frame `n * (frames - 1) / (samples - 1)` - and
//! transformers' loaders (PyAV, torchcodec: FFmpeg with the frame's own
//! matrix) for the pixels (`ColorPath::Reference`) and the stamps: a pair is
//! `index / average_rate`. Meta's runtime stamps `index * seconds / frames`,
//! which rounds the other way at a .x5 boundary (21.45 s -> "21.5" against
//! "21.4"; 2 of the 52 stamps on Meta's own demo clip). H.264 decodes bit-exactly on any conforming
//! decoder; H.265 rides the same engine (the reference runtime reads H.264
//! only).
//!
//! ISO/IEC 14496-12 boxes read: ftyp, moov/mvhd, trak/tkhd, edts/elst,
//! mdia/mdhd, hdlr, minf/dinf/dref, stbl/{stsd (avc1/avc3 + avcC, hvc1/hev1 +
//! hvcC), stts, ctts, stsc, stsz, stco, co64}. Fragmented files (moof) and
//! multi-segment edit lists are refused by name.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use paddock_engine::generator::VideoBudget;
use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu::video::{Codec, ColorPath, VideoDecoder};
use paddock_engine::service::PairSource;

use crate::video_stream::{Frames, PairQueue, Take};

/// The most frames a file may hold (Meta's runtime: the compressed scan's
/// bound), and the most source pixels a decode may touch.
const MAX_FRAMES: usize = 18_000;
const MAX_DECODE_PIXELS: u64 = 8 << 30;

fn be16(d: &[u8], o: usize) -> Result<u16, String> {
    d.get(o..o + 2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]))
        .ok_or_else(|| "MP4: a box is truncated".to_string())
}

fn be32(d: &[u8], o: usize) -> Result<u32, String> {
    d.get(o..o + 4)
        .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| "MP4: a box is truncated".to_string())
}

fn be64(d: &[u8], o: usize) -> Result<u64, String> {
    Ok(((be32(d, o)? as u64) << 32) | be32(d, o + 4)? as u64)
}

/// The sibling boxes of `d`: (type, body).
fn boxes(mut d: &[u8]) -> Result<Vec<([u8; 4], &[u8])>, String> {
    let mut out = Vec::new();
    while d.len() >= 8 {
        let kind: [u8; 4] = d[4..8].try_into().expect("4 bytes");
        let (hdr, size) = match be32(d, 0)? {
            1 => (16usize, be64(d, 8)?),
            0 => (8, d.len() as u64),
            s => (8, s as u64),
        };
        if size < hdr as u64 || size > d.len() as u64 {
            return Err(format!(
                "MP4: box {:?} runs past its parent",
                String::from_utf8_lossy(&kind)
            ));
        }
        out.push((kind, &d[hdr..size as usize]));
        d = &d[size as usize..];
    }
    Ok(out)
}

fn child<'a>(d: &'a [u8], kind: &[u8; 4]) -> Result<Option<&'a [u8]>, String> {
    Ok(boxes(d)?
        .into_iter()
        .find(|(k, _)| k == kind)
        .map(|(_, b)| b))
}

fn need<'a>(d: &'a [u8], kind: &[u8; 4]) -> Result<&'a [u8], String> {
    child(d, kind)?.ok_or_else(|| {
        format!(
            "MP4: the video track has no {} box",
            String::from_utf8_lossy(kind)
        )
    })
}

/// A unit-axis display transform (tkhd matrix a, b, c, d): rotations by
/// quarter turns and mirrors, the only ones a frame can take exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rotation {
    a: i32,
    b: i32,
    c: i32,
    d: i32,
}

impl Rotation {
    fn valid(&self) -> bool {
        self.a.abs() + self.c.abs() == 1
            && self.b.abs() + self.d.abs() == 1
            && self.a * self.d - self.b * self.c != 0
    }
}

struct Sample {
    offset: u64,
    size: u32,
    /// presentation time, media timescale
    cts: i64,
}

/// One file's video track, read.
pub(crate) struct Track {
    codec: Codec,
    /// bytes of each NAL unit's length prefix
    nal_len: usize,
    /// the parameter sets (VPS / SPS / PPS), as NAL units
    params: Vec<Vec<u8>>,
    /// decode order
    samples: Vec<Sample>,
    /// sample indices in presentation order, the edit list applied
    visible: Vec<usize>,
    seconds: f64,
    /// FFmpeg's `average_rate`: samples * timescale / duration, the rational
    /// read as a float once
    fps: f64,
    /// tkhd's display size, before rotation
    display: (u32, u32),
    rot: Rotation,
}

/// Read the first video track of an MP4 / QuickTime file.
pub(crate) fn read(file: &[u8]) -> Result<Track, String> {
    if file.get(4..8) != Some(b"ftyp") {
        return Err("not an MP4 / QuickTime file (no ftyp box)".into());
    }
    let top = boxes(file)?;
    if top.iter().any(|(k, _)| k == b"moof") {
        return Err("fragmented MP4 is not read - export the video as a regular MP4".into());
    }
    let moov = top
        .iter()
        .find(|(k, _)| k == b"moov")
        .map(|(_, b)| *b)
        .ok_or("MP4: no moov box")?;
    let mvhd = need(moov, b"mvhd")?;
    let movie_scale = if mvhd.first() == Some(&1) {
        be32(mvhd, 20)?
    } else {
        be32(mvhd, 12)?
    };
    for (k, trak) in boxes(moov)? {
        if &k != b"trak" {
            continue;
        }
        let mdia = need(trak, b"mdia")?;
        let hdlr = need(mdia, b"hdlr")?;
        if hdlr.get(8..12) != Some(b"vide") {
            continue;
        }
        return read_track(trak, mdia, movie_scale, file);
    }
    Err("MP4: no video track".into())
}

fn read_track(trak: &[u8], mdia: &[u8], movie_scale: u32, file: &[u8]) -> Result<Track, String> {
    let tkhd = need(trak, b"tkhd")?;
    let v1 = match tkhd.first() {
        Some(0) => false,
        Some(1) => true,
        _ => return Err("MP4: tkhd version".into()),
    };
    let m = if v1 { 52 } else { 40 };
    let fixed = |i: usize| -> Result<i32, String> {
        let v = be32(tkhd, m + 4 * i)? as i32;
        if v % 65536 != 0 {
            return Err("MP4: the track is rotated by a non-quarter turn".into());
        }
        Ok(v / 65536)
    };
    let rot = Rotation {
        a: fixed(0)?,
        b: fixed(1)?,
        c: fixed(3)?,
        d: fixed(4)?,
    };
    if !rot.valid() {
        return Err("MP4: the track's display matrix is not a quarter-turn rotation".into());
    }
    let wh = if v1 { 88 } else { 76 };
    let display = (be32(tkhd, wh)? >> 16, be32(tkhd, wh + 4)? >> 16);
    if display.0 == 0 || display.1 == 0 {
        return Err("MP4: the track has no display size".into());
    }

    let mdhd = need(mdia, b"mdhd")?;
    let (scale, duration) = if mdhd.first() == Some(&1) {
        (be32(mdhd, 20)?, be64(mdhd, 24)?)
    } else {
        (be32(mdhd, 12)?, be32(mdhd, 16)? as u64)
    };
    if scale == 0 {
        return Err("MP4: the track's timescale is 0".into());
    }
    let minf = need(mdia, b"minf")?;
    // only self-contained data (every dref entry a `url ` with flag 1)
    let dref = need(need(minf, b"dinf")?, b"dref")?;
    let n_refs = be32(dref, 4)?;
    let refs = boxes(dref.get(8..).unwrap_or_default())?;
    if n_refs == 0
        || refs.len() != n_refs as usize
        || refs
            .iter()
            .any(|(k, b)| k != b"url " || be32(b, 0).ok() != Some(1))
    {
        return Err("MP4: the video data lives outside the file".into());
    }

    let stbl = need(minf, b"stbl")?;
    let (codec, nal_len, params) = sample_entry(need(stbl, b"stsd")?)?;

    // sizes
    let stsz = need(stbl, b"stsz")?;
    let fixed_size = be32(stsz, 4)?;
    let count = be32(stsz, 8)? as usize;
    if count == 0 {
        return Err("MP4: the video track holds no samples".into());
    }
    if count > MAX_FRAMES {
        return Err(format!(
            "the video has {count} frames; at most {MAX_FRAMES} are read"
        ));
    }
    let sizes: Vec<u32> = if fixed_size != 0 {
        vec![fixed_size; count]
    } else {
        (0..count)
            .map(|i| be32(stsz, 12 + 4 * i))
            .collect::<Result<_, _>>()?
    };
    // chunk offsets
    let chunks: Vec<u64> = if let Some(stco) = child(stbl, b"stco")? {
        (0..be32(stco, 4)? as usize)
            .map(|i| be32(stco, 8 + 4 * i).map(u64::from))
            .collect::<Result<_, _>>()?
    } else {
        let co64 = need(stbl, b"co64")?;
        (0..be32(co64, 4)? as usize)
            .map(|i| be64(co64, 8 + 8 * i))
            .collect::<Result<_, _>>()?
    };
    // sample -> chunk
    let stsc = need(stbl, b"stsc")?;
    let runs: Vec<(u32, u32)> = (0..be32(stsc, 4)? as usize)
        .map(|i| Ok((be32(stsc, 8 + 12 * i)?, be32(stsc, 12 + 12 * i)?)))
        .collect::<Result<_, String>>()?;
    let mut offsets = Vec::with_capacity(count);
    'chunks: for (r, &(first, per)) in runs.iter().enumerate() {
        let last = runs.get(r + 1).map_or(chunks.len() as u32, |n| n.0 - 1);
        for chunk in first..=last {
            let mut at = *chunks
                .get(chunk as usize - 1)
                .ok_or("MP4: stsc names a chunk stco does not")?;
            for _ in 0..per {
                if offsets.len() == count {
                    break 'chunks;
                }
                offsets.push(at);
                at += sizes[offsets.len() - 1] as u64;
            }
        }
    }
    if offsets.len() != count {
        return Err("MP4: the chunk table covers fewer samples than stsz".into());
    }
    // decode times, then presentation times
    let stts = need(stbl, b"stts")?;
    let mut dts = Vec::with_capacity(count);
    let mut t = 0i64;
    for i in 0..be32(stts, 4)? as usize {
        let (n, delta) = (be32(stts, 8 + 8 * i)?, be32(stts, 12 + 8 * i)?);
        for _ in 0..n {
            dts.push(t);
            t += delta as i64;
        }
    }
    if dts.len() < count {
        return Err("MP4: stts covers fewer samples than stsz".into());
    }
    let mut cts = dts[..count].to_vec();
    if let Some(ctts) = child(stbl, b"ctts")? {
        let signed = ctts.first() == Some(&1);
        let mut s = 0usize;
        for i in 0..be32(ctts, 4)? as usize {
            let n = be32(ctts, 8 + 8 * i)? as usize;
            let raw = be32(ctts, 12 + 8 * i)?;
            let off = if signed {
                raw as i32 as i64
            } else {
                raw as i64
            };
            for c in cts.iter_mut().skip(s).take(n) {
                *c += off;
            }
            s += n;
        }
    }
    let samples: Vec<Sample> = (0..count)
        .map(|i| Sample {
            offset: offsets[i],
            size: sizes[i],
            cts: cts[i],
        })
        .collect();
    for s in &samples {
        if s.offset.saturating_add(s.size as u64) > file.len() as u64 {
            return Err("MP4: a sample lies past the end of the file".into());
        }
    }

    // the edit list: one segment (after an optional leading empty one)
    // selects the presented span; frames outside it are decoded, not shown
    let mut window: Option<(i64, Option<i64>)> = None;
    // the clip's length is the media header's, as FFmpeg reports it - the
    // edit's own span is in the movie's coarser timescale (52.634 s for
    // 52.6333)
    let seconds = duration as f64 / scale as f64;
    if let Some(elst) = child(trak, b"edts")?
        .map(|e| child(e, b"elst"))
        .transpose()?
        .flatten()
    {
        let v1 = elst.first() == Some(&1);
        let n = be32(elst, 4)? as usize;
        let mut segs = Vec::new();
        for i in 0..n {
            let (dur, media) = if v1 {
                let o = 8 + 20 * i;
                (be64(elst, o)?, be64(elst, o + 8)? as i64)
            } else {
                let o = 8 + 12 * i;
                (be32(elst, o)? as u64, be32(elst, o + 4)? as i32 as i64)
            };
            if media != -1 {
                segs.push((dur, media));
            }
        }
        match segs.as_slice() {
            [] => {}
            [(dur, media)] => {
                let span = (*dur > 0 && movie_scale > 0)
                    .then(|| (*dur as u128 * scale as u128 / movie_scale as u128) as i64);
                window = Some((*media, span.map(|s| media + s)));
            }
            _ => {
                return Err(
                    "this MP4's edit list splices several segments - export it as a plain clip"
                        .into(),
                );
            }
        }
    }
    let mut visible: Vec<usize> = (0..count)
        .filter(|&i| {
            window.is_none_or(|(from, to)| {
                samples[i].cts >= from && to.is_none_or(|to| samples[i].cts < to)
            })
        })
        .collect();
    visible.sort_by_key(|&i| samples[i].cts);
    if visible.is_empty() || !(seconds.is_finite() && seconds > 0.0) {
        return Err("MP4: the video track presents no frames".into());
    }
    let fps = (count as u64 * scale as u64) as f64 / duration as f64;
    if !(fps.is_finite() && fps > 0.0) {
        return Err("MP4: the video track has no duration".into());
    }
    Ok(Track {
        codec,
        nal_len,
        params,
        samples,
        visible,
        seconds,
        fps,
        display,
        rot,
    })
}

/// The track's one sample description: codec, NAL length size and the
/// parameter sets from avcC / hvcC.
fn sample_entry(stsd: &[u8]) -> Result<(Codec, usize, Vec<Vec<u8>>), String> {
    let entries = boxes(stsd.get(8..).unwrap_or_default())?;
    let (kind, entry) = entries.first().ok_or("MP4: no sample description")?;
    // the VisualSampleEntry fields before its child boxes
    let kids = entry
        .get(78..)
        .ok_or("MP4: the sample entry is truncated")?;
    let nal = |d: &[u8], o: &mut usize| -> Result<Vec<u8>, String> {
        let n = be16(d, *o)? as usize;
        let v = d
            .get(*o + 2..*o + 2 + n)
            .ok_or("MP4: a parameter set is truncated")?
            .to_vec();
        *o += 2 + n;
        Ok(v)
    };
    match kind {
        b"avc1" | b"avc3" => {
            let c = need(kids, b"avcC")?;
            let short = || "MP4: avcC is truncated".to_string();
            let nal_len = (*c.get(4).ok_or_else(short)? & 3) as usize + 1;
            let mut params = Vec::new();
            let mut o = 6;
            for _ in 0..(*c.get(5).ok_or_else(short)? & 0x1f) {
                params.push(nal(c, &mut o)?);
            }
            let n_pps = *c.get(o).ok_or_else(short)?;
            o += 1;
            for _ in 0..n_pps {
                params.push(nal(c, &mut o)?);
            }
            Ok((Codec::H264, nal_len, params))
        }
        b"hvc1" | b"hev1" => {
            let c = need(kids, b"hvcC")?;
            let short = || "MP4: hvcC is truncated".to_string();
            let nal_len = (*c.get(21).ok_or_else(short)? & 3) as usize + 1;
            let mut params = Vec::new();
            let mut o = 23;
            for _ in 0..*c.get(22).ok_or_else(short)? {
                // array_completeness | NAL unit type, then the unit count
                let n = be16(c, o + 1)?;
                o += 3;
                for _ in 0..n {
                    params.push(nal(c, &mut o)?);
                }
            }
            Ok((Codec::Hevc, nal_len, params))
        }
        other => Err(format!(
            "the video is {:?}; H.264 (avc1) and H.265 (hvc1) are decoded",
            String::from_utf8_lossy(other)
        )),
    }
}

/// One sample as an Annex-B access unit: each length prefix replaced by a
/// start code, the parameter sets ahead of a random access point.
fn annexb(t: &Track, s: &Sample, file: &[u8], first: bool) -> Result<Vec<u8>, String> {
    let data = &file[s.offset as usize..(s.offset + s.size as u64) as usize];
    let mut out = Vec::with_capacity(data.len() + 64);
    if first {
        for p in &t.params {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(p);
        }
    }
    let mut o = 0usize;
    while o < data.len() {
        let mut n = 0usize;
        for i in 0..t.nal_len {
            n = n << 8 | *data.get(o + i).ok_or("MP4: a NAL unit is truncated")? as usize;
        }
        o += t.nal_len;
        let unit = data
            .get(o..o + n)
            .ok_or("MP4: a NAL unit runs past its sample")?;
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(unit);
        o += n;
    }
    Ok(out)
}

/// The reference's frame plan over `frames` visible frames lasting
/// `seconds`: the frame indices, pairs back to back.
pub(crate) fn plan(frames: usize, seconds: f64, budget: VideoBudget) -> Vec<usize> {
    let cap = (budget.max_frames as f64)
        .min(frames as f64)
        .min(seconds * budget.fps);
    let samples = ((cap as usize) / 2 * 2).max(2);
    (0..samples)
        .map(|n| (n as u64 * (frames as u64 - 1) / (samples as u64 - 1)) as usize)
        .collect()
}

/// Quarter-turn a decoded frame (Meta's `orient_rgb`).
fn orient(rgb: &[u8], w: usize, h: usize, r: Rotation) -> (Vec<u8>, usize, usize) {
    if r == (Rotation {
        a: 1,
        b: 0,
        c: 0,
        d: 1,
    }) {
        return (rgb.to_vec(), w, h);
    }
    let (ow, oh) = if r.a != 0 { (w, h) } else { (h, w) };
    let (wi, hi) = (w as i32, h as i32);
    let x0 = -(r.a * (wi - 1)).min(0) - (r.c * (hi - 1)).min(0);
    let y0 = -(r.b * (wi - 1)).min(0) - (r.d * (hi - 1)).min(0);
    let mut out = vec![0u8; rgb.len()];
    for y in 0..hi {
        for x in 0..wi {
            let dx = (x0 + r.a * x + r.c * y) as usize;
            let dy = (y0 + r.b * x + r.d * y) as usize;
            let s = (y as usize * w + x as usize) * 3;
            let d = (dy * ow + dx) * 3;
            out[d..d + 3].copy_from_slice(&rgb[s..s + 3]);
        }
    }
    (out, ow, oh)
}

/// The decode device: the served model's GPU and pack, recorded at load.
static DEVICE: OnceLock<(usize, Option<PathBuf>)> = OnceLock::new();

pub(crate) fn set_device(gpu: usize, pack: Option<PathBuf>) {
    let _ = DEVICE.set((gpu, pack));
}

/// An executor of the decoder's own, opened on the first video: the engine
/// thread owns the serving one.
fn exec() -> Result<Arc<GpuExecutor>, String> {
    static EXEC: OnceLock<Result<Arc<GpuExecutor>, String>> = OnceLock::new();
    EXEC.get_or_init(|| {
        let (gpu, pack) = DEVICE.get().cloned().unwrap_or((0, None));
        GpuExecutor::with_pack(gpu, pack.as_deref())
            .map(Arc::new)
            .map_err(|e| format!("video decode: {e}"))
    })
    .clone()
}

/// A file's sampled frames: pairs back to back, each frame stretched to the
/// pair grid, and each pair's timestamp.
pub(crate) type Pairs = Vec<([Vec<u8>; 2], usize, usize, f64)>;

/// One pair of a clip, as the prompt lays it out: its store identity, the
/// size its frames are stretched to, and its timestamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PairPlace {
    pub key: [u8; 32],
    pub w: usize,
    pub h: usize,
    pub t: f64,
}

/// Decoded frames a streaming clip may hold ahead of the tower (~6 MB a
/// 1080p pair on the pair grid).
const STREAM_WINDOW: usize = 16;

/// A file opened for streaming: the pair layout from the container alone,
/// the frames decoded on demand (`source`).
pub(crate) struct Clip {
    pub places: Vec<PairPlace>,
    pub source: Arc<Mp4Stream>,
}

/// Read `file`'s container and plan its pairs without decoding a frame. A
/// pair's key is the FILE's identity and the pair's place in it (blake3
/// over the file digest, the sampling budget, the pair grid and the index):
/// the same file sent again keys the same rows, so its prefix and stored
/// pairs serve without a decode, and a fresh file is admitted at once - its
/// frames decode while the tower works through the first pairs.
pub(crate) fn open(file: Vec<u8>, budget: VideoBudget) -> Result<Clip, String> {
    let t = read(&file)?;
    let idx = plan(t.visible.len(), t.seconds, budget);
    let (gw, gh) = grid(&t, budget);
    let mut uniq = idx.clone();
    uniq.dedup();
    if (t.display.0 as u64) * (t.display.1 as u64) * uniq.len() as u64 > MAX_DECODE_PIXELS {
        return Err("the video's sampled frames exceed the decode budget".into());
    }
    let id = blake3::hash(&file);
    let places = idx
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .map(|(p, &[a, _])| {
            let mut h = blake3::Hasher::new();
            h.update(b"muse mp4 frame pair/1");
            h.update(id.as_bytes());
            h.update(&budget.cell_px.to_le_bytes());
            h.update(&budget.pair_tokens.to_le_bytes());
            h.update(&budget.fps.to_le_bytes());
            h.update(&budget.max_frames.to_le_bytes());
            h.update(&(gw as u64).to_le_bytes());
            h.update(&(gh as u64).to_le_bytes());
            h.update(&(p as u64).to_le_bytes());
            PairPlace {
                key: *h.finalize().as_bytes(),
                w: gw,
                h: gh,
                t: a as f64 / t.fps,
            }
        })
        .collect();
    let source = Arc::new(Mp4Stream(Arc::new(StreamInner {
        file,
        track: t,
        idx,
        grid: (gw, gh),
        queue: PairQueue::new(STREAM_WINDOW),
        started: std::sync::atomic::AtomicBool::new(false),
    })));
    Ok(Clip { places, source })
}

/// The pair grid: from the display size (rotated), as the reference has it.
fn grid(t: &Track, budget: VideoBudget) -> (usize, usize) {
    let (dw, dh) = if t.rot.a != 0 {
        t.display
    } else {
        (t.display.1, t.display.0)
    };
    let (gw, gh) = budget.frame_px(dw, dh);
    (gw as usize, gh as usize)
}

/// A clip's frame pairs, decoded on a thread of its own once the engine
/// first asks (`PairSource`): in order, through a bounded window
/// (`video_stream`). Dropping the last reference stops the decode.
pub(crate) struct Mp4Stream(Arc<StreamInner>);

struct StreamInner {
    file: Vec<u8>,
    track: Track,
    idx: Vec<usize>,
    grid: (usize, usize),
    queue: PairQueue,
    started: std::sync::atomic::AtomicBool,
}

impl StreamInner {
    /// Decode the clip into the queue: each sampled frame oriented and
    /// stretched as it comes out, each pair handed over once both are in.
    fn run(&self) -> Result<(), String> {
        let t = &self.track;
        let (gw, gh) = self.grid;
        let mut uniq = self.idx.clone();
        uniq.dedup();
        // frame -> the (pair, side) places it fills (the pad repeats one)
        let mut fills: std::collections::HashMap<usize, Vec<(usize, usize)>> =
            std::collections::HashMap::new();
        for (j, &i) in self.idx.iter().enumerate() {
            fills.entry(i).or_default().push((j / 2, j % 2));
        }
        let mut half: std::collections::BTreeMap<usize, [Option<Vec<u8>>; 2]> =
            std::collections::BTreeMap::new();
        decode_each(t, &self.file, &uniq, |i, rgb, w, h| {
            let fill = &fills[&i];
            if !fill.iter().any(|&(p, _)| self.queue.wanted(p)) {
                // every pair it fills was swept past (cached): no stretch;
                // a placeholder keeps the pairs completing in order
                for &(p, side) in fill {
                    half.entry(p).or_default()[side] = Some(Vec::new());
                }
                return drain(&mut half, &self.queue);
            }
            let (rgb, w, h) = orient(&rgb, w, h, t.rot);
            let rgb = paddock_engine::pillow::resize_rgb8(
                &rgb,
                w,
                h,
                gw,
                gh,
                paddock_engine::pillow::Filter::Lanczos3,
            );
            for &(p, side) in fill {
                half.entry(p).or_default()[side] = Some(rgb.clone());
            }
            drain(&mut half, &self.queue)
        })
    }
}

/// Hand every completed pair at the front of `half` to the queue - pairs
/// complete in order, frames coming out in presentation order. A pair with
/// a skipped (empty) frame was never wanted: the queue drops it.
fn drain(
    half: &mut std::collections::BTreeMap<usize, [Option<Vec<u8>>; 2]>,
    queue: &PairQueue,
) -> Result<(), String> {
    while let Some(e) = half.first_entry() {
        if e.get().iter().any(Option::is_none) {
            break;
        }
        let (p, [a, b]) = e.remove_entry();
        let f: Frames = [a.expect("checked"), b.expect("checked")];
        if f.iter().any(Vec::is_empty) {
            queue.skip(p)?;
        } else {
            queue.put(p, f)?;
        }
    }
    Ok(())
}

impl PairSource for Mp4Stream {
    fn start(&self) {
        use std::sync::atomic::Ordering;
        if self.0.started.swap(true, Ordering::AcqRel) {
            return;
        }
        let inner = self.0.clone();
        std::thread::Builder::new()
            .name("video-decode".into())
            .spawn(move || {
                let r = inner.run();
                inner.queue.finish(r);
            })
            .map(drop)
            .unwrap_or_else(|e| {
                self.0
                    .queue
                    .finish(Err(format!("video decode thread: {e}")))
            });
    }

    fn pair(&self, index: usize) -> Option<Result<[Vec<u8>; 2], String>> {
        match self.0.queue.take(index) {
            Take::Pair(f) => Some(Ok(f)),
            Take::Waiting => None,
            Take::Failed(e) => Some(Err(e)),
        }
    }
}

impl Drop for Mp4Stream {
    fn drop(&mut self) {
        self.0.queue.cancel();
    }
}

/// Decode `file` into the reference's frame pairs, all at once - the
/// streaming path's reference in the gates.
#[cfg(test)]
pub(crate) fn decode(file: &[u8], budget: VideoBudget) -> Result<Pairs, String> {
    let t = read(file)?;
    let idx = plan(t.visible.len(), t.seconds, budget);
    let (gw, gh) = grid(&t, budget);
    let got = decode_frames(&t, file, &idx, |rgb, w, h| {
        let (rgb, w, h) = orient(&rgb, w, h, t.rot);
        paddock_engine::pillow::resize_rgb8(
            &rgb,
            w,
            h,
            gw,
            gh,
            paddock_engine::pillow::Filter::Lanczos3,
        )
    })?;
    let frame = |i: usize| -> Result<Vec<u8>, String> {
        got.get(&i)
            .cloned()
            .ok_or_else(|| format!("video frame {i} never came out of the decoder"))
    };
    idx.as_chunks::<2>()
        .0
        .iter()
        .map(|&[a, b]| Ok(([frame(a)?, frame(b)?], gw, gh, a as f64 / t.fps)))
        .collect()
}

/// [`decode_each`], the kept frames collected by index.
#[cfg(test)]
fn decode_frames(
    t: &Track,
    file: &[u8],
    idx: &[usize],
    mut each: impl FnMut(Vec<u8>, usize, usize) -> Vec<u8>,
) -> Result<std::collections::HashMap<usize, Vec<u8>>, String> {
    let mut got = std::collections::HashMap::new();
    decode_each(t, file, idx, |i, rgb, w, h| {
        got.insert(i, each(rgb, w, h));
        Ok(())
    })?;
    Ok(got)
}

/// Decode the whole track, handing visible frames `idx` (presentation
/// positions) to `each(index, rgb, w, h)` as they come out, in presentation
/// order - straight away, so the caller holds only what it keeps. An Err
/// from `each` stops the decode.
fn decode_each(
    t: &Track,
    file: &[u8],
    idx: &[usize],
    mut each: impl FnMut(usize, Vec<u8>, usize, usize) -> Result<(), String>,
) -> Result<(), String> {
    let wanted: std::collections::HashMap<i64, usize> = idx
        .iter()
        .map(|&i| (t.samples[t.visible[i]].cts, i))
        .collect();
    let keys: std::collections::HashSet<i64> = wanted.keys().copied().collect();
    let mut dec = VideoDecoder::with_path(exec()?, t.codec, ColorPath::Reference)
        .map_err(|e| e.to_string())?;
    dec.set_keep(move |pts| keys.contains(&pts));
    let mut pixels = 0u64;
    let mut take = |dec: &VideoDecoder,
                    frames: Vec<paddock_engine::gpu::video::VideoFrame>|
     -> Result<(), String> {
        for f in frames {
            let Some(&i) = wanted.get(&f.pts) else {
                continue;
            };
            pixels += (f.width * f.height) as u64;
            if pixels > MAX_DECODE_PIXELS {
                return Err("the video's sampled frames exceed the decode budget".into());
            }
            let rgb = dec.download(&f).map_err(|e| e.to_string())?;
            each(i, rgb, f.width, f.height)?;
        }
        Ok(())
    };
    for (n, s) in t.samples.iter().enumerate() {
        let au = annexb(t, s, file, n == 0)?;
        let out = dec.decode(&au, s.cts).map_err(|e| e.to_string())?;
        take(&dec, out)?;
    }
    let out = dec.flush().map_err(|e| e.to_string())?;
    take(&dec, out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget() -> VideoBudget {
        VideoBudget {
            cell_px: 56,
            pair_tokens: 256,
            fps: 2.0,
            max_frames: 600,
        }
    }

    /// Meta's runtime numbers: the demo clip (3158 frames, 52.63 s) samples
    /// 104 frames, 30 apart; a one-frame clip one pair of that frame; a long
    /// clip caps at 600.
    #[test]
    fn plan_follows_the_reference() {
        let p = plan(3158, 808_448.0 / 15_360.0, budget());
        assert_eq!(p.len(), 104);
        assert_eq!((p[0], p[1], p[103]), (0, 30, 3157));
        assert_eq!(plan(1, 0.04, budget()), vec![0, 0]);
        assert_eq!(plan(90_000, 3000.0, budget()).len(), 600);
    }

    /// The decoded pixels against the reference (`MUSE_VIDEO_MP4` the clip,
    /// `MUSE_VIDEO_MP4_REF` a dir of PyAV-decoded frames: `exact<i>.rgb` =
    /// the exact BT matrix over PyAV's own YUV planes, chroma replicated,
    /// rounded once; `pyav<i>.rgb` = PyAV's rgb24, i.e. FFmpeg's SIMD
    /// kernel). The frame plan must match the reference's, and every
    /// decoded frame the exact conversion of the same YUV - which also proves
    /// the H.264 decode bit-exact.
    #[test]
    fn decoded_frames_match_the_reference() {
        let (Some(clip), Some(dir)) = (
            std::env::var_os("MUSE_VIDEO_MP4"),
            std::env::var_os("MUSE_VIDEO_MP4_REF"),
        ) else {
            eprintln!("skipped: MUSE_VIDEO_MP4 / MUSE_VIDEO_MP4_REF unset");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let r: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("ref.json")).unwrap()).unwrap();
        let file = std::fs::read(clip).unwrap();
        let t0 = std::time::Instant::now();
        let t = read(&file).expect("read");
        assert_eq!(t.visible.len() as u64, r["frames"].as_u64().unwrap());
        assert!((t.seconds - r["seconds"].as_f64().unwrap()).abs() < 1e-9);
        let idx = plan(t.visible.len(), t.seconds, budget());
        let want: Vec<usize> = r["plan"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(idx, want, "the frame plan");
        let pick: Vec<usize> = r["pick"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["index"].as_u64().unwrap() as usize)
            .collect();
        let got = decode_frames(&t, &file, &pick, |rgb, _, _| rgb).expect("decode");
        println!(
            "decoded {} frames, kept {} in {:.2} s",
            t.samples.len(),
            got.len(),
            t0.elapsed().as_secs_f64()
        );
        for i in pick {
            let ours = &got[&i];
            let exact = std::fs::read(dir.join(format!("exact{i}.rgb"))).unwrap();
            let pyav = std::fs::read(dir.join(format!("pyav{i}.rgb"))).unwrap();
            assert_eq!(ours.len(), exact.len(), "frame {i}: size");
            let off = |a: &[u8], b: &[u8]| {
                let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
                let m = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
                (n, m)
            };
            let (ne, me) = off(ours, &exact);
            let (np, mp) = off(ours, &pyav);
            println!(
                "frame {i}: vs exact {ne} bytes differ (max {me}), vs PyAV rgb24 {np} (max {mp})"
            );
            assert_eq!(
                ne, 0,
                "frame {i}: not the exact conversion of the reference's YUV"
            );
            assert!(mp <= 1, "frame {i}: {mp} levels off PyAV");
        }
    }

    /// The streamed pairs are the eager decode's, byte for byte, with the
    /// same sizes and stamps - read in order, and from a late pair first
    /// (the rest cached), which must not stall on the window. The keys are
    /// the file's: the same bytes key the same, another sampling another.
    /// `MUSE_VIDEO_MP4` names the clip (decoded on NVDEC).
    #[test]
    fn streamed_pairs_are_the_decoded_ones() {
        let Some(clip) = std::env::var_os("MUSE_VIDEO_MP4") else {
            eprintln!("skipped: MUSE_VIDEO_MP4 unset");
            return;
        };
        let file = std::fs::read(clip).unwrap();
        let t0 = std::time::Instant::now();
        let want = decode(&file, budget()).expect("decode");
        let eager = t0.elapsed().as_secs_f64();
        let n = want.len();
        for first in [0, n * 3 / 4] {
            let c = open(file.clone(), budget()).expect("open");
            assert_eq!(c.places.len(), n);
            for (p, w) in c.places.iter().zip(&want) {
                assert_eq!((p.w, p.h, p.t), (w.1, w.2, w.3));
            }
            let t0 = std::time::Instant::now();
            c.source.start();
            let mut first_ms = None;
            for (k, w) in want.iter().enumerate().skip(first) {
                let f = loop {
                    match c.source.pair(k) {
                        Some(r) => break r.expect("pair"),
                        None => std::thread::sleep(std::time::Duration::from_millis(1)),
                    }
                };
                first_ms.get_or_insert(t0.elapsed().as_secs_f64() * 1e3);
                assert!(f == w.0, "pair {k} differs from the eager decode");
            }
            println!(
                "pairs {first}..{n}: first after {:.0} ms, all in {:.2} s (eager decode {eager:.2} s)",
                first_ms.unwrap(),
                t0.elapsed().as_secs_f64()
            );
        }
        let again = open(file.clone(), budget()).expect("open");
        let other = open(
            file,
            VideoBudget {
                fps: 1.0,
                ..budget()
            },
        )
        .expect("open");
        let c = open(
            std::fs::read(std::env::var_os("MUSE_VIDEO_MP4").unwrap()).unwrap(),
            budget(),
        )
        .expect("open");
        assert_eq!(again.places[0].key, c.places[0].key);
        assert_ne!(other.places[0].key, c.places[0].key);
        assert_ne!(c.places[0].key, c.places[1].key);
    }

    #[test]
    fn quarter_turns_land_every_pixel() {
        // 3 x 2 frame, pixel value = its index
        let rgb: Vec<u8> = (0..6).flat_map(|i| [i, i, i]).collect();
        // 90 degrees clockwise (matrix 0, 1, -1, 0)
        let r = Rotation {
            a: 0,
            b: 1,
            c: -1,
            d: 0,
        };
        let (o, w, h) = orient(&rgb, 3, 2, r);
        assert_eq!((w, h), (2, 3));
        let px: Vec<u8> = o.chunks(3).map(|p| p[0]).collect();
        assert_eq!(px, vec![3, 0, 4, 1, 5, 2]);
    }
}
